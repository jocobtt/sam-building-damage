"""Analysis jobs that wait in a queue until a worker with the model loaded can take them.

The browser app answers one request at a time and is only there while its pod runs. Jobs are for everything else: a script
posts an image, gets an id straight away, and asks for the result later. The queue lives outside the pod that does the work,
so a job can be submitted while that pod is at zero replicas (it is what wakes it, see infra/app-autoscale) and is not lost
when the pod is replaced.

    submit        a gateway (sam_plat.gateway) stores the image and puts the job id at the back of the queue
    claim         a worker takes the oldest id, marks it running, and holds a lease on it
    renew         while it works, the worker keeps renewing the lease
    complete/fail the result (or the reason) is stored, and the lease is let go

Delivery is at least once: a worker that stops renewing its lease (the pod was killed, the node went away) has its job put back
at the front of the queue by `reap`, up to MAX_ATTEMPTS tries, so a job that crashes every worker that touches it ends as
`failed` instead of looping. A job that can never succeed (the image is unreadable) is failed at once with `Rejected`.

Two stores with the same behaviour: MemoryQueue (one process: tests, `--queue memory://`) and RedisQueue (Redis or Valkey, for
a gateway and a worker in different pods). Results and failures are kept for KEEP_SECONDS and then forgotten.
"""

import collections
import json
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from sam_plat import telemetry

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
MAX_ATTEMPTS = 3
LEASE_SECONDS = 60.0  # a worker that has not renewed for this long is presumed gone
KEEP_SECONDS = 24 * 3600  # how long a finished job can still be asked about
WAITING_SECONDS = 7 * 24 * 3600  # how long a job may wait for a worker before it is forgotten
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
SEPARATOR = "||"  # between the pieces of a job's error text, never user input


class Rejected(Exception):
    """This job can never succeed (for example, the image cannot be read): fail it now and do not try again."""


class Full(Exception):
    """The queue has no room for another job."""


@dataclass
class Job:
    id: str
    data: bytes
    attempts: int
    created: float
    started: float


def new_id() -> str:
    return uuid.uuid4().hex


# ---- one process ------------------------------------------------------------------------------------------------------


class MemoryQueue:
    """The queue inside one process. Everything is lost when it ends; it exists for tests and for running without Redis."""

    def __init__(self, clock: Callable[[], float] = time.time, lease: float = LEASE_SECONDS, max_attempts: int = MAX_ATTEMPTS, keep: float = KEEP_SECONDS) -> None:
        self.clock, self.lease, self.max_attempts, self.keep = clock, lease, max_attempts, keep
        self.cond = threading.Condition()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.waiting: Deque[str] = collections.deque()  # oldest on the left
        self.running: List[str] = []
        self.images: Dict[str, bytes] = {}
        self.results: Dict[str, bytes] = {}
        self.leases: Dict[str, float] = {}

    def submit(self, data: bytes, max_queued: Optional[int] = None) -> str:
        with self.cond:
            self.forget_old()
            if max_queued is not None and len(self.waiting) >= max_queued:
                raise Full(f"{len(self.waiting)} jobs are already waiting")
            job_id = new_id()
            self.jobs[job_id] = {"id": job_id, "state": QUEUED, "created": self.clock(), "started": None, "finished": None, "attempts": 0, "error": None}
            self.images[job_id] = data
            self.waiting.append(job_id)
            self.cond.notify()
            return job_id

    def claim(self, wait: float = 0.0) -> Optional[Job]:
        with self.cond:
            if not self.waiting and wait > 0:
                self.cond.wait(wait)
            if not self.waiting:
                return None
            job_id = self.waiting.popleft()
            job = self.jobs[job_id]
            job.update(state=RUNNING, started=self.clock(), attempts=job["attempts"] + 1)
            self.running.append(job_id)
            self.leases[job_id] = self.clock() + self.lease
            return Job(job_id, self.images[job_id], job["attempts"], job["created"], job["started"])

    def renew(self, job_id: str) -> None:
        with self.cond:
            if job_id in self.running:
                self.leases[job_id] = self.clock() + self.lease

    def complete(self, job_id: str, result: bytes) -> None:
        with self.cond:
            self.results[job_id] = result
            self.finish(job_id, DONE, None)

    def fail(self, job_id: str, error: str, retry: bool = True) -> str:
        """Put the job back (if it may be tried again) or end it. Returns the state it is in now."""
        with self.cond:
            job = self.jobs[job_id]
            if retry and job["attempts"] < self.max_attempts:
                self.drop_claim(job_id)
                job.update(state=QUEUED, started=None, error=error)
                self.waiting.appendleft(job_id)  # the front: it has already waited its turn
                self.cond.notify()
                return QUEUED
            self.finish(job_id, FAILED, error)
            return FAILED

    def reap(self) -> int:
        """Put back the jobs whose worker stopped renewing. Returns how many."""
        with self.cond:
            now = self.clock()
            lost = [j for j in self.running if self.leases.get(j, 0) < now]
            for job_id in lost:
                self.fail(job_id, "the worker stopped answering")
            return len(lost)

    def status(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.cond:
            self.forget_old()
            job = self.jobs.get(job_id)
            if job is None:
                return None
            body = dict(job)
            if job["state"] == QUEUED:
                body["position"] = list(self.waiting).index(job_id) + 1
            return body

    def result(self, job_id: str) -> Optional[bytes]:
        with self.cond:
            return self.results.get(job_id)

    def counts(self) -> Tuple[int, int]:
        with self.cond:
            return len(self.waiting), len(self.running)

    def oldest_waiting(self) -> Optional[float]:
        """Seconds the job at the front has been waiting, or None when nothing is."""
        with self.cond:
            return None if not self.waiting else max(0.0, self.clock() - self.jobs[self.waiting[0]]["created"])

    def ping(self) -> None:
        return None

    # -- inside the lock

    def drop_claim(self, job_id: str) -> None:
        if job_id in self.running:
            self.running.remove(job_id)
        self.leases.pop(job_id, None)

    def finish(self, job_id: str, state: str, error: Optional[str]) -> None:
        self.drop_claim(job_id)
        self.images.pop(job_id, None)
        self.jobs[job_id].update(state=state, finished=self.clock(), error=error)

    def forget_old(self) -> None:
        cutoff = self.clock() - self.keep
        for job_id in [j for j, v in self.jobs.items() if v["finished"] is not None and v["finished"] < cutoff]:
            self.jobs.pop(job_id)
            self.results.pop(job_id, None)


# ---- Redis ------------------------------------------------------------------------------------------------------------


class RedisQueue:
    """The queue in Redis or Valkey: `sam:queue` (oldest at the right end), `sam:running`, and per job a hash, its image,
    its result and its lease. Needs a server with BLMOVE (Redis 6.2, Valkey 7.2) and the `redis` package."""

    QUEUE, RUNNING_LIST = "sam:queue", "sam:running"

    def __init__(self, client: Any, lease: float = LEASE_SECONDS, max_attempts: int = MAX_ATTEMPTS, keep: float = KEEP_SECONDS, clock: Callable[[], float] = time.time) -> None:
        self.r, self.lease, self.max_attempts, self.keep, self.clock = client, lease, max_attempts, keep, clock
        self.suspects: Dict[str, float] = {}  # running jobs seen without a lease, and when first

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> "RedisQueue":
        import redis

        return cls(redis.Redis.from_url(url, socket_connect_timeout=5, socket_timeout=30, health_check_interval=30), **kwargs)

    @staticmethod
    def key(kind: str, job_id: str) -> str:
        return f"sam:{kind}:{job_id}"

    def submit(self, data: bytes, max_queued: Optional[int] = None) -> str:
        if max_queued is not None and self.r.llen(self.QUEUE) >= max_queued:
            raise Full(f"{self.r.llen(self.QUEUE)} jobs are already waiting")
        job_id = new_id()
        try:
            pipe = self.r.pipeline()
            pipe.hset(self.key("job", job_id), mapping={"state": QUEUED, "created": self.clock(), "attempts": 0})
            pipe.expire(self.key("job", job_id), int(WAITING_SECONDS))
            pipe.set(self.key("image", job_id), data, ex=int(WAITING_SECONDS))
            pipe.lpush(self.QUEUE, job_id)  # pushed on the left, claimed from the right: first in, first out
            pipe.execute()
        except Exception as error:
            if type(error).__name__ == "OutOfMemoryError" or "maxmemory" in str(error) or "OOM" in str(error):  # the server's memory limit is how a full queue shows up
                raise Full("the queue's memory is full") from error
            raise
        return job_id

    def claim(self, wait: float = 0.0) -> Optional[Job]:
        raw = self.r.blmove(self.QUEUE, self.RUNNING_LIST, max(wait, 0.1), src="RIGHT", dest="LEFT") if wait > 0 else self.r.lmove(self.QUEUE, self.RUNNING_LIST, src="RIGHT", dest="LEFT")
        if raw is None:
            return None
        job_id = raw.decode() if isinstance(raw, bytes) else raw
        started = self.clock()
        pipe = self.r.pipeline()
        pipe.hincrby(self.key("job", job_id), "attempts", 1)
        pipe.hset(self.key("job", job_id), mapping={"state": RUNNING, "started": started})
        pipe.set(self.key("lease", job_id), 1, ex=max(int(self.lease), 1))
        pipe.get(self.key("image", job_id))
        pipe.hget(self.key("job", job_id), "created")
        attempts, _, _, data, created = pipe.execute()
        if data is None:  # the image expired while it waited: nothing to analyse
            self.fail(job_id, "the image is no longer stored", retry=False)
            return self.claim(wait=0.0)
        return Job(job_id, data, int(attempts), float(created or started), started)

    def renew(self, job_id: str) -> None:
        self.r.set(self.key("lease", job_id), 1, ex=max(int(self.lease), 1))

    def complete(self, job_id: str, result: bytes) -> None:
        pipe = self.r.pipeline()
        pipe.set(self.key("result", job_id), result, ex=int(self.keep))
        pipe.hset(self.key("job", job_id), mapping={"state": DONE, "finished": self.clock()})
        pipe.hdel(self.key("job", job_id), "error")
        pipe.expire(self.key("job", job_id), int(self.keep))
        pipe.delete(self.key("image", job_id), self.key("lease", job_id))
        pipe.lrem(self.RUNNING_LIST, 1, job_id)
        pipe.execute()

    def fail(self, job_id: str, error: str, retry: bool = True) -> str:
        attempts = int(self.r.hget(self.key("job", job_id), "attempts") or 0)
        pipe = self.r.pipeline()
        if retry and attempts < self.max_attempts:
            pipe.hset(self.key("job", job_id), mapping={"state": QUEUED, "error": error})
            pipe.hdel(self.key("job", job_id), "started")
            pipe.lrem(self.RUNNING_LIST, 1, job_id)
            pipe.delete(self.key("lease", job_id))
            pipe.rpush(self.QUEUE, job_id)  # the oldest end: it has already waited its turn
            pipe.execute()
            return QUEUED
        pipe.hset(self.key("job", job_id), mapping={"state": FAILED, "error": error, "finished": self.clock()})
        pipe.expire(self.key("job", job_id), int(self.keep))
        pipe.delete(self.key("image", job_id), self.key("lease", job_id))
        pipe.lrem(self.RUNNING_LIST, 1, job_id)
        pipe.execute()
        return FAILED

    def reap(self) -> int:
        """Put back running jobs that have had no lease for a while. A job is only put back the second time it is seen without one
        (a worker takes a job and sets its lease in two steps, and this must not act in between). Returns how many."""
        now = self.clock()
        running = [i.decode() if isinstance(i, bytes) else i for i in self.r.lrange(self.RUNNING_LIST, 0, -1)]
        for job_id in list(self.suspects):
            if job_id not in running or self.r.exists(self.key("lease", job_id)):
                del self.suspects[job_id]
        lost = 0
        for job_id in running:
            if self.r.exists(self.key("lease", job_id)):
                continue
            first = self.suspects.setdefault(job_id, now)
            if now - first >= min(self.lease / 2, 30.0):
                del self.suspects[job_id]
                self.fail(job_id, "the worker stopped answering")
                lost += 1
        return lost

    def status(self, job_id: str) -> Optional[Dict[str, Any]]:
        raw = self.r.hgetall(self.key("job", job_id))
        if not raw:
            return None
        fields = {(k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v) for k, v in raw.items()}
        body: Dict[str, Any] = {"id": job_id, "state": fields["state"], "attempts": int(fields.get("attempts", 0)), "error": fields.get("error")}
        for name in ("created", "started", "finished"):
            body[name] = float(fields[name]) if fields.get(name) else None
        if body["state"] == QUEUED:
            index = self.r.lpos(self.QUEUE, job_id)
            if index is not None:
                body["position"] = int(self.r.llen(self.QUEUE)) - int(index)  # 1 is next
        return body

    def result(self, job_id: str) -> Optional[bytes]:
        return self.r.get(self.key("result", job_id))

    def counts(self) -> Tuple[int, int]:
        return int(self.r.llen(self.QUEUE)), int(self.r.llen(self.RUNNING_LIST))

    def oldest_waiting(self) -> Optional[float]:
        raw = self.r.lindex(self.QUEUE, -1)
        if raw is None:
            return None
        created = self.r.hget(self.key("job", raw.decode() if isinstance(raw, bytes) else raw), "created")
        return None if created is None else max(0.0, self.clock() - float(created))

    def ping(self) -> None:
        self.r.ping()


def connect(url: str) -> Any:
    """`memory://` for a queue inside this process, `redis://host:port/0` (or rediss://) for Redis or Valkey."""
    if url.startswith("memory:"):
        return MemoryQueue()
    if url.startswith(("redis://", "rediss://")):
        return RedisQueue.from_url(url)
    raise ValueError(f"queue url must be memory:// or redis://host:port/db, not {url!r}")


# ---- the worker -------------------------------------------------------------------------------------------------------


def work(queue: Any, process: Callable[[bytes], Dict[str, Any]], stop: threading.Event, poll: float = 5.0,
         on_done: Optional[Callable[[str, Job, float], None]] = None) -> None:
    """Take jobs one at a time until `stop` is set, running `process(image bytes) -> result` on each.

    `process` raises Rejected for a job that can never succeed; any other exception puts the job back for another try (up to
    MAX_ATTEMPTS). While a job runs, its lease is renewed every quarter of the lease time. `on_done(outcome, job, seconds)` is
    called with "done", "retried" or "failed", for metrics. A stop request lets the job in hand finish.
    """
    while not stop.is_set():
        try:
            job = queue.claim(wait=poll)
        except Exception as error:  # the queue is unreachable: say so, wait, try again
            telemetry.event(logging.ERROR, "jobs: could not claim", error=str(error))
            stop.wait(poll)
            continue
        if job is None:
            continue
        done = threading.Event()
        beat = threading.Thread(target=_renew_until, args=(queue, job.id, done, getattr(queue, "lease", LEASE_SECONDS) / 4), daemon=True)
        beat.start()
        began = time.perf_counter()
        outcome = "done"
        try:
            result = process(job.data)
            queue.complete(job.id, json.dumps(result, separators=(",", ":")).encode())
        except Rejected as error:
            queue.fail(job.id, str(error), retry=False)
            outcome = "failed"
        except Exception as error:
            outcome = "retried" if queue.fail(job.id, f"{type(error).__name__}: {error}") == QUEUED else "failed"
            telemetry.event(logging.ERROR, "jobs: analysis failed", job=job.id, attempt=job.attempts, outcome=outcome, error=f"{type(error).__name__}: {error}")
        finally:
            done.set()
        if on_done is not None:
            on_done(outcome, job, time.perf_counter() - began)


def _renew_until(queue: Any, job_id: str, done: threading.Event, every: float) -> None:
    while not done.wait(max(every, 0.05)):
        try:
            queue.renew(job_id)
        except Exception as error:  # a missed renewal is survivable: there are several per lease
            telemetry.event(logging.WARNING, "jobs: could not renew a lease", job=job_id, error=str(error))


def keep_tidy(queue: Any, stop: threading.Event, every: float = 30.0) -> None:
    """Run in the gateway: put back the jobs of workers that vanished."""
    while not stop.wait(every):
        try:
            put_back = queue.reap()
            if put_back:
                telemetry.event(logging.WARNING, "jobs: put back jobs whose worker stopped answering", jobs=put_back)
        except Exception as error:
            telemetry.event(logging.ERROR, "jobs: could not check leases", error=str(error))
