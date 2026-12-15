"""The job queue: the same behaviour from the in-process queue and from the Redis one (against a fake client)."""

import json
import threading
import time

import pytest

from sam_plat import jobs
from tests.fake_redis import FakeRedis


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture(params=["memory", "redis"])
def make(request):
    """A factory for a queue and the clock that drives it (the Redis one also moves its fake server's clock)."""

    def build(**kwargs):
        clock = Clock()
        if request.param == "memory":
            queue = jobs.MemoryQueue(clock=clock, **kwargs)
        else:
            fake = FakeRedis()
            queue = jobs.RedisQueue(fake, clock=clock, **kwargs)
            queue.advance = lambda seconds: (setattr(clock, "now", clock.now + seconds), setattr(fake, "now", fake.now + seconds))
            return queue, clock
        queue.advance = lambda seconds: setattr(clock, "now", clock.now + seconds)
        return queue, clock

    return build


def test_a_job_goes_from_queued_to_running_to_done_and_keeps_its_result(make):
    queue, clock = make()
    job_id = queue.submit(b"image")
    assert jobs.JOB_ID.match(job_id)
    assert queue.status(job_id)["state"] == jobs.QUEUED and queue.status(job_id)["position"] == 1
    assert queue.counts() == (1, 0)

    queue.advance(5)
    job = queue.claim()
    assert (job.id, job.data, job.attempts) == (job_id, b"image", 1)
    assert queue.counts() == (0, 1) and queue.status(job_id)["state"] == jobs.RUNNING
    assert queue.claim() is None

    queue.advance(3)
    queue.complete(job_id, b'{"count": 2}')
    done = queue.status(job_id)
    assert done["state"] == jobs.DONE and done["finished"] - done["started"] == pytest.approx(3) and done["started"] - done["created"] == pytest.approx(5)
    assert queue.result(job_id) == b'{"count": 2}'
    assert queue.counts() == (0, 0)


def test_jobs_are_taken_oldest_first_and_say_where_they_stand(make):
    queue, _ = make()
    ids = [queue.submit(bytes([n])) for n in range(3)]
    assert [queue.status(i)["position"] for i in ids] == [1, 2, 3]
    queue.advance(10)
    assert queue.oldest_waiting() == pytest.approx(10)
    assert [queue.claim().id for _ in range(3)] == ids
    assert queue.oldest_waiting() is None


def test_a_full_queue_refuses_more(make):
    queue, _ = make()
    queue.submit(b"a", max_queued=2)
    queue.submit(b"b", max_queued=2)
    with pytest.raises(jobs.Full):
        queue.submit(b"c", max_queued=2)
    queue.claim()  # one leaves the line: there is room again
    queue.submit(b"c", max_queued=2)


def test_a_failed_attempt_goes_back_to_the_front_until_the_attempts_run_out(make):
    queue, _ = make(max_attempts=2)
    first, second = queue.submit(b"1"), queue.submit(b"2")
    job = queue.claim()
    assert job.id == first
    assert queue.fail(first, "boom") == jobs.QUEUED
    assert queue.status(first)["state"] == jobs.QUEUED and queue.status(first)["error"] == "boom"
    again = queue.claim()
    assert again.id == first and again.attempts == 2  # ahead of the job that was behind it
    assert queue.fail(first, "boom again") == jobs.FAILED
    final = queue.status(first)
    assert final["state"] == jobs.FAILED and final["error"] == "boom again" and queue.result(first) is None
    assert queue.claim().id == second


def test_a_job_that_cannot_succeed_is_not_retried(make):
    queue, _ = make()
    job_id = queue.submit(b"x")
    queue.claim()
    assert queue.fail(job_id, "not an image", retry=False) == jobs.FAILED
    assert queue.counts() == (0, 0)


def test_a_worker_that_stops_renewing_loses_its_job(make):
    queue, _ = make(lease=60)
    job_id = queue.submit(b"x")
    queue.claim()
    queue.advance(40)
    assert queue.reap() == 0  # still within the lease
    queue.renew(job_id)
    queue.advance(40)
    assert queue.reap() == 0  # renewed 40 s ago
    queue.advance(70)  # silent for longer than a lease
    for _ in range(3):  # the Redis queue acts the second time it sees a job without a lease
        queue.reap()
        queue.advance(30)
    assert queue.status(job_id)["state"] == jobs.QUEUED
    assert queue.counts() == (1, 0)
    assert queue.claim().attempts == 2


def test_a_job_nobody_stops_crashing_ends_as_failed(make):
    queue, _ = make(lease=10, max_attempts=2)
    job_id = queue.submit(b"x")
    for _ in range(2):
        queue.claim()
        for _ in range(4):
            queue.advance(15)
            queue.reap()
    assert queue.status(job_id)["state"] == jobs.FAILED and "stopped answering" in queue.status(job_id)["error"]


def test_finished_jobs_are_forgotten_after_the_keeping_time(make):
    queue, _ = make(keep=100)
    job_id = queue.submit(b"x")
    queue.claim()
    queue.complete(job_id, b"{}")
    queue.advance(50)
    assert queue.status(job_id) is not None
    queue.advance(60)
    assert queue.status(job_id) is None and queue.result(job_id) is None


def test_the_worker_loop_completes_retries_and_rejects(make):
    queue, _ = make(max_attempts=2)
    good, bad, flaky = queue.submit(b"good"), queue.submit(b"bad"), queue.submit(b"flaky")
    seen, outcomes = {"flaky": 0}, []

    def process(data):
        if data == b"bad":
            raise jobs.Rejected("not an image")
        if data == b"flaky":
            seen["flaky"] += 1
            if seen["flaky"] == 1:
                raise RuntimeError("out of memory")
        return {"echo": data.decode()}

    stop = threading.Event()
    done = lambda outcome, job, seconds: (outcomes.append((job.id, outcome)), len(outcomes) >= 4 and stop.set())  # noqa: E731
    jobs.work(queue, process, stop, poll=0, on_done=done)

    assert json.loads(queue.result(good)) == {"echo": "good"}
    assert queue.status(bad)["state"] == jobs.FAILED and queue.status(bad)["error"] == "not an image"
    assert queue.status(flaky)["state"] == jobs.DONE and queue.status(flaky)["attempts"] == 2
    assert sorted(o for _, o in outcomes) == ["done", "done", "failed", "retried"]


def test_a_working_worker_keeps_its_lease_alive():
    queue = jobs.MemoryQueue(lease=0.4)
    job_id = queue.submit(b"x")
    stop = threading.Event()

    def slow(data):
        time.sleep(1.0)  # several leases long
        assert queue.reap() == 0  # renewed in the background the whole time
        stop.set()
        return {}

    jobs.work(queue, slow, stop, poll=0)
    assert queue.status(job_id)["state"] == jobs.DONE


def test_connect_knows_its_urls():
    assert isinstance(jobs.connect("memory://"), jobs.MemoryQueue)
    with pytest.raises(ValueError, match="memory://"):
        jobs.connect("http://example.com")


def test_the_error_a_full_redis_server_really_raises_is_a_full_queue_not_a_crash():
    import redis

    class Pipe:
        def __getattr__(self, name):
            return lambda *a, **k: None

        def execute(self):  # what redis-py raised against a real Valkey at its maxmemory (the text has no "OOM" in it)
            raise redis.exceptions.OutOfMemoryError("Command # 3 (SET sam:image:x ...) of pipeline caused error: command not allowed when used memory > 'maxmemory'.")

    class Client:
        def pipeline(self):
            return Pipe()

        def llen(self, key):
            return 0

    with pytest.raises(jobs.Full):
        jobs.RedisQueue(Client()).submit(b"x")
