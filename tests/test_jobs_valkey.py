"""The Redis queue against a real Redis or Valkey server, in real time (the fake in test_jobs.py cannot say whether the server behaves as assumed).

Skipped unless SAM_TEST_REDIS_URL names a server that may be written to and emptied, e.g.
    docker run -d -p 127.0.0.1:6390:6379 valkey/valkey:9.2.2-alpine
    SAM_TEST_REDIS_URL=redis://127.0.0.1:6390/15 uv run --locked pytest tests/test_jobs_valkey.py
"""

import os
import threading
import time

import pytest

from sam_plat import jobs

URL = os.environ.get("SAM_TEST_REDIS_URL")
pytestmark = pytest.mark.skipif(not URL, reason="SAM_TEST_REDIS_URL is not set (see the top of this file)")


@pytest.fixture()
def make():
    made = []

    def build(**kwargs):
        queue = jobs.RedisQueue.from_url(URL, **kwargs)
        queue.r.flushdb()
        made.append(queue)
        return queue

    yield build
    for queue in made:
        queue.r.flushdb()
        queue.r.close()


def test_the_whole_life_of_a_job_in_order(make):
    queue = make()
    first, second = queue.submit(b"one"), queue.submit(b"two")
    assert queue.status(second)["position"] == 2 and queue.counts() == (2, 0)
    job = queue.claim()
    assert (job.id, job.data, job.attempts) == (first, b"one", 1)  # first in, first out
    assert queue.counts() == (1, 1) and queue.status(first)["state"] == jobs.RUNNING
    queue.complete(first, b'{"count": 1}')
    assert queue.status(first)["state"] == jobs.DONE and queue.result(first) == b'{"count": 1}'
    assert queue.counts() == (1, 0) and queue.r.exists(queue.key("image", first)) == 0  # the image is not kept


def test_a_blocking_claim_waits_for_a_job_and_returns_it(make):
    queue = make()
    threading.Timer(0.4, lambda: queue.submit(b"late")).start()
    started = time.time()
    job = queue.claim(wait=5)
    assert job is not None and job.data == b"late" and 0.3 < time.time() - started < 3
    assert queue.claim(wait=0.2) is None


def test_a_retry_goes_to_the_front_and_the_attempts_run_out(make):
    queue = make(max_attempts=2)
    first, second = queue.submit(b"1"), queue.submit(b"2")
    queue.claim()
    assert queue.fail(first, "boom") == jobs.QUEUED
    again = queue.claim()
    assert again.id == first and again.attempts == 2
    assert queue.fail(first, "boom again") == jobs.FAILED
    assert queue.claim().id == second and queue.counts() == (0, 1)


def test_a_queue_that_is_full_refuses_and_a_cap_is_enforced(make):
    queue = make()
    queue.submit(b"1"), queue.submit(b"2")
    with pytest.raises(jobs.Full):
        queue.submit(b"3", max_queued=2)
    assert queue.counts() == (2, 0)


def test_a_worker_that_goes_silent_loses_its_job_and_a_live_one_does_not(make):
    queue = make(lease=1)
    lost, kept = queue.submit(b"lost"), queue.submit(b"kept")
    queue.claim(), queue.claim()
    deadline = time.time() + 12
    while time.time() < deadline and queue.status(lost)["state"] != jobs.QUEUED:
        queue.renew(kept)  # only one of them is still being worked on
        queue.reap()
        time.sleep(0.4)
    assert queue.status(lost)["state"] == jobs.QUEUED and queue.status(kept)["state"] == jobs.RUNNING
    assert queue.claim().id == lost  # back at the front, a second attempt
    assert queue.status(lost)["attempts"] == 2


def test_a_job_that_keeps_losing_its_worker_ends_as_failed(make):
    queue = make(lease=1, max_attempts=2)
    job_id = queue.submit(b"x")
    deadline = time.time() + 20
    while time.time() < deadline and queue.status(job_id)["state"] != jobs.FAILED:
        queue.claim()
        queue.reap()
        time.sleep(0.4)
    status = queue.status(job_id)
    assert status["state"] == jobs.FAILED and "stopped answering" in status["error"] and queue.counts() == (0, 0)


def test_results_and_states_are_forgotten_after_the_keeping_time(make):
    queue = make(keep=1)
    job_id = queue.submit(b"x")
    queue.claim()
    queue.complete(job_id, b"{}")
    assert queue.result(job_id) == b"{}"
    time.sleep(1.6)
    assert queue.status(job_id) is None and queue.result(job_id) is None


def test_the_server_memory_limit_shows_up_as_full(make):
    queue = make()
    big, submitted = b"x" * 4_000_000, 0
    with pytest.raises(jobs.Full):
        for _ in range(40):  # 64 MB in the test container
            queue.submit(big)
            submitted += 1
    assert 5 < submitted < 40
    assert queue.counts()[0] == submitted  # nothing already waiting was dropped to make room


def test_the_worker_loop_runs_a_job_to_the_end_with_the_lease_renewed(make):
    queue = make(lease=1)
    job_id = queue.submit(b"x")
    stop = threading.Event()

    def slow(data):
        time.sleep(3.0)  # three leases long
        assert queue.reap() == 0 and queue.reap() == 0
        stop.set()
        return {"ok": True}

    jobs.work(queue, slow, stop, poll=0.2)
    assert queue.status(job_id)["state"] == jobs.DONE and queue.status(job_id)["attempts"] == 1
