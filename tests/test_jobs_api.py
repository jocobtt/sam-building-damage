"""The job routes and the gateway: what a client sees, with no model involved."""

import io
import json
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sam_plat import jobs
from sam_plat.gateway import create_gateway
from tests.test_web_ops import sample


def png(width=64, height=48):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (90, 120, 60)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture()
def queue():
    return jobs.MemoryQueue()


@pytest.fixture()
def client(queue):
    return TestClient(create_gateway(queue, max_queued=3))


def scrape(client):
    return client.get("/metrics").text


def test_a_submitted_job_is_accepted_at_once_and_can_be_followed(client, queue):
    accepted = client.post("/api/jobs", content=png())
    assert accepted.status_code == 202
    body = accepted.json()
    assert body["state"] == "queued" and accepted.headers["location"] == f"/api/jobs/{body['id']}" == body["status_url"]

    status = client.get(body["status_url"]).json()
    assert status["state"] == "queued" and status["position"] == 1 and "result_url" not in status

    job = queue.claim()
    assert client.get(body["status_url"]).json()["state"] == "running"
    queue.complete(job.id, json.dumps({"count": 2, "geojson": {"type": "FeatureCollection", "features": []}}).encode())
    done = client.get(body["status_url"]).json()
    assert done["state"] == "done" and done["result_url"] == f"/api/jobs/{job.id}/result" and "took_seconds" in done and "waited_seconds" in done
    assert client.get(done["result_url"]).json()["count"] == 2
    geojson = client.get(f"/api/jobs/{job.id}/buildings.geojson")
    assert geojson.headers["content-type"].startswith("application/geo+json") and geojson.json()["type"] == "FeatureCollection"


def test_the_result_says_why_it_is_not_there_yet(client, queue):
    job_id = client.post("/api/jobs", content=png()).json()["id"]
    waiting = client.get(f"/api/jobs/{job_id}/result")
    assert waiting.status_code == 409 and waiting.json()["detail"]["state"] == "queued"
    queue.claim()
    queue.fail(job_id, "not an image", retry=False)
    failed = client.get(f"/api/jobs/{job_id}/result")
    assert failed.status_code == 409 and failed.json()["detail"] == {"state": "failed", "error": "not an image"}
    assert client.get(f"/api/jobs/{job_id}").json()["error"] == "not an image"


def test_what_no_worker_could_use_is_refused_at_the_door(client, queue):
    assert client.post("/api/jobs", content=b"not an image").status_code == 400
    assert client.post("/api/jobs", content=png(5000, 100)).status_code == 413  # the longest side limit
    assert queue.counts() == (0, 0)
    text = scrape(client)
    assert sample(text, "sam_jobs_submitted_total", result="not_an_image") == 1 and sample(text, "sam_jobs_submitted_total", result="too_large") == 1


def test_a_full_queue_says_try_later(client):
    for _ in range(3):
        assert client.post("/api/jobs", content=png()).status_code == 202
    full = client.post("/api/jobs", content=png())
    assert full.status_code == 429 and int(full.headers["retry-after"]) > 0
    assert sample(scrape(client), "sam_jobs_submitted_total", result="queue_full") == 1


@pytest.mark.parametrize("bad", ["x", "../etc/passwd", "0" * 31, "G" * 32, "0" * 33])
def test_a_malformed_or_unknown_job_id_is_a_404_and_never_reaches_the_queue(client, bad):
    for path in ("", "/result", "/buildings.geojson"):
        assert client.get(f"/api/jobs/{bad}{path}").status_code == 404
    assert client.get(f"/api/jobs/{'0' * 32}").status_code == 404


def test_the_gateway_reports_the_queue_it_reads(client, queue):
    for _ in range(2):
        client.post("/api/jobs", content=png())
    queue.claim()
    text = scrape(client)
    assert sample(text, "sam_jobs_queued") == 1 and sample(text, "sam_jobs_running") == 1 and sample(text, "sam_jobs_queue_up") == 1
    assert sample(text, "sam_jobs_oldest_queued_seconds") >= 0
    assert sample(text, "sam_http_requests_total", method="POST", route="/api/jobs", status="202") == 2


class Broken(jobs.MemoryQueue):
    def counts(self):
        raise ConnectionError("down")

    def ping(self):
        raise ConnectionError("down")

    def submit(self, *args, **kwargs):
        raise ConnectionError("down")


def test_an_unreachable_queue_is_a_503_and_shows_in_readiness_and_metrics():
    client = TestClient(create_gateway(Broken()))
    assert client.get("/healthz").json() == {"status": "ok"}  # alive: restarting it would not fix the queue
    assert client.get("/readyz").status_code == 503
    assert client.post("/api/jobs", content=png()).status_code == 503
    assert sample(scrape(client), "sam_jobs_queue_up") == 0


def test_the_gateway_never_loads_the_model_libraries():
    code = "import sys, sam_plat.gateway as g; g.create_gateway(g.jobs.MemoryQueue()); assert 'torch' not in sys.modules and 'transformers' not in sys.modules, sorted(m for m in sys.modules if m in ('torch', 'transformers'))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]


def test_the_gateway_puts_back_the_jobs_of_a_worker_that_vanished():
    clock = [1000.0]
    queue = jobs.MemoryQueue(clock=lambda: clock[0], lease=10)
    job_id = queue.submit(b"x")
    queue.claim()
    clock[0] += 60  # the worker never renewed
    with TestClient(create_gateway(queue, tidy_every=0.05)) as client:  # the context starts the gateway's own thread
        deadline = time.time() + 5
        while queue.status(job_id)["state"] != "queued" and time.time() < deadline:
            time.sleep(0.02)
        assert client.get(f"/api/jobs/{job_id}").json()["state"] == "queued"
