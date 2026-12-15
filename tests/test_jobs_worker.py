"""A worker: the model app taking jobs from the queue, with the tiny test models."""

import time

import pytest
from fastapi.testclient import TestClient

from sam_plat import jobs, web
from sam_plat.feedback import Store
from tests.test_jobs_api import png as small_png
from tests.test_web import photo, png, segmenter  # noqa: F401  (the fixture)
from tests.test_web_ops import INFO, sample, scrape


@pytest.fixture()
def app(segmenter, tmp_path):  # noqa: F811
    queue = jobs.MemoryQueue()
    # serve_jobs: this one process takes the jobs and serves their routes, as `--queue memory://` does
    with TestClient(web.create_app(segmenter, INFO, feedback=Store(tmp_path / "fb"), queue=queue, serve_jobs=True)) as client:
        yield client, queue


def wait_for(client, job_id, states=("done", "failed"), seconds=60):
    deadline = time.time() + seconds
    while time.time() < deadline:
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["state"] in states:
            return status
        time.sleep(0.05)
    raise AssertionError(f"job still {status['state']} after {seconds} s")


def test_a_job_is_analysed_and_its_buildings_come_back_as_geojson(app):
    client, queue = app
    job_id = client.post("/api/jobs", content=png(photo(300, 200))).json()["id"]
    status = wait_for(client, job_id)
    assert status["state"] == "done", status
    result = client.get(status["result_url"]).json()
    assert (result["width"], result["height"]) == (300, 200) and result["threshold"] == INFO["threshold"]
    assert result["models"]["detector"] == "det v3" and "id" not in result  # nothing is held for a follow-up request
    assert result["geojson"]["type"] == "FeatureCollection" and len(result["geojson"]["features"]) == result["count"]
    assert client.get(f"/api/jobs/{job_id}/buildings.geojson").json() == result["geojson"]

    text = scrape(client)
    assert sample(text, "sam_jobs_processed_total", outcome="done") == 1
    assert sample(text, "sam_job_wait_seconds_count") == 1 and sample(text, "sam_job_run_seconds_count") == 1
    assert sample(text, "sam_analyses_total", source="job") == 1
    assert (sample(text, "sam_stage_seconds_count", stage="detect") or 0) >= 1  # the worker's stages are timed like a request's


def test_a_job_whose_image_the_model_cannot_use_fails_without_retries(app):
    client, queue = app
    # Passes the gateway's header check but is not an image the analysis can load fully
    truncated = small_png()[:60]
    job_id = queue.submit(truncated)  # straight into the queue: the door would have refused it
    status = wait_for(client, job_id)
    assert status["state"] == "failed" and status["attempts"] == 1 and "not an image" in status["error"]
    assert sample(scrape(client), "sam_jobs_processed_total", outcome="failed") == 1


def test_jobs_share_the_one_model_with_the_browser(app):
    client, queue = app
    ids = [client.post("/api/jobs", content=png(photo(200, 200, seed=n))).json()["id"] for n in range(6)]
    assert client.post("/api/analyze", content=png(photo(120, 120))).status_code == 200  # the browser path works meanwhile
    assert all(wait_for(client, i)["state"] == "done" for i in ids)
    held = client.post("/api/analyze", content=png(photo(120, 120, seed=9))).json()["id"]
    assert client.get(f"/api/analyze/{held}/buildings.geojson").status_code == 200
    assert queue.counts() == (0, 0)
    assert sample(scrape(client), "sam_jobs_processed_total", outcome="done") == 6
