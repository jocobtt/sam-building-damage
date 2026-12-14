"""What an operator sees of the app: health, metrics, request ids, stage timings, access logs, pinned versions."""

import logging
import re

import pytest

from sam_plat import web
from sam_plat.feedback import Store
from tests.test_web import photo, png, segmenter  # noqa: F401  (the fixture)

INFO = {"detector": "det v3", "decoder": "dec v1 (pinned)", "sam": "tiny", "damage": None, "structural": None, "threshold": 0.05}  # low, so the random detector has boxes to encode


@pytest.fixture()
def client(segmenter, tmp_path):  # noqa: F811
    from fastapi.testclient import TestClient

    return TestClient(web.create_app(segmenter, INFO, feedback=Store(tmp_path / "fb")))


def scrape(client):
    response = client.get("/metrics")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/plain; version=0.0.4")
    return response.text


def sample(text, name, **labels):
    """The value of one sample line, e.g. sample(text, 'sam_http_requests_total', route='/api/analyze', status='200')."""
    wanted = ",".join(f'{k}="{v}"' for k, v in labels.items())
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        head, _, value = line.rpartition(" ")
        base, _, rest = head.partition("{")
        if base == name and all(part in rest for part in wanted.split(",") if part):
            return float(value)
    return None


def test_health_says_alive_and_readiness_says_which_models_are_loaded(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready" and ready["busy"] is False
    assert ready["models"]["detector"] == "det v3" and ready["models"]["decoder"] == "dec v1 (pinned)" and ready["models"]["sam"] == "tiny"


def test_metrics_count_requests_by_route_template_and_time_the_stages(client):
    assert client.post("/api/analyze", content=png(photo(300, 200))).status_code == 200
    assert client.post("/api/analyze", content=b"not an image").status_code == 400
    text = scrape(client)
    assert sample(text, "sam_http_requests_total", method="POST", route="/api/analyze", status="200") == 1
    assert sample(text, "sam_http_requests_total", method="POST", route="/api/analyze", status="400") == 1
    assert sample(text, "sam_http_request_seconds_count", method="POST", route="/api/analyze") == 2
    assert sample(text, "sam_analyses_total", source="upload") == 1  # the rejected upload is not an analysis
    assert sample(text, "sam_image_megapixels_count") == 1 and sample(text, "sam_buildings_found_count") == 1
    for stage in ("queue", "decode_image", "detect", "encode"):
        assert (sample(text, "sam_stage_seconds_count", stage=stage) or 0) >= 1, stage
    assert sample(text, "sam_http_requests_in_flight") == 1  # the scrape itself
    assert sample(text, "sam_model_busy") == 0
    assert sample(text, "sam_process_peak_memory_bytes") > 1e6
    assert sample(text, "sam_start_time_seconds") > 1.6e9
    assert 'sam_model_info{detector="det v3",decoder="dec v1 (pinned)",damage="none",structural="none",sam="tiny"} 1' in text


def test_routes_are_templates_so_ids_and_junk_paths_cannot_make_a_label_for_each(client):
    client.get("/api/compare/0123456789abcdef/overlay.png")
    client.get("/api/analyze/deadbeefdeadbeef/mask.png")
    client.get("/no/such/page/123")
    client.get("/no/such/page/456")
    text = scrape(client)
    assert sample(text, "sam_http_requests_total", route="/api/compare/{key}/overlay.png", status="404") == 1
    assert sample(text, "sam_http_requests_total", route="/api/analyze/{key}/mask.png", status="404") == 1
    assert sample(text, "sam_http_requests_total", route="unmatched", status="404") == 2
    for leaked in ("0123456789abcdef", "deadbeefdeadbeef", "/no/such"):
        assert leaked not in text


def test_every_answer_carries_a_request_id_a_good_one_is_kept_and_a_bad_one_replaced(client):
    made = client.get("/api/info").headers["x-request-id"]
    assert re.fullmatch(r"[0-9a-f]{32}", made)
    assert client.get("/api/info", headers={"X-Request-ID": "load-test.7"}).headers["x-request-id"] == "load-test.7"
    assert client.get("/api/info", headers={"X-Request-ID": "bad id with spaces"}).headers["x-request-id"] != "bad id with spaces"
    assert client.get("/healthz").headers["x-request-id"]  # the probes too


def test_server_timing_breaks_a_request_into_its_stages(client):
    response = client.post("/api/analyze", content=png(photo(300, 200)))
    timing = {part.split(";")[0]: float(part.split("dur=")[1]) for part in response.headers["server-timing"].split(", ")}
    assert {"queue", "decode_image", "detect", "encode"} <= set(timing) and all(v >= 0 for v in timing.values())
    assert "server-timing" not in client.get("/healthz").headers  # nothing to break down


def test_the_access_log_has_the_ids_the_route_template_and_the_stages_and_probes_stay_out_of_it(client, caplog):
    trace = "0af7651916cd43dd8448eb211c80319c"
    with caplog.at_level(logging.INFO, logger="sam_plat"):
        client.post("/api/analyze", content=png(photo(300, 200)), headers={"X-Request-ID": "abc-1", "traceparent": f"00-{trace}-b7ad6b7169203331-01"})
        client.get("/healthz")
        client.get("/readyz")
        client.get("/metrics")
    requests = [r.fields for r in caplog.records if r.getMessage() == "request"]
    assert [r["route"] for r in requests] == ["/api/analyze"]
    [line] = requests
    assert line["request_id"] == "abc-1" and line["trace_id"] == trace and line["status"] == 200 and line["method"] == "POST"
    assert line["duration_ms"] > 0 and {"queue", "detect", "encode"} <= set(line["stages"])
    assert "id" not in line and "path" not in line  # the route template only: no image ids, nothing from the request body


def test_an_unhandled_error_is_a_500_that_is_counted_and_logged_as_a_warning(segmenter, tmp_path, monkeypatch, caplog):  # noqa: F811
    from fastapi.testclient import TestClient

    monkeypatch.setattr(segmenter, "analyze", lambda image: (_ for _ in ()).throw(RuntimeError("out of memory")))
    quiet = TestClient(web.create_app(segmenter, INFO), raise_server_exceptions=False)
    with caplog.at_level(logging.INFO, logger="sam_plat"):
        assert quiet.post("/api/analyze", content=png(photo(100, 100))).status_code == 500
    assert sample(quiet.get("/metrics").text, "sam_http_requests_total", route="/api/analyze", status="500") == 1
    [record] = [r for r in caplog.records if r.getMessage() == "request"]
    assert record.levelno == logging.WARNING and record.fields["status"] == 500
    assert sample(quiet.get("/metrics").text, "sam_model_busy") == 0  # the failed request let go of the model


def test_corrections_are_counted_by_kind(client):
    key = client.post("/api/analyze", content=png(photo(300, 200))).json()["id"]
    assert client.post(f"/api/analyze/{key}/review", json={"threshold": 0.4}).status_code == 200
    assert client.post(f"/api/analyze/{key}/review", json={"threshold": 0.4}).status_code == 200
    assert sample(scrape(client), "sam_corrections_total", kind="review") == 2


def test_two_requests_at_once_take_turns_and_the_second_waits_in_the_queue_stage(client):
    from concurrent.futures import ThreadPoolExecutor

    body = png(photo(300, 200))
    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(lambda _: client.post("/api/analyze", content=body), range(2)))
    assert [a.status_code for a in answers] == [200, 200]
    text = scrape(client)
    assert sample(text, "sam_stage_seconds_count", stage="queue") == 2
    assert sample(text, "sam_model_busy") == 0


@pytest.mark.parametrize(
    "spec, expected",
    [("building-detector-xbd", ("building-detector-xbd", "production")), ("m:3", ("m", 3)), ("m:staging", ("m", "staging")), ("m:production", ("m", "production"))],
)
def test_a_model_can_be_pinned_by_version_or_stage(spec, expected):
    assert web.split_spec(spec) == expected


def test_an_empty_model_name_is_refused_and_the_label_says_when_a_version_is_pinned():
    with pytest.raises(SystemExit, match="names no model"):
        web.split_spec(":3")
    assert web.served_label("det", 2) == "det v2"
    assert web.served_label("det:2", 2) == "det v2 (pinned)"
    assert web.served_label("det:production", 5) == "det v5"


def test_a_feedback_event_carries_the_id_of_the_request_that_wrote_it(segmenter, tmp_path):  # noqa: F811
    from fastapi.testclient import TestClient

    store = Store(tmp_path / "fb")
    client = TestClient(web.create_app(segmenter, INFO, feedback=store))
    key = client.post("/api/analyze", content=png(photo(300, 200))).json()["id"]
    client.post(f"/api/analyze/{key}/review", json={"threshold": 0.4}, headers={"X-Request-ID": "review-77"})
    [event] = [e for e in store.events() if e["kind"] == "review"]
    assert event["request_id"] == "review-77"  # grep the access log for it to see what the reviewer asked for and how long it took


def test_gpu_memory_is_reported_only_on_a_gpu(segmenter, tmp_path, monkeypatch):  # noqa: F811
    import torch
    from fastapi.testclient import TestClient

    cpu = scrape(TestClient(web.create_app(segmenter, INFO, feedback=Store(tmp_path / "cpu"))))
    assert "sam_gpu_memory_bytes" not in cpu  # a CPU pod has no such series to alert on or draw

    monkeypatch.setattr(segmenter, "device", "cuda")  # only /metrics is read, so nothing needs a real GPU
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 3_000_000_000)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 4_000_000_000)
    gpu = scrape(TestClient(web.create_app(segmenter, INFO, feedback=Store(tmp_path / "gpu"))))
    assert sample(gpu, "sam_gpu_memory_bytes", kind="peak_allocated") == 3e9
    assert sample(gpu, "sam_gpu_memory_bytes", kind="reserved") == 4e9


def test_asking_for_cuda_without_a_gpu_is_an_error_not_a_quiet_cpu_run(monkeypatch):
    import torch

    from sam_plat import modeling

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("cuda", "cuda:1"):
        with pytest.raises(RuntimeError, match="sees no GPU"):
            modeling.pick_device(name)
    assert modeling.pick_device("cpu") == "cpu"  # naming a device that exists is untouched
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert modeling.pick_device("auto") == "cuda" and modeling.pick_device("cuda") == "cuda"
