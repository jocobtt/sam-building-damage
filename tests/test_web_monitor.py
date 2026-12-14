"""The app logs numbers about what it analyses, and a failure in doing so never costs anyone a result."""

import json

import pytest

from sam_plat import monitoring
from sam_plat.monitoring import FEATURES, Log
from tests.test_web import photo, png, segmenter  # noqa: F401  (the fixture)

INFO = {"detector": "det v3", "decoder": "dec v1", "sam": "tiny", "threshold": 0.4}


def client_for(segmenter, log, **extra):  # noqa: F811
    from fastapi.testclient import TestClient

    from sam_plat.web import create_app

    return TestClient(create_app(segmenter, INFO, monitor=log, **extra))


def test_an_upload_is_logged_with_numbers_only_and_the_detector_version(segmenter, tmp_path):  # noqa: F811
    log = Log(tmp_path / "m")
    client = client_for(segmenter, log)
    assert client.get("/api/info").json()["monitor"].endswith("m")
    assert client.post("/api/analyze", content=png(photo(200, 100))).status_code == 200
    [row] = log.rows()
    assert row["source"] == "upload" and row["detector"] == "det v3" and row["threshold"] == 0.4
    assert set(row["stats"]) == set(FEATURES) and row["stats"]["megapixels"] == pytest.approx(200 * 100 / 1e6)
    assert set(json.loads(log.path.read_text())) == {"time", "source", "detector", "threshold", "stats"}


def test_the_built_in_samples_and_pairs_are_logged_as_samples_not_as_use(segmenter, tmp_path):  # noqa: F811
    log = Log(tmp_path / "m")
    image = photo(120, 120)
    client = client_for(segmenter, log, samples=lambda i: image, sample_count=1, pairs=lambda i, side: image, pair_count=1)
    assert client.post("/api/samples/0/analyze").status_code == 200
    assert client.post("/api/pairs/0/before/analyze").status_code == 200
    assert log.rows() == []  # nothing that counts as someone's own images
    assert [r["source"] for r in log.rows(source="sample")] == ["sample", "sample"]


def test_a_failure_to_log_does_not_break_the_analysis(segmenter, tmp_path, monkeypatch, caplog):  # noqa: F811
    log = Log(tmp_path / "m")
    monkeypatch.setattr(log, "append", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    client = client_for(segmenter, log)
    with caplog.at_level("WARNING", logger="sam_plat"):
        answer = client.post("/api/analyze", content=png(photo(200, 100)))
    assert answer.status_code == 200 and answer.json()["id"]
    warning = next(r for r in caplog.records if r.getMessage() == "monitoring: not logged")
    assert warning.fields["error"] == "disk full" and warning.fields["request_id"]  # the log line says which request it was


def test_with_monitoring_off_nothing_is_written_and_info_says_so(segmenter, tmp_path):  # noqa: F811
    client = client_for(segmenter, None)
    assert client.post("/api/analyze", content=png(photo(200, 100))).status_code == 200
    assert client.get("/api/info").json()["monitor"] is None
    assert not list(tmp_path.iterdir())


def test_a_rejected_upload_logs_nothing(segmenter, tmp_path):  # noqa: F811
    log = Log(tmp_path / "m")
    assert client_for(segmenter, log).post("/api/analyze", content=b"not an image").status_code == 400
    assert log.rows() == [] and not log.path.exists()


def test_what_is_logged_can_be_compared_with_a_reference(segmenter, tmp_path):  # noqa: F811
    log = Log(tmp_path / "m")
    client = client_for(segmenter, log)
    for _ in range(3):
        client.post("/api/analyze", content=png(photo(200, 100)))
    report = monitoring.compare(log.rows(), log.rows())
    assert report["n_live"] == 3 and report["status"] == "insufficient"
