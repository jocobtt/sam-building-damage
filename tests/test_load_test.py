"""The load test, against a real server on a socket (tiny random models)."""

import importlib.util
import json
from pathlib import Path

from sam_plat import web
from tests.test_web import segmenter  # noqa: F401  (the fixture)

SPEC = importlib.util.spec_from_file_location("load_test", Path(__file__).parent.parent / "experiments" / "load_test.py")
load_test = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(load_test)


def test_percentiles_are_nearest_rank_and_server_timing_parses_to_seconds():
    assert [load_test.percentile(list(range(1, 11)), q) for q in (50, 95, 99, 100)] == [5, 10, 10, 10]
    assert load_test.percentile([3.0], 95) == 3.0
    assert load_test.parse_server_timing("queue;dur=1.5, detect;dur=20.0") == {"queue": 0.0015, "detect": 0.02}
    assert load_test.parse_server_timing(None) == {} and load_test.parse_server_timing("junk, ;dur=") == {}
    assert load_test.metrics_value("# HELP x y\nsam_x 4.5\nsam_xy 9\n", "sam_x") == 4.5


def test_the_load_test_runs_against_a_live_app_and_reports_latency_queueing_and_memory(segmenter, tmp_path, capsys):  # noqa: F811
    url, stop = web.serve_in_background(web.create_app(segmenter, {"detector": "d v1", "decoder": "x", "sam": "tiny"}))
    try:
        out = tmp_path / "result.json"
        code = load_test.main(["--url", url, "--concurrency", "1", "2", "--requests", "4", "--timeout", "120", "--out", str(out)])
        assert code == 0
        result = json.loads(out.read_text())
        one, two = result["levels"]
        assert one["requests"] == two["requests"] == 4 and one["errors"] == two["errors"] == 0
        assert 0 < one["p50"] <= one["p95"] <= one["max"] and one["mean_work"] > 0 and one["throughput_per_second"] > 0
        assert two["mean_queue"] >= one["mean_queue"]  # two clients on one model wait for each other
        assert result["peak_memory_bytes"] > 1e6 and result["app"]["detector"] == "d v1"
        assert "p95" in capsys.readouterr().out
    finally:
        stop()


def test_an_unreachable_app_is_reported_not_a_traceback(capsys):
    assert load_test.main(["--url", "http://127.0.0.1:9", "--requests", "1"]) == 1
    assert "cannot reach" in capsys.readouterr().err


def test_errors_are_counted_and_make_the_exit_code_nonzero(segmenter, monkeypatch, tmp_path):  # noqa: F811
    url, stop = web.serve_in_background(web.create_app(segmenter, {"detector": "d v1", "sam": "tiny"}))
    try:
        bad = tmp_path / "bad.png"
        bad.write_bytes(b"not an image")
        assert load_test.main(["--url", url, "--image", str(bad), "--concurrency", "1", "--requests", "2", "--warmup", "0"]) == 2
    finally:
        stop()
