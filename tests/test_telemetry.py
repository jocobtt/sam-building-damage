"""Metrics in the Prometheus text format, request ids, stage timings, trace headers and structured logs."""

import io
import json
import logging

import pytest

from sam_plat import telemetry


def lines(registry):
    return registry.render().splitlines()


def test_a_counter_renders_with_its_help_type_and_sorted_labels():
    registry = telemetry.Registry()
    counter = registry.counter("sam_things_total", "Things done.", ["kind"])
    counter.inc(kind="b")
    counter.inc(2, kind="a")
    counter.inc(kind="a")
    assert lines(registry) == ["# HELP sam_things_total Things done.", "# TYPE sam_things_total counter", 'sam_things_total{kind="a"} 3', 'sam_things_total{kind="b"} 1']
    assert counter.value(kind="a") == 3 and counter.value(kind="never") == 0
    with pytest.raises(ValueError, match="only goes up"):
        counter.inc(-1, kind="a")


def test_labels_must_match_and_names_must_be_valid():
    registry = telemetry.Registry()
    counter = registry.counter("sam_x_total", "x", ["a"])
    with pytest.raises(ValueError, match="takes the labels"):
        counter.inc(b="1")
    with pytest.raises(ValueError, match="takes the labels"):
        counter.inc()
    with pytest.raises(ValueError, match="not a valid"):
        registry.counter("bad-name", "x")
    with pytest.raises(ValueError, match="not a valid"):
        registry.gauge("sam_ok", "x", ["__reserved"])
    with pytest.raises(ValueError, match="already registered"):
        registry.counter("sam_x_total", "again")


def test_label_values_and_help_are_escaped():
    registry = telemetry.Registry()
    registry.gauge("sam_g", "line one\nline two \\ done", ["v"]).set(1, v='a"b\\c\nd')
    text = registry.render()
    assert "# HELP sam_g line one\\nline two \\\\ done" in text
    assert 'sam_g{v="a\\"b\\\\c\\nd"} 1' in text


def test_a_gauge_goes_both_ways_and_floats_render_plainly():
    registry = telemetry.Registry()
    gauge = registry.gauge("sam_in_flight", "In flight.")
    gauge.inc()
    gauge.inc(2)
    gauge.dec()
    assert gauge.value() == 2 and "sam_in_flight 2" in lines(registry)
    gauge.set(0.25)
    assert "sam_in_flight 0.25" in lines(registry)


def test_a_histogram_is_cumulative_and_ends_with_inf_sum_and_count():
    registry = telemetry.Registry()
    histogram = registry.histogram("sam_seconds", "Time.", ["route"], buckets=(0.1, 1))
    for value in (0.05, 0.5, 0.5, 5):
        histogram.observe(value, route="/x")
    assert lines(registry)[2:] == [
        'sam_seconds_bucket{route="/x",le="0.1"} 1',
        'sam_seconds_bucket{route="/x",le="1"} 3',
        'sam_seconds_bucket{route="/x",le="+Inf"} 4',
        'sam_seconds_sum{route="/x"} 6.05',
        'sam_seconds_count{route="/x"} 4',
    ]
    assert histogram.count(route="/x") == 4
    with pytest.raises(ValueError, match="'le'"):
        registry.histogram("sam_bad", "x", ["le"])


def test_collectors_run_before_a_render():
    registry = telemetry.Registry()
    gauge = registry.gauge("sam_fresh", "Read on scrape.")
    calls = []
    registry.collect(lambda: (calls.append(1), gauge.set(len(calls))))
    registry.render()
    assert "sam_fresh 2" in registry.render().splitlines()


def test_traceparent_is_parsed_strictly():
    good = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    assert telemetry.parse_traceparent(good) == ("0af7651916cd43dd8448eb211c80319c", "b7ad6b7169203331")
    assert telemetry.parse_traceparent(good.upper()) is not None  # header values are compared case-insensitively
    for bad in (None, "", "nonsense", "01-" + good[3:], "00-" + "0" * 32 + "-b7ad6b7169203331-01", "00-0af7651916cd43dd8448eb211c80319c-" + "0" * 16 + "-01", good + "-extra"):
        assert telemetry.parse_traceparent(bad) is None


def test_a_request_keeps_a_sane_id_and_the_callers_trace_and_makes_up_the_rest():
    traced = telemetry.begin({"x-request-id": "run-42.a_b", "traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"})
    assert traced.id == "run-42.a_b" and traced.trace_id == "0af7651916cd43dd8448eb211c80319c" and len(traced.span_id) == 16
    assert telemetry.current.get() is traced
    for hostile in ("has space", "x" * 65, "new\nline", '"quote"', ""):
        fresh = telemetry.begin({"x-request-id": hostile})
        assert fresh.id != hostile and len(fresh.id) == 32 and len(fresh.trace_id) == 32
    assert telemetry.begin({}).trace_id != telemetry.begin({}).trace_id


def test_stages_add_up_per_request_feed_the_histogram_and_make_a_server_timing_header():
    registry = telemetry.Registry()
    histogram = registry.histogram("sam_stage_seconds", "Stage time.", ["stage"])
    request = telemetry.begin({}, histogram)
    with telemetry.stage("detect"):
        with telemetry.stage("inner"):
            pass
    with telemetry.stage("detect"):
        pass
    assert set(request.stages) == {"detect", "inner"} and request.stages["detect"] >= request.stages["inner"] >= 0
    assert histogram.count(stage="detect") == 2 and histogram.count(stage="inner") == 1
    header = request.server_timing()
    assert header.startswith("inner;dur=") or header.startswith("detect;dur=")
    assert "detect;dur=" in header and "inner;dur=" in header and ", " in header


def test_a_stage_outside_a_request_is_harmless_and_still_runs_its_body_and_errors():
    telemetry.current.set(None)
    ran = []
    with telemetry.stage("alone"):
        ran.append(1)
    assert ran == [1]
    request = telemetry.begin({})
    with pytest.raises(RuntimeError):
        with telemetry.stage("boom"):
            raise RuntimeError("x")
    assert "boom" in request.stages  # time is recorded even when the stage fails


@pytest.fixture(autouse=True)
def clean_state():
    """Each test starts with no current request and leaves the `sam_plat` logger as it found it (propagating to the root)."""
    telemetry.current.set(None)
    yield
    logger = logging.getLogger(telemetry.LOGGER)
    for handler in [h for h in logger.handlers if getattr(h, "_sam_plat", False)]:
        logger.removeHandler(handler)
    logger.propagate = True
    logger.setLevel(logging.NOTSET)
    telemetry.current.set(None)


def capture(fmt):
    stream = io.StringIO()
    logger = telemetry.configure_logging(fmt, "INFO", stream)
    return stream, logger


def test_json_logs_are_one_object_per_line_with_the_request_ids():
    stream, _ = capture("json")
    request = telemetry.begin({"x-request-id": "abc"})
    telemetry.event(logging.INFO, "request", route="/api/info", status=200, stages={"detect": 0.5})
    telemetry.current.set(None)
    telemetry.event(logging.WARNING, "no request here", n=1)
    first, second = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert first["msg"] == "request" and first["level"] == "info" and first["request_id"] == "abc" and first["trace_id"] == request.trace_id
    assert first["route"] == "/api/info" and first["status"] == 200 and first["stages"] == {"detect": 0.5} and first["ts"].endswith("Z")
    assert second["level"] == "warning" and "request_id" not in second and second["n"] == 1


def test_text_logs_are_readable_and_configuring_twice_does_not_duplicate_lines():
    stream, logger = capture("text")
    telemetry.current.set(None)
    telemetry.configure_logging("text", "INFO", stream)
    telemetry.event(logging.INFO, "models loaded", detector="d v1")
    assert stream.getvalue().count("models loaded") == 1 and "detector=d v1" in stream.getvalue()
    assert len([h for h in logger.handlers if getattr(h, "_sam_plat", False)]) == 1
    with pytest.raises(ValueError, match="json"):
        telemetry.configure_logging("yaml")


def test_spans_are_recorded_when_a_provider_is_configured_and_nested_under_the_request():
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    export = pytest.importorskip("opentelemetry.sdk.trace.export")
    memory = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    from opentelemetry import trace

    exporter = memory.InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(export.SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)  # one provider per process; no other test configures one
    caller = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    headers = {"traceparent": caller}
    request = telemetry.begin(headers)
    with telemetry.server_span(headers, request) as finish:
        with telemetry.stage("detect"):
            pass
        finish("GET", "/api/info", 200)
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {"sam_plat.detect", "GET /api/info"}
    root, child = spans["GET /api/info"], spans["sam_plat.detect"]
    assert format(root.context.trace_id, "032x") == "0af7651916cd43dd8448eb211c80319c"  # the caller's trace continues
    assert child.parent.span_id == root.context.span_id and root.attributes["http.response.status_code"] == 200
