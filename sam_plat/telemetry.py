"""Metrics, request ids, stage timings and structured logs for the app (stdlib only; no web or ZenML imports).

What it gives the browser app (`sam_plat/web.py`):

* **Metrics** in the Prometheus text format (`Registry`): counters, gauges and histograms with labels. Written here instead
  of pulling in a client library, so the locked dependencies stay as they are; `render()` is the exposition format 0.0.4.
* **A request context** (`Request`): a request id (taken from `X-Request-ID` if it is sane, else made up) and a trace id and
  span id (taken from a W3C `traceparent` header if there is one). Both go in every log line and come back in headers, so a
  slow request can be followed from the client to the log.
* **Stages** (`stage("detect")`): time a step of the work. Each one is added to the request's breakdown (returned in a
  `Server-Timing` header and the access log), observed in a histogram, and, when OpenTelemetry's API is installed and a
  provider is configured, recorded as a span. With no provider configured the spans cost nothing.
* **Logs** (`configure_logging`, `event`): one JSON object per line (or plain text), with the fields of the event.

What is never recorded: images, file names, locations, client addresses. Paths are logged as route templates
(`/api/compare/{key}/relabel`), never with the ids filled in. This matches what `sam_plat/monitoring.py` logs.
"""

import contextlib
import contextvars
import json
import logging
import math
import re
import secrets
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:  # optional: spans are only recorded if the API is installed and a provider is configured
    from opentelemetry import trace as _otel
except ImportError:  # pragma: no cover - exercised only without the package
    _otel = None

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
COUNT_BUCKETS = (0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500)
NAME = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$")


# ---- metrics ------------------------------------------------------------------------------


def _escape(text: str, quote: bool = False) -> str:
    text = text.replace("\\", "\\\\").replace("\n", "\\n")
    return text.replace('"', '\\"') if quote else text


def _number(value: float) -> str:
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return str(int(value)) if float(value).is_integer() and abs(value) < 1e15 else repr(float(value))


class _Family:
    kind = "untyped"

    def __init__(self, name: str, help: str, labels: Sequence[str] = ()):
        if not NAME.match(name) or any(not NAME.match(label) or label.startswith("__") for label in labels):
            raise ValueError(f"not a valid metric or label name: {name} {list(labels)}")
        self.name, self.help, self.labels = name, help, tuple(labels)
        self._lock = threading.Lock()
        self._values: Dict[Tuple[str, ...], Any] = {}

    def _key(self, labels: Dict[str, Any]) -> Tuple[str, ...]:
        if set(labels) != set(self.labels):
            raise ValueError(f"{self.name} takes the labels {list(self.labels)}, got {sorted(labels)}")
        return tuple(str(labels[name]) for name in self.labels)

    def _labelled(self, key: Tuple[str, ...], extra: Iterable[Tuple[str, str]] = ()) -> str:
        pairs = list(zip(self.labels, key)) + list(extra)
        return "{" + ",".join(f'{name}="{_escape(value, True)}"' for name, value in pairs) + "}" if pairs else ""

    def samples(self) -> List[str]:  # pragma: no cover - overridden
        raise NotImplementedError

    def render(self) -> List[str]:
        return [f"# HELP {self.name} {_escape(self.help)}", f"# TYPE {self.name} {self.kind}", *self.samples()]


class Counter(_Family):
    kind = "counter"

    def inc(self, amount: float = 1, **labels: Any) -> None:
        if amount < 0:
            raise ValueError("a counter only goes up")
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0) + amount

    def value(self, **labels: Any) -> float:
        with self._lock:
            return self._values.get(self._key(labels), 0)

    def samples(self) -> List[str]:
        with self._lock:
            return [f"{self.name}{self._labelled(key)} {_number(value)}" for key, value in sorted(self._values.items())]


class Gauge(_Family):
    kind = "gauge"

    def set(self, value: float, **labels: Any) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = value

    def inc(self, amount: float = 1, **labels: Any) -> None:
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0) + amount

    def dec(self, amount: float = 1, **labels: Any) -> None:
        self.inc(-amount, **labels)

    def value(self, **labels: Any) -> float:
        with self._lock:
            return self._values.get(self._key(labels), 0)

    def samples(self) -> List[str]:
        with self._lock:
            return [f"{self.name}{self._labelled(key)} {_number(value)}" for key, value in sorted(self._values.items())]


class Histogram(_Family):
    kind = "histogram"

    def __init__(self, name: str, help: str, labels: Sequence[str] = (), buckets: Sequence[float] = LATENCY_BUCKETS):
        super().__init__(name, help, labels)
        if "le" in self.labels:
            raise ValueError("'le' is the bucket label")
        self.buckets = tuple(sorted(float(b) for b in buckets))

    def observe(self, value: float, **labels: Any) -> None:
        key = self._key(labels)
        with self._lock:
            counts, total, n = self._values.get(key, ([0] * len(self.buckets), 0.0, 0))
            for i, bound in enumerate(self.buckets):
                if value <= bound:
                    counts[i] += 1
            self._values[key] = (counts, total + value, n + 1)

    def count(self, **labels: Any) -> int:
        with self._lock:
            return self._values.get(self._key(labels), (None, 0.0, 0))[2]

    def samples(self) -> List[str]:
        out: List[str] = []
        with self._lock:
            for key, (counts, total, n) in sorted(self._values.items()):
                for bound, count in zip(self.buckets, counts):  # each bucket already counts everything at or below its bound
                    out.append(f"{self.name}_bucket{self._labelled(key, [('le', _number(bound))])} {count}")
                out.append(f"{self.name}_bucket{self._labelled(key, [('le', '+Inf')])} {n}")
                out.append(f"{self.name}_sum{self._labelled(key)} {_number(total)}")
                out.append(f"{self.name}_count{self._labelled(key)} {n}")
        return out


class Registry:
    """A set of metric families, rendered together. `collect` callbacks run first, to refresh gauges that are read on scrape."""

    def __init__(self) -> None:
        self._families: Dict[str, _Family] = {}
        self._collectors: List[Callable[[], None]] = []
        self._lock = threading.Lock()

    def _add(self, family: _Family) -> Any:
        with self._lock:
            if family.name in self._families:
                raise ValueError(f"{family.name} is already registered")
            self._families[family.name] = family
        return family

    def counter(self, name: str, help: str, labels: Sequence[str] = ()) -> Counter:
        return self._add(Counter(name, help, labels))

    def gauge(self, name: str, help: str, labels: Sequence[str] = ()) -> Gauge:
        return self._add(Gauge(name, help, labels))

    def histogram(self, name: str, help: str, labels: Sequence[str] = (), buckets: Sequence[float] = LATENCY_BUCKETS) -> Histogram:
        return self._add(Histogram(name, help, labels, buckets))

    def collect(self, callback: Callable[[], None]) -> None:
        self._collectors.append(callback)

    def render(self) -> str:
        for callback in self._collectors:
            callback()
        with self._lock:
            families = [self._families[name] for name in sorted(self._families)]
        return "\n".join(line for family in families for line in family.render()) + "\n"


# ---- requests, stages, traces -------------------------------------------------------------


@dataclass
class Request:
    id: str
    trace_id: str
    span_id: str
    stages: Dict[str, float] = field(default_factory=dict)  # seconds spent in each named stage
    histogram: Optional[Histogram] = field(default=None, repr=False)  # observed per stage, labelled `stage`

    def server_timing(self) -> str:
        """The `Server-Timing` header value: `detect;dur=412.3, encode;dur=...` (milliseconds)."""
        return ", ".join(f"{name};dur={took * 1000:.1f}" for name, took in self.stages.items())


current: "contextvars.ContextVar[Optional[Request]]" = contextvars.ContextVar("sam_request", default=None)


def parse_traceparent(header: Optional[str]) -> Optional[Tuple[str, str]]:
    """(trace id, parent span id) of a W3C `traceparent` header, or None if absent or malformed."""
    match = TRACEPARENT.match((header or "").strip().lower())
    if not match or set(match.group(1)) == {"0"} or set(match.group(2)) == {"0"}:
        return None
    return match.group(1), match.group(2)


def begin(headers: Dict[str, str], histogram: Optional[Histogram] = None) -> Request:
    """Start a request context from (lower-case) request headers and make it the current one."""
    wanted = headers.get("x-request-id", "")
    parent = parse_traceparent(headers.get("traceparent"))
    request = Request(
        id=wanted if REQUEST_ID.match(wanted) else uuid.uuid4().hex,
        trace_id=parent[0] if parent else secrets.token_hex(16),
        span_id=secrets.token_hex(8),
        histogram=histogram,
    )
    current.set(request)
    return request


@contextlib.contextmanager
def stage(name: str) -> Iterator[None]:
    """Time a step of the work and attribute it to the current request (a no-op outside one, apart from the span)."""
    request = current.get()
    span = _otel.get_tracer("sam_plat").start_as_current_span(f"sam_plat.{name}") if _otel is not None else contextlib.nullcontext()
    start = time.perf_counter()
    try:
        with span:
            yield
    finally:
        took = time.perf_counter() - start
        if request is not None:
            request.stages[name] = request.stages.get(name, 0.0) + took
            if request.histogram is not None:
                request.histogram.observe(took, stage=name)


@contextlib.contextmanager
def server_span(headers: Dict[str, str], request: Request) -> Iterator[Callable[[str, str, int], None]]:
    """A span for the whole request, a child of the caller's trace if it sent one. Yields `finish(method, route, status)`."""
    if _otel is None:
        yield lambda method, route, status: None
        return
    from opentelemetry import propagate

    tracer = _otel.get_tracer("sam_plat")
    with tracer.start_as_current_span("request", context=propagate.extract(headers), kind=_otel.SpanKind.SERVER) as span:
        span.set_attribute("sam.request_id", request.id)

        def finish(method: str, route: str, status: int) -> None:
            span.update_name(f"{method} {route}")
            span.set_attribute("http.request.method", method)
            span.set_attribute("http.route", route)
            span.set_attribute("http.response.status_code", status)
            if status >= 500:
                span.set_status(_otel.Status(_otel.StatusCode.ERROR))

        yield finish


def instrument(app: Any, requests_total: Counter, request_seconds: Histogram, in_flight: Gauge, stage_seconds: Histogram, probes: Tuple[str, ...] = ()) -> None:
    """Give a FastAPI app request ids, a Server-Timing header, per-route request counts and latencies, an in-flight gauge, trace
    spans and one access-log line per request (none for `probes`, which run every few seconds). Used by the model app and the
    job gateway, so both are read the same way."""

    @app.middleware("http")
    async def observe(request: Any, call_next: Any) -> Any:
        headers = {name.lower(): value for name, value in request.headers.items()}
        context = begin(headers, stage_seconds)
        in_flight.inc()
        start = time.perf_counter()
        status, route = 500, "unmatched"  # an unhandled error is a 500; paths that match nothing share one label
        try:
            with server_span(headers, context) as finish:
                try:
                    response = await call_next(request)
                    status = response.status_code
                finally:
                    matched = request.scope.get("route")
                    route = getattr(matched, "path", None) or "unmatched"
                    finish(request.method, route, status)
            response.headers["X-Request-ID"] = context.id
            timing = context.server_timing()
            if timing:
                response.headers["Server-Timing"] = timing
            return response
        finally:
            took = time.perf_counter() - start
            in_flight.dec()
            requests_total.inc(method=request.method, route=route, status=status)
            request_seconds.observe(took, method=request.method, route=route)
            if route not in probes:
                event(
                    logging.WARNING if status >= 500 else logging.INFO, "request",
                    method=request.method, route=route, status=status, duration_ms=round(took * 1000, 1),
                    stages={name: round(value * 1000, 1) for name, value in context.stages.items()},
                )  # fmt: skip


# ---- logs ---------------------------------------------------------------------------------

LOGGER = "sam_plat"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        body: Dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        body.update(getattr(record, "fields", {}))
        if record.exc_info:
            body["error"] = self.formatException(record.exc_info)
        return json.dumps(body, default=str, separators=(",", ":"))


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = " ".join(f"{k}={json.dumps(v, default=str) if isinstance(v, (dict, list)) else v}" for k, v in getattr(record, "fields", {}).items())
        line = f"{time.strftime('%H:%M:%S', time.localtime(record.created))} {record.levelname.lower():7} {record.getMessage()} {fields}".rstrip()
        return line + ("\n" + self.formatException(record.exc_info) if record.exc_info else "")


def configure_logging(fmt: str = "text", level: str = "INFO", stream: Any = None) -> logging.Logger:
    """Send the `sam_plat` logger to a stream (stderr by default) as JSON lines or plain text. Safe to call again."""
    if fmt not in ("json", "text"):
        raise ValueError("log format is 'json' or 'text'")
    logger = logging.getLogger(LOGGER)
    logger.setLevel(getattr(logging, level.upper()))
    logger.propagate = False
    for handler in [h for h in logger.handlers if getattr(h, "_sam_plat", False)]:
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler._sam_plat = True  # type: ignore[attr-defined]
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    logger.addHandler(handler)
    return logger


def event(level: int, message: str, **fields: Any) -> None:
    """Log `message` with structured `fields`, plus the current request's ids if there is one."""
    request = current.get()
    if request is not None:
        fields = {"request_id": request.id, "trace_id": request.trace_id, **fields}
    logging.getLogger(LOGGER).log(level, message, extra={"fields": fields})
