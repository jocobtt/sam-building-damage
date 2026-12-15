"""The front door for analysis jobs: always on, holds no model, and so is cheap to keep running while the model pod is at zero.

    python -m sam_plat.gateway --queue redis://sam-queue:6379/0

It accepts images at `POST /api/jobs`, answers `GET /api/jobs/{id}` and `.../result` (sam_plat/jobs_api.py), and puts back the
jobs of workers that stopped answering. The workers are the model app started with the same `--queue`. Like the model app it has
no login (see SECURITY.md): keep it off any network you do not control. `/healthz`, `/readyz` (the queue answers) and `/metrics`
are the same as the model app's, under their own scrape job.
"""

import argparse
import contextlib
import logging
import os
import threading
from typing import Any

from sam_plat import jobs, jobs_api, telemetry

PROBES = ("/healthz", "/readyz", "/metrics")


def create_gateway(queue: Any, max_queued: int = 50, tidy_every: float = 30.0) -> Any:
    from fastapi import FastAPI, HTTPException, Response
    from fastapi.concurrency import run_in_threadpool

    stop = threading.Event()

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> Any:
        threading.Thread(target=jobs.keep_tidy, args=(queue, stop, tidy_every), daemon=True, name="tidy").start()
        yield
        stop.set()

    app = FastAPI(title="Building finder: jobs", docs_url=None, redoc_url=None, lifespan=lifespan)
    registry = telemetry.Registry()
    requests_total = registry.counter("sam_http_requests_total", "HTTP requests by method, route template and status.", ["method", "route", "status"])
    request_seconds = registry.histogram("sam_http_request_seconds", "Time to answer a request, by method and route template.", ["method", "route"])
    in_flight = registry.gauge("sam_http_requests_in_flight", "Requests being handled right now.")
    stage_seconds = registry.histogram("sam_stage_seconds", "Time spent in each stage of the work.", ["stage"])
    telemetry.instrument(app, requests_total, request_seconds, in_flight, stage_seconds, PROBES)
    jobs_api.mount(app, queue, registry, max_queued)
    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict:
        try:
            await run_in_threadpool(queue.ping)
        except Exception as error:
            raise HTTPException(503, f"the job queue does not answer: {type(error).__name__}")
        return {"status": "ready"}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(registry.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queue", default=os.environ.get("SAM_QUEUE_URL"), help="redis://host:port/db (or memory:// for one process, which only makes sense in tests)")
    parser.add_argument("--max-queued", type=int, default=int(os.environ.get("SAM_MAX_QUEUED", "50")), help="refuse new jobs (429) while this many are waiting")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 inside a container; there is no login, never expose it)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-format", choices=("text", "json"), default=os.environ.get("SAM_LOG_FORMAT", "text"))
    parser.add_argument("--log-level", default=os.environ.get("SAM_LOG_LEVEL", "INFO"), choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args()
    if not args.queue:
        parser.error("--queue (or SAM_QUEUE_URL) is required")
    telemetry.configure_logging(args.log_format, args.log_level)
    queue = jobs.connect(args.queue)
    telemetry.event(logging.INFO, "gateway ready", host=args.host, port=args.port, max_queued=args.max_queued)
    uvicorn.run(create_gateway(queue, args.max_queued), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
