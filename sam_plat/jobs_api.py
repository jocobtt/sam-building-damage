"""The HTTP side of analysis jobs: submit an image, ask how it is doing, fetch the result. See sam_plat/jobs.py for the queue.

    POST /api/jobs                       the image as the request body        -> 202 {id, state, status_url}
    GET  /api/jobs/{id}                  queued (with its place), running, done or failed
    GET  /api/jobs/{id}/result           the analysis once done (409 until then, with the state and any error)
    GET  /api/jobs/{id}/buildings.geojson  just the buildings, as GeoJSON

Mounted by the gateway (sam_plat/gateway.py, always on, no model) and, for `--queue memory://`, by the model app itself.
"""

import io
import json
import logging
from typing import Any, Dict

from sam_plat import jobs, telemetry
from sam_plat.segment import MAX_SIDE

MAX_UPLOAD = 40 * 1024 * 1024  # as for the one-image mode
RETRY_AFTER = "30"


def add_metrics(registry: Any, queue: Any) -> None:
    """Gauges read from the queue each time /metrics is scraped, so they are right even when nothing else happens."""
    waiting = registry.gauge("sam_jobs_queued", "Jobs waiting for a worker.")
    running = registry.gauge("sam_jobs_running", "Jobs a worker has taken and not finished.")
    oldest = registry.gauge("sam_jobs_oldest_queued_seconds", "How long the job at the front of the queue has been waiting (0 when none is).")
    reachable = registry.gauge("sam_jobs_queue_up", "1 when the job queue answers, else 0.")

    def read() -> None:
        try:
            queued, taken = queue.counts()
            age = queue.oldest_waiting()
        except Exception:
            reachable.set(0)
            return
        waiting.set(queued)
        running.set(taken)
        oldest.set(age or 0.0)
        reachable.set(1)

    registry.collect(read)


def mount(app: Any, queue: Any, registry: Any, max_queued: int = 50) -> None:
    from fastapi import HTTPException, Request, Response
    from fastapi.concurrency import run_in_threadpool
    from PIL import Image, UnidentifiedImageError

    submitted = registry.counter("sam_jobs_submitted_total", "Jobs offered to the queue, by what became of them.", ["result"])
    add_metrics(registry, queue)

    async def ask(function: Any, *args: Any) -> Any:
        """Run a queue call off the event loop; an unreachable queue is a 503, not a stack trace."""
        try:
            return await run_in_threadpool(function, *args)
        except (jobs.Full, HTTPException):
            raise
        except Exception as error:
            telemetry.event(logging.ERROR, "jobs: the queue did not answer", error=f"{type(error).__name__}: {error}")
            raise HTTPException(503, "the job queue is not answering; try again shortly")

    def known(job_id: str) -> str:
        if not jobs.JOB_ID.match(job_id):
            raise HTTPException(404, "no such job (it may be older than the time results are kept)")
        return job_id

    def describe(status: Dict[str, Any]) -> Dict[str, Any]:
        body = {k: status.get(k) for k in ("id", "state", "created", "started", "finished", "attempts", "error", "position")}
        if status["started"] and status["state"] != jobs.QUEUED:
            body["waited_seconds"] = round(status["started"] - status["created"], 2)
        if status.get("finished") and status["started"]:
            body["took_seconds"] = round(status["finished"] - status["started"], 2)
        body["status_url"] = f"/api/jobs/{status['id']}"
        if status["state"] == jobs.DONE:
            body["result_url"] = f"/api/jobs/{status['id']}/result"
        return {k: v for k, v in body.items() if v is not None}

    @app.post("/api/jobs", status_code=202)
    async def submit(request: Request, response: Response) -> Dict[str, Any]:
        if int(request.headers.get("content-length") or 0) > MAX_UPLOAD:
            submitted.inc(result="too_large")
            raise HTTPException(413, f"upload is over {MAX_UPLOAD // 2**20} MB")
        data = await request.body()
        if len(data) > MAX_UPLOAD:
            submitted.inc(result="too_large")
            raise HTTPException(413, f"upload is over {MAX_UPLOAD // 2**20} MB")
        try:  # only the header is read: enough to refuse what no worker could use, before anyone waits for it
            size = Image.open(io.BytesIO(data)).size
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            submitted.inc(result="not_an_image")
            raise HTTPException(400, "not an image I can read (PNG, JPEG or TIFF)")
        if max(size) > MAX_SIDE:
            submitted.inc(result="too_large")
            raise HTTPException(413, f"image is {size[0]}x{size[1]}; the longest side is limited to {MAX_SIDE}px")
        try:
            job_id = await ask(queue.submit, data, max_queued)
        except jobs.Full:
            submitted.inc(result="queue_full")
            raise HTTPException(429, "too many jobs are waiting; try again later", headers={"Retry-After": RETRY_AFTER})
        submitted.inc(result="accepted")
        response.headers["Location"] = f"/api/jobs/{job_id}"
        return {"id": job_id, "state": jobs.QUEUED, "status_url": f"/api/jobs/{job_id}"}

    @app.get("/api/jobs/{job_id}")
    async def job_status(job_id: str) -> Dict[str, Any]:
        status = await ask(queue.status, known(job_id))
        if status is None:
            raise HTTPException(404, "no such job (it may be older than the time results are kept)")
        return describe(status)

    async def finished(job_id: str) -> bytes:
        status = await ask(queue.status, known(job_id))
        if status is None:
            raise HTTPException(404, "no such job (it may be older than the time results are kept)")
        if status["state"] != jobs.DONE:
            raise HTTPException(409, {"state": status["state"], "error": status.get("error")})
        data = await ask(queue.result, job_id)
        if data is None:
            raise HTTPException(404, "the result is no longer stored")
        return data

    @app.get("/api/jobs/{job_id}/result")
    async def job_result(job_id: str) -> Response:
        return Response(await finished(job_id), media_type="application/json")

    @app.get("/api/jobs/{job_id}/buildings.geojson")
    async def job_buildings(job_id: str) -> Response:
        body = json.dumps(json.loads(await finished(job_id))["geojson"])
        return Response(body, media_type="application/geo+json", headers={"Content-Disposition": 'attachment; filename="buildings.geojson"'})
