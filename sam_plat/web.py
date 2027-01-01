"""A local web app: drop in an aerial image, see its buildings outlined.

    uv run python -m sam_plat.web --detector building-detector-whu --decoder sam-buildings-whu
    uv run python -m sam_plat.web --detector building-detector-xbd --decoder sam-buildings-whu \
        --damage building-damage-xbd-events          # adds the before/after mode

Loads the `production` version of each model from the ZenML registry (the stack you last
activated), so a newly promoted model is what the next start serves. Name a model as `name:3` to pin
version 3 (or `name:staging` for a stage): a restart then serves the same thing whatever was promoted since.
Listens on localhost only.

For whoever runs it: `/healthz` (alive), `/readyz` (models loaded, what they are) and `/metrics` (Prometheus text:
request rates and latencies by route, time spent in each stage, queueing for the one model, corrections made, the
models being served). Each request has an id (`X-Request-ID`, honoured if you send one) and a `Server-Timing` header with
its stage breakdown; logs are one JSON object per line with `--log-format json`. See docs/operations.md.
"""

import argparse
import collections
import contextlib
import io
import json
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from sam_plat import align
from sam_plat import assess as assessing
from sam_plat import damage
from sam_plat import damage_feedback
from sam_plat import jobs, jobs_api
from sam_plat import feedback as feedbacks
from sam_plat import monitoring
from sam_plat import telemetry
from sam_plat import vector
from sam_plat.segment import FLOOR, MAX_SIDE, Instance, Segmenter, confidence

STATIC = Path(__file__).with_name("static")  # the built React app (frontend/); `make ui` writes it
NOT_BUILT = (
    "<!DOCTYPE html><title>Building finder</title><body style=\"font:16px system-ui;max-width:40em;margin:3em auto\">"
    "<h1>The page has not been built</h1><p>The API is up, but the browser page is built from <code>frontend/</code>. "
    "Run <code>make ui</code> (needs Node 20 or later) and reload.</p></body>"
)
MAX_UPLOAD = 40 * 1024 * 1024
KEEP_IMAGES = 4  # analyses held in memory (each keeps one SAM embedding per window)
MODEL_KEYS = ("detector", "decoder", "damage", "structural")
PROBES = ("/healthz", "/readyz", "/metrics")  # counted, but not written to the access log: they run every few seconds
OVERLAY = (255, 40, 140)  # mask colour, picked to stand out on roofs, roads and trees


def to_png(array: np.ndarray, mode: str) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(array, mode).save(buffer, "PNG")
    return buffer.getvalue()


def mask_png(mask: np.ndarray, style: str) -> bytes:
    """`overlay`: the colour where there are buildings, transparent elsewhere. `binary`: white on black."""
    if style == "binary":
        return to_png(mask.astype(np.uint8) * 255, "L")
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask] = (*OVERLAY, 255)
    return to_png(rgba, "RGBA")


def building_union(size: tuple, items: List[Instance]) -> np.ndarray:
    """(height, width) bool: every building mask placed in the image."""
    width, height = size
    union = np.zeros((height, width), dtype=bool)
    for item in items:
        x0, y0, x1, y1 = item.box
        union[y0:y1, x0:x1] |= item.mask
    return union


def create_app(
    segmenter: Segmenter,
    info: Dict[str, Any],
    samples: Optional[Callable[[int], Any]] = None,
    sample_count: int = 0,
    classifier: Any = None,
    pairs: Optional[Callable[[int, str], Any]] = None,
    pair_count: int = 0,
    feedback: Optional[feedbacks.Store] = None,
    monitor: Optional[monitoring.Log] = None,
    structural: Any = None,
    queue: Any = None,
    serve_jobs: bool = False,
) -> Any:
    """`classifier` (a damage classifier) switches on the before/after mode; `pairs(i, "before"|"after")` are sample pairs for it.

    `structural` (a classifier that reads only the building) adds a "roofs and walls" view of each comparison beside the overall grade.

    `feedback` (a sam_plat.feedback.Store) lets people fix the buildings in the one-image mode and
    keeps what they fixed; without it the editing tools still work but nothing is written to disk.

    `queue` (a sam_plat.jobs queue) makes this app a worker: once it is up, a thread takes analysis jobs from the queue one at a
    time, sharing the one model with the browser. With `serve_jobs` it also serves the job routes itself (for a queue in this
    process); otherwise the gateway (sam_plat/gateway.py) does, in another pod.
    """
    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from PIL import Image, UnidentifiedImageError
    from pydantic import BaseModel

    starters: List[Callable[[], Any]] = []  # run when the server starts and stops (the job worker)
    stoppers: List[Callable[[], Any]] = []

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> Any:
        for start in starters:
            start()
        yield
        for stop in stoppers:
            stop()

    app = FastAPI(title="Building finder", docs_url=None, redoc_url=None, lifespan=lifespan)
    lock = threading.RLock()  # one model, one accelerator: requests take turns

    registry = telemetry.Registry()
    requests_total = registry.counter("sam_http_requests_total", "HTTP requests by method, route template and status.", ["method", "route", "status"])
    request_seconds = registry.histogram("sam_http_request_seconds", "Time to answer a request, by method and route template.", ["method", "route"])
    in_flight = registry.gauge("sam_http_requests_in_flight", "Requests being handled right now (some may be queued for the model).")
    stage_seconds = registry.histogram("sam_stage_seconds", "Time spent in each stage of the work; `queue` is waiting for the one model.", ["stage"])
    busy = registry.gauge("sam_model_busy", "1 while a request holds the model, else 0.")
    analyses_total = registry.counter("sam_analyses_total", "Images analysed by the finder, by where the image came from.", ["source"])
    buildings_found = registry.histogram("sam_buildings_found", "Buildings found per analysed image at the model's default confidence.", buckets=telemetry.COUNT_BUCKETS)
    megapixels = registry.histogram("sam_image_megapixels", "Size of analysed images in megapixels.", buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32))
    corrections = registry.counter("sam_corrections_total", "Corrections and reviews saved, by kind.", ["kind"])
    served = registry.gauge("sam_model_info", "The models being served (the value is always 1).", list(MODEL_KEYS) + ["sam"])
    served.set(1, sam=str(info.get("sam") or "none"), **{k: str(info.get(k) or "none") for k in MODEL_KEYS})
    started = registry.gauge("sam_start_time_seconds", "Unix time the app started.")
    started.set(time.time())
    memory = registry.gauge("sam_process_peak_memory_bytes", "Peak resident memory of the process so far.")

    def peak_memory() -> None:
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            memory.set(peak if sys.platform == "darwin" else peak * 1024)  # macOS reports bytes, Linux kilobytes
        except ImportError:  # no `resource` module on this platform
            pass

    registry.collect(peak_memory)

    if str(segmenter.device).startswith("cuda"):
        # Sizes the GPU: the most torch has had allocated on the card since start, and what it holds reserved from the driver.
        gpu_memory = registry.gauge("sam_gpu_memory_bytes", "GPU memory held by torch in this process: its peak allocation so far and what it has reserved.", ["kind"])

        def gpu_usage() -> None:
            import torch

            gpu_memory.set(torch.cuda.max_memory_allocated(), kind="peak_allocated")
            gpu_memory.set(torch.cuda.memory_reserved(), kind="reserved")

        registry.collect(gpu_usage)

    holder = threading.local()  # how many times this thread holds the lock (it is re-entrant)

    @contextlib.contextmanager
    def exclusive() -> Any:
        """Hold the model. The wait is the `queue` stage, so a slow request can be told apart from a busy server."""
        depth = getattr(holder, "depth", 0)
        if depth == 0:
            with telemetry.stage("queue"):
                lock.acquire()
            busy.set(1)
        else:
            lock.acquire()
        holder.depth = depth + 1
        try:
            yield
        finally:
            holder.depth = depth
            if depth == 0:
                busy.set(0)
            lock.release()

    def append_event(kind: str, *args: Any, **fields: Any) -> Any:
        """Write a feedback event, count it, and tie it to the request that made it (so a correction can be found in the logs)."""
        corrections.inc(kind=kind)
        request = telemetry.current.get()
        if request is not None:
            fields.setdefault("request_id", request.id)
        return feedback.append(kind, *args, **fields)
    analyses: "collections.OrderedDict[str, Any]" = collections.OrderedDict()
    masks: Dict[tuple, tuple] = {}  # (image, threshold, style) -> (PNG, share of pixels that are building)

    found: Dict[tuple, Any] = {}  # (image, threshold) -> building masks, for the before/after mode
    assessments: "collections.OrderedDict[str, Any]" = collections.OrderedDict()
    edits: Dict[str, feedbacks.Edits] = {}  # image -> what a person changed on it
    pair_of: Dict[str, tuple] = {}  # assessment -> (before image, after image)
    grades: Dict[tuple, assessing.Corrections] = {}  # (before image, after image) -> grades set by hand, kept across thresholds

    fits: Dict[tuple, align.Fit] = {}  # (before image, after image) -> the shift between them

    def remember(key: str, analysis: Any) -> None:
        analyses[key] = analysis
        while len(analyses) > KEEP_IMAGES:
            old, _ = analyses.popitem(last=False)
            edits.pop(old, None)
            for by_pair in (grades, fits):
                for stale in [k for k in by_pair if old in k]:
                    del by_pair[stale]
            for cache in (masks, found):
                for stale in [k for k in cache if k[0] == old]:
                    del cache[stale]

    def shown(key: str, threshold: float) -> Any:
        """The buildings on screen: the model's at this confidence, minus removed, plus drawn in."""
        with exclusive():
            return edits.get(key, feedbacks.Edits()).apply(instances(analyses[key], threshold))

    def changed(key: str) -> None:
        for stale in [k for k in masks if k[0] == key]:
            del masks[stale]

    def edit_state(key: str, threshold: float) -> Dict[str, Any]:
        mine = edits.get(key, feedbacks.Edits())
        return {"count": len(shown(key, threshold)), "added": len(mine.added), "removed": len(mine.rejected), "can_undo": bool(mine.history)}

    def model_info() -> Dict[str, Any]:
        return {k: info.get(k) for k in ("detector", "decoder", "sam", "damage")}

    def instances(analysis: Any, threshold: float) -> Any:
        key = next(k for k, v in analyses.items() if v is analysis)
        if (key, round(threshold, 3)) not in found:
            found[(key, round(threshold, 3))] = segmenter.instances(analysis, threshold)
        return found[(key, round(threshold, 3))]

    def record(analysis: Any, source: str) -> None:
        """Log a few numbers about this image and what was found in it. Never allowed to break an analysis."""
        if monitor is None:
            return
        try:
            threshold = float(info.get("threshold") or 0.5)
            monitor.append(source, str(info.get("detector")), threshold, monitoring.profile(analysis.image, analysis.boxes, analysis.scores, threshold))
        except Exception as error:  # a full disk or a bad number must not cost anyone their result
            telemetry.event(logging.WARNING, "monitoring: not logged", error=str(error))

    def analyze_image(data: bytes, source: str = "upload") -> Dict[str, Any]:
        return run_analysis(data, source)[2]

    def run_analysis(data: bytes, source: str, keep: bool = True) -> tuple:
        """Analyse an image. Returns (id, the analysis, the response body); `keep` False leaves it out of the held analyses."""
        try:
            with telemetry.stage("decode_image"):
                image = Image.open(io.BytesIO(data))
                image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(400, f"not an image I can read: {error}")
        if max(image.size) > MAX_SIDE:
            raise HTTPException(413, f"image is {image.size[0]}x{image.size[1]}; the longest side is limited to {MAX_SIDE}px")
        georef = vector.georeference(image)
        start = time.time()
        with exclusive():
            analysis = segmenter.analyze(image)
            # Encode now what the first view will need (so the overlay is quick), and skip windows with nothing to show.
            segmenter.ensure_for(analysis, float(info.get("threshold") or 0.5))
        analysis.georef = georef
        analyses_total.inc(source=source)
        megapixels.observe(image.size[0] * image.size[1] / 1e6)
        buildings_found.observe(analysis.count(float(info.get("threshold") or 0.5)))
        record(analysis, source)
        key = uuid.uuid4().hex
        if keep:
            remember(key, analysis)
        width, height = analysis.image.size
        return key, analysis, {
            "id": key,
            "width": width,
            "height": height,
            "windows": len(analysis.windows),
            "seconds": round(time.time() - start, 2),
            "floor": FLOOR,
            "detections": [
                {"box": [round(float(v), 1) for v in box], "score": round(float(score), 3)}
                for box, score in zip(analysis.boxes, analysis.scores)
            ],
        }

    if queue is not None:
        processed = registry.counter("sam_jobs_processed_total", "Jobs this worker has finished with, by outcome: done, retried (put back for another try) or failed.", ["outcome"])
        job_wait = registry.histogram("sam_job_wait_seconds", "Time a job waited in the queue before this worker took it (includes waking the pod from zero).", buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1200, 3600))
        job_run = registry.histogram("sam_job_run_seconds", "Time this worker spent on a job.")
        stop_worker = threading.Event()

        def process_job(data: bytes) -> Dict[str, Any]:
            """One job: the analysis, then the buildings at the model's own confidence as GeoJSON. Nothing is held for later."""
            telemetry.begin({}, stage_seconds)  # so this thread's stages (detect, encode, ...) are timed like a request's
            try:
                _, analysis, body = run_analysis(data, "job", keep=False)
            except HTTPException as error:
                raise jobs.Rejected(str(error.detail))
            threshold = float(info.get("threshold") or 0.5)
            with exclusive():
                found = segmenter.instances(analysis, threshold)
            body.pop("id")
            body.update(threshold=threshold, count=len(found), models=model_info(), geojson=vector.to_geojson(found, analysis.georef))
            return body

        def finished(outcome: str, job: Any, seconds: float) -> None:
            processed.inc(outcome=outcome)
            job_wait.observe(max(job.started - job.created, 0.0))
            job_run.observe(seconds)

        app.state.process_job = process_job
        starters.append(lambda: threading.Thread(target=jobs.work, args=(queue, process_job, stop_worker), kwargs={"on_done": finished}, daemon=True, name="jobs").start())
        stoppers.append(stop_worker.set)
        if serve_jobs:
            jobs_api.mount(app, queue, registry)

    telemetry.instrument(app, requests_total, request_seconds, in_flight, stage_seconds, PROBES)

    @app.get("/healthz")
    async def healthz() -> Dict[str, str]:
        """Alive. Touches nothing, so it answers even while the model is busy with a long analysis."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Dict[str, Any]:
        """Ready: the models are loaded (the app does not start listening before they are). Says which ones."""
        return {"status": "ready", "models": {k: info.get(k) for k in (*MODEL_KEYS, "sam")}, "busy": bool(busy.value())}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(registry.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    if (STATIC / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")  # hashed file names: the build changes them

    @app.get("/", response_class=HTMLResponse)
    def index() -> Any:
        page = STATIC / "index.html"
        if not page.is_file():
            return HTMLResponse(NOT_BUILT, status_code=503)
        return HTMLResponse(page.read_text(), headers={"Cache-Control": "no-cache"})  # it names the current assets

    @app.get("/api/info")
    def get_info() -> Dict[str, Any]:
        return {**info, "samples": sample_count, "device": segmenter.device, "compare": classifier is not None, "structural_view": structural is not None and classifier is not None, "pairs": pair_count,
                "feedback": str(feedback.root) if feedback is not None else None,
                "monitor": str(monitor.root) if monitor is not None else None}

    @app.post("/api/analyze")
    async def analyze(request: Request) -> Dict[str, Any]:
        if int(request.headers.get("content-length") or 0) > MAX_UPLOAD:
            raise HTTPException(413, f"upload is over {MAX_UPLOAD // 2**20} MB")
        data = await request.body()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, f"upload is over {MAX_UPLOAD // 2**20} MB")
        return await run_in_threadpool(analyze_image, data)

    @app.post("/api/samples/{index}/analyze")
    def analyze_sample(index: int) -> Dict[str, Any]:
        if samples is None or not 0 <= index < sample_count:
            raise HTTPException(404, "no such sample")
        buffer = io.BytesIO()
        samples(index).convert("RGB").save(buffer, "PNG")
        return analyze_image(buffer.getvalue(), source="sample")

    @app.get("/api/samples/{index}.png")
    def sample_image(index: int) -> Response:
        if samples is None or not 0 <= index < sample_count:
            raise HTTPException(404, "no such sample")
        buffer = io.BytesIO()
        samples(index).convert("RGB").save(buffer, "PNG")
        return Response(buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/analyze/{key}/mask.png")
    def mask(key: str, threshold: float = 0.5, style: str = "overlay") -> Response:
        if key not in analyses:
            raise HTTPException(404, "that image is no longer held; upload it again")
        if style not in ("overlay", "binary"):
            raise HTTPException(400, "style is `overlay` or `binary`")
        threshold = min(max(threshold, FLOOR), 1.0)
        cache_key = (key, round(threshold, 3), style)
        if cache_key not in masks:
            count = None  # only known when people have edited this image (the detector's own count is on the client)
            with exclusive():
                if key in edits and not edits[key].empty:
                    items = shown(key, threshold)
                    found, count = building_union(analyses[key].image.size, items), len(items)
                else:
                    found = segmenter.mask(analyses[key], threshold)
            masks[cache_key] = (mask_png(found, style), float(found.mean()), count)
        png, coverage, count = masks[cache_key]
        headers = {"Cache-Control": "no-store", "X-Coverage": f"{coverage:.4f}"}
        if count is not None:
            headers["X-Count"] = str(count)
        return Response(png, media_type="image/png", headers=headers)

    class Point(BaseModel):
        x: float
        y: float
        threshold: float = 0.5

    class Drawn(BaseModel):
        box: List[float]
        threshold: float = 0.5

    class Threshold(BaseModel):
        threshold: float = 0.5

    def held_image(key: str) -> Any:
        if key not in analyses:
            raise HTTPException(404, "that image is no longer held; upload it again")
        return analyses[key]

    @app.post("/api/analyze/{key}/reject")
    def reject(key: str, request: Point) -> Dict[str, Any]:
        """Remove the building under a click (a false positive)."""
        held_image(key)
        threshold = min(max(request.threshold, FLOOR), 1.0)
        mine = edits.setdefault(key, feedbacks.Edits())
        with exclusive():
            item = mine.hit(instances(analyses[key], threshold), int(request.x), int(request.y))
            if item is None:
                return {"hit": False, **edit_state(key, threshold)}
            dropped = mine.reject(item)
        changed(key)
        if feedback is not None:
            image = feedback.save_image(analyses[key].image)
            if dropped is not None:  # a building the person drew in: taking it back, not a model mistake
                append_event("undo", image=image, of=dropped, model=model_info())
            else:
                append_event("reject", image=image, box=list(item.box), score=item.score, threshold=threshold, model=model_info())
        return {"hit": True, "box": list(item.box), **edit_state(key, threshold)}

    @app.post("/api/analyze/{key}/add")
    def add(key: str, request: Drawn) -> Dict[str, Any]:
        """Draw in a building the finder missed: SAM masks the box the person drew."""
        held_image(key)
        if len(request.box) != 4:
            raise HTTPException(400, "box is [x0, y0, x1, y1]")
        threshold = min(max(request.threshold, FLOOR), 1.0)
        with exclusive():
            item = segmenter.instance_from_box(analyses[key], tuple(request.box))
        if item is None:
            raise HTTPException(400, "SAM found nothing inside that box; draw it a little larger, around the whole roof")
        event = uuid.uuid4().hex
        edits.setdefault(key, feedbacks.Edits()).add(event, item)
        changed(key)
        if feedback is not None:
            image = feedback.save_image(analyses[key].image)
            feedback.save_mask("added", event, item.mask)
            append_event("add", event, image=image, box=[round(v, 1) for v in request.box], result=list(item.box), area=item.area, x0=item.x0, y0=item.y0, threshold=threshold, model=model_info())
        return {"box": list(item.box), **edit_state(key, threshold)}

    @app.post("/api/analyze/{key}/undo")
    def undo(key: str, request: Threshold) -> Dict[str, Any]:
        held_image(key)
        threshold = min(max(request.threshold, FLOOR), 1.0)
        undone = edits.get(key, feedbacks.Edits()).undo()
        if undone is not None:
            changed(key)
            if feedback is not None:
                append_event("undo", image=feedback.save_image(analyses[key].image), of=undone[0], model=model_info())
        return {"undone": undone is not None, **edit_state(key, threshold)}

    @app.post("/api/analyze/{key}/review")
    def review(key: str, request: Threshold) -> Dict[str, Any]:
        """Say that what is on screen is right: the one signal that counts the untouched buildings as correct."""
        if feedback is None:
            raise HTTPException(404, "this server was started without feedback (--no-feedback)")
        held_image(key)
        threshold = min(max(request.threshold, FLOOR), 1.0)
        mine = edits.setdefault(key, feedbacks.Edits())
        with exclusive():
            offered = instances(analyses[key], threshold)
            final = mine.apply(offered)
            union = building_union(analyses[key].image.size, final)
        verdicts = [
            {"box": list(i.box), "score": round(i.score, 4), "area": i.area, "verdict": "removed" if i.box in mine.rejected else "kept"}
            for i in offered
        ]
        event = uuid.uuid4().hex
        feedback.save_mask("reviews", event, union)
        append_event(
            "review", event, image=feedback.save_image(analyses[key].image), threshold=threshold, model=model_info(),
            size=list(analyses[key].image.size), buildings=verdicts,
            added=[{"box": list(i.box), "area": i.area} for i in mine.added.values()],
        )  # fmt: skip
        return {"reviewed": True, "images_reviewed": feedback.summary()["images_reviewed"], **edit_state(key, threshold)}

    @app.get("/api/feedback/summary")
    def feedback_summary() -> Dict[str, Any]:
        if feedback is None:
            raise HTTPException(404, "this server was started without feedback (--no-feedback)")
        return feedback.summary()

    def pair_image(index: int, side: str) -> Any:
        if pairs is None or side not in ("before", "after") or not 0 <= index < pair_count:
            raise HTTPException(404, "no such sample pair")
        return pairs(index, side).convert("RGB")

    @app.get("/api/pairs/{index}/{side}.png")
    def pair_png(index: int, side: str) -> Response:
        buffer = io.BytesIO()
        pair_image(index, side).save(buffer, "PNG")
        return Response(buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/pairs/{index}/{side}/analyze")
    def analyze_pair(index: int, side: str) -> Dict[str, Any]:
        buffer = io.BytesIO()
        pair_image(index, side).save(buffer, "PNG")
        return analyze_image(buffer.getvalue(), source="sample")

    class CompareRequest(BaseModel):
        before: str
        after: str
        threshold: float = 0.5

    @app.post("/api/compare")
    def compare(request: CompareRequest) -> Dict[str, Any]:
        if classifier is None:
            raise HTTPException(404, "this server was started without a damage classifier (--damage)")
        for key in (request.before, request.after):
            if key not in analyses:
                raise HTTPException(404, "an image is no longer held; upload it again")
        threshold = min(max(request.threshold, FLOOR), 1.0)
        start = time.time()
        try:
            pair = (request.before, request.after)
            with exclusive():
                if pair not in fits and analyses[pair[0]].image.size == analyses[pair[1]].image.size:
                    fits[pair] = align.fit(analyses[pair[0]].image, analyses[pair[1]].image)
                result = assessing.assess(
                    analyses[request.before], analyses[request.after], threshold, classifier, instances,
                    grades.setdefault(pair, assessing.Corrections()), structural, fits.get(pair),
                )  # fmt: skip
        except ValueError as error:
            raise HTTPException(400, str(error))
        key = uuid.uuid4().hex
        assessments[key] = result
        pair_of[key] = pair
        while len(assessments) > KEEP_IMAGES:
            pair_of.pop(assessments.popitem(last=False)[0], None)
        return {"id": key, "seconds": round(time.time() - start, 2), "threshold": threshold, **grade_state(result),
                "added": [[int(v) for v in result.after[j].box] for j in result.comparison.added]}  # fmt: skip

    def held(key: str) -> Any:
        if key not in assessments:
            raise HTTPException(404, "that comparison is no longer held; run it again")
        return assessments[key]

    def grade_state(result: Any) -> Dict[str, Any]:
        return {**result.counts(), "corrected": result.corrected, "can_undo": bool(result.corrections.history), "buildings": result.buildings()}

    class Grade(BaseModel):
        x: float
        y: float
        level: int

    @app.post("/api/compare/{key}/relabel")
    def relabel(key: str, request: Grade) -> Dict[str, Any]:
        """Set the damage grade of the building under a click (the classifier was wrong, or right and you're saying so)."""
        result = held(key)
        if request.level not in range(len(damage.LEVELS)):
            raise HTTPException(400, f"level is 0-{len(damage.LEVELS) - 1}")
        index = result.hit(int(request.x), int(request.y))
        if index is None:
            return {"hit": False, **grade_state(result)}
        item = result.before[index]
        predicted = int(result.predicted[index])
        result.corrections.set(item.box, request.level)
        if feedback is not None:
            before, _ = pair_of[key]
            append_event(
                "relabel", before=feedback.save_image(analyses[before].image), after=feedback.save_image(result.after_image),
                box=list(item.box), predicted=predicted, level=request.level, probabilities=[round(float(p), 4) for p in result.proba[index]],
                model=model_info(),
            )  # fmt: skip
        return {"hit": True, "box": list(item.box), "predicted": predicted, "level": request.level, **grade_state(result)}

    @app.post("/api/compare/{key}/undo")
    def undo_grade(key: str) -> Dict[str, Any]:
        result = held(key)
        box = result.corrections.undo()
        if box is not None and feedback is not None:
            before, _ = pair_of[key]
            append_event(
                "undo", before=feedbacks.image_id(analyses[before].image), after=feedbacks.image_id(result.after_image),
                box=list(box), model=model_info(),
            )  # fmt: skip
        return {"undone": box is not None, **grade_state(result)}

    @app.post("/api/compare/{key}/review")
    def review_grades(key: str) -> Dict[str, Any]:
        """Say the grades on screen are right: the one signal that counts the untouched buildings as agreed with."""
        if feedback is None:
            raise HTTPException(404, "this server was started without feedback (--no-feedback)")
        result = held(key)
        before, _ = pair_of[key]
        levels = [int(v) for v in result.levels]
        event = uuid.uuid4().hex
        feedback.save_labels("damage-labels", event, damage_feedback.label_mask(result.shape, list(zip(result.before, levels))))
        append_event(
            "damage_review", event, before=feedback.save_image(analyses[before].image), after=feedback.save_image(result.after_image),
            threshold=result.threshold, model=model_info(), size=[result.shape[1], result.shape[0]],
            buildings=[
                {"box": [int(v) for v in item.box], "area": item.area, "predicted": int(guess), "final": level,
                 "confidence": round(float(probs.max()), 4), "probabilities": [round(float(p), 4) for p in probs]}
                for item, guess, level, probs in zip(result.before, result.predicted, levels, result.proba)
            ],
        )  # fmt: skip
        return {"reviewed": True, "pairs_reviewed": len(feedback.damage_reviews()), **grade_state(result)}

    @app.get("/api/compare/{key}/overlay.png")
    def compare_overlay(key: str, view: str = "overall", minimum: int = 0) -> Response:
        """`view=structural` colours by the roofs-and-walls classifier; `minimum=1` paints only buildings graded damaged or worse."""
        result = held(key)
        if view not in assessing.VIEWS:
            raise HTTPException(400, f"view is one of {assessing.VIEWS}")
        if view == "structural" and result.structural is None:
            raise HTTPException(404, "this server was started without a structural classifier (--structural)")
        if minimum not in range(len(damage.LEVELS)):
            raise HTTPException(400, f"minimum is 0-{len(damage.LEVELS) - 1}")
        return Response(to_png(result.overlay(view, minimum), "RGBA"), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/compare/{key}/after.png")
    def compare_after(key: str) -> Response:
        """The after image as it was graded: moved onto the before image if the two were apart."""
        return Response(to_png(np.asarray(held(key).after_image.convert("RGB")), "RGB"), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/compare/{key}/buildings.geojson")
    def compare_geojson(key: str) -> Response:
        return Response(
            json.dumps(held(key).geojson()), media_type="application/geo+json",
            headers={"Content-Disposition": 'attachment; filename="building-damage.geojson"'},
        )  # fmt: skip

    @app.get("/api/analyze/{key}/buildings.geojson")
    def buildings(key: str, threshold: float = 0.5) -> Response:
        if key not in analyses:
            raise HTTPException(404, "that image is no longer held; upload it again")
        threshold = min(max(threshold, FLOOR), 1.0)
        with exclusive():
            found = shown(key, threshold)
        body = json.dumps(vector.to_geojson(found, analyses[key].georef))
        return Response(body, media_type="application/geo+json", headers={"Content-Disposition": 'attachment; filename="buildings.geojson"'})

    return app


def split_spec(spec: str) -> tuple:
    """'name' -> (name, 'production'); 'name:3' -> (name, 3); 'name:staging' -> (name, 'staging')."""
    name, _, ref = spec.partition(":")
    if not name:
        raise SystemExit(f"'{spec}' names no model")
    return name, (int(ref) if ref.isdigit() else ref) if ref else "production"


def registered(spec: str, artifact: str) -> tuple:
    """(the named weights artifact, run metadata, version number) of a registry model: its production version, or the
    one pinned as `name:3` / `name:stage`."""
    from zenml.client import Client

    name, ref = split_spec(spec)
    try:
        version = Client().get_model_version(name, ref)
    except KeyError:
        if ref == "production":
            raise SystemExit(f"'{name}' has no production version. Train it first (`make train-detector-local`, `make train-local`).")
        raise SystemExit(f"'{name}' has no version {ref!r}. `python -m sam_plat.registry list {name}` shows what exists.")
    found = version.get_artifact(artifact)
    if found is None:
        raise SystemExit(f"version {version.number} of '{name}' has no '{artifact}' artifact")
    return found.load(), version.run_metadata, version.number


def served_label(spec: str, number: int) -> str:
    """'name v3', or 'name v3 (pinned)' when the version was asked for rather than whatever is production."""
    name, ref = split_spec(spec)
    return f"{name} v{number}" + ("" if ref == "production" else " (pinned)")


def sample_reader(path: str, split: str, count: int, class_id: int = 255) -> tuple:
    """A function returning sample `i`, and how many there are (0 if no data).

    Samples are the first `count` tiles of the shuffled split that have a building in them.
    """
    from datasets import load_dataset

    from sam_plat.data.prompts import binarize_mask

    try:
        data = load_dataset(path, split=split).shuffle(seed=0)
    except (FileNotFoundError, ValueError):
        return None, 0
    chosen = []
    for index, row in enumerate(data):
        if binarize_mask(row["mask"], class_id).any():
            chosen.append(index)
            if len(chosen) == count:
                break
    return (lambda i: data[chosen[i]]["image"]), len(chosen)


def pair_reader(path: str, split: str, count: int) -> tuple:
    """A function returning the before or after image of pair `i`, and how many there are (0 if no data).

    Pairs are the first `count` of the shuffled split with a good number of buildings, some of them damaged.
    """
    from datasets import load_dataset

    from sam_plat import damage

    try:
        data = load_dataset(path, split=split).shuffle(seed=0)
    except (FileNotFoundError, ValueError):
        return None, 0
    chosen = []
    for index, row in enumerate(data):
        levels = [level for _, level in damage.labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"]))]
        if len(levels) >= 15 and sum(level >= 1 for level in levels) >= 3:
            chosen.append(index)
            if len(chosen) == count:
                break
    column = {"before": "t1_image", "after": "t2_image"}
    return (lambda i, side: data[chosen[i]][column[side]]), len(chosen)


def serve_in_background(app: Any, host: str = "127.0.0.1", port: int = 0) -> tuple:
    """Run `app` on a thread and return (its base URL, a function that stops it). Port 0 picks a free one.

    For demos and tests that want a real socket (a load test, a client in another process) instead of an in-process client.
    """
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started:
        if not thread.is_alive() or time.time() > deadline:
            raise RuntimeError("the server did not start")
        time.sleep(0.02)

    def stop() -> None:
        server.should_exit = True
        thread.join(timeout=30)

    return f"http://{host}:{server.servers[0].sockets[0].getsockname()[1]}", stop


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", required=True, help="registry name of the building detector")
    parser.add_argument("--decoder", help="registry name of the fine-tuned SAM decoder (default: SAM as released)")
    parser.add_argument("--sam", default="facebook/sam-vit-base", help="SAM checkpoint when there is no decoder")
    parser.add_argument("--samples", default=".local/datasets/whu", help="dataset dir with tiles to try (optional)")
    parser.add_argument("--samples-split", default="test")
    parser.add_argument("--sample-count", type=int, default=12)
    parser.add_argument("--damage", help="registry name of a damage classifier: adds the before/after mode")
    parser.add_argument("--structural", help="registry name of a building-only damage classifier (needs --damage): adds a roofs-and-walls view")
    parser.add_argument("--pairs", default=".local/datasets/xbd-pairs", help="dataset dir with before/after pairs to try (optional)")
    parser.add_argument("--pairs-split", default="test")
    parser.add_argument("--pair-count", type=int, default=8)
    parser.add_argument("--feedback", default=".local/feedback", help="folder where corrections are kept (images you correct are copied here)")
    parser.add_argument("--no-feedback", action="store_true", help="don't write anything to disk when a building is added, removed or reviewed")
    parser.add_argument("--monitor", default=".local/monitor", help="folder for the per-image numbers behind drift monitoring (never the images)")
    parser.add_argument("--no-monitor", action="store_true", help="don't log anything about uploaded images")
    parser.add_argument("--queue", default=os.environ.get("SAM_QUEUE_URL"), help="take analysis jobs from this queue, one at a time, beside the browser: redis://host:port/db (the gateway, sam_plat/gateway.py, is where jobs are submitted), or memory:// for a queue inside this process, which also serves the job routes (docs/jobs.md)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encoder-precision", choices=("fp32", "fp16"), default=os.environ.get("SAM_ENCODER_PRECISION", "fp32"), help="fp16 runs SAM's image encoder in half precision on an accelerator: about 1.2x faster and half the memory on an Apple GPU, with masks that differ by under 1 %% (docs/operations.md). Off by default")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 inside a container; the app has no login, never expose it)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-format", choices=("text", "json"), default=os.environ.get("SAM_LOG_FORMAT", "text"), help="text for people, json (one object per line) for a log collector")
    parser.add_argument("--log-level", default=os.environ.get("SAM_LOG_LEVEL", "INFO"), choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args()
    telemetry.configure_logging(args.log_format, args.log_level)

    loading = time.perf_counter()
    detector_weights, detector_meta, detector_version = registered(args.detector, "detector_weights")
    decoder_weights, sam_name, decoder_label = None, args.sam, "SAM as released"
    if args.decoder:
        decoder_weights, decoder_meta, number = registered(args.decoder, "decoder_weights")
        sam_name = decoder_meta.get("base_model", sam_name)
        decoder_label = served_label(args.decoder, number)
    telemetry.event(logging.INFO, "loading models", detector=served_label(args.detector, detector_version), decoder=decoder_label)
    segmenter = Segmenter.from_weights(detector_weights, sam_name, decoder_weights, args.device, args.encoder_precision)
    samples, count = sample_reader(args.samples, args.samples_split, args.sample_count)
    classifier = pairs = None
    pair_count = 0
    damage_label = structural = structural_label = None
    if args.structural and not args.damage:
        parser.error("--structural needs --damage: it is a second view of the before/after comparison")
    if args.damage:
        from sam_plat import damage

        classifier_weights, _, number = registered(args.damage, "classifier_weights")
        classifier = damage.load_classifier(classifier_weights).to(segmenter.device)
        damage_label = served_label(args.damage, number)
        if args.structural:
            structural_weights, _, number = registered(args.structural, "classifier_weights")
            structural = damage.load_classifier(structural_weights).to(segmenter.device)
            if structural.crop.focus != "building":
                parser.error(f"{args.structural} reads whole crops (focus {structural.crop.focus!r}); a roofs-and-walls classifier is trained with focus 'building'")
            structural_label = served_label(args.structural, number)
        pairs, pair_count = pair_reader(args.pairs, args.pairs_split, args.pair_count)
    info = {
        "damage": damage_label,
        "structural": structural_label,
        "detector": served_label(args.detector, detector_version),
        "decoder": decoder_label,
        "sam": sam_name + (" (fp16 encoder)" if args.encoder_precision == "fp16" else ""),
        "threshold": confidence(detector_meta, 0.5),
        "detector_f1": detector_meta.get("candidate_f1"),
    }
    store = None if args.no_feedback else feedbacks.Store(args.feedback)
    log = None if args.no_monitor else monitoring.Log(args.monitor)
    telemetry.event(
        logging.INFO, "ready", seconds=round(time.perf_counter() - loading, 1), device=segmenter.device, host=args.host, port=args.port,
        models={k: info.get(k) for k in (*MODEL_KEYS, "sam")}, feedback=None if store is None else str(store.root), monitor=None if log is None else str(log.root),
    )  # fmt: skip
    queue = jobs.connect(args.queue) if args.queue else None
    app = create_app(segmenter, info, samples, count, classifier, pairs, pair_count, store, log, structural, queue, serve_jobs=bool(args.queue) and args.queue.startswith("memory:"))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
