"""A local web app: drop in an aerial image, see its buildings outlined.

    uv run python -m sam_plat.web --detector building-detector-whu --decoder sam-buildings-whu
    uv run python -m sam_plat.web --detector building-detector-xbd --decoder sam-buildings-whu \
        --damage building-damage-xbd-context-e4          # adds the before/after mode

Loads the `production` version of each model from the ZenML registry (the stack you last
activated), so a newly promoted model is what the next start serves. Listens on localhost only.
"""

import argparse
import collections
import io
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from sam_plat import assess as assessing
from sam_plat import damage
from sam_plat import damage_feedback
from sam_plat import feedback as feedbacks
from sam_plat import monitoring
from sam_plat import vector
from sam_plat.segment import FLOOR, MAX_SIDE, Instance, Segmenter

PAGE = Path(__file__).with_name("web.html")
MAX_UPLOAD = 40 * 1024 * 1024
KEEP_IMAGES = 4  # analyses held in memory (each keeps one SAM embedding per window)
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
) -> Any:
    """`classifier` (a damage classifier) switches on the before/after mode; `pairs(i, "before"|"after")` are sample pairs for it.

    `structural` (a classifier that reads only the building) adds a "roofs and walls" view of each comparison beside the overall grade.

    `feedback` (a sam_plat.feedback.Store) lets people fix the buildings in the one-image mode and
    keeps what they fixed; without it the editing tools still work but nothing is written to disk.
    """
    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import HTMLResponse
    from PIL import Image, UnidentifiedImageError
    from pydantic import BaseModel

    app = FastAPI(title="Building finder", docs_url=None, redoc_url=None)
    lock = threading.RLock()  # one model, one accelerator: requests take turns
    analyses: "collections.OrderedDict[str, Any]" = collections.OrderedDict()
    masks: Dict[tuple, tuple] = {}  # (image, threshold, style) -> (PNG, share of pixels that are building)

    found: Dict[tuple, Any] = {}  # (image, threshold) -> building masks, for the before/after mode
    assessments: "collections.OrderedDict[str, Any]" = collections.OrderedDict()
    edits: Dict[str, feedbacks.Edits] = {}  # image -> what a person changed on it
    pair_of: Dict[str, tuple] = {}  # assessment -> (before image, after image)
    grades: Dict[tuple, assessing.Corrections] = {}  # (before image, after image) -> grades set by hand, kept across thresholds

    def remember(key: str, analysis: Any) -> None:
        analyses[key] = analysis
        while len(analyses) > KEEP_IMAGES:
            old, _ = analyses.popitem(last=False)
            edits.pop(old, None)
            for stale in [k for k in grades if old in k]:
                del grades[stale]
            for cache in (masks, found):
                for stale in [k for k in cache if k[0] == old]:
                    del cache[stale]

    def shown(key: str, threshold: float) -> Any:
        """The buildings on screen: the model's at this confidence, minus removed, plus drawn in."""
        with lock:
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
            print(f"monitoring: not logged ({error})")

    def analyze_image(data: bytes, source: str = "upload") -> Dict[str, Any]:
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(400, f"not an image I can read: {error}")
        if max(image.size) > MAX_SIDE:
            raise HTTPException(413, f"image is {image.size[0]}x{image.size[1]}; the longest side is limited to {MAX_SIDE}px")
        georef = vector.georeference(image)
        start = time.time()
        with lock:
            analysis = segmenter.analyze(image)
        analysis.georef = georef
        record(analysis, source)
        key = uuid.uuid4().hex
        remember(key, analysis)
        width, height = analysis.image.size
        return {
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

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE.read_text()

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
            with lock:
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
        with lock:
            item = mine.hit(instances(analyses[key], threshold), int(request.x), int(request.y))
            if item is None:
                return {"hit": False, **edit_state(key, threshold)}
            dropped = mine.reject(item)
        changed(key)
        if feedback is not None:
            image = feedback.save_image(analyses[key].image)
            if dropped is not None:  # a building the person drew in: taking it back, not a model mistake
                feedback.append("undo", image=image, of=dropped, model=model_info())
            else:
                feedback.append("reject", image=image, box=list(item.box), score=item.score, threshold=threshold, model=model_info())
        return {"hit": True, "box": list(item.box), **edit_state(key, threshold)}

    @app.post("/api/analyze/{key}/add")
    def add(key: str, request: Drawn) -> Dict[str, Any]:
        """Draw in a building the finder missed: SAM masks the box the person drew."""
        held_image(key)
        if len(request.box) != 4:
            raise HTTPException(400, "box is [x0, y0, x1, y1]")
        threshold = min(max(request.threshold, FLOOR), 1.0)
        with lock:
            item = segmenter.instance_from_box(analyses[key], tuple(request.box))
        if item is None:
            raise HTTPException(400, "SAM found nothing inside that box; draw it a little larger, around the whole roof")
        event = uuid.uuid4().hex
        edits.setdefault(key, feedbacks.Edits()).add(event, item)
        changed(key)
        if feedback is not None:
            image = feedback.save_image(analyses[key].image)
            feedback.save_mask("added", event, item.mask)
            feedback.append("add", event, image=image, box=[round(v, 1) for v in request.box], result=list(item.box), area=item.area, x0=item.x0, y0=item.y0, threshold=threshold, model=model_info())
        return {"box": list(item.box), **edit_state(key, threshold)}

    @app.post("/api/analyze/{key}/undo")
    def undo(key: str, request: Threshold) -> Dict[str, Any]:
        held_image(key)
        threshold = min(max(request.threshold, FLOOR), 1.0)
        undone = edits.get(key, feedbacks.Edits()).undo()
        if undone is not None:
            changed(key)
            if feedback is not None:
                feedback.append("undo", image=feedback.save_image(analyses[key].image), of=undone[0], model=model_info())
        return {"undone": undone is not None, **edit_state(key, threshold)}

    @app.post("/api/analyze/{key}/review")
    def review(key: str, request: Threshold) -> Dict[str, Any]:
        """Say that what is on screen is right: the one signal that counts the untouched buildings as correct."""
        if feedback is None:
            raise HTTPException(404, "this server was started without feedback (--no-feedback)")
        held_image(key)
        threshold = min(max(request.threshold, FLOOR), 1.0)
        mine = edits.setdefault(key, feedbacks.Edits())
        with lock:
            offered = instances(analyses[key], threshold)
            final = mine.apply(offered)
            union = building_union(analyses[key].image.size, final)
        verdicts = [
            {"box": list(i.box), "score": round(i.score, 4), "area": i.area, "verdict": "removed" if i.box in mine.rejected else "kept"}
            for i in offered
        ]
        event = uuid.uuid4().hex
        feedback.save_mask("reviews", event, union)
        feedback.append(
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
            with lock:
                result = assessing.assess(
                    analyses[request.before], analyses[request.after], threshold, classifier, instances,
                    grades.setdefault(pair, assessing.Corrections()), structural,
                )  # fmt: skip
        except ValueError as error:
            raise HTTPException(400, str(error))
        key = uuid.uuid4().hex
        assessments[key] = result
        pair_of[key] = pair
        while len(assessments) > KEEP_IMAGES:
            pair_of.pop(assessments.popitem(last=False)[0], None)
        return {"id": key, "seconds": round(time.time() - start, 2), "threshold": threshold, **grade_state(result), "buildings": result.buildings(),
                "added": [[int(v) for v in result.after[j].box] for j in result.comparison.added]}  # fmt: skip

    def held(key: str) -> Any:
        if key not in assessments:
            raise HTTPException(404, "that comparison is no longer held; run it again")
        return assessments[key]

    def grade_state(result: Any) -> Dict[str, Any]:
        return {**result.counts(), "corrected": result.corrected, "can_undo": bool(result.corrections.history)}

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
            before, after = pair_of[key]
            feedback.append(
                "relabel", before=feedback.save_image(analyses[before].image), after=feedback.save_image(analyses[after].image),
                box=list(item.box), predicted=predicted, level=request.level, probabilities=[round(float(p), 4) for p in result.proba[index]],
                model=model_info(),
            )  # fmt: skip
        return {"hit": True, "box": list(item.box), "predicted": predicted, "level": request.level, **grade_state(result)}

    @app.post("/api/compare/{key}/undo")
    def undo_grade(key: str) -> Dict[str, Any]:
        result = held(key)
        box = result.corrections.undo()
        if box is not None and feedback is not None:
            before, after = pair_of[key]
            feedback.append(
                "undo", before=feedbacks.image_id(analyses[before].image), after=feedbacks.image_id(analyses[after].image),
                box=list(box), model=model_info(),
            )  # fmt: skip
        return {"undone": box is not None, **grade_state(result)}

    @app.post("/api/compare/{key}/review")
    def review_grades(key: str) -> Dict[str, Any]:
        """Say the grades on screen are right: the one signal that counts the untouched buildings as agreed with."""
        if feedback is None:
            raise HTTPException(404, "this server was started without feedback (--no-feedback)")
        result = held(key)
        before, after = pair_of[key]
        levels = [int(v) for v in result.levels]
        event = uuid.uuid4().hex
        feedback.save_labels("damage-labels", event, damage_feedback.label_mask(result.shape, list(zip(result.before, levels))))
        feedback.append(
            "damage_review", event, before=feedback.save_image(analyses[before].image), after=feedback.save_image(analyses[after].image),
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
        with lock:
            found = shown(key, threshold)
        body = json.dumps(vector.to_geojson(found, analyses[key].georef))
        return Response(body, media_type="application/geo+json", headers={"Content-Disposition": 'attachment; filename="buildings.geojson"'})

    return app


def registered(name: str, artifact: str) -> tuple:
    """(the named weights artifact, run metadata, version number) of a registry model's production version."""
    from zenml.client import Client

    try:
        version = Client().get_model_version(name, "production")
    except KeyError:
        raise SystemExit(f"'{name}' has no production version. Train it first (`make train-detector-local`, `make train-local`).")
    found = version.get_artifact(artifact)
    if found is None:
        raise SystemExit(f"version {version.number} of '{name}' has no '{artifact}' artifact")
    return found.load(), version.run_metadata, version.number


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
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 inside a container; the app has no login, never expose it)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    detector_weights, detector_meta, detector_version = registered(args.detector, "detector_weights")
    decoder_weights, sam_name, decoder_label = None, args.sam, "SAM as released"
    if args.decoder:
        decoder_weights, decoder_meta, number = registered(args.decoder, "decoder_weights")
        sam_name = decoder_meta.get("base_model", sam_name)
        decoder_label = f"{args.decoder} v{number}"
    print("loading models...")
    segmenter = Segmenter.from_weights(detector_weights, sam_name, decoder_weights, args.device)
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
        damage_label = f"{args.damage} v{number}"
        if args.structural:
            structural_weights, _, number = registered(args.structural, "classifier_weights")
            structural = damage.load_classifier(structural_weights).to(segmenter.device)
            if structural.crop.focus != "building":
                parser.error(f"{args.structural} reads whole crops (focus {structural.crop.focus!r}); a roofs-and-walls classifier is trained with focus 'building'")
            structural_label = f"{args.structural} v{number}"
        pairs, pair_count = pair_reader(args.pairs, args.pairs_split, args.pair_count)
    info = {
        "damage": damage_label,
        "structural": structural_label,
        "detector": f"{args.detector} v{detector_version}",
        "decoder": decoder_label,
        "sam": sam_name,
        "threshold": detector_meta.get("confidence_threshold"),
        "detector_f1": detector_meta.get("candidate_f1"),
    }
    store = None if args.no_feedback else feedbacks.Store(args.feedback)
    log = None if args.no_monitor else monitoring.Log(args.monitor)
    uvicorn.run(create_app(segmenter, info, samples, count, classifier, pairs, pair_count, store, log, structural), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
