"""Compare SAM with a vision LLM (served by Ollama) at finding and outlining buildings.

Stage 1 asks the LLM for every building in each tile and caches the answers:

    uv run python experiments/llm_compare.py ask --split validation --tiles 5 --out .local/llm/pilot.jsonl

Stage 1 can instead use a zero-shot detector (`detect`, OWLv2) in place of the LLM.
Stage 2 scores everything on the same tiles:

    uv run python experiments/llm_compare.py score --split test --llm .local/llm/test-gemma4.jsonl \
        --decoder sam-buildings-whu

Every system is scored the same way, so they can be put side by side: the union of all the
buildings it predicts, against the union of all buildings in the ground truth, as Dice and
IoU on the 512x512 tile. The systems are

  * the LLM alone: its boxes filled in (or its polygons, with `--mode polygons`);
  * the LLM's boxes handed to SAM as prompts, untrained and with a fine-tuned decoder;
  * ground-truth boxes handed to SAM (an upper bound on mask quality: it is told where
    every building is, which the LLM has to work out for itself).

The LLM's boxes are also scored as a detector (precision and recall at IoU 0.5 against the
ground-truth buildings). Like score_test.py, run `score` once on the test split, after the
prompt and coordinate convention were settled on the validation split.
"""

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sam_plat.data.prompts import binarize_mask, find_regions
from sam_plat.detection import box_iou, detection
from sam_plat.segment import sam_union

OLLAMA = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")

ASK = "This is an aerial photo, {w} pixels wide and {h} pixels tall. Find every building roof in it. "
FRAME = {
    "pixels": ("[x_min, y_min, x_max, y_max]", "[x, y]", "in pixels, with (0, 0) at the top left corner"),
    "yx1000": ("[y_min, x_min, y_max, x_max]", "[y, x]", "normalized to a 0 to 1000 scale (0 is the top or left edge, 1000 the bottom or right edge)"),
}


def prompt(mode: str, convention: str, size: Tuple[int, int]) -> str:
    box, point, units = FRAME[convention]
    what = f"its bounding box as {box}" if mode == "boxes" else f"the outline of the roof as a polygon: a list of {point} corner points"
    return ASK.format(w=size[0], h=size[1]) + f"For each one give {what}, {units}. Return only JSON."


_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
SCHEMAS = {
    "boxes": {
        "type": "object",
        "properties": {"buildings": {"type": "array", "items": {"type": "object", "properties": {
            "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}}, "required": ["box"]}}},
        "required": ["buildings"],
    },
    "polygons": {
        "type": "object",
        "properties": {"buildings": {"type": "array", "items": {"type": "object", "properties": {
            "polygon": {"type": "array", "items": _POINT, "minItems": 3}}, "required": ["polygon"]}}},
        "required": ["buildings"],
    },
}  # fmt: skip


def ask_llm(image: Any, model: str, mode: str, convention: str, timeout: float = 600) -> Dict[str, Any]:
    """One chat request with the image; returns the parsed answer and how long it took."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    width, height = image.size
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": SCHEMAS[mode],
        "options": {"temperature": 0, "num_predict": 3000},
        "keep_alive": "30m",
        "messages": [{
            "role": "user",
            "content": prompt(mode, convention, (width, height)),
            "images": [base64.b64encode(buffer.getvalue()).decode()],
        }],
    }  # fmt: skip
    request = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    text = reply["message"]["content"]
    try:
        buildings = json.loads(text)["buildings"]
    except (ValueError, KeyError, TypeError):
        buildings = None  # truncated or malformed: counts as finding nothing, and is reported
    return {"buildings": buildings, "seconds": round(time.time() - start, 1), "raw": text if buildings is None else None}


def select_tiles(args: argparse.Namespace) -> List[Tuple[int, Any, Any]]:
    """The same tiles score_test.py uses: the shuffled split (seed 0), minus tiles with no buildings."""
    from datasets import load_dataset

    tiles = []
    for index, row in enumerate(load_dataset(args.dataset, split=args.split).shuffle(seed=0)):
        _, boxes = find_regions(binarize_mask(row["mask"], args.class_id), args.min_region_fraction, 255)
        if len(boxes):
            tiles.append((index, row["image"], row["mask"]))
            if len(tiles) == args.tiles:
                break
    return tiles


def ask(args: argparse.Namespace) -> None:
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(line)["tile"] for line in open(args.out)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tiles = select_tiles(args)
    with open(args.out, "a") as out:
        for n, (index, image, _) in enumerate(tiles, 1):
            if index in done:
                continue
            answer = ask_llm(image, args.llm_model, args.mode, args.convention)
            out.write(json.dumps({"tile": index, "mode": args.mode, "convention": args.convention, "model": args.llm_model, **answer}) + "\n")
            out.flush()
            found = "unreadable" if answer["buildings"] is None else len(answer["buildings"])
            print(f"tile {n}/{len(tiles)}: {found} buildings, {answer['seconds']}s", flush=True)


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Indices of the boxes kept: highest score first, dropping any that overlap a kept box at IoU > threshold."""
    keep: List[int] = []
    for i in np.argsort(-scores):
        if not keep or box_iou(boxes[i : i + 1], boxes[keep]).max() <= threshold:
            keep.append(int(i))
    return np.asarray(keep, dtype=int)


def detect(args: argparse.Namespace) -> None:
    """Zero-shot detector (OWLv2) instead of an LLM: writes answers in the same format as `ask`."""
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    from sam_plat import modeling

    device = modeling.pick_device(args.device)
    processor = Owlv2Processor.from_pretrained(args.detector)
    model = Owlv2ForObjectDetection.from_pretrained(args.detector).to(device).eval()
    queries = [[q.strip() for q in args.query.split(",")]]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(line)["tile"] for line in open(args.out)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tiles = select_tiles(args)
    with open(args.out, "a") as out:
        for n, (index, image, _) in enumerate(tiles, 1):
            if index in done:
                continue
            start = time.time()
            inputs = processor(text=queries, images=image.convert("RGB"), return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            side = max(image.size)  # OWLv2 pads to a square, and answers in that frame
            found = processor.post_process_grounded_object_detection(outputs, threshold=args.detect_floor, target_sizes=torch.tensor([[side, side]]).to(device))[0]
            boxes, scores = found["boxes"].cpu().numpy(), found["scores"].cpu().numpy()
            keep = non_max_suppression(boxes, scores) if len(boxes) else np.zeros(0, dtype=int)
            buildings = [{"box": [round(float(v), 1) for v in boxes[i]], "score": round(float(scores[i]), 4)} for i in keep]
            row = {"tile": index, "mode": "boxes", "convention": "pixels", "model": args.detector, "query": args.query,
                   "buildings": buildings, "seconds": round(time.time() - start, 1), "raw": None}  # fmt: skip
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"tile {n}/{len(tiles)}: {len(buildings)} boxes, {row['seconds']}s", flush=True)


# ---- scoring -----------------------------------------------------------------------------


def _shapes(buildings: Optional[list], mode: str, convention: str, size: Tuple[int, int]) -> List[np.ndarray]:
    """Each answer as an array of (x, y) points in pixels: two corners for a box, the corners of a polygon.

    Malformed entries are dropped. Coordinates are in the order and units the prompt asked for.
    """
    width, height = size
    shapes = []
    for item in buildings or []:
        try:
            values = np.asarray(item["box"] if mode == "boxes" else item["polygon"], dtype=float)
            points = values.reshape(-1, 2) if mode == "polygons" else values.reshape(2, 2)
        except (KeyError, TypeError, ValueError):
            continue
        if convention == "yx1000":
            points = points[:, ::-1] * [width / 1000, height / 1000]
        shapes.append(np.clip(points, 0, [width, height]))
    return shapes


def llm_boxes(buildings: Optional[list], mode: str, convention: str, size: Tuple[int, int]) -> np.ndarray:
    """(N, 4) x_min, y_min, x_max, y_max in pixels, clipped to the tile; degenerate boxes are dropped."""
    boxes = [[*p.min(0), *p.max(0)] for p in _shapes(buildings, mode, convention, size) if len(p)]
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return boxes[(boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)]


def llm_mask(buildings: Optional[list], mode: str, convention: str, size: Tuple[int, int]) -> np.ndarray:
    """The LLM's own mask: its boxes filled in, or its polygons drawn, on a (height, width) grid."""
    from PIL import Image, ImageDraw

    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for points in _shapes(buildings, mode, convention, size):
        if mode == "boxes":
            draw.rectangle([*points.min(0), *points.max(0)], fill=1)
        elif len(points) >= 3:
            draw.polygon([tuple(p) for p in points], fill=1)
    return np.asarray(canvas, dtype=bool)


def dice_iou(predicted: np.ndarray, truth: np.ndarray) -> Tuple[float, float]:
    overlap = float((predicted & truth).sum())
    union = float((predicted | truth).sum())
    total = float(predicted.sum() + truth.sum())
    return (2 * overlap / total if total else 1.0), (overlap / union if union else 1.0)


def interval(values: np.ndarray, rounds: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95% bootstrap interval of the mean, resampling tiles."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (rounds, len(values)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score(args: argparse.Namespace) -> None:
    import torch
    from transformers import SamProcessor
    from zenml.client import Client

    from sam_plat import modeling

    cached = {}
    for line in open(args.llm):
        row = json.loads(line)
        if row["buildings"] is not None:
            row["buildings"] = [b for b in row["buildings"] if b.get("score", 1.0) >= args.min_score]
        cached[row["tile"]] = row
    first = next(iter(cached.values()))
    mode, convention = first["mode"], first["convention"]
    tiles = [t for t in select_tiles(args) if t[0] in cached]
    who = "LLM" if "score" not in (next((b for r in cached.values() for b in r["buildings"] or []), {})) else "detector"
    print(f"{len(tiles)} {args.split} tiles; {first['model']} answers: {mode}, {convention} coordinates, min score {args.min_score}")

    device = modeling.pick_device(args.device)
    processor = SamProcessor.from_pretrained(args.model)
    sam = {"untrained SAM": modeling.load_sam(args.model).to(device)}
    for name in args.decoder:
        version = Client().get_model_version(name, "production")
        weights = version.get_artifact("decoder_weights").load()
        sam[f"{name} v{version.number}"] = modeling.load_sam(args.model, weights).to(device)
    encoder = next(iter(sam.values()))  # the encoder is frozen and identical in all of them

    rows: Dict[str, List[Tuple[float, float]]] = {}
    hits = guessed = truth_total = unreadable = 0
    seconds = []
    for index, image, label_map in tiles:
        answer = cached[index]
        unreadable += answer["buildings"] is None
        seconds.append(answer["seconds"])
        truth = binarize_mask(label_map, args.class_id)
        truth = np.asarray(truth, dtype=bool)
        _, truth_boxes = find_regions(truth, args.min_region_fraction, 255)
        boxes = llm_boxes(answer["buildings"], mode, convention, image.size)
        h, w, n = detection(boxes, np.asarray(truth_boxes, dtype=np.float32))
        hits, guessed, truth_total = hits + h, guessed + w, truth_total + n

        pixel_values = processor(image.convert("RGB"), return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            embedding = encoder.get_image_embeddings(pixel_values)
        systems = {f"{who} alone ({mode})": llm_mask(answer["buildings"], mode, convention, image.size)}
        for name, model in sam.items():
            systems[f"{who} boxes -> {name}"] = sam_union(model, processor, image, embedding, boxes, device)
        for name, model in sam.items():
            systems[f"true boxes -> {name}"] = sam_union(model, processor, image, embedding, np.asarray(truth_boxes, dtype=np.float32), device)
        for name, mask in systems.items():
            rows.setdefault(name, []).append(dice_iou(mask, truth))
        print(f"  tile {index}: " + "  ".join(f"{v[-1][0]:.2f}" for v in rows.values()), flush=True)

    precision, recall = hits / max(guessed, 1), hits / max(truth_total, 1)
    print(f"\nLLM as a detector (IoU >= 0.5): precision {precision:.3f}, recall {recall:.3f} "
          f"({guessed} boxes for {truth_total} buildings); {unreadable} unreadable answers; "
          f"{np.mean(seconds):.1f}s per tile")  # fmt: skip
    print(f"\nunion Dice / IoU over {len(tiles)} tiles (95% interval of Dice, resampling tiles)")
    for name, values in rows.items():
        dice, iou = np.array(values).T
        low, high = interval(dice)
        print(f"  {name:<44} dice {dice.mean():.4f} ({low:.4f} to {high:.4f})  iou {iou.mean():.4f}")
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["ask", "detect", "score"])
    parser.add_argument("--dataset", default=".local/datasets/whu")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--tiles", type=int, default=100)
    parser.add_argument("--class-id", type=int, default=255)
    parser.add_argument("--min-region-fraction", type=float, default=0.002)
    parser.add_argument("--llm-model", default="gemma4:e4b")
    parser.add_argument("--mode", choices=["boxes", "polygons"], default="boxes")
    parser.add_argument("--convention", choices=["pixels", "yx1000"], default="pixels", help="ask: the coordinates the LLM is asked for")
    parser.add_argument("--out", default=".local/llm/answers.jsonl", help="ask: where the answers are cached (resumes if present)")
    parser.add_argument("--llm", help="score: the cached answers to score (from `ask` or `detect`)")
    parser.add_argument("--min-score", type=float, default=0.0, help="score: drop detector boxes below this confidence")
    parser.add_argument("--detector", default="google/owlv2-base-patch16-ensemble", help="detect: zero-shot detector")
    parser.add_argument("--query", default="building", help="detect: what to look for (comma-separated for several)")
    parser.add_argument("--detect-floor", type=float, default=0.05, help="detect: lowest confidence kept in the answers file")
    parser.add_argument("--decoder", action="append", default=[], help="score: registry model whose production version is scored")
    parser.add_argument("--model", default="facebook/sam-vit-base")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    {"ask": ask, "detect": detect, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
