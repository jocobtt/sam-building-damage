"""Corrections people make in the browser app, kept as a log to measure and retrain from.

No ZenML or web imports. Everything stays on this computer, under one folder:

    events.jsonl       one JSON line per action (add, reject, undo, review), oldest first
    images/<id>.png    the image a correction was made on, saved the first time it is corrected
    added/<event>.png  the mask a person asked for with a box (cut to its bounding box)
    reviews/<event>.png  the final building mask of a reviewed image (white = building)

The unit of evidence is a *review*. A person marking an image as reviewed says: the buildings
shown are right apart from what I changed. Only reviewed images say anything about precision and
recall; an image someone merely clicked on says nothing about the buildings they didn't touch,
because people only fix what they notice.
"""

import hashlib
import io
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from sam_plat.segment import Instance, windows

Box = Tuple[int, int, int, int]


def contains(item: Instance, x: int, y: int) -> bool:
    """Whether image pixel (x, y) is inside the building's mask."""
    row, col = y - item.y0, x - item.x0
    return 0 <= row < item.mask.shape[0] and 0 <= col < item.mask.shape[1] and bool(item.mask[row, col])


@dataclass
class Edits:
    """What a person changed on one image: model buildings they removed, buildings they drew in.

    Removals are remembered by the building's box, so they hold when the confidence slider moves
    and the same building comes back. `history` lets undo step back through both kinds.
    """

    rejected: Dict[Box, float] = field(default_factory=dict)  # box -> the detector's score for it
    added: Dict[str, Instance] = field(default_factory=dict)  # event id -> the building drawn in
    history: List[Tuple[str, Any]] = field(default_factory=list)  # ("reject", box) or ("add", event id)

    def apply(self, found: Iterable[Instance]) -> List[Instance]:
        """The model's buildings minus the removed ones, plus the added ones."""
        return [i for i in found if i.box not in self.rejected] + list(self.added.values())

    def hit(self, found: Iterable[Instance], x: int, y: int) -> Optional[Instance]:
        """The building under (x, y): a drawn-in one first, else the smallest model one (so a small
        building inside a big merged mask is still reachable)."""
        for item in reversed(list(self.added.values())):
            if contains(item, x, y):
                return item
        candidates = [i for i in found if i.box not in self.rejected and contains(i, x, y)]
        return min(candidates, key=lambda i: i.area, default=None)

    def reject(self, item: Instance) -> Optional[str]:
        """Remove a building. A drawn-in one is dropped (returns its event id), a model one is remembered."""
        for event, mine in list(self.added.items()):
            if mine is item:
                del self.added[event]
                self.history.append(("unadd", (event, item)))
                return event
        self.rejected[item.box] = item.score
        self.history.append(("reject", item.box))
        return None

    def add(self, event: str, item: Instance) -> None:
        self.added[event] = item
        self.history.append(("add", event))

    def undo(self) -> Optional[Tuple[str, Any]]:
        """Step back the last change; returns what was undone, or None if there is nothing."""
        if not self.history:
            return None
        kind, payload = self.history.pop()
        if kind == "reject":
            del self.rejected[payload]
        elif kind == "add":
            del self.added[payload]
        elif kind == "unadd":
            self.added[payload[0]] = payload[1]
        return kind, payload

    @property
    def empty(self) -> bool:
        return not self.rejected and not self.added


def image_id(image: Any) -> str:
    """A stable id for the pixels (not the file), so the same picture uploaded twice is one image."""
    rgb = image.convert("RGB")
    digest = hashlib.sha256(rgb.tobytes())
    digest.update(f"{rgb.size[0]}x{rgb.size[1]}".encode())
    return digest.hexdigest()[:20]


def png_bytes(array: np.ndarray, mode: str) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(array, mode).save(buffer, "PNG")
    return buffer.getvalue()


class Store:
    """The feedback folder. Appending is thread-safe; nothing is ever rewritten, so a crash loses at most a line."""

    def __init__(self, root: Any):
        self.root = Path(root)
        self.lock = threading.Lock()

    @property
    def log(self) -> Path:
        return self.root / "events.jsonl"

    def save_image(self, image: Any) -> str:
        key = image_id(image)
        path = self.root / "images" / f"{key}.png"
        with self.lock:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                image.convert("RGB").save(path, "PNG")
        return key

    def append(self, kind: str, event_id: Optional[str] = None, **fields: Any) -> str:
        """Write one event and return its id (pass `event_id` when files named after it are saved first)."""
        event = {"id": event_id or uuid.uuid4().hex, "kind": kind, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **fields}
        with self.lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.log.open("a") as out:
                out.write(json.dumps(event) + "\n")
        return event["id"]

    def save_mask(self, folder: str, event: str, mask: np.ndarray) -> None:
        path = self.root / folder / f"{event}.png"
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png_bytes(mask.astype(np.uint8) * 255, "L"))

    def events(self) -> List[Dict[str, Any]]:
        if not self.log.exists():
            return []
        found = []
        for line in self.log.read_text().splitlines():
            try:
                found.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut short by a crash
                continue
        return found

    def save_labels(self, folder: str, event: str, labels: np.ndarray) -> None:
        """A small-integer label image (e.g. damage level + 1 on each building, 0 elsewhere)."""
        path = self.root / folder / f"{event}.png"
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png_bytes(labels.astype(np.uint8), "L"))

    def load_labels(self, folder: str, event: str) -> Optional[np.ndarray]:
        from PIL import Image

        path = self.root / folder / f"{event}.png"
        return np.asarray(Image.open(path).convert("L")) if path.exists() else None

    def load_mask(self, folder: str, event: str) -> Optional[np.ndarray]:
        from PIL import Image

        path = self.root / folder / f"{event}.png"
        return np.asarray(Image.open(path).convert("L")) > 127 if path.exists() else None

    # ---- what the log says ------------------------------------------------------------

    def reviews(self) -> List[Dict[str, Any]]:
        """The latest review of each image (reviewing again replaces the earlier one)."""
        latest: Dict[str, Dict[str, Any]] = {}
        for event in self.events():
            if event["kind"] == "review":
                latest[event["image"]] = event
        return list(latest.values())

    def damage_reviews(self) -> List[Dict[str, Any]]:
        """The latest review of each before/after pair (reviewing again replaces the earlier one)."""
        latest: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for event in self.events():
            if event["kind"] == "damage_review":
                latest[(event["before"], event["after"])] = event
        return list(latest.values())

    def summary(self, thresholds: Optional[Iterable[float]] = None) -> Dict[str, Any]:
        return summarize(self.reviews(), self.events(), thresholds)


def at_threshold(review: Dict[str, Any], t: float) -> Tuple[int, int, int]:
    """(kept, removed, drawn in) among the buildings that a review shows at confidence `t`.

    Drawn-in buildings are counted as missed at every threshold: the model never offered them at
    the review's threshold, and a higher one would not have either.
    """
    shown = [b for b in review["buildings"] if b["score"] >= t]
    kept = sum(b["verdict"] == "kept" for b in shown)
    return kept, len(shown) - kept, len(review["added"])


def summarize(reviews: List[Dict[str, Any]], events: List[Dict[str, Any]], thresholds: Optional[Iterable[float]] = None) -> Dict[str, Any]:
    """Precision and recall of the finder as people judged it, plus what kind of building it gets wrong.

    Only reviewed images count. Thresholds below the one an image was reviewed at are skipped for
    that image: buildings under that line were never shown, so nobody judged them.
    """
    out: Dict[str, Any] = {"images_reviewed": len(reviews), "images_touched": len({e["image"] for e in events if "image" in e}), "events": len(events)}
    if not reviews:
        return {**out, "curve": [], "models": {}, "removed_scores": [], "added_areas": []}
    steps = sorted(set(thresholds) if thresholds else {round(0.1 * k, 1) for k in range(1, 10)})
    curve = []
    for t in steps:
        kept = removed = added = 0
        for review in reviews:
            if t < review["threshold"] - 1e-9:
                continue
            k, r, a = at_threshold(review, t)
            kept, removed, added = kept + k, removed + r, added + a
        if kept + removed == 0:
            continue
        precision = kept / (kept + removed)
        recall = kept / (kept + added) if kept + added else None
        f1 = 2 * precision * recall / (precision + recall) if recall and precision + recall else None
        curve.append({"threshold": t, "kept": kept, "removed": removed, "added": added, "precision": precision, "recall": recall, "f1": f1})
    models: Dict[str, Dict[str, int]] = {}
    for review in reviews:
        label = review.get("model", {}).get("detector", "unknown")
        entry = models.setdefault(label, {"images": 0, "kept": 0, "removed": 0, "added": 0})
        kept, removed, added = at_threshold(review, review["threshold"])
        entry["images"] += 1
        entry["kept"] += kept
        entry["removed"] += removed
        entry["added"] += added
    return {
        **out,
        "curve": curve,
        "models": models,
        "removed_scores": sorted(b["score"] for r in reviews for b in r["buildings"] if b["verdict"] != "kept"),
        "kept_scores": sorted(b["score"] for r in reviews for b in r["buildings"] if b["verdict"] == "kept"),
        "added_areas": sorted(a["area"] for r in reviews for a in r["added"]),
        "kept_areas": sorted(b["area"] for r in reviews for b in r["buildings"] if b["verdict"] == "kept" and "area" in b),
    }


MIN_IMAGES = 30  # below this, intervals are too wide to act on
MIN_FOR_INTERVAL = 5  # resampling fewer images than this gives intervals that look certain and aren't


def bootstrap(reviews: List[Dict[str, Any]], threshold: float, rounds: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """95% intervals for precision and recall at `threshold`, resampling whole images.

    Buildings in one image share a scene, a camera and a person's attention, so images (not
    buildings) are what gets drawn with replacement. With few images the intervals are wide; that
    width is the point.
    """
    usable = [r for r in reviews if threshold >= r["threshold"] - 1e-9]
    rng = np.random.default_rng(seed)
    counts = np.array([at_threshold(r, threshold) for r in usable], dtype=float).reshape(-1, 3)
    out: Dict[str, Any] = {"images": len(usable)}
    if not len(usable) or counts[:, :2].sum() == 0:
        return {**out, "precision": None, "recall": None}
    precisions, recalls = [], []
    for _ in range(rounds):
        kept, removed, added = counts[rng.integers(0, len(counts), len(counts))].sum(0)
        if kept + removed:
            precisions.append(kept / (kept + removed))
        if kept + added:
            recalls.append(kept / (kept + added))
    kept, removed, added = counts.sum(0)
    enough = len(usable) >= MIN_FOR_INTERVAL
    for name, found, point in (("precision", precisions, kept / max(kept + removed, 1)), ("recall", recalls, kept / max(kept + added, 1))):
        low, high = np.percentile(found, [2.5, 97.5]) if found and enough else (None, None)
        out[name] = {"value": float(point), "low": None if low is None else float(low), "high": None if high is None else float(high)}
    return out




def median(values: List[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def findings(reviews: List[Dict[str, Any]], threshold: float) -> List[str]:
    """What the reviews suggest changing, in plain sentences. Conservative: each says what it rests on."""
    usable = [r for r in reviews if threshold >= r["threshold"] - 1e-9]
    if not usable:
        return ["No image was reviewed at or below this confidence, so there is nothing to say yet."]
    notes: List[str] = []
    if len(usable) < MIN_IMAGES:
        notes.append(f"Only {len(usable)} reviewed image(s). Below {MIN_IMAGES} the intervals are too wide to act on; treat what follows as leads, not conclusions.")
    shown = [b for r in usable for b in r["buildings"] if b["score"] >= threshold]
    kept = [b for b in shown if b["verdict"] == "kept"]
    wrong = [b for b in shown if b["verdict"] != "kept"]
    added = [a for r in usable for a in r["added"]]
    if wrong:
        gap = median([b["score"] for b in kept]) - median([b["score"] for b in wrong])
        if gap < 0.1:
            notes.append(
                f"False alarms ({len(wrong)} of {len(shown)} shown) are about as confident as real buildings "
                f"(median {median([b['score'] for b in wrong]):.2f} vs {median([b['score'] for b in kept]):.2f}), so a higher threshold can't separate them. "
                "They need to be learned as examples of what isn't a building: export the reviews and train on them."
            )
        else:
            notes.append(
                f"False alarms ({len(wrong)} of {len(shown)} shown) score lower than real buildings "
                f"(median {median([b['score'] for b in wrong]):.2f} vs {median([b['score'] for b in kept]):.2f}); a higher threshold removes them. See the table for what it costs in recall."
            )
    if added:
        small = median([a["area"] for a in added]) < 0.5 * median([b["area"] for b in kept if "area" in b] or [float("nan")])
        notes.append(
            f"{len(added)} building(s) were missed against {len(kept)} found ({100 * len(added) / (len(added) + len(kept)):.0f}% of the real ones). "
            + ("The missed ones are small compared with the found ones (median area "
               f"{median([a['area'] for a in added]):.0f} px vs {median([b['area'] for b in kept if 'area' in b]):.0f} px): look at resolution or a smaller-object setting." if small
               else "They are not especially small, so lowering the threshold or more training examples are the first things to try.")
        )  # fmt: skip
    detectors = sorted({r.get("model", {}).get("detector", "unknown") for r in usable})
    if len(detectors) > 1:
        notes.append("These reviews come from different detector versions (" + ", ".join(detectors) + "); the table mixes them. Compare versions before drawing conclusions.")
    if not wrong and not added:
        notes.append("Nothing was removed or added: the finder matched what was reviewed.")
    return notes


def fingerprint(directory: Any) -> str:
    """A short hash of an exported dataset's files, so a pipeline's cache notices when the reviews change."""
    digest = hashlib.sha256()
    folder = Path(directory)
    files = sorted(folder.glob("*.parquet")) if folder.is_dir() else []
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16] if files else "empty"


def export_tiles(store: Store, out_dir: Any, val_fraction: float = 0.2) -> Dict[str, int]:
    """Write the reviewed images as a dataset the detector pipeline reads: 512 px `image` + `mask` tiles.

    One parquet per split, `train.parquet` and `validation.parquet`, in `out_dir`. Images are
    split whole (never tile by tile), by a hash of the image, so a re-export puts each image
    on the same side. `mask` is 255 on buildings: the model's buildings that were kept plus the ones drawn in.
    `boxes` has one box for each of them, because a mask merges buildings that touch. It is empty (None) for a review that
    recorded a mask but no list of buildings, and the mask is used then.
    """
    from datasets import Dataset, Image, Sequence, Value

    from sam_plat.detection import boxes_in

    out = Path(out_dir)
    rows: Dict[str, Dict[str, List[Any]]] = {s: {"image": [], "mask": [], "boxes": [], "source": []} for s in ("train", "validation")}
    usable = {"train": 0, "validation": 0}  # tiles with a building: the detector pipeline samples only those
    skipped = 0
    for review in store.reviews():
        mask = store.load_mask("reviews", review["id"])
        picture = store.root / "images" / f"{review['image']}.png"
        if mask is None or not picture.exists():
            skipped += 1
            continue
        from PIL import Image as PILImage

        image = PILImage.open(picture).convert("RGB")
        split = "validation" if int(review["image"][:8], 16) % 100 < val_fraction * 100 else "train"
        listed = [b["box"] for b in review["buildings"] if b["verdict"] == "kept"] + [a["box"] for a in review["added"]]
        buildings = np.array(listed, dtype=float).reshape(-1, 4)
        for n, (x0, y0, x1, y1) in enumerate(windows(*image.size)):
            rows[split]["image"].append(image.crop((x0, y0, x1, y1)))
            usable[split] += int(mask[y0:y1, x0:x1].any())
            rows[split]["mask"].append(PILImage.fromarray(mask[y0:y1, x0:x1].astype(np.uint8) * 255))
            rows[split]["boxes"].append(boxes_in(buildings, (x0, y0, x1, y1)).tolist() if listed or not mask.any() else None)
            rows[split]["source"].append(f"{review['image']}:{n}")
    out.mkdir(parents=True, exist_ok=True)
    counts = {"skipped_reviews": skipped, "train_with_buildings": usable["train"], "validation_with_buildings": usable["validation"]}
    for split, columns in rows.items():
        if not columns["image"]:
            counts[split] = 0
            (out / f"{split}.parquet").unlink(missing_ok=True)  # a file from an earlier export would still be read
            continue
        data = Dataset.from_dict(columns).cast_column("image", Image()).cast_column("mask", Image())
        data = data.cast_column("boxes", Sequence(Sequence(Value("float32"))))
        data.to_parquet(str(out / f"{split}.parquet"))
        counts[split] = len(columns["image"])
    return counts

