"""Grades people corrected in the before/after view: what they say about the damage classifier, and an export to retrain on.

No ZenML or web imports. Sits next to sam_plat/feedback.py (the building corrections) and uses
its store. The unit of evidence is again the *review*: a person marking a comparison as reviewed
says the grades now shown are right. Buildings they didn't touch count as agreed with; without that
button, an untouched grade says nothing, because people only fix what they notice.

Events written by the app (all in the feedback folder's `events.jsonl`):

    relabel        one grade set by hand: the building's box, what the classifier said, what the person chose
    undo           a grade taken back
    damage_review  the comparison marked reviewed: every building shown, with the classifier's grade and the final one
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sam_plat import damage
from sam_plat.feedback import Store
from sam_plat.segment import Instance

LEVELS = damage.LEVELS
MIN_PAIRS = 10  # below this, the intervals are too wide to act on
MIN_FOR_INTERVAL = 5


def label_mask(shape: Tuple[int, int], buildings: List[Tuple[Instance, int]]) -> np.ndarray:
    """(height, width) uint8: damage level + 1 inside each building, 0 elsewhere (xBD's convention: 1-4).

    Each mask is shrunk by a pixel where that leaves most of it, so buildings that touch stay
    separate regions when the mask is read back as a footprint.
    """
    import cv2

    labels = np.zeros(shape, dtype=np.uint8)
    for item, level in buildings:
        mask = item.mask
        # Pad first: OpenCV doesn't erode against the array's edge, and a building's mask is cut to its own bounding box.
        eroded = cv2.erode(np.pad(mask.astype(np.uint8), 1), np.ones((3, 3), np.uint8))[1:-1, 1:-1].astype(bool)
        if eroded.sum() >= 0.5 * mask.sum():
            mask = eroded
        x0, y0, x1, y1 = item.box
        labels[y0:y1, x0:x1][mask] = level + 1
    return labels


def matrix(reviews: List[Dict[str, Any]]) -> np.ndarray:
    """4x4 counts, rows the final (person-approved) grade, columns the classifier's: damage.confusion's layout."""
    out = np.zeros((len(LEVELS), len(LEVELS)), dtype=int)
    for review in reviews:
        for b in review["buildings"]:
            out[b["final"], b["predicted"]] += 1
    return out


def scores_of(m: np.ndarray) -> Dict[str, float]:
    """Accuracy and macro-F1 (over the levels that occur) from a confusion matrix, as damage.scores does."""
    hits, truth, guessed = np.diag(m), m.sum(1), m.sum(0)
    recall = hits / np.maximum(truth, 1)
    precision = hits / np.maximum(guessed, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    present = truth > 0
    return {"accuracy": float(hits.sum() / max(m.sum(), 1)), "macro_f1": float(f1[present].mean()) if present.any() else 0.0}


def bootstrap(reviews: List[Dict[str, Any]], rounds: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """Accuracy and macro-F1 with 95% intervals, resampling whole comparisons (buildings in one scene aren't independent)."""
    out: Dict[str, Any] = {"pairs": len(reviews)}
    if not reviews or not sum(len(r["buildings"]) for r in reviews):
        return {**out, "accuracy": None, "macro_f1": None}
    per_review = np.stack([matrix([r]) for r in reviews])
    point = scores_of(per_review.sum(0))
    rng = np.random.default_rng(seed)
    draws = [scores_of(per_review[rng.integers(0, len(reviews), len(reviews))].sum(0)) for _ in range(rounds)] if len(reviews) >= MIN_FOR_INTERVAL else []
    for name in ("accuracy", "macro_f1"):
        low, high = np.percentile([d[name] for d in draws], [2.5, 97.5]) if draws else (None, None)
        out[name] = {"value": point[name], "low": None if low is None else float(low), "high": None if high is None else float(high)}
    return out


def summarize(reviews: List[Dict[str, Any]], events: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    m = matrix(reviews)
    buildings = [b for r in reviews for b in r["buildings"]]
    return {
        "pairs_reviewed": len(reviews),
        "buildings": len(buildings),
        "corrected": sum(b["final"] != b["predicted"] for b in buildings),
        "regrades": sum(e["kind"] == "relabel" for e in events or []),
        "matrix": m.tolist(),
        "recall": {name: (float(m[k, k] / m[k].sum()) if m[k].sum() else None) for k, name in enumerate(LEVELS)},
        "precision": {name: (float(m[k, k] / m[:, k].sum()) if m[:, k].sum() else None) for k, name in enumerate(LEVELS)},
        "models": sorted({r.get("model", {}).get("damage") or "unknown" for r in reviews}),
        **{k: v for k, v in bootstrap(reviews).items() if k != "pairs"},
    }


def median(values: List[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def findings(reviews: List[Dict[str, Any]]) -> List[str]:
    """What the corrections suggest, in plain sentences, each saying what it rests on."""
    buildings = [b for r in reviews for b in r["buildings"]]
    if not buildings:
        return ["No reviewed comparison has any building in it, so there is nothing to say yet."]
    notes: List[str] = []
    if len(reviews) < MIN_PAIRS:
        notes.append(f"Only {len(reviews)} reviewed comparison(s). Below {MIN_PAIRS} the intervals are too wide to act on; treat what follows as leads.")
    m = matrix(reviews)
    wrong = [b for b in buildings if b["final"] != b["predicted"]]
    if not wrong:
        notes.append("Every grade was left as the classifier gave it.")
        return notes
    off = [(m[t, p], t, p) for t in range(len(LEVELS)) for p in range(len(LEVELS)) if t != p and m[t, p]]
    for count, t, p in sorted(off, reverse=True)[:2]:
        notes.append(f"{count} building(s) the classifier called '{LEVELS[p]}' were set to '{LEVELS[t]}'.")
    bias = float(np.mean([b["predicted"] - b["final"] for b in buildings]))
    if abs(bias) >= 0.1:
        notes.append(f"On average it grades {abs(bias):.2f} level(s) {'more' if bias > 0 else 'less'} severe than the reviewers did.")
    right = [b for b in buildings if b["final"] == b["predicted"]]
    gap = median([b["confidence"] for b in right]) - median([b["confidence"] for b in wrong])
    if gap < 0.1:
        notes.append(
            f"Its wrong grades are about as confident as its right ones (median {median([b['confidence'] for b in wrong]):.2f} vs "
            f"{median([b['confidence'] for b in right]):.2f}), so confidence can't flag the ones to check."
        )
    else:
        notes.append(f"Its wrong grades are less confident (median {median([b['confidence'] for b in wrong]):.2f} vs {median([b['confidence'] for b in right]):.2f}): low confidence is where to look.")
    for k, name in enumerate(LEVELS):
        if m[k].sum() < 10:
            notes.append(f"Only {int(m[k].sum())} building(s) ended up as '{name}', too few to judge that level.")
    return notes


def export_pairs(store: Store, out_dir: Any, val_fraction: float = 0.2) -> Dict[str, int]:
    """Write the reviewed comparisons as a pair dataset the damage pipeline reads (xBD's columns).

    `train.parquet` and `validation.parquet` hold `t1_image`, `t2_image`, `t1_mask` (building footprint,
    0/1), `t2_mask` (damage level + 1 on each building) and `image_name`. Pairs are split whole, by
    a hash of the two image ids, so a re-export keeps each pair on the same side. The counts include
    `validation_corrected`: how many validation buildings the reviewer regraded.
    """
    from datasets import Dataset, Image
    from PIL import Image as PILImage

    out = Path(out_dir)
    columns = ("t1_image", "t2_image", "t1_mask", "t2_mask", "image_name")
    rows: Dict[str, Dict[str, List[Any]]] = {s: {c: [] for c in columns} for s in ("train", "validation")}
    buildings = {"train": 0, "validation": 0}
    corrected = 0  # validation buildings whose grade the reviewer changed
    skipped = 0
    for review in store.damage_reviews():
        labels = store.load_labels("damage-labels", review["id"])
        pictures = [store.root / "images" / f"{review[side]}.png" for side in ("before", "after")]
        if labels is None or not all(p.exists() for p in pictures):
            skipped += 1
            continue
        split = "validation" if int((review["before"] + review["after"])[:8], 16) % 100 < val_fraction * 100 else "train"
        rows[split]["t1_image"].append(PILImage.open(pictures[0]).convert("RGB"))
        rows[split]["t2_image"].append(PILImage.open(pictures[1]).convert("RGB"))
        rows[split]["t1_mask"].append(PILImage.fromarray((labels > 0).astype(np.uint8)))
        rows[split]["t2_mask"].append(PILImage.fromarray(labels))
        rows[split]["image_name"].append(f"{review['before']}:{review['after']}")
        buildings[split] += len(damage.labelled_buildings(labels > 0, labels))
        if split == "validation":
            corrected += sum(1 for b in review.get("buildings", []) if b.get("final") != b.get("predicted"))
    out.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {"skipped_reviews": skipped, "train_buildings": buildings["train"], "validation_buildings": buildings["validation"], "validation_corrected": corrected}
    for split, cols in rows.items():
        counts[split] = len(cols["image_name"])
        if not cols["image_name"]:
            (out / f"{split}.parquet").unlink(missing_ok=True)  # a file from an earlier export would still be read
            continue
        data = Dataset.from_dict(cols)
        for column in ("t1_image", "t2_image", "t1_mask", "t2_mask"):
            data = data.cast_column(column, Image())
        data.to_parquet(str(out / f"{split}.parquet"))
    return counts
