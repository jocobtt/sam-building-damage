"""Is the app being used on images unlike the ones the detector was built on?

The app logs a handful of numbers about each uploaded image and what the detector found in it
(never the image, its name or its location), and `compare` sets them against the same numbers for a
reference sample from the data the model was trained and checked on.

What this can and cannot say:
* It says the inputs or the detector's behaviour have shifted (darker images, smaller buildings, more
  uncertain detections). It does not say the model got worse: nothing here knows the right answer.
  Whether it did is what reviews in the app measure (feedback.py).
* A few uploads always look different from a large reference by chance, so a shift has to be
  statistically real (a two-sample Kolmogorov-Smirnov test, with the bar raised for checking
  several numbers at once) as well as big enough to matter, and nothing is judged below `MIN_LIVE`.
* One person uploading twenty similar images is twenty rows. Read a shift as "these uploads", not
  "the world".

No ZenML or web imports.
"""

import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

MIN_LIVE = 30  # uploads (per number) before anything is judged
ALPHA = 0.05  # chance of a false alarm across all the numbers together (shared out between them)
WATCH, DRIFT = 0.2, 0.4  # KS statistic: the largest gap between the two cumulative distributions
THUMB = 256  # images are measured at this size, so a 4000 px upload costs the same as a 512 px one

# name -> what it means. Order is the order of the report.
FEATURES: Dict[str, str] = {
    "brightness": "brightness (0 black, 1 white)",
    "contrast": "contrast (spread of brightness)",
    "saturation": "colour saturation (0 grey, 1 vivid)",
    "sharpness": "sharpness (fine detail)",
    "megapixels": "image size (megapixels)",
    "density": "buildings found per megapixel",
    "mean_score": "average confidence of the buildings found",
    "median_side": "typical building width (pixels)",
    "uncertain_share": "share of candidate buildings below the operating confidence",
}


def image_stats(image: Any) -> Dict[str, Optional[float]]:
    """Brightness, contrast, saturation, sharpness and size, measured on a thumbnail."""
    import cv2

    rgb = image.convert("RGB")
    width, height = rgb.size
    small = rgb.copy()
    small.thumbnail((THUMB, THUMB))
    gray = np.asarray(small.convert("L"), dtype=np.float32) / 255.0
    saturation = np.asarray(small.convert("HSV"), dtype=np.float32)[..., 1] / 255.0
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "saturation": float(saturation.mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        "megapixels": width * height / 1e6,
    }


def detection_stats(boxes: np.ndarray, scores: np.ndarray, megapixels: float, threshold: float) -> Dict[str, Optional[float]]:
    """What the detector found: how many, how sure, how big. `boxes` are every candidate above the detector's floor."""
    kept = scores >= threshold
    n = int(kept.sum())
    sides = np.minimum(boxes[kept, 2] - boxes[kept, 0], boxes[kept, 3] - boxes[kept, 1]) if n else np.array([])
    return {
        "density": n / max(megapixels, 1e-9),
        "mean_score": float(scores[kept].mean()) if n else None,
        "median_side": float(np.median(sides)) if n else None,
        "uncertain_share": float((~kept).mean()) if len(scores) else None,
    }


def profile(image: Any, boxes: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, Optional[float]]:
    """Every number in FEATURES for one image and what the detector found in it."""
    stats = image_stats(image)
    stats.update(detection_stats(np.asarray(boxes, dtype=np.float64).reshape(-1, 4), np.asarray(scores), stats["megapixels"], threshold))
    return {name: stats[name] for name in FEATURES}


def profile_with(detector: Any, image: Any, threshold: float) -> Dict[str, Optional[float]]:
    """`profile` for an image the app never saw: runs the same detection the app runs."""
    from sam_plat import segment

    image = image.convert("RGB")
    _, boxes, scores, _ = segment.detect(detector, image)
    return profile(image, boxes, scores, threshold)


def reference_rows(detector: Any, dataset_name: str, split: str, image_column: str, n_images: int, seed: int, threshold: float) -> List[Dict[str, Any]]:
    """The monitored numbers for up to `n_images` of a held-out split: the detector run on them the way the app runs it."""
    from datasets import load_dataset

    data = load_dataset(dataset_name, split=split).shuffle(seed=seed)
    if len(data) == 0:
        raise ValueError(f"{dataset_name} split '{split}' has no images to build a reference from")
    if n_images > len(data):
        print(f"asked for {n_images} reference images; the split only has {len(data)}, so all of them are used")
    return [{"stats": profile_with(detector, row[image_column], threshold)} for row in data.select(range(min(n_images, len(data))))]


class Log:
    """One JSON line per analysed image in `<root>/predictions.jsonl`: numbers only, so nothing private is kept."""

    def __init__(self, root: Any):
        self.root = Path(root)
        self.path = self.root / "predictions.jsonl"
        self._lock = threading.Lock()

    def append(self, source: str, detector: str, threshold: float, stats: Dict[str, Optional[float]]) -> None:
        """`source` is "upload" for someone's own image and "sample" for the app's built-in ones, which say nothing about use."""
        row = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": source,
            "detector": detector,
            "threshold": threshold,
            "stats": {k: (None if v is None else round(float(v), 6)) for k, v in stats.items()},
        }
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")

    def rows(self, source: str = "upload", detector: Optional[str] = None, since: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """The logged rows, oldest first. A line that doesn't parse is skipped rather than ending the report."""
        if not self.path.exists():
            return []
        found = []
        for line in self.path.read_text().splitlines():
            try:
                row = json.loads(line)
                when = datetime.fromisoformat(row["time"])
            except (ValueError, KeyError, TypeError):
                continue
            if row.get("source") != source or (detector is not None and row.get("detector") != detector):
                continue
            if since is not None and when < since:
                continue
            found.append(row)
        return found


# ---- comparing -------------------------------------------------------------------------------


def ks(reference: Sequence[float], current: Sequence[float]) -> float:
    """Kolmogorov-Smirnov statistic: the largest gap between the two cumulative distributions (0 same, 1 no overlap)."""
    ref, cur = np.sort(np.asarray(reference, dtype=float)), np.sort(np.asarray(current, dtype=float))
    points = np.concatenate([ref, cur])
    return float(np.max(np.abs(np.searchsorted(ref, points, side="right") / len(ref) - np.searchsorted(cur, points, side="right") / len(cur))))


def ks_pvalue(statistic: float, n: int, m: int) -> float:
    """How often two samples of sizes n and m from one distribution would be this far apart (asymptotic, with the usual small-sample correction)."""
    effective = np.sqrt(n * m / (n + m))
    lam = (effective + 0.12 + 0.11 / effective) * statistic
    if lam < 0.2:
        return 1.0
    k = np.arange(1, 101)
    return float(np.clip(2 * np.sum((-1.0) ** (k - 1) * np.exp(-2 * k**2 * lam**2)), 0.0, 1.0))


@dataclass
class Shift:
    name: str
    label: str
    n_live: int
    reference_median: Optional[float] = None
    live_median: Optional[float] = None
    ks: Optional[float] = None
    p_value: Optional[float] = None
    level: str = "too_few"  # ok | watch | drift | too_few

    def describe(self) -> str:
        if self.level == "too_few":
            return f"{self.label}: only {self.n_live} value(s); not judged"
        direction = "higher" if self.live_median > self.reference_median else "lower"
        return f"{self.label}: median {self.live_median:.3g} against {self.reference_median:.3g} in the reference ({direction}); KS {self.ks:.2f}, p {self.p_value:.4f}"


def _column(rows: Iterable[Dict[str, Any]], name: str) -> np.ndarray:
    return np.array([r["stats"][name] for r in rows if r.get("stats", {}).get(name) is not None], dtype=float)


def compare(reference_rows: List[Dict[str, Any]], live_rows: List[Dict[str, Any]], min_live: int = MIN_LIVE) -> Dict[str, Any]:
    """Each number's distribution in the live rows against the reference.

    A number is flagged only if the gap is statistically real (KS p-value under ALPHA shared out
    between the numbers) AND big enough to matter: "watch" from a KS statistic of 0.2, "drift" from
    0.4. A number with fewer than `min_live` live values is not judged. The status is the worst of
    them, or "insufficient" when none could be judged.
    """
    shifts: List[Shift] = []
    alpha = ALPHA / len(FEATURES)
    for name, label in FEATURES.items():
        ref, cur = _column(reference_rows, name), _column(live_rows, name)
        shift = Shift(name, label, len(cur))
        if len(cur) >= min_live and len(ref) >= min_live:
            shift.reference_median, shift.live_median = float(np.median(ref)), float(np.median(cur))
            shift.ks = ks(ref, cur)
            shift.p_value = ks_pvalue(shift.ks, len(ref), len(cur))
            real = shift.p_value < alpha
            shift.level = "drift" if real and shift.ks >= DRIFT else "watch" if real and shift.ks >= WATCH else "ok"
        shifts.append(shift)
    judged = [s for s in shifts if s.level != "too_few"]
    order = {"ok": 0, "watch": 1, "drift": 2}
    status = max((s.level for s in judged), key=order.get) if judged else "insufficient"
    notes = []
    if not judged:
        notes.append(f"Only {len(live_rows)} upload(s) and {len(reference_rows)} reference image(s); at least {min_live} of each are needed before anything is judged.")
    elif status == "ok":
        notes.append("Uploads look like the reference on every number that could be judged.")
    return {
        "status": status,
        "n_reference": len(reference_rows),
        "n_live": len(live_rows),
        "min_live": min_live,
        "features": [s.__dict__ for s in shifts],
        "notes": notes + [s.describe() for s in sorted(judged, key=lambda s: -s.ks) if s.level in ("watch", "drift")],
    }


def report_markdown(report: Dict[str, Any], detector: str = "") -> str:
    """The comparison as a small page: the status, then each number with its shift."""
    lines = [f"# Input and detection drift{f' — {detector}' if detector else ''}", ""]
    lines.append(f"**Status: {report['status']}** — {report['n_live']} upload(s) against {report['n_reference']} reference image(s).")
    lines += ["", *[f"- {note}" for note in report["notes"]], ""]
    lines += ["| number | live median | reference median | KS | p | verdict |", "|---|---|---|---|---|---|"]
    for f in report["features"]:
        if f["level"] == "too_few":
            lines.append(f"| {f['label']} | — | — | — | — | not judged ({f['n_live']} values) |")
        else:
            lines.append(f"| {f['label']} | {f['live_median']:.3g} | {f['reference_median']:.3g} | {f['ks']:.2f} | {f['p_value']:.4f} | {f['level']} |")
    lines += [
        "",
        "A shift means the images or the detector's behaviour changed, not that the model got worse: nothing here knows the right answer.",
        "Reviews in the app measure that. KS is the largest gap between the two distributions (0 the same, 1 no overlap); a number is flagged",
        "only when that gap is statistically real for this many uploads (p, checked across all nine numbers) and at least 0.2 (watch) or 0.4 (drift).",
    ]
    return "\n".join(lines)
