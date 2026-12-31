"""Which of two building finders finds more, on pairs neither was trained on? For choosing: nothing here touches the fresh pairs.

    uv run python experiments/compare_finders.py --new building-detector-xbd-events-a

Two groups of pairs, scored on their before images against xBD's own outlines (one per building, matched one to one at IoU 0.5):

- familiar: the validation pairs, from disasters both finders trained on
- new:      pairs of `.local/xbd/more` from the disasters named in the new finder's config header (`--exclude`), which neither saw

Each finder is scored at its own recommended confidence, and at the confidence where it is as precise as the old one, because a finder
can always buy recall with false alarms. Boxes are cached, so a rerun is quick.
"""

import argparse
import os
import pickle
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from sam_plat import damage, detection, modeling, segment
from sam_plat.outlines import Outlines
from sam_plat.platform import LOCAL_DIR

ROOT = Path(__file__).parent.parent
CUTS = np.round(np.arange(0.2, 0.9, 0.02), 2)
Counts = np.ndarray  # (cuts, 3): hits, boxes returned, buildings


def excluded(detector: str) -> List[str]:
    """The disasters a finder was trained without, from the prepare command in its config's header."""
    text = (ROOT / "configs" / f"{detector.removeprefix('building-')}.yaml").read_text()
    found = re.search(r"--exclude (\S+)", text)
    if not found:
        raise SystemExit(f"{detector} left out no disaster, so nothing in {LOCAL_DIR / 'xbd' / 'more'} is new to it")
    return found.group(1).split(",")


def count(boxes: np.ndarray, scores: np.ndarray, truth: np.ndarray) -> Counts:
    """Hits, returned and labelled at every confidence in CUTS, pairing boxes with buildings one to one."""
    from scipy.optimize import linear_sum_assignment

    out = np.zeros((len(CUTS), 3))
    iou = detection.box_iou(boxes, truth) if len(boxes) and len(truth) else np.zeros((len(boxes), len(truth)))
    for k, cut in enumerate(CUTS):
        shown = iou[scores >= cut]
        good = np.where(shown >= 0.5, shown, 0)  # only pairs that count compete for a partner
        rows, cols = linear_sum_assignment(-good)
        out[k] = (good[rows, cols] > 0).sum(), len(shown), len(truth)
    return out


def rates(total: np.ndarray) -> Tuple[float, float, float]:
    hits, returned, labelled = total
    return hits / max(labelled, 1), hits / max(returned, 1), 2 * hits / max(returned + labelled, 1)


def at_precision(total: Counts, wanted: float) -> int:
    """The lowest confidence at which this finder is at least as precise as `wanted`."""
    good = np.flatnonzero(total[:, 0] / np.maximum(total[:, 1], 1) >= wanted)
    return int(good[0]) if len(good) else len(CUTS) - 1


def look(detectors: List[str], paths: List[Path], keep: Any, limit: int, cache: Path) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    from sam_plat.web import registered

    rows = load_dataset("parquet", data_files=[str(p) for p in paths], split="train")
    names = rows["image_name"]
    outlines = Outlines(names)
    chosen = [i for i, n in enumerate(names) if keep(n) and outlines.buildings(n)]
    random.Random(0).shuffle(chosen)
    chosen = chosen[:limit]
    found = {}
    for name in detectors:
        weights, _, number = registered(name, "detector_weights")
        path = cache / f"{name}-v{number}-{segment.WINDOWING}.pkl"
        found[name] = pickle.loads(path.read_bytes()) if path.exists() else {}
        todo = [i for i in chosen if names[i] not in found[name]]
        if todo:
            model = detection.load_detector(weights).to(modeling.pick_device())
            for i in todo:
                _, boxes, scores, _ = segment.detect(model, rows[i]["t1_image"])
                found[name][names[i]] = (boxes, scores)
            path.write_bytes(pickle.dumps(found[name]))
    records = []
    for i in chosen:
        truth = np.array([b.box for b, _ in outlines.buildings(names[i])], dtype=float).reshape(-1, 4)
        records.append({"disaster": damage.disaster_of(names[i]), **{n: count(*found[n][names[i]], truth) for n in detectors}})
    return records


def main() -> None:
    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", default="building-detector-xbd-outlines")
    parser.add_argument("--new", required=True, help="a finder whose config header says which disasters it left out")
    parser.add_argument("--limit", type=int, default=150, help="pairs per group")
    args = parser.parse_args()

    held_out = set(excluded(args.new))
    cache = LOCAL_DIR / "xbd" / "finders"
    cache.mkdir(exist_ok=True)
    detectors = [args.old, args.new]
    own = [int(np.abs(CUTS - segment.confidence(registered(n, "detector_weights")[1], 0.5)).argmin()) for n in detectors]
    groups = {
        "familiar": ([LOCAL_DIR / "datasets" / "xbd-pairs" / "validation.parquet"], lambda n: True),
        "new": (sorted((LOCAL_DIR / "xbd" / "more").glob("*.parquet")), lambda n: damage.disaster_of(n) in held_out),
    }
    rng = np.random.default_rng(0)
    for group, (paths, keep) in groups.items():
        records = look(detectors, paths, keep, args.limit, cache)
        old, new = (np.stack([r[n] for r in records]) for n in detectors)
        same = at_precision(new.sum(0), rates(old.sum(0)[own[0]])[1])
        print(f"\n{group}: {len(records)} pairs, {int(old[:, 0, 2].sum())} buildings\n  {'':34}{'found':>7}{'real':>7}{'F1':>7}")
        for title, data, cut in ((f"old, at {CUTS[own[0]]}", old, own[0]), (f"new, at {CUTS[own[1]]}", new, own[1]), (f"new, as precise as old: at {CUTS[same]}", new, same)):
            print(f"  {title:34}" + "".join(f"{v:7.3f}" for v in rates(data.sum(0)[cut])))
        draws = rng.integers(0, len(records), (1000, len(records)))
        for title, cut in (("each at its own confidence", own[1]), ("at the old one's precision", same)):
            gain = lambda i: np.subtract(rates(new[i].sum(0)[cut]), rates(old[i].sum(0)[own[0]]))
            low, high = np.percentile([gain(d) for d in draws], [2.5, 97.5], axis=0)
            print(f"  new minus old, {title}: " + ", ".join(f"{t} {v:+.3f} ({a:+.3f} to {b:+.3f})" for t, v, a, b in zip(("found", "real", "F1"), gain(np.arange(len(records))), low, high)))
        for disaster in sorted({r["disaster"] for r in records}):
            i = np.array([r["disaster"] == disaster for r in records])
            print(f"    {disaster:22}{i.sum():>4} pairs   found {rates(old[i].sum(0)[own[0]])[0]:.2f} -> {rates(new[i].sum(0)[own[1]])[0]:.2f}   F1 {rates(old[i].sum(0)[own[0]])[2]:.2f} -> {rates(new[i].sum(0)[own[1]])[2]:.2f}")
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
