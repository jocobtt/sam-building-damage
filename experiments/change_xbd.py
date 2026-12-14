"""How much of a building's damage shows up as a change in its footprint? Scored on xBD.

    uv run python experiments/prepare_xbd.py                      # splits the pairs; writes pairs.json
    uv run python run.py detector --config configs/detector-xbd.yaml
    uv run python experiments/change_xbd.py --detector building-detector-xbd --decoder sam-buildings-whu

Only the pairs prepare_xbd.py put in its `test` split are scored (pass --all-pairs to use every pair),
so the detector never saw them.

xBD pairs a before and an after image of the same place with a footprint mask (before) and a
damage mask (after: 1 no damage, 2 minor, 3 major, 4 destroyed). Both images go through the
building finder; buildings are paired across dates (sam_plat/change.py). For every labelled
building (a connected region of the footprint mask) three scores say "this changed":

    footprint   1 - the best overlap between its true footprint and any building found in the after image
    detected    1 - the overlap with its partner, when the finder found it in the before image and
                the partner in the after image (buildings the finder missed in the before image are left out)
    pixels      mean colour difference between the two images inside the footprint (no model at all)

Each is scored by AUROC at telling damaged classes from undamaged ones. Detections are cached in
.local/xbd so the scoring can be repeated without re-running the models.
"""

import argparse
import json
import os
import pickle
import sys
import time
from typing import Any, Dict, Tuple

import numpy as np

from sam_plat import change, segment
from sam_plat import damage as damage_levels
from sam_plat.damage import labelled_buildings

DAMAGE = dict(enumerate(damage_levels.LEVELS))  # 0 no damage .. 3 destroyed


def auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Chance that a random positive scores above a random negative (ties count half)."""
    from scipy.stats import rankdata

    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def detect_all(args: argparse.Namespace, rows: Any) -> Dict[str, Tuple[list, list]]:
    from sam_plat.web import registered

    cache: Dict[str, Tuple[list, list]] = pickle.load(open(args.cache, "rb")) if os.path.exists(args.cache) else {}
    todo = [i for i in range(len(rows)) if rows[i]["image_name"] not in cache][: args.pairs]
    if not todo:
        return cache
    detector_weights, meta, version = registered(args.detector, "detector_weights")
    threshold = args.threshold or float(meta.get("confidence_threshold") or 0.6)
    decoder_weights, sam_name = None, args.sam
    if args.decoder:
        decoder_weights, decoder_meta, _ = registered(args.decoder, "decoder_weights")
        sam_name = decoder_meta.get("base_model", sam_name)
    finder = segment.Segmenter.from_weights(detector_weights, sam_name, decoder_weights, args.device)
    print(f"{args.detector} v{version} at confidence {threshold}; {len(todo)} pairs to run", flush=True)
    start = time.time()
    for n, i in enumerate(todo, 1):
        row = rows[i]
        pair = [finder.instances(finder.analyze(row[k]), threshold) for k in ("t1_image", "t2_image")]
        cache[row["image_name"]] = (pair[0], pair[1])
        if n % 5 == 0 or n == len(todo):
            pickle.dump(cache, open(args.cache, "wb"))
            print(f"  {n}/{len(todo)} pairs, {(time.time() - start) / n:.1f}s each", flush=True)
    return cache


def score(args: argparse.Namespace, rows: Any, cache: Dict[str, Tuple[list, list]]) -> None:
    records = []  # (damage class, footprint score, detected score or nan, pixel score, disaster)
    missed = total = 0
    for i in range(len(rows)):
        row = rows[i]
        if row["image_name"] not in cache:
            continue
        before, after = cache[row["image_name"]]
        buildings = labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"]))
        if not buildings:
            continue
        truth = [b for b, _ in buildings]
        against_after = change.overlap_matrix(truth, after) if after else np.zeros((len(truth), 0))
        against_before = change.overlap_matrix(truth, before) if before else np.zeros((len(truth), 0))
        partner = change.compare(before, after).best_overlap()
        a, b = np.asarray(row["t1_image"].convert("RGB"), dtype=np.float32), np.asarray(row["t2_image"].convert("RGB"), dtype=np.float32)
        disaster = row["image_name"].split("/")[-1].rsplit("_", 1)[0]
        for k, (building, damage) in enumerate(buildings):
            total += 1
            x0, y0, x1, y1 = building.box
            pixels = float(np.abs(a[y0:y1, x0:x1] - b[y0:y1, x0:x1])[building.mask].mean() / 255)
            footprint = 1 - (against_after[k].max() if against_after.shape[1] else 0.0)
            found = against_before[k].argmax() if against_before.shape[1] and against_before[k].max() >= 0.3 else None
            if found is None:
                missed += 1
            detected = 1 - partner[found] if found is not None else float("nan")
            records.append((damage, footprint, detected, pixels, disaster))

    damage = np.array([r[0] for r in records])
    scores = {"footprint": np.array([r[1] for r in records]), "detected": np.array([r[2] for r in records]), "pixels": np.array([r[3] for r in records])}
    print(f"\n{len(set(r[4] for r in records))} disasters, {len(records)} labelled buildings; the finder found {1 - missed / total:.0%} of them in the before image\n")
    print(f"{'':14}{'buildings':>10}{'footprint':>11}{'detected':>10}{'pixels':>9}   (mean 'changed' score)")
    for level, name in DAMAGE.items():
        here = damage == level
        means = [np.nanmean(scores[k][here]) if here.any() else float("nan") for k in scores]
        print(f"{name:14}{int(here.sum()):>10}{means[0]:>11.3f}{means[1]:>10.3f}{means[2]:>9.3f}")

    tests = {"destroyed vs no damage": (damage == 3, damage == 0), "major or destroyed vs no damage or minor": (damage >= 2, damage <= 1), "any damage vs none": (damage >= 1, damage == 0)}
    print(f"\nAUROC (0.5 is chance, 1.0 is perfect)\n{'':42}{'footprint':>10}{'detected':>10}{'pixels':>9}")
    for name, (positive, negative) in tests.items():
        keep = positive | negative
        row = []
        for key in scores:
            ok = keep & ~np.isnan(scores[key])
            row.append(auroc(scores[key][ok], positive[ok]))
        print(f"{name:42}{row[0]:>10.3f}{row[1]:>10.3f}{row[2]:>9.3f}")

    print("\nBy disaster (destroyed vs no damage, footprint score)")
    disasters = np.array([r[4] for r in records])
    for name in sorted(set(disasters)):
        here = disasters == name
        positive, negative = (damage == 3) & here, (damage == 0) & here
        if positive.sum() >= 5 and negative.sum() >= 5:
            keep = positive | negative
            print(f"  {name:22} {int(positive.sum()):>4} destroyed, {int(negative.sum()):>4} undamaged   AUROC {auroc(scores['footprint'][keep], positive[keep]):.3f}")


def main() -> None:
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=".local/xbd/test-00000-of-00006.parquet")
    parser.add_argument("--detector", default="building-detector-xbd")
    parser.add_argument("--decoder", default="sam-buildings-whu")
    parser.add_argument("--sam", default="facebook/sam-vit-base")
    parser.add_argument("--threshold", type=float, help="detector confidence (default: the one recorded with the model)")
    parser.add_argument("--pairs", type=int, default=10**9, help="run at most this many new pairs")
    parser.add_argument("--pairs-file", default=".local/datasets/xbd/pairs.json")
    parser.add_argument("--all-pairs", action="store_true", help="score every pair, including ones a detector was trained on")
    parser.add_argument("--cache", default=".local/xbd/detections.pkl")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-only", action="store_true", help="don't run the models; score what is cached")
    args = parser.parse_args()

    rows = load_dataset("parquet", data_files=args.data, split="train")
    if not args.all_pairs:
        held_out = set(json.load(open(args.pairs_file))["test"])
        rows = rows.filter(lambda name: name in held_out, input_columns="image_name")
        print(f"{len(rows)} held-out pairs", flush=True)
    cache = pickle.load(open(args.cache, "rb")) if args.score_only else detect_all(args, rows)
    score(args, rows, cache)
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
