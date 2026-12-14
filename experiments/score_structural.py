"""Is a classifier that sees only the building better at structural damage than the all-purpose one?

    uv run python experiments/score_structural.py [--structural building-damage-structural] [--baseline building-damage-xbd-context-e4]

Both classifiers grade the same labelled buildings (their true footprints) of the pairs in the chosen splits that were not
in `train`: the structural one from building-only crops, the all-purpose one from its normal crops. Scores are broken down
by kind of disaster. The structural classifier is trained on wind, fire and earthquake only, so flood is shown to
confirm it is not expected to do well there, not as a result. `damaged vs none` is the AUROC of the probability of any damage.
Ranges are 95%, resampling whole pairs (the buildings in a pair are not independent). The validation pairs chose the best
epoch of the structural classifier, so the held-out `test` pairs are the cleaner yardstick; both are shown.
"""

import argparse
import os
import sys
from typing import Callable, Dict, Tuple

import numpy as np

from sam_plat import damage, modeling


def interval(pairs: np.ndarray, metric: Callable[[np.ndarray], float], rounds: int = 1000, seed: int = 0) -> Tuple[float, float, float]:
    """(value, low, high) of metric(selected building indices), resampling whole pairs with replacement."""
    rng = np.random.default_rng(seed)
    unique = np.unique(pairs)
    members = {p: np.nonzero(pairs == p)[0] for p in unique}
    base = metric(np.arange(len(pairs)))
    draws = []
    for _ in range(rounds):
        pick = np.concatenate([members[p] for p in rng.choice(unique, len(unique))])
        value = metric(pick)
        if not np.isnan(value):
            draws.append(value)
    low, high = np.percentile(draws, [2.5, 97.5]) if draws else (float("nan"), float("nan"))
    return base, float(low), float(high)


def main() -> None:
    from datasets import load_dataset

    from experiments.change_xbd import auroc
    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structural", default="building-damage-structural")
    parser.add_argument("--baseline", default="building-damage-xbd-context-e4")
    parser.add_argument("--data", default=".local/datasets/xbd-pairs")
    parser.add_argument("--splits", nargs="+", default=["test", "validation"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if "train" in args.splits:
        sys.exit("`train` is what the classifiers learned from; use test or validation")

    device = modeling.pick_device(args.device)
    models = {}
    for label, name in (("structural", args.structural), ("baseline", args.baseline)):
        weights, _, version = registered(name, "classifier_weights")
        models[label] = damage.load_classifier(weights).to(device)
        print(f"{label}: {name} v{version}, crop {models[label].crop}")

    for split in args.splits:
        rows = load_dataset(args.data, split=split)
        crops: Dict[str, list] = {k: [] for k in models}
        levels, kinds, pair_ids, names = [], [], [], []
        for i in range(len(rows)):
            row = rows[i]
            before, after = row["t1_image"].convert("RGB"), row["t2_image"].convert("RGB")
            for building, level in damage.labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"])):
                for label, model in models.items():
                    crops[label].append(damage.crop_pair(before, after, building.box, model.crop, footprint=building))
                levels.append(level)
                kinds.append(damage.kind_of(row["image_name"]))
                names.append(damage.disaster_of(row["image_name"]))
                pair_ids.append(i)
        levels, kinds, pair_ids = np.array(levels), np.array(kinds), np.array(pair_ids)
        proba = {label: damage.predict_proba(models[label], np.stack(crops[label])) for label in models}
        print(f"\n=== {split}: {len(levels)} labelled buildings in {len(set(pair_ids))} pairs ===")
        print(f"{'':16} {'n':>5} {'pairs':>5}   {'accuracy: baseline':>20} {'structural':>12}   {'damaged vs none (AUROC): baseline':>34} {'structural':>12}")
        for kind in ["wind", "fire", "earthquake", "flood and rain"]:
            here = np.nonzero(kinds == kind)[0]
            if len(here) < 20:
                continue
            row_cells = []
            for label in ("baseline", "structural"):
                p = proba[label]
                acc = interval(pair_ids[here], lambda idx, p=p: float((p[here][idx].argmax(1) == levels[here][idx]).mean()))
                has = (levels[here] > 0).any() and (levels[here] == 0).any()
                au = interval(pair_ids[here], lambda idx, p=p: auroc(1 - p[here][idx][:, 0], levels[here][idx] > 0)) if has else (float("nan"),) * 3
                row_cells.append((acc, au))
            fmt = lambda t: f"{t[0]:.2f} ({t[1]:.2f}-{t[2]:.2f})"
            print(f"{kind:16} {len(here):>5} {len(set(pair_ids[here])):>5}   {fmt(row_cells[0][0]):>20} {fmt(row_cells[1][0]):>22}   {fmt(row_cells[0][1]):>34} {fmt(row_cells[1][1]):>22}")
        wind = np.nonzero(kinds == "wind")[0]
        if len(wind) >= 20:
            def gap(idx: np.ndarray, metric: str) -> float:
                a, b = proba["structural"][wind][idx], proba["baseline"][wind][idx]
                y = levels[wind][idx]
                if metric == "accuracy":
                    return float((a.argmax(1) == y).mean() - (b.argmax(1) == y).mean())
                return auroc(1 - a[:, 0], y > 0) - auroc(1 - b[:, 0], y > 0)

            for metric in ("accuracy", "auroc"):
                v, lo, hi = interval(pair_ids[wind], lambda idx, m=metric: gap(idx, m))
                print(f"  wind, structural minus baseline, {metric}: {v:+.3f} (95% {lo:+.3f} to {hi:+.3f})")
            print("  wind recall of each level (no damage / minor / major / destroyed):")
            for label in ("baseline", "structural"):
                pred = proba[label][wind].argmax(1)
                recalls = " / ".join(f"{(pred[levels[wind] == k] == k).mean():.2f}" if (levels[wind] == k).any() else "  - " for k in range(4))
                print(f"    {label:11} {recalls}   (buildings: {np.bincount(levels[wind], minlength=4).tolist()})")
            for name in sorted({n for n, k in zip(names, kinds) if k == "wind"}):
                here = np.array([n == name for n in names]) & (kinds == "wind")
                accs = [float((proba[label][here].argmax(1) == levels[here]).mean()) for label in ("baseline", "structural")]
                print(f"    {name:20} {int(here.sum()):>5} buildings   accuracy baseline {accs[0]:.2f}  structural {accs[1]:.2f}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
