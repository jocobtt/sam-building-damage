"""Score the registered damage classifier on the held-out xBD test pairs.

    uv run python experiments/score_damage.py --classifier building-damage-xbd

Two ways, both on pairs neither the detector nor the classifier saw (`test` of xbd-pairs):
  true footprints  each labelled building is cut out using its true outline: the classifier alone
  found buildings  only buildings the finder located in the before image (cached by change_xbd.py),
                   cut out by the finder's own box: what the whole chain delivers, on the share it finds
and the footprint-change baseline from change_xbd.py for comparison (AUROC, destroyed vs no damage).
"""

import argparse
import os
import pickle
import sys

import numpy as np

from sam_plat import change, damage


def report(title: str, proba: np.ndarray, levels: np.ndarray) -> None:
    result = damage.scores(proba, levels)
    matrix = damage.confusion(proba, levels)
    print(f"\n{title}: {len(levels)} buildings, accuracy {result['accuracy']:.3f}, macro-F1 {result['macro_f1']:.3f}")
    print(f"{'true / predicted':18}" + "".join(f"{name:>11}" for name in damage.LEVELS) + "     recall")
    for k, name in enumerate(damage.LEVELS):
        recall = matrix[k, k] / max(matrix[k].sum(), 1)
        print(f"{name:18}" + "".join(f"{v:>11}" for v in matrix[k]) + f"{recall:>11.2f}")
    from experiments.change_xbd import auroc

    keep = (levels == 0) | (levels == 3)
    if (levels == 3).any() and (levels == 0).any():
        print(f"AUROC destroyed vs no damage: {auroc(proba[keep, 3], levels[keep] == 3):.3f}")
    print(f"AUROC major or destroyed vs the rest: {auroc(proba[:, 2] + proba[:, 3], levels >= 2):.3f}")


def main() -> None:
    from datasets import load_dataset

    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classifier", default="building-damage-xbd")
    parser.add_argument("--data", default=".local/datasets/xbd-pairs")
    parser.add_argument("--split", default="test")
    parser.add_argument("--detections", default=".local/xbd/detections.pkl", help="from change_xbd.py; skip the second view if missing")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from sam_plat import modeling

    weights, meta, version = registered(args.classifier, "classifier_weights")
    model = damage.load_classifier(weights).to(modeling.pick_device(args.device))
    print(f"{args.classifier} v{version}; validation macro-F1 when promoted: {meta.get('candidate_macro_f1')}")
    rows = load_dataset(args.data, split=args.split)
    cache = pickle.load(open(args.detections, "rb")) if os.path.exists(args.detections) else {}

    true_crops, true_levels, found_crops, found_levels, true_disaster = [], [], [], [], []
    for i in range(len(rows)):
        row = rows[i]
        buildings = damage.labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"]))
        before, after = row["t1_image"], row["t2_image"]
        detected = cache.get(row["image_name"], ([], []))[0]
        overlap = change.overlap_matrix([b for b, _ in buildings], detected) if buildings and detected else None
        for k, (building, level) in enumerate(buildings):
            true_crops.append(damage.crop_pair(before, after, building.box, model.crop, footprint=building))
            true_levels.append(level)
            true_disaster.append(row["image_name"].split("/")[-1].rsplit("_", 1)[0])
            if overlap is not None and overlap[k].max() >= 0.3:
                found_crops.append(damage.crop_pair(before, after, detected[int(overlap[k].argmax())].box, model.crop, footprint=detected[int(overlap[k].argmax())]))
                found_levels.append(level)

    proba = damage.predict_proba(model, np.stack(true_crops))
    report("True footprints", proba, np.array(true_levels))
    levels, disasters = np.array(true_levels), np.array(true_disaster)
    print("\nBy disaster (true footprints)")
    for name in sorted(set(disasters)):
        here = disasters == name
        result = damage.scores(proba[here], levels[here])
        print(f"  {name:22} {int(here.sum()):>5} buildings  accuracy {result['accuracy']:.2f}  recall destroyed {result['recall_destroyed']:.2f}  (destroyed: {int((levels[here] == 3).sum())})")
    other = disasters != "palu-tsunami"
    result = damage.scores(proba[other], levels[other])
    print(f"  without Palu: {int(other.sum())} buildings, accuracy {result['accuracy']:.3f}, macro-F1 {result['macro_f1']:.3f}")
    if found_crops:
        share = len(found_levels) / len(true_levels)
        report(f"Found buildings ({share:.0%} of the labelled ones)", damage.predict_proba(model, np.stack(found_crops)), np.array(found_levels))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
