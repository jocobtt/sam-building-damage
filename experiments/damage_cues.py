"""What does the damage classifier look at: the building, or its surroundings?

    uv run python experiments/damage_cues.py [--classifier building-damage-xbd-context-e4] [--splits validation test]

For every labelled building of the chosen xBD pair splits (never `train`, which the classifier learned from),
the classifier grades three versions of the same before/after crop:

    full           the crop as the classifier was trained on it
    building only  everything outside the building's true footprint is replaced by grey
    surroundings   the footprint itself is replaced by grey, leaving what is around it

and the scores are broken down by the kind of disaster. If the classifier mostly reads the building (a roof, a
wall), "building only" stays near "full" and "surroundings" collapses; if it mostly reads the surroundings
(floodwater, debris, a burnt neighbourhood), the reverse. The grey-outs are inputs the classifier never saw in
training, so read the comparison between kinds of disaster rather than the absolute numbers.
"""

import argparse
import os
import sys
from collections import defaultdict
from typing import Dict

import numpy as np

from sam_plat import damage, modeling

KIND = damage.KIND
GREY = damage.GREY


disaster = damage.disaster_of


def masked_crop(before, after, building, crop, keep_inside: bool) -> np.ndarray:
    """The classifier's crop with the footprint (or everything but it) greyed out, in the crop's own coordinates."""
    out = damage.crop_pair(before, after, building.box, crop)
    inside = damage.inside_footprint(before.size, building, building.box, crop)
    out[:, ~inside if keep_inside else inside] = GREY
    return out


def main() -> None:
    from datasets import load_dataset

    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classifier", default="building-damage-xbd-context-e4")
    parser.add_argument("--data", default=".local/datasets/xbd-pairs")
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if "train" in args.splits:
        sys.exit("`train` is what the classifier learned from; use validation or test")

    weights, _, version = registered(args.classifier, "classifier_weights")
    model = damage.load_classifier(weights).to(modeling.pick_device(args.device))
    crops: Dict[str, list] = defaultdict(list)
    levels, kinds, names = [], [], []
    for split in args.splits:
        rows = load_dataset(args.data, split=split)
        for i in range(len(rows)):
            row = rows[i]
            before, after = row["t1_image"].convert("RGB"), row["t2_image"].convert("RGB")
            for building, level in damage.labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"])):
                crops["full"].append(damage.crop_pair(before, after, building.box, model.crop))
                crops["building only"].append(masked_crop(before, after, building, model.crop, keep_inside=True))
                crops["surroundings"].append(masked_crop(before, after, building, model.crop, keep_inside=False))
                levels.append(level)
                name = disaster(row["image_name"])
                names.append(name)
                kinds.append(KIND.get(name, "other"))
    levels, kinds = np.array(levels), np.array(kinds)
    proba = {k: damage.predict_proba(model, np.stack(v)) for k, v in crops.items()}
    print(f"{args.classifier} v{version}; {len(levels)} labelled buildings from {', '.join(args.splits)} pairs\n")

    def line(label: str, here: np.ndarray) -> None:
        cells = []
        for view in ("full", "building only", "surroundings"):
            r = damage.scores(proba[view][here], levels[here])
            cells.append(f"{r['accuracy']:.2f} / {r['macro_f1']:.2f}")
        counts = np.bincount(levels[here], minlength=4)
        print(f"  {label:16} {int(here.sum()):>5}   no/minor/major/destroyed {counts[0]:>4}/{counts[1]:>3}/{counts[2]:>3}/{counts[3]:>3}   " + "   ".join(f"{c:>12}" for c in cells))

    print(f"  {'':16} {'n':>5}   {'':41}   {'full':>12}   {'building only':>12}   {'surroundings':>12}   (accuracy / macro-F1)")
    for kind in ["flood and rain", "tsunami", "wind", "fire", "earthquake", "volcano"]:
        if (kinds == kind).sum() >= 20:
            line(kind, kinds == kind)
    line("all", np.ones(len(levels), dtype=bool))

    print("\nDamaged (minor, major or destroyed) vs none: AUROC of the classifier's probability of any damage")
    from experiments.change_xbd import auroc

    for kind in ["flood and rain", "tsunami", "wind", "fire"]:
        here = kinds == kind
        if here.sum() >= 20 and (levels[here] > 0).any() and (levels[here] == 0).any():
            cells = [f"{auroc(1 - proba[v][here][:, 0], levels[here] > 0):.2f}" for v in ("full", "building only", "surroundings")]
            print(f"  {kind:16} full {cells[0]}   building only {cells[1]}   surroundings {cells[2]}")
    print("\nBy disaster, recall of each level (full crop)")
    pred = proba["full"].argmax(1)
    for name in sorted(set(names)):
        here = np.array(names) == name
        if here.sum() < 20:
            continue
        recalls = [f"{(pred[here & (levels == k)] == k).mean():.2f}" if (here & (levels == k)).any() else "  - " for k in range(4)]
        print(f"  {name:22} {KIND.get(name, 'other'):15} {int(here.sum()):>5} buildings   recall no/minor/major/destroyed: " + " / ".join(recalls))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
