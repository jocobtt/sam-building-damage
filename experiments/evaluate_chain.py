"""How good is the whole chain, end to end, on pairs nothing was trained on?

    uv run python experiments/evaluate_chain.py [--detector building-detector-xbd] [--out .local/xbd/chain.json]

For each held-out xBD pair (`test` of xbd-pairs) the registered finder and decoder outline the
buildings in the before image, the registered classifier grades each one from its before and after
crops, and the result is scored against xBD's labels (sam_plat/evaluation.py): how many labelled
buildings were found, how well they were outlined, how often the grade was right, and how often a
major or destroyed building was both found and flagged. Missed buildings count as wrong. Every figure
comes with a 95% range from resampling whole pairs. `--truth outlines` scores against xBD's original outlines
(fetch_xbd_outlines.py), where buildings that touch are separate; the default is the footprint raster, where they are one. Detections are cached per model version, so
re-scoring (or scoring another classifier on the same detections) does not re-run SAM.
"""

import argparse
import json
import os
import pickle
import sys
import time
from typing import Dict

import numpy as np

from sam_plat import damage, evaluation, modeling, segment
from sam_plat.outlines import Outlines

SHOWN = [
    ("found_recall", "labelled buildings found (IoU >= 0.5)"),
    ("found_precision", "returned buildings that are real"),
    ("outline_iou", "outline IoU, of the found ones"),
    ("grade_accuracy_on_found", "grade right, of the found ones"),
    ("end_to_end_accuracy", "grade right, of all labelled buildings"),
    ("end_to_end_macro_recall", "  the same, averaged over the four grades"),
    ("severe_recall", "major or destroyed: found and flagged"),
    ("severe_precision", "buildings flagged major or destroyed that are"),
]


def detect(args: argparse.Namespace, rows, label: str) -> Dict[str, list]:
    from sam_plat.web import registered

    path = args.cache.format(label=label)
    cache: Dict[str, list] = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    todo = [i for i in range(len(rows)) if rows[i]["image_name"] not in cache]
    if not todo:
        return cache
    detector_weights, meta, _ = registered(args.detector, "detector_weights")
    threshold = args.threshold or segment.confidence(meta, 0.6)
    decoder_weights, decoder_meta, _ = registered(args.decoder, "decoder_weights")
    finder = segment.Segmenter.from_weights(detector_weights, decoder_meta.get("base_model", args.sam), decoder_weights, args.device)
    print(f"finding buildings in {len(todo)} before images at confidence {threshold}", flush=True)
    start = time.time()
    for n, i in enumerate(todo, 1):
        cache[rows[i]["image_name"]] = finder.instances(finder.analyze(rows[i]["t1_image"]), threshold)
        if n % 5 == 0 or n == len(todo):
            pickle.dump(cache, open(path, "wb"))
            print(f"  {n}/{len(todo)}, {(time.time() - start) / n:.1f}s each", flush=True)
    return cache


def main() -> None:
    from datasets import load_dataset

    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", default="building-detector-xbd")
    parser.add_argument("--decoder", default="sam-buildings-whu")
    parser.add_argument("--classifier", default="building-damage-xbd-context-e4")
    parser.add_argument("--sam", default="facebook/sam-vit-base")
    parser.add_argument("--threshold", type=float, help="detector confidence (default: the one recorded with the model)")
    parser.add_argument("--data", default=".local/datasets/xbd-pairs")
    parser.add_argument("--split", default="test")
    parser.add_argument("--truth", choices=("regions", "outlines"), default="regions", help="footprint regions, or each building's own outline")
    parser.add_argument("--cache", default=".local/xbd/chain-{label}.pkl")
    parser.add_argument("--out", help="write the figures here as JSON")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from zenml.client import Client

    versions = {n: Client().get_model_version(n, "production").number for n in (args.detector, args.decoder, args.classifier)}
    label = f"{args.detector}-v{versions[args.detector]}-{args.decoder}-v{versions[args.decoder]}-{segment.WINDOWING}"
    label += f"-at{args.threshold}" if args.threshold else ""
    rows = load_dataset(args.data, split=args.split)
    cache = detect(args, rows, label)

    weights, _, _ = registered(args.classifier, "classifier_weights")
    model = damage.load_classifier(weights).to(modeling.pick_device(args.device))
    results, disasters = [], []
    outlines = Outlines(rows["image_name"]) if args.truth == "outlines" else None
    for i in range(len(rows)):
        row = rows[i]
        if outlines:
            truth = outlines.graded(row["image_name"], row["t1_image"].size)
        else:
            truth = damage.labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"]))
        found = cache[row["image_name"]]
        grades = (
            damage.predict_proba(model, np.stack([damage.crop_pair(row["t1_image"], row["t2_image"], f.box, model.crop, footprint=f) for f in found])).argmax(1)
            if found
            else np.zeros(0, dtype=int)
        )
        results.append(evaluation.score_pair([b for b, _ in truth], [level for _, level in truth], found, grades))
        disasters.append(row["image_name"].split("/")[-1].rsplit("_", 1)[0])

    figures = evaluation.bootstrap(results)
    print(f"\n{args.detector} v{versions[args.detector]} + {args.decoder} v{versions[args.decoder]} + {args.classifier} v{versions[args.classifier]}")
    print(f"{len(results)} held-out pairs, {int(figures['buildings'][0])} labelled buildings; 95% ranges resample pairs\n")
    for key, title in SHOWN:
        value, low, high = figures[key]
        print(f"  {title:48} {value:6.3f}   ({low:.3f} to {high:.3f})")
    confusion = sum(r.confusion for r in results)
    print(f"\n{'true / graded as':18}" + "".join(f"{n:>11}" for n in [*damage.LEVELS, "missed"]))
    for k, name in enumerate(damage.LEVELS):
        print(f"{name:18}" + "".join(f"{v:>11}" for v in confusion[k]))
    print("\nBy disaster (no ranges: a few pairs each)")
    names = np.array(disasters)
    for name in sorted(set(names)):
        part = [r for r, d in zip(results, names) if d == name]
        m = evaluation.metrics(part)
        print(f"  {name:22} {int((names == name).sum()):>2} pairs {int(m['buildings']):>5} buildings   found {m['found_recall']:.2f}   graded right {m['end_to_end_accuracy']:.2f}")
    if args.out:
        json.dump({"models": versions, "figures": {k: list(v) for k, v in figures.items()}, "confusion": confusion.tolist()}, open(args.out, "w"), indent=2)
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
