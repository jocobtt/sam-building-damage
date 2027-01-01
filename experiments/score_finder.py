"""Do four looks find more than one, in the whole chain, on pairs nothing was trained or tuned on? For reporting only.

    uv run python experiments/score_finder.py --find-only --shards tier3   # the slow part, a few shards at a time
    uv run python experiments/score_finder.py                              # score everything

The fresh pairs of score_unseen.py, with the same models throughout: "before" looks at each image once, "after" in each of
segment.VIEWS and lets the looks vote, each at the confidence the app would use. The finder has seen none of the unseen disasters. The
classifier has, so as in score_events.py each is graded by the sister version trained without it.

It also counts what the "worth checking" mark (damage.WORTH_CHECKING) adds: buildings graded "no damage" that the app asks a person to look at.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

from experiments.score_events import ROOT, SHOWN, find_buildings, held_out_by
from experiments.score_unseen import refuse_used, used_pairs, without_ungraded
from sam_plat import damage, evaluation, modeling, segment
from sam_plat.outlines import Outlines

ARMS = ("before", "after")


def marks(proba: np.ndarray) -> np.ndarray:
    """1 where the app would mark a building as worth checking, 2 where it graded damage, else 0."""
    grades = proba.argmax(1)
    return np.where(grades > 0, 2, np.where(1 - proba[:, 0] >= damage.WORTH_CHECKING, 1, 0))


def main() -> None:
    import pyarrow.parquet as pq
    from datasets import load_dataset

    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", type=Path, default=Path(".local/xbd/fresh"))
    parser.add_argument("--trained", type=Path, default=Path(".local/datasets/xbd-pairs"))
    parser.add_argument("--more", type=Path, default=Path(".local/xbd/more"))
    parser.add_argument("--detector", default="building-detector-xbd-outlines")
    parser.add_argument("--decoder", default="sam-buildings-xbd")
    parser.add_argument("--classifier", default="building-damage-xbd-events", help="with its -a and -b versions")
    parser.add_argument("--shards", nargs="+", help="with --find-only: just the shards whose name starts with one of these")
    parser.add_argument("--find-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=Path(".local/xbd/finder.json"))
    args = parser.parse_args()

    shards = [p for p in sorted(args.fresh.glob("*.parquet")) if not args.shards or p.name.startswith(tuple(args.shards))]
    names_in = lambda path: pq.read_table(path, columns=["image_name"])["image_name"].to_pylist()
    used = used_pairs(args.trained)
    for shard in shards:
        refuse_used(names_in(shard), sum(used.values(), []) + sum((names_in(p) for p in args.more.glob("*.parquet")), []))
    familiar = {damage.disaster_of(n) for n in used["train"]}
    grader = held_out_by([ROOT / "configs" / f"{args.classifier.removeprefix('building-')}-{v}.yaml" for v in "ab"])

    folder = args.fresh / "found"
    folder.mkdir(exist_ok=True)
    found: Dict[str, Dict[str, list]] = {arm: {} for arm in ARMS}
    ways = {"before": ("overlap1", segment.VIEWS[:1]), "after": (segment.WINDOWING, segment.VIEWS)}  # "overlap1" is what one look was called
    for arm, (segment.WINDOWING, segment.VIEWS) in ways.items():
        for shard in shards:
            found[arm].update(find_buildings(shard, folder, args))
    if args.find_only:
        sys.stdout.flush()
        os._exit(0)

    device = modeling.pick_device(args.device)
    models = {n: damage.load_classifier(registered(n, "classifier_weights")[0]).to(device) for n in {args.classifier, *grader.values()}}
    results: Dict[str, Dict[str, list]] = {g: {"disaster": [], **{arm: [] for arm in ARMS}, "marks": []} for g in ("familiar", "unseen")}
    for shard in shards:
        rows = load_dataset("parquet", data_files=str(shard), split="train")
        outlines = Outlines(rows["image_name"])
        for row in rows:
            name, disaster = row["image_name"], damage.disaster_of(row["image_name"])
            truth = outlines.graded(name, row["t1_image"].size)
            if not truth:
                continue
            group = "familiar" if disaster in familiar else "unseen"
            model = models[args.classifier if group == "familiar" else grader[disaster]]
            before_image, after_image = row["t1_image"].convert("RGB"), row["t2_image"].convert("RGB")
            results[group]["disaster"].append(disaster)
            for arm in ARMS:
                buildings = without_ungraded(found[arm][name], np.asarray(row["t2_mask"]))
                crops = [damage.crop_pair(before_image, after_image, b.box, model.crop) for b in buildings]
                proba = damage.predict_proba(model, np.stack(crops)) if crops else np.zeros((0, len(damage.LEVELS)))
                score = lambda grades: evaluation.score_pair([b for b, _ in truth], [k for _, k in truth], buildings, grades)
                results[group][arm].append(score(proba.argmax(1)))
                if arm == "after":
                    seen = marks(proba)
                    results[group]["marks"].append((score(seen).confusion, int((seen == 1).sum())))
        print(f"scored {shard.stem}", flush=True)

    out: Dict[str, Any] = {}
    for group, r in results.items():
        base = {arm: evaluation.bootstrap(r[arm], rounds=1000) for arm in ARMS}
        out[group] = dict(base)
        print(f"\n{group}: {len(r['before'])} pairs, {int(base['before']['buildings'][0])} buildings\n  {'':32}{'before':>8}{'after':>8}   after minus before (95%)")
        for key, title in [*SHOWN, ("found_precision", "returned that are real"), ("outline_iou", "outline IoU, of the found")]:
            d = evaluation.paired_difference(r["before"], r["after"], key, rounds=1000)
            out[group][f"difference_{key}"] = d
            print(f"  {title:32}" + "".join(f"{base[arm][key][0]:8.3f}" for arm in ARMS) + f"   {d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f})")
        c = {arm: sum(x.confusion for x in r[arm]) for arm in ARMS}
        for k, level in enumerate(damage.LEVELS):
            print(f"  {'right: ' + level:32}" + "".join(f"{c[arm][k, k] / max(c[arm][k].sum(), 1):8.3f}" for arm in ARMS) + f"   of {c['before'][k].sum()}")
        print(f"  {'always no damage would get':32}" + "".join(f"{c[arm][0, :4].sum() / c[arm].sum():8.3f}" for arm in ARMS))
        seen, marked = sum(m for m, _ in r["marks"]), sum(n for _, n in r["marks"])
        out[group]["worth_checking"] = {"marked": marked, "by_level": seen[:, 1].tolist(), "labelled": seen.sum(1).tolist()}
        damaged = seen[1:, 1].sum()
        print(f"  worth checking: {marked} marked of {sum(x.found for x in r['after'])} returned; {damaged} are damaged ({damaged / max(marked, 1):.2f}), {seen[0, 1]} intact, {marked - seen[:, 1].sum()} match no building")
        for k, level in enumerate(damage.LEVELS[1:], 1):
            print(f"    {level}: graded as damaged {seen[k, 2] / max(seen[k].sum(), 1):.2f}, and marked {seen[k, 1] / max(seen[k].sum(), 1):.2f} more")
        print(f"  {'':24}{'pairs':>6}   found        right        severe recall  severe precision   (before/after)")
        for disaster in sorted(set(r["disaster"])):
            index = [i for i, d in enumerate(r["disaster"]) if d == disaster]
            m = [evaluation.metrics([r[arm][i] for i in index]) for arm in ARMS]
            print(f"  {disaster:24}{len(index):>6}   " + "    ".join("/".join(f"{x[k]:.2f}" for x in m) for k in ("found_recall", "end_to_end_accuracy", "severe_recall", "severe_precision")))
    args.out.write_text(json.dumps(out, indent=2, default=float))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
