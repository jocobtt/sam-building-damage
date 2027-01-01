"""Did training on more disasters help the damage classifier, on disasters it has still not seen?

    uv run python experiments/score_events.py

Scores the whole chain on the fresh pairs of score_unseen.py with the same finder and outlines, swapping only the classifier:

- before:  the classifier trained on ten disasters
- bias:    the same weights, with "no damage" favoured as the new ones do (what that change alone is worth)
- after:   for a familiar disaster, `building-damage-xbd-events`; for each of the nine others, whichever of `-events-a` and
           `-events-b` was trained without it. So "after" on the unseen side is always a disaster new to the model that grades it.

`building-damage-xbd-events` itself has seen all nineteen, so its own score on the nine would flatter it and is not shown.
Buildings found are cached, so scoring another classifier takes minutes.
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from experiments.score_unseen import refuse_used, save, used_pairs, without_ungraded
from sam_plat import damage, evaluation, modeling, segment
from sam_plat.outlines import Outlines

ROOT = Path(__file__).parent.parent
ARMS = ("before", "bias", "after")
SHOWN = [
    ("end_to_end_accuracy", "grade right, of all labelled"),
    ("found_recall", "labelled buildings found"),
    ("grade_accuracy_on_found", "grade right, of the found"),
    ("end_to_end_macro_recall", "grade right, mean of 4 levels"),
    ("severe_recall", "severe: found and flagged"),
    ("severe_precision", "flagged severe that are"),
]


def held_out_by(configs: List[Path]) -> Dict[str, str]:
    """disaster -> the model trained without it, from the training configs themselves."""
    out: Dict[str, str] = {}
    for path in configs:
        config = yaml.safe_load(path.read_text())
        for disaster in config["parameters"]["exclude"]:
            if disaster in out:
                raise ValueError(f"{disaster} is left out by two models")
            out[disaster] = config["model"]["name"]
    return out


def find_buildings(shard: Path, folder: Path, args: argparse.Namespace) -> Dict[str, List[segment.Instance]]:
    """The buildings of every pair of a shard, by args.detector at its own confidence. Cached."""
    from datasets import load_dataset

    from sam_plat.web import registered

    weights, meta, v1 = registered(args.detector, "detector_weights")
    decoder, decoder_meta, v2 = registered(args.decoder, "decoder_weights")
    cache = folder / f"{args.detector}-v{v1}-{args.decoder}-v{v2}-{segment.WINDOWING}-{shard.stem}.pkl"
    done: Dict[str, List[segment.Instance]] = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    rows = load_dataset("parquet", data_files=str(shard), split="train")
    todo = [i for i, name in enumerate(rows["image_name"]) if name not in done]
    if todo:
        finder = segment.Segmenter.from_weights(weights, decoder_meta.get("base_model", "facebook/sam-vit-base"), decoder, args.device)
        start = time.time()
        for n, i in enumerate(todo, 1):
            done[rows[i]["image_name"]] = finder.instances(finder.analyze(rows[i]["t1_image"]), segment.confidence(meta, 0.5))
            if n % 20 == 0:
                save(cache, done)
                print(f"  {shard.stem[:11]} {n}/{len(todo)}, {(time.time() - start) / n:.1f}s each", flush=True)
        save(cache, done)
    return done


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
    parser.add_argument("--before", default="building-damage-xbd-context-e4")
    parser.add_argument("--after", default="building-damage-xbd-events", help="graded by its -a and -b versions on the disasters each has not seen")
    parser.add_argument("--find-only", action="store_true", help="only find the buildings, for a later run to score")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=Path(".local/xbd/events.json"))
    args = parser.parse_args()

    shards = sorted(args.fresh.glob("*.parquet"))
    names_in = lambda path: pq.read_table(path, columns=["image_name"])["image_name"].to_pylist()
    used = used_pairs(args.trained)
    for shard in shards:
        refuse_used(names_in(shard), sum(used.values(), []) + sum((names_in(p) for p in args.more.glob("*.parquet")), []))
    folder = args.fresh / "found"
    folder.mkdir(exist_ok=True)
    found = {shard: find_buildings(shard, folder, args) for shard in shards}
    if args.find_only:
        sys.stdout.flush()
        os._exit(0)

    familiar = {damage.disaster_of(n) for n in used["train"]}
    grader = held_out_by([ROOT / "configs" / f"{args.after.removeprefix('building-')}-{v}.yaml" for v in ("a", "b")])
    device = modeling.pick_device(args.device)
    models, versions = {}, {}
    for name in {args.before, args.after, *grader.values()}:
        weights, _, versions[name] = registered(name, "classifier_weights")
        models[name] = damage.load_classifier(weights).to(device)
    biased = damage.load_classifier(registered(args.before, "classifier_weights")[0]).to(device)
    biased.undamaged_bias = models[args.after].undamaged_bias

    results: Dict[str, Dict[str, list]] = {g: {"disaster": [], **{arm: [] for arm in ARMS}} for g in ("familiar", "unseen")}
    for shard in shards:
        rows = load_dataset("parquet", data_files=str(shard), split="train")
        outlines = Outlines(rows["image_name"])
        for row in rows:
            name, disaster = row["image_name"], damage.disaster_of(row["image_name"])
            truth = outlines.graded(name, row["t1_image"].size)
            if not truth:
                continue
            group = "familiar" if disaster in familiar else "unseen"
            after = models[args.after] if group == "familiar" else models[grader[disaster]]
            buildings = without_ungraded(found[shard][name], np.asarray(row["t2_mask"]))
            before_image, after_image = row["t1_image"].convert("RGB"), row["t2_image"].convert("RGB")
            if any(m.crop != after.crop for m in (models[args.before], biased)):
                raise SystemExit("the classifiers read different crops")
            crops = np.stack([damage.crop_pair(before_image, after_image, b.box, after.crop) for b in buildings]) if buildings else None
            results[group]["disaster"].append(disaster)
            for arm, model in (("before", models[args.before]), ("bias", biased), ("after", after)):
                grades = damage.predict_proba(model, crops).argmax(1) if buildings else np.zeros(0, dtype=int)
                results[group][arm].append(evaluation.score_pair([b for b, _ in truth], [k for _, k in truth], buildings, grades))
        print(f"scored {shard.stem}", flush=True)

    out: Dict[str, Any] = {"models": versions}
    for group, r in results.items():
        base = {arm: evaluation.bootstrap(r[arm], rounds=1000) for arm in ARMS}
        out[group] = base
        print(f"\n{group}: {len(r['before'])} pairs, {int(base['before']['buildings'][0])} buildings\n  {'':32}{'before':>8}{'bias':>8}{'after':>8}   after minus before (95%)")
        for key, title in SHOWN:
            d = evaluation.paired_difference(r["before"], r["after"], key, rounds=1000)
            out[group][f"difference_{key}"] = d
            print(f"  {title:32}" + "".join(f"{base[arm][key][0]:8.3f}" for arm in ARMS) + f"   {d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f})")
        c = {arm: sum(x.confusion for x in r[arm]) for arm in ARMS}
        recall = {arm: np.diag(c[arm][:, :4]) / np.maximum(c[arm].sum(1), 1) for arm in ARMS}
        for k, level in enumerate(damage.LEVELS):
            print(f"  {'found and graded right: ' + level:36}" + "".join(f"{recall[arm][k]:8.3f}" for arm in ARMS)[4:] + f"   of {c['before'][k].sum()}")
        out[group]["recall_by_level"] = {arm: recall[arm].tolist() for arm in ARMS}
        for key, title in SHOWN:
            d = evaluation.paired_difference(r["bias"], r["after"], key, rounds=1000)
            out[group][f"after_minus_bias_{key}"] = d
            print(f"  after minus bias: {title:32}{d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f})")
        print(f"  {'always no damage would get':32}{c['before'][0, :4].sum() / c['before'].sum():8.3f}")
        rng = np.random.default_rng(0)

        def gain(pairs: list) -> float:
            total = sum(x.confusion for x in pairs)
            return float((np.trace(total[:, :4]) - total[0, :4].sum()) / total.sum())

        draws = [gain([r["after"][i] for i in rng.integers(0, len(r["after"]), len(r["after"]))]) for _ in range(1000)]
        out[group]["after_minus_always_undamaged"] = (gain(r["after"]), *np.percentile(draws, [2.5, 97.5]))
        print("  after minus always no damage     {:+.3f} ({:+.3f} to {:+.3f})".format(*out[group]["after_minus_always_undamaged"]))
        print(f"  {'':24}{'pairs':>6}  right before/bias/after   severe recall       severe precision")
        for disaster in sorted(set(r["disaster"])):
            index = [i for i, d in enumerate(r["disaster"]) if d == disaster]
            m = [evaluation.metrics([r[arm][i] for i in index]) for arm in ARMS]
            print(f"  {disaster:24}{len(index):>6}  " + "   ".join("/".join(f"{x[k]:.2f}" for x in m) for k in ("end_to_end_accuracy", "severe_recall", "severe_precision")))
    args.out.write_text(json.dumps(out, indent=2, default=float))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
