"""Does the chain hold up on disasters it never trained on? And what does it score on a fresh, larger test set?

    uv run python experiments/score_unseen.py                      # score every shard in .local/xbd/fresh, then report
    uv run python experiments/score_unseen.py --shards tier3-00000 # score only the matching shards, no report

The 40 `test` pairs behind the older figures come from disasters that are also in the training data, and they were used to
compare settings. This scores the production models on xBD shards nothing here was trained, tuned or gated on:

- familiar: new pairs from the ten disasters the models trained on (shards `test-00001`, `test-00002`)
- unseen:   pairs from nine other disasters, xBD's "tier 3" (shards `tier3-00000`, `tier3-00001`)

Keep it that way: compare settings on the validation pairs or the old 40, and run this to report. The shards live in their
own folder because prepare_xbd_pairs.py pools every parquet directly under .local/xbd into the training set. A pair that is in
any split of the training data stops the run.

Two things are scored: the whole chain as in evaluate_chain.py, and the classifiers alone on xBD's own footprints, which
shows whether a drop comes from finding buildings or from grading them. Labels are xBD's original outlines, one per building
(fetch_xbd_outlines.py); `--truth regions` uses the footprint raster, where touching buildings are one, as the older figures did. Results are cached per shard and model version.

The classifier now served, `building-damage-xbd-events`, trained on other pairs of these nine disasters, so it is refused here:
score_events.py measures it through versions that left them out.
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Set, Tuple

import numpy as np

from sam_plat import damage, evaluation, modeling, segment
from sam_plat.outlines import Outlines

GROUPS = ("familiar", "unseen")
CHAIN = [
    ("end_to_end_accuracy", "grade right, of all labelled"),
    ("found_recall", "labelled buildings found"),
    ("found_precision", "returned that are real"),
    ("outline_iou", "outline IoU, of the found"),
    ("grade_accuracy_on_found", "grade right, of the found"),
    ("end_to_end_macro_recall", "grade right, mean of 4 levels"),
    ("severe_recall", "severe: found and flagged"),
    ("severe_precision", "flagged severe that are"),
]


def pair_id(image_name: str) -> str:
    """'tier3/images/joplin-tornado_00000012' -> 'joplin-tornado_00000012': the same scene whatever split it was filed under."""
    return image_name.split("/")[-1]


def group_of(image_name: str, trained_on: Set[str]) -> str:
    return "familiar" if damage.disaster_of(image_name) in trained_on else "unseen"


def refuse_used(names: Sequence[str], used: Sequence[str]) -> None:
    """Stop if any pair about to be scored is one the models trained on, were validated on or were gated on."""
    overlap = sorted({pair_id(n) for n in names} & {pair_id(n) for n in used})
    if overlap:
        raise SystemExit(f"{len(overlap)} of these pairs are already in the training, validation or test data, for example {overlap[0]}")


def used_pairs(folder: Path) -> Dict[str, List[str]]:
    """Image names by split of the pair dataset the models were built from."""
    import pyarrow.parquet as pq

    return {s: pq.read_table(folder / f"{s}.parquet", columns=["image_name"])["image_name"].to_pylist() for s in ("train", "validation", "test")}


def without_ungraded(found: Sequence[segment.Instance], labels: np.ndarray) -> List[segment.Instance]:
    """Drop returned buildings that sit mostly on one xBD could not grade: neither a hit nor a false alarm."""

    def ungraded(b: segment.Instance) -> bool:
        x0, y0, x1, y1 = b.box
        return bool((labels[y0:y1, x0:x1][b.mask] == damage.UNCLASSIFIED).mean() > 0.5)

    return [b for b in found if not ungraded(b)]


def score_pair(row: Dict[str, Any], found: Sequence[segment.Instance], outlines: Outlines, models: Dict[str, Any]) -> Dict[str, Any]:
    """For each yardstick: the chain's counts, and each classifier's probabilities on the labelled buildings."""
    before, after = row["t1_image"].convert("RGB"), row["t2_image"].convert("RGB")
    found = without_ungraded(found, np.asarray(row["t2_mask"]))

    def grade(model: Any, buildings: Sequence[segment.Instance]) -> np.ndarray:
        if not buildings:
            return np.zeros((0, len(damage.LEVELS)))
        return damage.predict_proba(model, np.stack([damage.crop_pair(before, after, b.box, model.crop, footprint=b) for b in buildings]))

    grades = grade(models["overall"], found).argmax(1)
    record: Dict[str, Any] = {"name": row["image_name"]}
    for truth, labelled in (
        ("outlines", outlines.graded(row["image_name"], before.size)),
        ("regions", damage.labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"]))),
    ):
        footprints, levels = [b for b, _ in labelled], [level for _, level in labelled]
        record[truth] = {
            "levels": np.array(levels, dtype=int),
            "chain": evaluation.score_pair(footprints, levels, found, grades),
            "overall": grade(models["overall"], footprints),
            "structural": grade(models["structural"], footprints),
        }
    return record


def score_shard(path: Path, cache: Path, models: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    """`score_pair` for every pair of a shard, resuming from the cache."""
    from datasets import load_dataset

    rows = load_dataset("parquet", data_files=str(path), split="train")
    done: Dict[str, Dict[str, Any]] = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    names = rows["image_name"]
    wanted = range(min(limit or len(rows), len(rows)))
    outlines = Outlines(names)
    start, fresh = time.time(), 0
    for i in wanted:
        if names[i] in done:
            continue
        row = rows[i]
        found = models["finder"].instances(models["finder"].analyze(row["t1_image"]), models["threshold"])
        done[names[i]] = score_pair(row, found, outlines, models)
        fresh += 1
        if fresh % 20 == 0:
            save(cache, done)
            print(f"  {path.stem[:11]} {len(done)}/{len(wanted)}, {(time.time() - start) / fresh:.1f}s each", flush=True)
    save(cache, done)
    return [done[names[i]] for i in wanted]


def save(path: Path, data: Any) -> None:
    """Written beside and moved into place, so a killed run never leaves half a cache."""
    partial = path.with_suffix(".part")
    partial.write_bytes(pickle.dumps(data))
    partial.replace(path)


def classifier_range(records: Sequence[Dict[str, Any]], metric: Callable[[np.ndarray, np.ndarray], float], view: str, rounds: int = 1000) -> Tuple[float, float, float]:
    """metric(probabilities, levels) over all labelled buildings, with a 95% range from resampling whole pairs."""
    rng = np.random.default_rng(0)

    def value(chosen: Sequence[Dict[str, Any]]) -> float:
        return metric(np.concatenate([r[view] for r in chosen]), np.concatenate([r["levels"] for r in chosen]))

    draws = [value([records[i] for i in rng.integers(0, len(records), len(records))]) for _ in range(rounds)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return value(records), float(low), float(high)


def accuracy(proba: np.ndarray, levels: np.ndarray) -> float:
    return float((proba.argmax(1) == levels).mean()) if len(levels) else float("nan")


def macro_f1(proba: np.ndarray, levels: np.ndarray) -> float:
    return damage.scores(proba, levels)["macro_f1"]


def always_undamaged(proba: np.ndarray, levels: np.ndarray) -> float:
    """What answering "no damage" every time would score: accuracy means little without it when most buildings are intact."""
    return float((levels == 0).mean()) if len(levels) else float("nan")


def report(records: Sequence[Dict[str, Any]], trained_on: Set[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"chain": {}, "mean_over_disasters": {}, "classifier": {}, "by_disaster": {}}
    groups = {g: [r for r in records if group_of(r["name"], trained_on) == g and len(r["levels"])] for g in GROUPS}
    groups = {g: rs for g, rs in groups.items() if rs}
    by_disaster: Dict[str, Dict[str, List[Dict[str, Any]]]] = {g: {} for g in groups}
    for g, rs in groups.items():
        for r in rs:
            by_disaster[g].setdefault(damage.disaster_of(r["name"]), []).append(r)

    def line(title: str, values: Sequence[Tuple[float, float, float]]) -> None:
        print(f"  {title:32}" + "".join(f"  {v:6.3f} ({low:.3f} to {high:.3f})" for v, low, high in values))

    header = "  " + " " * 32 + "".join(f"  {g:24}" for g in groups)
    print("\nPairs with a labelled building: " + ", ".join(f"{g} {len(rs)} ({sum(len(r['levels']) for r in rs)} buildings, {len(by_disaster[g])} disasters)" for g, rs in groups.items()))

    print("\nThe whole chain, every building counting once; ranges resample pairs\n" + header)
    figures = {g: evaluation.bootstrap([r["chain"] for r in rs], rounds=1000) for g, rs in groups.items()}
    for key, title in CHAIN:
        line(title, [figures[g][key] for g in groups])
    out["chain"] = figures

    print("\nThe whole chain, every disaster counting once; ranges resample disasters, then pairs\n" + header)
    for key, title in CHAIN[:5]:
        values = {g: evaluation.group_mean({d: [r["chain"] for r in rs] for d, rs in by_disaster[g].items()}, key, rounds=1000) for g in groups}
        out["mean_over_disasters"][key] = values
        line(title, list(values.values()))

    print("\nClassifiers alone, on xBD's own footprints\n" + header)
    for title, metric, view in (
        ("overall: accuracy", accuracy, "overall"),
        ("  always 'no damage' would get", always_undamaged, "overall"),
        ("overall: macro-F1", macro_f1, "overall"),
    ):
        values = {g: classifier_range(rs, metric, view) for g, rs in groups.items()}
        out["classifier"][title.strip()] = values
        line(title, list(values.values()))
    for kind in ("wind", "fire"):
        chosen = {g: [r for r in rs if damage.kind_of(r["name"]) == kind] for g, rs in groups.items()}
        if not all(chosen.values()):
            continue
        for view in ("overall", "structural"):
            values = {g: classifier_range(rs, macro_f1, view) for g, rs in chosen.items()}
            out["classifier"][f"{kind}, {view}: macro-F1"] = values
            line(f"{kind}, {view}: macro-F1", list(values.values()))

    print("\nDifferences (95% range)")
    out["differences"] = {}

    def difference(title: str, value: float, draws: Sequence[float]) -> None:
        low, high = np.nanpercentile(draws, [2.5, 97.5])
        out["differences"][title] = (value, float(low), float(high))
        print(f"  {title:58} {value:+.3f} ({low:+.3f} to {high:+.3f})")

    rng = np.random.default_rng(0)

    def joined(rs: Sequence[Dict[str, Any]], view: str) -> Tuple[np.ndarray, np.ndarray]:
        return np.concatenate([r[view] for r in rs]), np.concatenate([r["levels"] for r in rs])

    def redraw(rs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [rs[i] for i in rng.integers(0, len(rs), len(rs))]

    if len(groups) == 2:
        old, new = groups["familiar"], groups["unseen"]

        def drop(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> float:
            return macro_f1(*joined(b, "overall")) - macro_f1(*joined(a, "overall"))

        difference("overall macro-F1, unseen minus familiar", drop(old, new), [drop(redraw(old), redraw(new)) for _ in range(1000)])
    for g, rs in groups.items():
        # The same finder with a classifier that always says "no damage": what the grading adds to the chain.
        def gain(chosen: Sequence[Dict[str, Any]]) -> float:
            c = sum(r["chain"].confusion for r in chosen)
            return float((np.trace(c[:, :4]) - c[0, :4].sum()) / c.sum())

        difference(f"{g}: chain minus always answering 'no damage'", gain(rs), [gain(redraw(rs)) for _ in range(1000)])
        wind = [r for r in rs if damage.kind_of(r["name"]) == "wind"]
        for title, metric in (("accuracy", accuracy), ("macro-F1", macro_f1)):
            if wind:

                def better(chosen: Sequence[Dict[str, Any]]) -> float:
                    return metric(*joined(chosen, "structural")) - metric(*joined(chosen, "overall"))

                difference(f"{g} wind ({len(wind)} pairs): structural minus overall, {title}", better(wind), [better(redraw(wind)) for _ in range(1000)])
    print("\nRecall by level, on xBD's own footprints: " + ", ".join(damage.LEVELS))
    out["recall"] = {}
    for g, rs in groups.items():
        proba, levels = joined(rs, "overall")
        recall = [float((proba.argmax(1)[levels == k] == k).mean()) if (levels == k).any() else float("nan") for k in range(4)]
        out["recall"][g] = recall
        print(f"  {g:10}" + "".join(f"  {v:.2f} (n={int((levels == k).sum())})" for k, v in enumerate(recall)))

    print("\nBy disaster (few pairs each: read the order, not the second digit)")
    print(f"  {'':22} {'':9} {'pairs':>5} {'buildings':>9} {'undamaged':>9} {'found':>6} {'real':>6} {'grade|found':>11} {'right of all':>12}")
    for g in groups:
        for name, rs in sorted(by_disaster[g].items()):
            m = evaluation.metrics([r["chain"] for r in rs])
            levels = np.concatenate([r["levels"] for r in rs])
            out["by_disaster"][name] = {"group": g, "pairs": len(rs), "undamaged": float((levels == 0).mean()), **m}
            print(
                f"  {name:22} {g:9} {len(rs):>5} {len(levels):>9} {(levels == 0).mean():>9.2f} {m['found_recall']:>6.2f} {m['found_precision']:>6.2f}"
                f" {m['grade_accuracy_on_found']:>11.2f} {m['end_to_end_accuracy']:>12.2f}"
            )
    return out


def main() -> None:
    import pyarrow.parquet as pq

    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", type=Path, default=Path(".local/xbd/fresh"))
    parser.add_argument("--trained", type=Path, default=Path(".local/datasets/xbd-pairs"), help="the pair dataset the models were built from")
    parser.add_argument("--shards", nargs="+", help="score only shards whose name starts with one of these, and skip the report")
    parser.add_argument("--limit", type=int, default=0, help="first N pairs of each shard, for a quick look")
    parser.add_argument("--detector", default="building-detector-xbd-outlines")
    parser.add_argument("--decoder", default="sam-buildings-xbd")
    parser.add_argument("--classifier", default="building-damage-xbd-context-e4")
    parser.add_argument("--structural", default="building-damage-structural")
    parser.add_argument("--truth", choices=("outlines", "regions"), default="outlines", help="each building's own outline, or footprint regions where touching buildings are one")
    parser.add_argument("--out", type=Path, default=Path(".local/xbd/unseen.json"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.classifier.startswith("building-damage-xbd-events"):  # trained on the very disasters this calls unseen
        raise SystemExit(f"{args.classifier} has trained on disasters this script reports as unseen; use experiments/score_events.py")

    shards = [p for p in sorted(args.fresh.glob("*.parquet")) if not args.shards or p.name.startswith(tuple(args.shards))]
    if not shards:
        sys.exit(f"no matching shards in {args.fresh}; the manual says which to download")
    used = used_pairs(args.trained)
    for shard in shards:
        refuse_used(pq.read_table(shard, columns=["image_name"])["image_name"].to_pylist(), sum(used.values(), []))

    detector, detector_meta, v1 = registered(args.detector, "detector_weights")
    decoder, decoder_meta, v2 = registered(args.decoder, "decoder_weights")
    overall, _, v3 = registered(args.classifier, "classifier_weights")
    structural, _, v4 = registered(args.structural, "classifier_weights")
    device = modeling.pick_device(args.device)
    models = {
        "finder": segment.Segmenter.from_weights(detector, decoder_meta.get("base_model", "facebook/sam-vit-base"), decoder, args.device),
        "threshold": segment.confidence(detector_meta, 0.6),
        "overall": damage.load_classifier(overall).to(device),
        "structural": damage.load_classifier(structural).to(device),
    }
    versions = {args.detector: v1, args.decoder: v2, args.classifier: v3, args.structural: v4}
    label = "-".join(f"{name}-v{number}" for name, number in versions.items()) + f"-{segment.WINDOWING}"
    folder = args.fresh / "scores" / label
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{versions}, confidence {models['threshold']}", flush=True)

    records = [r for shard in shards for r in score_shard(shard, folder / f"{shard.stem}.pkl", models, args.limit)]
    if not args.shards:
        figures = report([{"name": r["name"], **r[args.truth]} for r in records], {damage.disaster_of(n) for n in used["train"]})
        args.out.write_text(json.dumps({"models": versions, "truth": args.truth, "shards": [s.name for s in shards], **figures}, indent=2, default=float))
        print(f"\nwritten to {args.out}")
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
