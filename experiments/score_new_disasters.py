"""How does the app do on disasters outside xBD? For reporting only: never train on these pairs or choose a setting with them.

    uv run python experiments/fetch_new_disasters.py     # once, 1.7 GB
    uv run python experiments/score_new_disasters.py     # finding the buildings is the slow part, and is cached

The served damage classifier has seen all nineteen xBD disasters, so on xBD a new disaster can only be graded by sister models. Here the
served models themselves meet something new:

- Hurricane Ida (Ida-BD, 87 pairs near New Orleans): people outlined and graded every building by xBD's rules. The whole chain is scored.
- The Turkey earthquake and Texas tornadoes (EBD): a model trained on xBD drew the labels and people checked them, so they may share our
  models' mistakes. Outlines there are blocks of houses, or shifted by metres, so finding is not scored: only grades, on EBD's own outlines.

In one of Ida-BD's two areas the before images sit about 7 px off the after images, and the labels follow the after images. The app needs
pairs that line up, so each area's before images are moved by the one offset that fits its image pairs best (`offset`; it looks at neither
labels nor predictions). "as delivered" is the score without that.

Labels are rasters, where touching buildings are one. For comparison the fresh xBD pairs of score_unseen.py are scored against
footprint rasters too, by the served classifier (familiar) and its sisters (unseen), as in score_finder.py.
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Sequence, Tuple

import numpy as np

from experiments.score_events import ROOT, SHOWN, find_buildings, held_out_by
from experiments.score_finder import marks
from experiments.score_unseen import save, used_pairs, without_ungraded
from sam_plat import damage, evaluation, modeling, segment

EVENTS = ("EARTHQUAKE-TURKEY", "TEXAS-TORNADOES")


class Pair(NamedTuple):
    name: str
    before: Any
    after: Any
    footprint: np.ndarray
    levels: np.ndarray


def read_pairs(folder: Path) -> Iterator[Pair]:
    """Pairs stored as images/ and masks/ of <name>_pre_disaster.png and <name>_post_disaster.png, as both sets are."""
    from PIL import Image

    for path in sorted((folder / "images").glob("*_pre_disaster.png")):
        name = path.name.removesuffix("_pre_disaster.png")
        files = [folder / part / f"{name}_{when}_disaster.png" for part in ("images", "masks") for when in ("pre", "post")]
        before, after, footprint, levels = (Image.open(f) for f in files)
        yield Pair(name, before.convert("RGB"), after.convert("RGB"), np.asarray(footprint), np.asarray(levels))


def offset(before: Any, after: Any, reach: int = 20) -> Tuple[int, int]:
    """How far (dx, dy) to move the before image so that it lies on the after image, from their fine detail alone.

    The app's own sam_plat/align.py came later and differs by a pixel or two; this stays as it was when the scores were made.
    """
    from scipy import ndimage

    grey = [np.asarray(image.convert("L")).astype(float) for image in (before, after)]
    a, b = (np.fft.fft2(ndimage.gaussian_filter(g, 1) - ndimage.gaussian_filter(g, 8)) for g in grey)
    fit = np.roll(np.fft.ifft2(b * np.conj(a)).real, (reach, reach), (0, 1))[: 2 * reach + 1, : 2 * reach + 1]
    dy, dx = np.unravel_index(fit.argmax(), fit.shape)
    return int(dx) - reach, int(dy) - reach


def moved(image: Any, by: Tuple[int, int]) -> Any:
    """The image moved by (dx, dy) pixels, black where nothing moved in."""
    from PIL import Image

    out = Image.new("RGB", image.size)
    out.paste(image, by)
    return out


def area_of(name: str) -> str:
    """'AOI3-tile_1-8' -> 'AOI3': tiles of one area come from the same pair of satellite images."""
    return name.split("-")[0]


def area_offsets(pairs: Iterator[Pair]) -> Dict[str, Tuple[int, int]]:
    """One offset per area, the median over its tiles: a tile of forest or cloud is no guide by itself."""
    by_area: Dict[str, List[Tuple[int, int]]] = {}
    for pair in pairs:
        by_area.setdefault(area_of(pair.name), []).append(offset(pair.before, pair.after))
    return {area: tuple(int(v) for v in np.round(np.median(found, axis=0))) for area, found in by_area.items()}


def pictured(pair: Pair) -> np.ndarray:
    """Where both images show something: both sets have tiles that run off the edge of a satellite's strip and are black there."""
    return (np.asarray(pair.before).max(-1) > 0) & (np.asarray(pair.after).max(-1) > 0)


def in_picture(buildings: Sequence[segment.Instance], seen: np.ndarray) -> List[bool]:
    """Which buildings lie mostly where both images show something. One that does not can be neither graded nor counted as a false alarm."""
    return [bool(seen[b.box[1] : b.box[3], b.box[0] : b.box[2]][b.mask].mean() > 0.5) for b in buildings]


def labelled(pair: Pair, seen: np.ndarray) -> List[Tuple[segment.Instance, int]]:
    truth = damage.labelled_buildings(pair.footprint, pair.levels)
    return [t for t, keep in zip(truth, in_picture([b for b, _ in truth], seen)) if keep]


def ranking(proba: np.ndarray, levels: np.ndarray) -> float:
    """The chance that a damaged building is given more chance of damage than an intact one: 0.5 is guessing. Needs no threshold."""
    from scipy.stats import rankdata

    damaged, ranks = levels > 0, rankdata(1 - proba[:, 0])
    n, m = damaged.sum(), (~damaged).sum()
    return float((ranks[damaged].sum() - n * (n + 1) / 2) / (n * m)) if n and m else float("nan")


def grade(model: Any, before: Any, after: Any, buildings: Sequence[segment.Instance]) -> np.ndarray:
    if not buildings:
        return np.zeros((0, len(damage.LEVELS)))
    return damage.predict_proba(model, np.stack([damage.crop_pair(before, after, b.box, model.crop, footprint=b) for b in buildings]))


class Scores:
    """The chain on one group of pairs."""

    def __init__(self) -> None:
        self.results: List[evaluation.PairResult] = []
        self.marked: List[Tuple[np.ndarray, int]] = []

    def add(self, truth: Sequence[Tuple[segment.Instance, int]], buildings: Sequence[segment.Instance], proba: np.ndarray) -> None:
        score = lambda grades: evaluation.score_pair([b for b, _ in truth], [k for _, k in truth], buildings, grades)
        self.results.append(score(proba.argmax(1)))
        seen = marks(proba)
        self.marked.append((score(seen).confusion, int((seen == 1).sum())))

    def report(self) -> Dict[str, Any]:
        c = sum(r.confusion for r in self.results)
        seen, marked = sum(m for m, _ in self.marked), sum(n for _, n in self.marked)
        rng = np.random.default_rng(0)

        def gain(results: Sequence[evaluation.PairResult]) -> float:
            total = sum(r.confusion for r in results)
            return float((np.trace(total[:, :4]) - total[0, :4].sum()) / total.sum())

        draws = [gain([self.results[i] for i in rng.integers(0, len(self.results), len(self.results))]) for _ in range(1000)]
        return {
            "pairs": len(self.results),
            **evaluation.bootstrap(self.results, rounds=1000),
            "always_undamaged": float(c[0, :4].sum() / c.sum()),
            "gain_over_always_undamaged": (gain(self.results), *map(float, np.percentile(draws, [2.5, 97.5]))),
            "confusion": c.tolist(),
            "recall_by_level": (np.diag(c[:, :4]) / np.maximum(c.sum(1), 1)).tolist(),
            "found_by_level": (c[:, :4].sum(1) / np.maximum(c.sum(1), 1)).tolist(),
            "worth_checking": {"marked": marked, "damaged": int(seen[1:, 1].sum()), "graded_damaged": seen[:, 2].tolist(), "marked_by_level": seen[:, 1].tolist()},
        }


def main() -> None:
    from datasets import load_dataset

    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", type=Path, default=Path(".local/new"))
    parser.add_argument("--fresh", type=Path, default=Path(".local/xbd/fresh"))
    parser.add_argument("--trained", type=Path, default=Path(".local/datasets/xbd-pairs"))
    parser.add_argument("--detector", default="building-detector-xbd-outlines")
    parser.add_argument("--decoder", default="sam-buildings-xbd")
    parser.add_argument("--classifier", default="building-damage-xbd-events", help="with its -a and -b versions")
    parser.add_argument("--structural", default="building-damage-structural")
    parser.add_argument("--find-only", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    weights, meta, v1 = registered(args.detector, "detector_weights")
    decoder, decoder_meta, v2 = registered(args.decoder, "decoder_weights")
    threshold = segment.confidence(meta, 0.5)
    cache = args.new / f"found-{args.detector}-v{v1}-{args.decoder}-v{v2}-{segment.WINDOWING}-{threshold}.pkl"
    found: Dict[str, List[segment.Instance]] = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    offsets = area_offsets(read_pairs(args.new / "ida"))
    print(f"before images moved by {offsets}", flush=True)
    lined_up = lambda pair: pair._replace(name=f"{pair.name}{offsets[area_of(pair.name)]}", before=moved(pair.before, offsets[area_of(pair.name)]))
    finder, start = None, time.time()
    for n, pair in enumerate((p for pair in read_pairs(args.new / "ida") for p in (pair, lined_up(pair))), 1):
        if pair.name in found:
            continue
        if pair.name.endswith("(0, 0)"):
            found[pair.name] = found[pair.name.removesuffix("(0, 0)")]
            continue
        finder = finder or segment.Segmenter.from_weights(weights, decoder_meta.get("base_model", "facebook/sam-vit-base"), decoder, args.device)
        found[pair.name] = finder.instances(finder.analyze(pair.before), threshold)
        if n % 10 == 0:
            save(cache, found)
            print(f"  {n} images, {time.time() - start:.0f} s", flush=True)
    save(cache, found)
    if args.find_only:
        sys.stdout.flush()
        os._exit(0)

    grader = held_out_by([ROOT / "configs" / f"{args.classifier.removeprefix('building-')}-{v}.yaml" for v in "ab"])
    device, versions, models = modeling.pick_device(args.device), {args.detector: v1, args.decoder: v2}, {}
    for name in {args.classifier, args.structural, *grader.values()}:
        data, _, versions[name] = registered(name, "classifier_weights")
        models[name] = damage.load_classifier(data).to(device)
    served = models[args.classifier]

    chain = {"ida as delivered": Scores(), "ida": Scores(), "ida AOI1": Scores(), "ida AOI3": Scores(), "xbd familiar": Scores(), "xbd unseen": Scores()}
    alone: Dict[str, Dict[str, List[np.ndarray]]] = {g: {"overall": [], "structural": [], "levels": []} for g in ("ida", *EVENTS)}

    def grade_labels(group: str, pair: Pair, truth: Sequence[Tuple[segment.Instance, int]]) -> None:
        buildings = [b for b, _ in truth]
        alone[group]["overall"].append(grade(served, pair.before, pair.after, buildings))
        alone[group]["structural"].append(grade(models[args.structural], pair.before, pair.after, buildings))
        alone[group]["levels"].append(np.array([k for _, k in truth], dtype=int))

    for groups, change in ((["ida as delivered"], lambda pair: pair), (["ida"], lined_up)):
        for pair in map(change, read_pairs(args.new / "ida")):
            seen = pictured(pair)
            truth = labelled(pair, seen)
            if not truth:
                continue
            buildings = [b for b, keep in zip(found[pair.name], in_picture(found[pair.name], seen)) if keep]
            proba = grade(served, pair.before, pair.after, buildings)
            for group in groups if change is not lined_up else [*groups, f"ida {area_of(pair.name)}"]:
                chain[group].add(truth, buildings, proba)
            if change is lined_up:
                grade_labels("ida", pair, truth)
    print("scored Hurricane Ida", flush=True)
    for event in EVENTS:
        for pair in read_pairs(args.new / "ebd" / event / event):
            truth = labelled(pair, pictured(pair))
            if truth:
                grade_labels(event, pair, truth)
        print(f"scored {event}", flush=True)

    familiar = {damage.disaster_of(n) for n in used_pairs(args.trained)["train"]}
    for shard in sorted(args.fresh.glob("*.parquet")):
        cached = find_buildings(shard, args.fresh / "found", args)
        for row in load_dataset("parquet", data_files=str(shard), split="train"):
            truth = damage.labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"]))
            if not truth:
                continue
            disaster = damage.disaster_of(row["image_name"])
            group, model = ("xbd familiar", served) if disaster in familiar else ("xbd unseen", models[grader[disaster]])
            buildings = without_ungraded(cached[row["image_name"]], np.asarray(row["t2_mask"]))
            chain[group].add(truth, buildings, grade(model, row["t1_image"].convert("RGB"), row["t2_image"].convert("RGB"), buildings))
        print(f"scored {shard.stem}", flush=True)

    out: Dict[str, Any] = {"models": versions, "chain": {g: s.report() for g, s in chain.items()}, "grades_alone": {}}
    print("\nThe whole chain; 95% ranges resample pairs\n" + " " * 34 + "".join(f"{g:>22}" for g in chain))
    for key in ("pairs", "buildings"):
        print(f"  {key:32}" + "".join(f"{np.ravel(r[key])[0]:>22.0f}" for r in out["chain"].values()))
    for key, title in [*SHOWN, ("found_precision", "returned that are real"), ("outline_iou", "outline IoU, of the found"), ("gain_over_always_undamaged", "grades minus always 'no damage'")]:
        print(f"  {title:32}" + "".join(f"{v:.3f} ({a:.2f}, {b:.2f})".rjust(22) for v, a, b in (r[key] for r in out["chain"].values())))
    print(f"  {'always no damage would get':32}" + "".join(f"{r['always_undamaged']:>22.3f}" for r in out["chain"].values()))
    for k, level in enumerate(damage.LEVELS):
        cells = ((r["found_by_level"][k], r["recall_by_level"][k], sum(r["confusion"][k])) for r in out["chain"].values())
        print(f"  {'found / right: ' + level:32}" + "".join(f"{a:.2f} / {b:.2f} of {n}".rjust(22) for a, b, n in cells))
    for group, r in out["chain"].items():
        w = r["worth_checking"]
        extra = ", ".join(f"{level} {(w['graded_damaged'][k] / max(sum(r['confusion'][k]), 1)):.2f} -> {((w['graded_damaged'][k] + w['marked_by_level'][k]) / max(sum(r['confusion'][k]), 1)):.2f}" for k, level in enumerate(damage.LEVELS) if k)
        print(f"  worth checking, {group}: {w['marked']} marked, {w['damaged']} of them damaged; drawn to attention: {extra}")

    print("\nGrades alone, on the labels' own outlines (EBD's labels are partly a model's)")
    for group, parts in alone.items():
        levels = np.concatenate(parts["levels"])
        out["grades_alone"][group] = {"buildings": np.bincount(levels, minlength=4).tolist()}
        print(f"  {group}: {np.bincount(levels, minlength=4).tolist()} buildings by level; always 'no damage' is right for {(levels == 0).mean():.3f}")
        for view in ("overall", "structural"):
            proba = np.concatenate(parts[view])
            guess = proba.argmax(1)
            severe = levels >= 2
            figures = {
                "accuracy": float((guess == levels).mean()),
                "ranking": ranking(proba, levels),
                "recall_by_level": [float((guess[levels == k] == k).mean()) if (levels == k).any() else float("nan") for k in range(4)],
                "severe_recall": float((guess[severe] >= 2).mean()),
                "severe_precision": float(severe[guess >= 2].mean()) if (guess >= 2).any() else float("nan"),
            }
            out["grades_alone"][group][view] = figures
            print(f"    {view:11}" + "  ".join(f"{k} {np.round(v, 3)}" for k, v in figures.items()))
    (args.new / "scores.json").write_text(json.dumps(out, indent=2, default=float))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
