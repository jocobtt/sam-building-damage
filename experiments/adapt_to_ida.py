"""Do 200 graded buildings fix the grades on Hurricane Ida, as they did on Delta? One look, with the rules fixed beforehand.

    uv run python -m experiments.adapt_to_ida           # prints the plan and reads nothing of Ida
    uv run python -m experiments.adapt_to_ida --look    # the one look; about 20 minutes

Run score_new_disasters.py (its found buildings are used) and `adapt_to_event.py --repeats` first; this refuses unless the repeats held.
Everything here was settled on Hurricane Delta (experiments/adapt_to_event.py) or from Ida's file names, before any of it ran on Ida:

- The served classifier is fine-tuned whole, with the steps and rates used on Delta. Nothing is tuned on Ida.
- Ida-BD has two areas, from different satellite images. Labels come from one and the scores from the other, then the other way round.
- What is graded: up to 8 buildings from each image, images in random order, going round again if that is not enough. On Delta whole tiles held
  about 8, so 200 labels covered some 25 places. An Ida image holds far more, and whole ones would cover one or two.
- Only buildings the served finder outlines are graded or scored, cut from its boxes with the before images moved by area, as in
  score_new_disasters.py. Missed buildings are not counted, so these are scores of the grades and not of the whole chain.

It passes if at 200 labels, averaged over both directions and the draws, AUROC rises by at least 0.05, the 95% range (resampling images and
draws) is above zero, and it rises in both directions. 50 and 500 labels are for the curve only. After this Ida is no longer an unseen
disaster for a classifier adapted here, and the result is not to be improved by trying again: it refuses to run twice.
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from experiments.adapt_to_event import DECIDING, LEAST_GAIN, SERVED, Group, auroc, fine_tune, log_odds, report
from sam_plat import damage, modeling
from sam_plat.platform import LOCAL_DIR

DRAWS = {50: 3, DECIDING: 5, 500: 3}  # sets of graded buildings, by number of labels
PER_IMAGE = 8


def few_from_each(n: int, images: np.ndarray, rng: np.random.Generator, each: int = PER_IMAGE) -> np.ndarray:
    """Up to `each` buildings from one image after another, then round again, until there are `n`."""
    if n > len(images):
        raise ValueError(f"{n} buildings to grade, and only {len(images)} there")
    waiting = [rng.permutation(np.flatnonzero(images == name)) for name in rng.permutation(np.unique(images))]
    out: List[int] = []
    while len(out) < n:
        for rows in waiting:
            out += rows[:each].tolist()
        waiting = [rows[each:] for rows in waiting]
    return np.array(out[:n])


def combined_gain(parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], rounds: int = 1000) -> Tuple[float, float, float]:
    """Mean rise in AUROC over the areas, each (draws x buildings, served, damaged, images), with a 95% range resampling images and draws."""
    rng = np.random.default_rng(0)
    members = [[np.flatnonzero(images == name) for name in np.unique(images)] for *_, images in parts]

    def rise(part: Any, rows: np.ndarray, draws: Any) -> float:
        adapted, served, damaged, _ = part
        return float(np.mean([auroc(adapted[d][rows], damaged[rows]) for d in draws]) - auroc(served[rows], damaged[rows]))

    value = float(np.mean([rise(p, np.arange(len(p[1])), range(len(p[0]))) for p in parts]))
    sampled = []
    for _ in range(rounds):
        one = [rise(p, np.concatenate([m[k] for k in rng.integers(0, len(m), len(m))]), rng.integers(0, len(p[0]), len(p[0]))) for p, m in zip(parts, members)]
        sampled.append(np.mean(one))
    return (value, *map(float, np.nanpercentile(sampled, [2.5, 97.5])))


def passes(both: Tuple[float, float, float], each: List[float]) -> bool:
    return both[0] >= LEAST_GAIN and both[1] > 0 and min(each) > 0


def ida(folder: Path, crop: damage.Crop) -> Dict[str, Group]:
    """Each area's buildings that the served finder outlined: crops, levels and images."""
    from experiments.prepare_ebd_buildings import agreed
    from experiments.score_new_disasters import area_of, area_offsets, in_picture, labelled, moved, pictured, read_pairs

    caches = list(folder.glob("found-*.pkl"))
    if len(caches) != 1:
        raise SystemExit(f"expected one file of found buildings in {folder}, not {len(caches)}: run experiments/score_new_disasters.py")
    found = pickle.loads(caches[0].read_bytes())
    offsets = area_offsets(read_pairs(folder / "ida"))
    parts: Dict[str, List[Tuple[np.ndarray, int, str]]] = {}
    for pair in read_pairs(folder / "ida"):
        area = area_of(pair.name)
        by = offsets[area]
        pair = pair._replace(name=f"{pair.name}{by}", before=moved(pair.before, by))
        seen = pictured(pair)
        buildings = [b for b, keep in zip(found[pair.name], in_picture(found[pair.name], seen)) if keep]
        boxes = np.array([b.box for b in buildings], dtype=float).reshape(-1, 4)
        for box, level, _ in agreed(boxes, labelled(pair, seen)):
            parts.setdefault(area, []).append((damage.crop_pair(pair.before, pair.after, tuple(box), crop), level, pair.name))
    return {area: Group(np.stack([c for c, _, _ in p]), np.array([k for _, k, _ in p]), np.array([n for *_, n in p])) for area, p in parts.items()}


def experiment(areas: Dict[str, Group], weights: bytes, kept: Path, **tuning: Any) -> Dict[str, Any]:
    """Labels from each area in turn, scores on the other."""
    model = damage.load_classifier(weights).to(modeling.pick_device())
    if len(areas) != 2:
        raise ValueError(f"needs two areas, not {sorted(areas)}")
    served = {a: log_odds(damage.predict_proba(model, g.crops)) for a, g in areas.items()}
    out: Dict[str, Any] = {"served": {}, "adapted": {}}
    first, second = sorted(areas)
    ways = ((first, second), (second, first))
    for _, area in ways:
        g = areas[area]
        out["served"][area] = report(f"{area}: served, 0 labels, {len(g.levels)} buildings", [served[area]], g.levels > 0)
    for budget, draws in DRAWS.items():
        parts, result = [], {}
        for source, target in ways:
            pool, test, scores = areas[source], areas[target], []
            for d in range(draws):
                file = kept / f"ida-{source}-{budget}-{d}.npy"
                if not file.exists():
                    rows = few_from_each(budget, pool.tiles, np.random.default_rng([budget, d]))
                    np.save(file, log_odds(damage.predict_proba(fine_tune(weights, pool.crops[rows], pool.levels[rows], d, **tuning), test.crops)))
                scores.append(np.load(file))
            result[target] = report(f"{target}: {budget} labels from {source}", scores, test.levels > 0)
            result[target]["gain"] = result[target]["auroc"] - out["served"][target]["auroc"]
            parts.append((np.stack(scores), served[target], test.levels > 0, test.tiles))
        result["gain"] = combined_gain(parts)
        print("  AUROC, adapted - served, both: {:+.3f} ({:+.3f} to {:+.3f})".format(*result["gain"]), flush=True)
        out["adapted"][str(budget)] = result
    deciding = out["adapted"][str(DECIDING)]
    out["passed"] = passes(deciding["gain"], [deciding[a]["gain"] for a in areas])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--look", action="store_true", help="spend the one look at Ida")
    parser.add_argument("--new", type=Path, default=Path(".local/new"))
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "adapt")
    args = parser.parse_args()
    if not args.look:
        print(__doc__)
        return
    result, repeats = args.out / "ida.json", args.out / "repeats.json"
    if result.exists():
        raise SystemExit(f"Ida has had its look: {result}")
    if not repeats.exists() or not json.loads(repeats.read_text())["holds"]:
        raise SystemExit("the gain on Delta has not held on the repeated trainings (adapt_to_event.py --repeats), so Ida stays closed")

    from sam_plat.web import registered

    weights, _, number = registered(SERVED, "classifier_weights")
    out = experiment(ida(args.new, damage.load_classifier(weights).crop), weights, args.out)
    print("passes" if out["passed"] else "fails: write it down, and do not try again on Ida")
    result.write_text(json.dumps({"served_version": number, **out}, indent=2))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
