"""Does the classifier trained with two more hurricanes help on a third? Its one look at Hurricane Ida, beside the served classifier.

    uv run python -m experiments.score_hurricane_option

Run score_new_disasters.py first: its found buildings and its line-up are used, so only the classifier differs. The bar, set beforehand: clearly
more of Ida's damaged buildings graded as damaged (95% range, resampling pairs, above zero), and at most 2 points more intact ones called damaged.
For reporting only: do not choose a setting with this.
"""

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from experiments.score_new_disasters import Scores, area_of, area_offsets, grade, in_picture, labelled, moved, pictured, read_pairs
from sam_plat import damage, modeling
from sam_plat.web import registered

SERVED, NEW = "building-damage-xbd-events", "building-damage-xbd-ebd"
EXTRA = 0.5  # added to the new one's lean toward "no damage"; chosen on Hurricane Delta (docs/evaluation.md, section 13)


def called(confusions: np.ndarray, rows: slice) -> np.ndarray:
    """(pairs, 2): labelled buildings of these levels graded as damaged, and all of them, missed ones included."""
    return np.stack([confusions[:, rows, 1:4].sum((1, 2)), confusions[:, rows].sum((1, 2))], axis=1)


def difference(new: np.ndarray, old: np.ndarray, rounds: int = 2000) -> Tuple[float, float, float]:
    """new - old in the share graded as damaged, with a 95% range that resamples pairs."""
    share = lambda x: x[..., 0].sum(-1) / x[..., 1].sum(-1)
    pick = np.random.default_rng(0).integers(0, len(new), (rounds, len(new)))
    return (float(share(new) - share(old)), *map(float, np.percentile(share(new[pick]) - share(old[pick]), [2.5, 97.5])))


def main() -> None:
    folder = Path(".local/new")
    (cache,) = folder.glob("found-*.pkl")
    found = pickle.loads(cache.read_bytes())
    offsets = area_offsets(read_pairs(folder / "ida"))
    models, scores = {}, {name: Scores() for name in (SERVED, NEW)}
    for name in scores:
        models[name] = damage.load_classifier(registered(name, "classifier_weights")[0]).to(modeling.pick_device())
    models[NEW].undamaged_bias += EXTRA
    for pair in read_pairs(folder / "ida"):
        by = offsets[area_of(pair.name)]
        pair = pair._replace(name=f"{pair.name}{by}", before=moved(pair.before, by))
        seen = pictured(pair)
        truth = labelled(pair, seen)
        if not truth:
            continue
        buildings = [b for b, keep in zip(found[pair.name], in_picture(found[pair.name], seen)) if keep]
        for name, model in models.items():
            scores[name].add(truth, buildings, grade(model, pair.before, pair.after, buildings))

    out: Dict[str, Dict] = {}
    confusions = {name: np.stack([r.confusion for r in s.results]) for name, s in scores.items()}
    for name, s in scores.items():
        r = out[name] = s.report()
        c, w = confusions[name].sum(0), r["worth_checking"]
        damaged = c[1:].sum()
        marked = (sum(w["graded_damaged"][1:]) + sum(w["marked_by_level"][1:])) / damaged
        print(f"{name}: damaged graded damaged {c[1:, 1:4].sum() / damaged:.3f} (or marked {marked:.3f}), intact called damaged {c[0, 1:4].sum() / c[0].sum():.3f}, "
              f"severe flagged severe {c[2:, 2:4].sum() / c[2:].sum():.3f}, grade right {r['end_to_end_accuracy'][0]:.3f}, always 'no damage' {r['always_undamaged']:.3f}, "
              f"called damaged that are {c[1:, 1:4].sum() / c[:, 1:4].sum():.3f} (of the labelled)\n{c.tolist()}")  # fmt: skip
    results: List[Tuple[float, float, float]] = []
    for title, rows in (("damaged", slice(1, 4)), ("intact", slice(0, 1))):
        results.append(difference(called(confusions[NEW], rows), called(confusions[SERVED], rows)))
        print(f"{title} called damaged, new - served: " + "{:+.3f} ({:+.3f} to {:+.3f})".format(*results[-1]))
    passed = results[0][1] > 0 and results[1][0] <= 0.02
    print("passes" if passed else "fails")
    (folder / "hurricane-option.json").write_text(json.dumps({**out, "differences": results, "passed": passed}, indent=2, default=float))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
