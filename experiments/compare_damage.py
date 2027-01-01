"""Is the damage classifier trained with EBD's two hurricanes better than the served one? Decided here, before Hurricane Ida is scored.

    uv run python -m experiments.compare_damage

On the areas of Hurricane Delta held out by prepare_ebd_buildings.py, and on xBD's validation buildings. The rules, set before training:

1. more of Delta's damaged buildings are graded as damaged, with the 95% range (resampling tiles) above zero;
2. at most 2 points more of Delta's intact buildings are called damaged;
3. on xBD, accuracy and macro-F1 each lose at most 1 point.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from sam_plat import damage, modeling
from sam_plat.platform import LOCAL_DIR


def gain(new: np.ndarray, old: np.ndarray, tiles: np.ndarray, rounds: int = 2000) -> Tuple[float, float, float]:
    """Mean difference of two yes/no columns, with a 95% range that resamples whole tiles."""
    names, where = np.unique(tiles, return_inverse=True)
    difference = np.bincount(where, new.astype(float) - old.astype(float), len(names))
    size = np.bincount(where, minlength=len(names))
    pick = np.random.default_rng(0).integers(0, len(names), (rounds, len(names)))
    draws = difference[pick].sum(1) / size[pick].sum(1)
    return (float(difference.sum() / size.sum()), *map(float, np.percentile(draws, [2.5, 97.5])))


def verdict(damaged: Tuple[float, float, float], intact: float, xbd: Dict[str, float]) -> List[str]:
    """The rules that fail; none means the new classifier may go on."""
    failed = []
    if damaged[1] <= 0:
        failed.append("no clear gain on Delta's damaged buildings")
    if intact > 0.02:
        failed.append("too many more intact buildings called damaged")
    failed += [f"xBD {name} fell by more than a point" for name, change in xbd.items() if change < -0.01]
    return failed


def main() -> None:
    from sam_plat.web import registered

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=LOCAL_DIR / "datasets" / "xbd-ebd-buildings")
    parser.add_argument("--served", default="building-damage-xbd-events")
    parser.add_argument("--new", default="building-damage-xbd-ebd")
    parser.add_argument("--served-only", action="store_true")
    args = parser.parse_args()

    held = np.load(args.data / "delta-held-out.npz")
    levels, tarps, tiles = held["levels"], held["tarps"], held["tiles"]
    stored = np.load(args.data / "validation.npz")["levels"].astype(int)
    crops = np.load(args.data / "validation.npy", mmap_mode="r")
    delta, xbd = {}, {}
    for name in [args.served] if args.served_only else [args.served, args.new]:
        model = damage.load_classifier(registered(name, "classifier_weights")[0]).to(modeling.pick_device())
        delta[name] = damage.predict_proba(model, held["crops"])
        xbd[name] = damage.scores(damage.predict_proba(model, crops), stored)
        called = delta[name].argmax(1) > 0
        noticed = called | (1 - delta[name][:, 0] >= damage.WORTH_CHECKING)
        print(f"{name}\n  Delta: damaged called damaged {called[levels > 0].mean():.3f} (or marked {noticed[levels > 0].mean():.3f}), tarps {called[tarps].mean():.3f} ({noticed[tarps].mean():.3f}), "
              f"intact called damaged {called[levels == 0].mean():.3f} ({noticed[levels == 0].mean():.3f}), grade right {(delta[name].argmax(1) == levels).mean():.3f}")  # fmt: skip
        print("  by level, called damaged: " + ", ".join(f"{n} {called[levels == k].mean():.2f}" for k, n in enumerate(damage.LEVELS)))
        print("  xBD: " + ", ".join(f"{k} {v:.3f}" for k, v in xbd[name].items()), flush=True)
    if not args.served_only:
        called = {n: p.argmax(1) > 0 for n, p in delta.items()}
        change = lambda rows: gain(called[args.new][rows], called[args.served][rows], tiles[rows])
        damaged, intact, blue = change(levels > 0), change(levels == 0), change(tarps)
        for title, (value, low, high) in (("damaged", damaged), ("tarps", blue), ("intact", intact)):
            print(f"called damaged, new - served, {title}: {value:+.3f} ({low:+.3f} to {high:+.3f})")
        failed = verdict(damaged, intact[0], {k: xbd[args.new][k] - xbd[args.served][k] for k in ("accuracy", "macro_f1")})
        print("passes" if not failed else "fails: " + "; ".join(failed))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
