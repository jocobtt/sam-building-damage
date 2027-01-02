"""Does averaging three trainings of the served damage classifier grade a new storm better than one training does? It needs no labels.

    uv run python -m experiments.average_trainings

The three differ only in their seed (configs/damage-xbd-events.yaml, -repeat1, -repeat2). On Hurricane Delta they differed by 0.04 AUROC, with the
served one lowest (docs/evaluation.md, section 14), so which one is served is partly luck. The average is of their probabilities, each given equally.

The average is compared with the mean of the three scores, which is what one training is worth on average. Comparing it with the served one alone
would flatter it: that one is already known to be the weakest on Delta.

The rule, set before any average was scored. All of it must hold:

1. damaged buildings are ranked above intact ones better (AUROC) on Delta and on Laura, each with the 95% range (resampling tiles) above zero,
   and by at least 0.01 on average over the two;
2. as graded, in each storm, at most 1 point fewer damaged buildings are called damaged and at most 1 point more intact ones;
3. on xBD's validation buildings, accuracy and macro-F1 each lose at most 1 point.

No training of this recipe saw Delta or Laura. Used here are the crops prepare_ebd_buildings.py cut for training another recipe. Delta's held-out
areas, looked at several times before, are shown and decide nothing. The two storms hit the same coast weeks apart and their labels are partly a
model's, so this is less than two independent disasters. Nothing here reads `.local/new`, where Ida is.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

import numpy as np

from experiments.adapt_to_event import auroc, caught, to_check
from sam_plat import damage, modeling
from sam_plat.platform import LOCAL_DIR

TRAININGS = tuple("building-damage-xbd-events" + end for end in ("", "-repeat1", "-repeat2"))
DELTA, LAURA = "hurricane-delta", "hurricane-laura"
LEAST_GAIN = 0.01  # AUROC, averaged over the storms
MOST_LOST = 0.01


class Storm(NamedTuple):
    crops: np.ndarray
    levels: np.ndarray
    tiles: np.ndarray


def average(probabilities: Sequence[np.ndarray]) -> np.ndarray:
    return np.mean(probabilities, axis=0)


def over_one(one_by_one: Sequence[np.ndarray], damaged: np.ndarray, tiles: np.ndarray, rounds: int = 1000) -> Tuple[float, float, float]:
    """AUROC of the average minus the mean AUROC of its members, with a 95% range that resamples tiles."""
    names, where = np.unique(tiles, return_inverse=True)
    members = [np.flatnonzero(where == k) for k in range(len(names))]
    scores = [1 - p[:, 0] for p in one_by_one]
    together = 1 - average(one_by_one)[:, 0]
    rise = lambda rows: auroc(together[rows], damaged[rows]) - np.mean([auroc(s[rows], damaged[rows]) for s in scores])
    rng = np.random.default_rng(0)
    draws = [rise(np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])) for _ in range(rounds)]
    return (float(rise(np.arange(len(tiles)))), *map(float, np.nanpercentile(draws, [2.5, 97.5])))


def figures(proba: np.ndarray, levels: np.ndarray) -> Dict[str, float]:
    damaged, score, called = levels > 0, 1 - proba[:, 0], proba.argmax(1) > 0
    return {
        "auroc": auroc(score, damaged),
        "damaged_called_damaged": float(called[damaged].mean()),
        "intact_called_damaged": float(called[~damaged].mean()),
        "caught_at_5": caught(score, damaged),
        "to_check_80": to_check(score, damaged),
    }


def one_image_at_a_time(score: np.ndarray, damaged: np.ndarray, tiles: np.ndarray, share: float = 0.8) -> Dict[str, float]:
    """What the app's list does: buildings are put in order within each image that has both kinds, and each is read until `share` of its damage is seen.

    `to_check` is the part of those images' buildings that gets read, and `at_random` the part that would be in no particular order.
    """
    read = blind = total = pairs = right = images = 0.0
    for tile in np.unique(tiles):
        s, d = score[tiles == tile], damaged[tiles == tile]
        n = int(d.sum())
        if not n or n == len(d):
            continue
        wanted = int(np.ceil(share * n))
        read += np.searchsorted(np.cumsum(d[np.argsort(-s, kind="stable")]), wanted) + 1
        blind += wanted * (len(d) + 1) / (n + 1)  # the expected place of the wanted-th damaged building
        total, images = total + len(d), images + 1
        pairs += n * (len(d) - n)
        right += n * (len(d) - n) * auroc(s, d)
    return {"images": images, "auroc": right / pairs, "to_check": read / total, "at_random": blind / total}


def change(rows: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Each figure of the average, minus its mean over the three trainings."""
    return {k: v - float(np.mean([rows[name][k] for name in TRAININGS])) for k, v in rows["average"].items()}


def verdict(gains: Dict[str, Tuple[float, float, float]], storms: Dict[str, Dict[str, float]], xbd: Dict[str, float]) -> List[str]:
    """The parts of the rule that fail; none means the average may be served."""
    failed = [f"no clear gain in ranking on {name}" for name, gain in gains.items() if gain[1] <= 0]
    if np.mean([gain[0] for gain in gains.values()]) < LEAST_GAIN:
        failed.append(f"ranking gains less than {LEAST_GAIN} on average")
    for name, c in storms.items():
        if c["damaged_called_damaged"] < -MOST_LOST:
            failed.append(f"fewer damaged buildings called damaged on {name}")
        if c["intact_called_damaged"] > MOST_LOST:
            failed.append(f"more intact buildings called damaged on {name}")
    return failed + [f"xBD {k} fell by more than a point" for k in ("accuracy", "macro_f1") if xbd[k] < -MOST_LOST]


def laura_tiles(data: Path, ebd: Path, crops: np.ndarray) -> np.ndarray:
    """Each Laura crop's tile. prepare_ebd_buildings.py did not save them, so its cutting is repeated, and refused unless the crops come out the same."""
    import pickle

    from experiments.prepare_ebd_buildings import cut, read_pairs

    stored = pickle.loads((data / f"boxes-{LAURA}.pkl").read_bytes())
    if len(stored) != 1:
        raise SystemExit("boxes of more than one finder are cached; cannot tell which one the crops were cut with")
    boxes, size = next(iter(stored.values())), np.load(data / "train.npz")
    crop = damage.Crop(size=int(size["size"]), context=float(size["context"]))
    work = lambda pair: (pair.name, cut(pair, boxes.get(pair.name, np.zeros((0, 4))), crop)[0])
    with ThreadPoolExecutor(6) as workers:
        done = [(name, cuts) for name, cuts in workers.map(work, read_pairs(ebd)) if cuts]
    again = np.stack(sum((cuts for _, cuts in done), []))
    if not np.array_equal(again, crops):
        raise SystemExit("cutting Laura again gave different crops, so the tiles would be wrong: run experiments/prepare_ebd_buildings.py again")
    return np.array([name for name, cuts in done for _ in cuts])


def read_storms(args: argparse.Namespace) -> Dict[str, Storm]:
    stored, pixels, out = np.load(args.data / "train.npz"), np.load(args.data / "train.npy", mmap_mode="r"), {}
    for name in (DELTA, LAURA):
        rows = np.flatnonzero(stored["disasters"] == name)
        if not len(rows) or rows[-1] - rows[0] + 1 != len(rows):
            raise SystemExit(f"{args.data} has no unbroken run of {name}: run experiments/prepare_ebd_buildings.py again")
        crops = np.array(pixels[rows[0] : rows[-1] + 1])
        if name == DELTA:
            tiles = np.load(args.tiles)["pool"]
        else:
            file = args.out / "laura-tiles.npy"
            if not file.exists():
                np.save(file, laura_tiles(args.data, args.ebd, crops))
            tiles = np.load(file)
        if len(tiles) != len(rows):
            raise SystemExit(f"the tiles of {name} are from other crops: delete them")
        out[name] = Storm(crops, stored["levels"][rows].astype(int), tiles)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=LOCAL_DIR / "datasets" / "xbd-ebd-buildings")
    parser.add_argument("--ebd", type=Path, default=LOCAL_DIR / "ebd-candidates" / "HURRICANE-LAURA" / "HURRICANE-LAURA")
    parser.add_argument("--tiles", type=Path, default=LOCAL_DIR / "adapt" / "tiles.npz", help="written by adapt_to_event.py --prepare")
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "average")
    args = parser.parse_args()

    from sam_plat.web import registered

    args.out.mkdir(parents=True, exist_ok=True)
    storms = read_storms(args)
    held = np.load(args.data / "delta-held-out.npz")
    shown = {**storms, "delta, held out": Storm(held["crops"], held["levels"].astype(int), held["tiles"])}
    truth = np.load(args.data / "validation.npz")["levels"].astype(int)
    validation = np.load(args.data / "validation.npy", mmap_mode="r")

    proba: Dict[str, List[np.ndarray]] = {name: [] for name in (*shown, "xbd")}
    for name in TRAININGS:
        weights, _, number = registered(name, "classifier_weights")
        model, start, count = damage.load_classifier(weights).to(modeling.pick_device()), time.time(), 0
        for group, crops in (*((g, s.crops) for g, s in shown.items()), ("xbd", validation)):
            proba[group].append(damage.predict_proba(model, crops))
            count += len(crops)
        print(f"{name} v{number}: {1000 * (time.time() - start) / count:.1f} ms a building", flush=True)

    out: Dict[str, Any] = {"storms": {}, "gain": {}, "change": {}}
    for group, storm in shown.items():
        rows = {name: figures(p, storm.levels) for name, p in (*zip(TRAININGS, proba[group]), ("average", average(proba[group])))}
        out["storms"][group], out["change"][group] = rows, change(rows)
        out["gain"][group] = over_one(proba[group], storm.levels > 0, storm.tiles)
        print(f"\n{group}: {len(storm.levels)} buildings, {(storm.levels > 0).sum()} damaged, {len(np.unique(storm.tiles))} tiles{'' if group in storms else ' (decides nothing)'}")
        for name, r in rows.items():
            print(f"  {name:36}" + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))
        served = out.setdefault("one_image_at_a_time", {})[group] = one_image_at_a_time(1 - proba[group][0][:, 0], storm.levels > 0, storm.tiles)
        print("  the served one, one image at a time: " + "  ".join(f"{k} {v:.3f}" for k, v in served.items()))
        print("  average - one training, AUROC: {:+.4f} ({:+.4f} to {:+.4f})".format(*out["gain"][group]))
    rows = {name: damage.scores(p, truth) for name, p in (*zip(TRAININGS, proba["xbd"]), ("average", average(proba["xbd"])))}
    out["xbd"], out["change"]["xbd"] = rows, change(rows)
    print("\nxBD validation")
    for name, r in rows.items():
        print(f"  {name:36}" + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))

    failed = out["failed"] = verdict({g: out["gain"][g] for g in storms}, {g: out["change"][g] for g in storms}, out["change"]["xbd"])
    print(f"\nmean gain of the two storms: {np.mean([out['gain'][g][0] for g in storms]):+.4f}")
    print("passes" if not failed else "fails: " + "; ".join(failed))
    (args.out / "scores.json").write_text(json.dumps(out, indent=2))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
