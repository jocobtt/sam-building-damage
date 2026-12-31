"""How many graded buildings from a new disaster does it take to fix the grades there? Tried on Hurricane Delta.

    uv run python -m experiments.adapt_to_event --prepare    # once: which tile each crop came from, and the features. Trains nothing
    uv run python -m experiments.adapt_to_event              # small classifiers on frozen features
    uv run python -m experiments.adapt_to_event --finetune   # also the whole network, every setting; slow, kept in a cache, so it can be stopped
    uv run python -m experiments.adapt_to_event --repeats    # the chosen way on two more trainings of the served recipe; about 6 minutes

The served classifier has seen neither Delta nor Laura. Someone grades 50, 200 or 500 buildings in some areas of Delta; the classifier is
adapted with those labels only and scored on other areas (the ones prepare_ebd_buildings.py held out). Two questions are asked at once:

- how to adapt: a correction to the served score, learned on frozen features (the served network's, or `--backbone`'s), or fine-tuning it all;
- what to grade: buildings at random, whole tiles (as a person would, one image at a time), or buildings spread evenly over the served
  ranking. The top of the ranking is no use alone: in Delta's pool 196 of its first 200 are damaged, so it shows no intact roofs.

The rule, set before any of this was trained: the way that ranks best at 200 labels on half of the held-out areas is judged once on the other
half. It goes on to Hurricane Ida only if, averaged over the draws of labels, AUROC there rises by at least 0.05 with the 95% range (resampling
tiles) above zero. Otherwise stop, and write that down. Nothing here reads `.local/new`, where Ida is.

Held-out Delta has been looked at before (docs/evaluation.md, section 13), and shares its storm and satellite passes with the labels. That is the
use being tested, grading the rest of one event, and says nothing about the next one.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Sequence, Tuple

import numpy as np

from sam_plat import damage, modeling
from sam_plat.platform import LOCAL_DIR

SERVED = "building-damage-xbd-events"
EVENT = "hurricane-delta"
BUDGETS = (50, 200, 500)
DECIDING = 200  # labels at which the way is chosen and judged
LEAST_GAIN = 0.05  # AUROC
STRENGTHS = (0.01, 0.1, 1.0, 10.0)  # how firmly the correction is held near zero, chosen inside the graded buildings


class Group(NamedTuple):
    crops: np.ndarray
    levels: np.ndarray
    tiles: np.ndarray


# ---- scores ------------------------------------------------------------------------------


def auroc(score: np.ndarray, damaged: np.ndarray) -> float:
    """The chance that a damaged building scores above an intact one: 0.5 is guessing."""
    from scipy.stats import rankdata

    n, m = int(damaged.sum()), int((~damaged).sum())
    return float((rankdata(score)[damaged].sum() - n * (n + 1) / 2) / (n * m)) if n and m else float("nan")


def to_check(score: np.ndarray, damaged: np.ndarray, share: float = 0.8) -> float:
    """The share of all buildings a person must look at, worst first, to have seen `share` of the damaged ones."""
    seen = np.cumsum(damaged[np.argsort(-score, kind="stable")])
    return float((np.searchsorted(seen, share * damaged.sum()) + 1) / len(score))


def caught(score: np.ndarray, damaged: np.ndarray, false_alarms: float = 0.05) -> float:
    """The share of damaged buildings flagged when `false_alarms` of the intact ones are flagged too."""
    return float((score[damaged] > np.quantile(score[~damaged], 1 - false_alarms)).mean())


def gain(draws: np.ndarray, served: np.ndarray, damaged: np.ndarray, tiles: np.ndarray, rounds: int = 1000) -> Tuple[float, float, float]:
    """Rise in AUROC over the served score, averaged over the draws (draws, buildings), with a 95% range that resamples tiles and draws."""
    names, where = np.unique(tiles, return_inverse=True)
    members = [np.flatnonzero(where == k) for k in range(len(names))]
    rng = np.random.default_rng(0)
    rise = lambda rows, picked: np.mean([auroc(draws[d][rows], damaged[rows]) for d in picked]) - auroc(served[rows], damaged[rows])
    sampled = []
    for _ in range(rounds):
        rows = np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])
        sampled.append(rise(rows, rng.integers(0, len(draws), len(draws))))
    return (float(rise(np.arange(len(tiles)), range(len(draws)))), *map(float, np.nanpercentile(sampled, [2.5, 97.5])))


def passes(result: Tuple[float, float, float]) -> bool:
    return result[0] >= LEAST_GAIN and result[1] > 0


# ---- what to grade -----------------------------------------------------------------------


def at_random(n: int, tiles: np.ndarray, served: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(len(tiles), n, replace=False)


def whole_tiles(n: int, tiles: np.ndarray, served: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every building of one tile after another; the last tile is cut short at `n`."""
    return np.concatenate([np.flatnonzero(tiles == t) for t in rng.permutation(np.unique(tiles))])[:n]


def spread(n: int, tiles: np.ndarray, served: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One building from each of `n` equal steps of the served ranking."""
    return np.array([rng.choice(step) for step in np.array_split(np.argsort(served, kind="stable"), n)])


PICKS: Dict[str, Callable[..., np.ndarray]] = {"at random": at_random, "whole tiles": whole_tiles, "spread": spread}


# ---- how to adapt ------------------------------------------------------------------------


def fit_correction(features: np.ndarray, served: np.ndarray, damaged: np.ndarray, strength: float) -> Tuple[np.ndarray, float]:
    """Logistic regression that starts from the served log-odds: with no evidence the correction is zero and the served ranking stands."""
    from scipy.optimize import minimize
    from scipy.special import expit

    y, n = damaged.astype(float), len(damaged)

    def loss(p: np.ndarray) -> Tuple[float, np.ndarray]:
        z = served + features @ p[:-1] + p[-1]
        wrong = expit(z) - y
        value = np.logaddexp(0, z).sum() - y @ z + 0.5 * strength * n * p[:-1] @ p[:-1]
        return value / n, np.append(features.T @ wrong + strength * n * p[:-1], wrong.sum()) / n

    p = minimize(loss, np.zeros(features.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x
    return p[:-1], float(p[-1])


def choose_strength(features: np.ndarray, served: np.ndarray, damaged: np.ndarray, rng: np.random.Generator, folds: int = 5) -> float:
    """The strength with the lowest log loss on graded buildings left out in turn. The test areas are not consulted."""
    fold = rng.permutation(len(damaged)) % folds
    total = dict.fromkeys(STRENGTHS, 0.0)
    for strength in STRENGTHS:
        for k in range(folds):
            w, b = fit_correction(features[fold != k], served[fold != k], damaged[fold != k], strength)
            z = served[fold == k] + features[fold == k] @ w + b
            total[strength] += float((np.logaddexp(0, z) - damaged[fold == k] * z).sum())
    return min(total, key=total.get)


def scaled(pool: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Centred and scaled by the pool, which needs no labels, and shrunk so that a building's features have length about 1."""
    middle, size = pool.mean(0), pool.std(0) + 1e-6
    return tuple(((x - middle) / size / np.sqrt(pool.shape[1])).astype(np.float64) for x in (pool, test))


def fine_tune(weights: bytes, crops: np.ndarray, levels: np.ndarray, seed: int, steps: int = 150, batch: int = 32, rate: float = 1e-4) -> Any:
    """The whole served network on the graded buildings alone, for a fixed number of steps: too few labels to spare any for early stopping."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = damage.load_classifier(weights).to(modeling.pick_device())
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": rate / 3}, {"params": model.head.parameters(), "lr": rate}], weight_decay=1e-2)
    model.head.train()  # dropout; the backbone stays in eval mode, as a few dozen buildings would spoil its batch statistics
    for _ in range(steps):
        rows = rng.choice(len(crops), min(batch, len(crops)), replace=False)
        x = crops[rows]
        x = x[:, :, :, ::-1] if rng.integers(2) else x
        x = np.rot90(x, int(rng.integers(4)), axes=(2, 3))
        loss = torch.nn.functional.cross_entropy(model(damage.to_tensor(x).to(device)), torch.from_numpy(levels[rows].astype(np.int64)).to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


# ---- data --------------------------------------------------------------------------------


def log_odds(proba: np.ndarray) -> np.ndarray:
    """Of any damage."""
    none = np.clip(proba[:, 0], 1e-7, 1 - 1e-7)
    return np.log1p(-none) - np.log(none)


def crops_of(data: Path) -> Tuple[Group, Group]:
    """(the areas labels may come from, the held-out areas). The pool's tiles are blank until `prepare` has found them."""
    stored = np.load(data / "train.npz")
    rows = np.flatnonzero(stored["disasters"] == EVENT)
    if not len(rows) or rows[-1] - rows[0] + 1 != len(rows):
        raise SystemExit(f"{data} has no unbroken run of {EVENT}: run experiments/prepare_ebd_buildings.py again")
    crops = np.array(np.load(data / "train.npy", mmap_mode="r")[rows[0] : rows[-1] + 1])
    held = np.load(data / "delta-held-out.npz")
    return Group(crops, stored["levels"][rows].astype(int), np.full(len(rows), "")), Group(held["crops"], held["levels"].astype(int), held["tiles"])


def find_tiles(data: Path, ebd: Path, pool: Group, test: Group) -> Tuple[np.ndarray, np.ndarray]:
    """(each pool crop's tile, the held-out tiles used to choose). prepare_ebd_buildings.py did not save them, so its cutting is
    repeated, and refused unless every crop comes out the same."""
    import pickle

    from experiments.prepare_ebd_buildings import areas, cut, hold_out, read_pairs

    stored = pickle.loads((data / f"boxes-{EVENT}.pkl").read_bytes())
    if len(stored) != 1:
        raise SystemExit("boxes of more than one finder are cached; cannot tell which one the crops were cut with")
    boxes = next(iter(stored.values()))
    size = np.load(data / "train.npz")
    crop = damage.Crop(size=int(size["size"]), context=float(size["context"]))
    held = set(test.tiles.tolist())

    def work(pair: Any) -> Tuple[str, List[np.ndarray], List[np.ndarray]]:
        grey = [np.asarray(i.convert("L")) for i in (pair.before, pair.after)]
        return pair.name, grey, cut(pair, boxes.get(pair.name, np.zeros((0, 4))), crop)[0]

    grey, crops, tiles = {}, [], []
    with ThreadPoolExecutor(6) as workers:
        for name, both, cuts in workers.map(work, read_pairs(ebd)):
            grey[name] = both
            if name not in held:
                crops += cuts
                tiles += [name] * len(cuts)
    groups = areas(grey)
    reserved = hold_out(groups, 0.3)  # that script's default share and seed
    keep = np.array([t not in reserved for t in tiles])
    crops, tiles = [c for c, k in zip(crops, keep) if k], np.array(tiles)[keep]
    if not held <= reserved or len(crops) != len(pool.crops) or not np.array_equal(np.stack(crops), pool.crops):
        raise SystemExit("cutting Delta again gave different crops, so the tiles would be wrong: run experiments/prepare_ebd_buildings.py again")
    # the same halves as section 13 of docs/evaluation.md
    choosing = hold_out([g & held for g in groups if g & held], 0.5, seed=1)
    return tiles, np.array(sorted(choosing))


def served_outputs(weights: bytes, crops: np.ndarray, batch: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    """(log-odds of damage, what the head reads) from the served classifier."""
    import torch

    model = damage.load_classifier(weights).to(modeling.pick_device())
    seen: List[np.ndarray] = []
    hook = model.head.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0].cpu().numpy()))
    with torch.no_grad():
        proba = damage.predict_proba(model, crops, batch)
    hook.remove()
    return log_odds(proba), np.concatenate(seen)


def backbone_features(name: str, crops: np.ndarray, batch: int = 64) -> np.ndarray:
    """Before, after and their difference from another pretrained network, already downloaded: this never fetches one."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    try:
        model = AutoModel.from_pretrained(name, local_files_only=True).to(modeling.pick_device()).eval()
        processor = AutoImageProcessor.from_pretrained(name, local_files_only=True)
    except OSError:
        raise SystemExit(f"{name} is not on this machine. Check its licence and size, then: uv run hf download {name}")
    device = next(model.parameters()).device
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (processor.image_mean, processor.image_std))
    out = []
    with torch.no_grad():
        for start in range(0, len(crops), batch):
            both = damage.to_tensor(crops[start : start + batch]).to(device)
            pixels = torch.nn.functional.interpolate(both.flatten(0, 1), size=(224, 224), mode="bilinear", align_corners=False)
            x = model(pixel_values=(pixels - mean) / std).pooler_output.flatten(1).unflatten(0, (len(both), 2))
            out.append(torch.cat([x[:, 0], x[:, 1], (x[:, 1] - x[:, 0]).abs()], 1).cpu().numpy())
    return np.concatenate(out)


# ---- the experiment ----------------------------------------------------------------------


def corrected(pool: np.ndarray, test: np.ndarray, pool_served: np.ndarray, test_served: np.ndarray, damaged: np.ndarray, rows: np.ndarray, seed: int) -> np.ndarray:
    """Scores of the test buildings after learning a correction from the graded `rows` of the pool."""
    if damaged[rows].all() or not damaged[rows].any():
        return test_served  # one kind of building only: nothing to learn a difference from
    strength = choose_strength(pool[rows], pool_served[rows], damaged[rows], np.random.default_rng(seed))
    w, b = fit_correction(pool[rows], pool_served[rows], damaged[rows], strength)
    return test_served + test @ w + b


def graded_rows(pick: str, budget: int, draw: int, tiles: np.ndarray, served: np.ndarray) -> np.ndarray:
    """The same draw for every way of adapting, so that they are compared on the same labels."""
    return PICKS[pick](budget, tiles, served, np.random.default_rng([list(PICKS).index(pick), budget, draw]))


def best_way(table: Dict[Tuple[str, str, int], np.ndarray], damaged: np.ndarray, choosing: np.ndarray) -> Tuple[str, str]:
    """(how, what to grade) with the highest mean AUROC at DECIDING labels on the choosing half."""
    mean = {key[:2]: np.mean([auroc(s[choosing], damaged[choosing]) for s in draws]) for key, draws in table.items() if key[2] == DECIDING}
    return max(mean, key=mean.get)


def report(title: str, scores: Sequence[np.ndarray], damaged: np.ndarray) -> Dict[str, float]:
    out = {name: float(np.mean([f(s, damaged) for s in scores])) for name, f in (("auroc", auroc), ("caught", caught), ("to_check", to_check))}
    out["auroc_sd"] = float(np.std([auroc(s, damaged) for s in scores]))
    print(f"{title:58} AUROC {out['auroc']:.3f} (draws differ by {out['auroc_sd']:.3f}), caught at 5% false alarms {out['caught']:.2f}, to check for 80% of damage {out['to_check']:.2f}", flush=True)
    return out


def check_repeats(args: argparse.Namespace, pool: Group, test: Group, judging: np.ndarray) -> None:
    """Was the served training, the weakest of its three on Delta, easy to improve? The chosen way and the same labels, on all three.

    The rule, set before the two others were adapted: averaged over the three, AUROC at DECIDING labels still rises by LEAST_GAIN.
    """
    from sam_plat.web import registered

    truth, out = test.levels > 0, {}
    for name in (SERVED, SERVED + "-repeat1", SERVED + "-repeat2"):
        weights, _, number = registered(name, "classifier_weights")
        prefix = "finetuned" if name == SERVED else f"finetuned-{name.removeprefix(SERVED + '-')}"
        plain = log_odds(damage.predict_proba(damage.load_classifier(weights).to(modeling.pick_device()), test.crops))
        scores = []
        for d in range(args.finetune_draws):
            kept = args.out / f"{prefix}-v{number}-whole-tiles-{DECIDING}-{d}.npy"
            if not kept.exists():
                rows = graded_rows("whole tiles", DECIDING, d, pool.tiles, np.zeros(len(pool.tiles)))
                np.save(kept, log_odds(damage.predict_proba(fine_tune(weights, pool.crops[rows], pool.levels[rows], d), test.crops)))
            scores.append(np.load(kept)[judging])
        print(name)
        r = out[name] = {"before": report("  0 labels", [plain[judging]], truth[judging]), "after": report(f"  {DECIDING} labels", scores, truth[judging])}
        r["gain"] = gain(np.stack(scores), plain[judging], truth[judging], test.tiles[judging])
        print("  AUROC, adapted - before: {:+.3f} ({:+.3f} to {:+.3f})".format(*r["gain"]), flush=True)
    mean = float(np.mean([r["gain"][0] for r in out.values()]))
    print(f"mean gain of the three: {mean:+.3f}: {'holds' if mean >= LEAST_GAIN else 'does not hold'}")
    (args.out / "repeats.json").write_text(json.dumps({**out, "mean_gain": mean, "holds": mean >= LEAST_GAIN}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=LOCAL_DIR / "datasets" / "xbd-ebd-buildings")
    parser.add_argument("--ebd", type=Path, default=LOCAL_DIR / "ebd-candidates" / "HURRICANE-DELTA" / "HURRICANE-DELTA")
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "adapt")
    parser.add_argument("--backbone", action="append", default=[], help="also correct from this Hugging Face model's features (already downloaded); repeatable")
    parser.add_argument("--draws", type=int, default=10, help="sets of graded buildings per setting")
    parser.add_argument("--finetune", action="store_true", help="also fine-tune the whole network, on --finetune-draws of them")
    parser.add_argument("--finetune-draws", type=int, default=3)
    parser.add_argument("--prepare", action="store_true", help="stop once tiles and features are stored; trains nothing")
    parser.add_argument("--repeats", action="store_true", help="only check the chosen way on the served recipe's two other trainings")
    args = parser.parse_args()

    from sam_plat.web import registered

    args.out.mkdir(parents=True, exist_ok=True)
    pool, test = crops_of(args.data)
    tiles_file = args.out / "tiles.npz"
    if not tiles_file.exists():
        tiles, choosing_tiles = find_tiles(args.data, args.ebd, pool, test)
        np.savez(tiles_file, pool=tiles, choosing=choosing_tiles)
    stored = np.load(tiles_file)
    if len(stored["pool"]) != len(pool.crops):
        raise SystemExit(f"{tiles_file} is from other crops: delete it")
    pool = pool._replace(tiles=stored["pool"])
    choosing = np.isin(test.tiles, stored["choosing"])
    if args.repeats:
        check_repeats(args, pool, test, ~choosing)
        sys.stdout.flush()
        os._exit(0)  # MPS can crash at interpreter shutdown

    weights, _, number = registered(SERVED, "classifier_weights")
    features: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    file = args.out / f"features-{SERVED}-v{number}.npz"
    if not file.exists():
        (a, b), (c, d) = (served_outputs(weights, g.crops) for g in (pool, test))
        np.savez(file, pool_served=a, pool=b, test_served=c, test=d)
    own = np.load(file)
    pool_served, test_served = own["pool_served"], own["test_served"]
    features["served features"] = scaled(own["pool"], own["test"])
    for name in args.backbone:
        file = args.out / f"features-{name.replace('/', '--')}.npz"
        if not file.exists():
            np.savez(file, pool=backbone_features(name, pool.crops), test=backbone_features(name, test.crops))
        other = np.load(file)
        features[name] = scaled(other["pool"], other["test"])

    damaged, truth = pool.levels > 0, test.levels > 0
    for title, y, t in (("labels may come from", damaged, pool.tiles), ("choosing half", truth[choosing], test.tiles[choosing]), ("judging half", truth[~choosing], test.tiles[~choosing])):
        print(f"{title}: {len(y)} buildings, {y.sum()} damaged, {len(np.unique(t))} tiles")
    if args.prepare:
        print("prepared; nothing was trained")
        sys.stdout.flush()
        os._exit(0)  # MPS can crash at interpreter shutdown

    table: Dict[Tuple[str, str, int], np.ndarray] = {}
    print("\non the choosing half")
    report("served, 0 labels", [test_served[choosing]], truth[choosing])
    for pick in PICKS:
        for budget in BUDGETS:
            rows = [graded_rows(pick, budget, d, pool.tiles, pool_served) for d in range(args.draws)]
            for how, (x, z) in features.items():
                table[how, pick, budget] = np.stack([corrected(x, z, pool_served, test_served, damaged, r, d) for d, r in enumerate(rows)])
            if args.finetune:
                scores = []
                for d, r in enumerate(rows[: args.finetune_draws]):
                    kept = args.out / f"finetuned-v{number}-{pick.replace(' ', '-')}-{budget}-{d}.npy"
                    if not kept.exists():
                        np.save(kept, log_odds(damage.predict_proba(fine_tune(weights, pool.crops[r], pool.levels[r], d), test.crops)))
                    scores.append(np.load(kept))
                table["fine-tuned", pick, budget] = np.stack(scores)
            for (how, p, b), scores in table.items():
                if (p, b) == (pick, budget):
                    report(f"{how}, {pick}, {budget} labels", [s[choosing] for s in scores], truth[choosing])

    way = best_way(table, truth, choosing)
    judging = ~choosing
    print(f"\nchosen: {way[0]}, {way[1]}. On the judging half")
    results = {"served": report("served, 0 labels", [test_served[judging]], truth[judging])}
    for budget in BUDGETS:
        draws = table[(*way, budget)][:, judging]
        r = results[str(budget)] = report(f"{budget} labels", draws, truth[judging])
        r["gain"] = gain(draws, test_served[judging], truth[judging], test.tiles[judging])
        print("  AUROC, adapted - served: {:+.3f} ({:+.3f} to {:+.3f})".format(*r["gain"]))
    passed = passes(results[str(DECIDING)]["gain"])
    print("passes: fix this way, then one look at Ida" if passed else "fails: stop here and write it down")
    (args.out / "scores.json").write_text(json.dumps({"way": way, "passed": passed, "ways": sorted(map(str, table)), **results}, indent=2))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
