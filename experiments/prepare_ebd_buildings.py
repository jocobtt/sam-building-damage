"""Add two hurricanes with stripped and tarped roofs to the damage classifier's training crops, and hold some of one out.

    uv run python experiments/fetch_new_disasters.py --train    # once, 1.4 GB
    uv run python -m experiments.prepare_ebd_buildings

Hurricanes Laura and Delta of EBD (Wang, Zhang, Wu 2024; imagery CC BY-NC 4.0). A model drew EBD's labels and people checked them, so they are
rough. A building is kept only if our own finder outlines the same one (which drops outlines of whole blocks and shifted ones), and a pair
only if its two images can be lined up (which drops clouds). Crops are cut from the finder's box, after lining up, as the app does.

Tiles are numbered at random, so neighbours cannot be told by number: they are joined by their matching edges, and whole areas of Delta are
held out. Writes `.local/datasets/xbd-ebd-buildings`: train (xBD's crops and these), validation (xBD's, unchanged), and `delta-held-out.npz`.
Pairs from `.local/new` are never read: Hurricane Ida stays the test.
"""

import argparse
import io
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

from experiments.score_new_disasters import read_pairs
from sam_plat import align, damage
from sam_plat.platform import LOCAL_DIR

EVENTS = {"HURRICANE-LAURA": "hurricane-laura", "HURRICANE-DELTA": "hurricane-delta"}
LOWEST = 0.4  # as in prepare_xbd_buildings.py


def areas(images: Dict[str, Sequence[np.ndarray]], alike: float = 0.85) -> List[Set[str]]:
    """Groups of tiles that touch: one's right (or bottom) edge continues as another's left (or top) edge, in any of its (grey) images."""
    names = sorted(images)
    group = {n: {n} for n in names}

    def unit(rows: List[np.ndarray]) -> np.ndarray:
        x = np.array(rows, dtype=float)
        x -= x.mean(1, keepdims=True)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)

    for date in range(len(images[names[0]])):
        edges = lambda cut: unit([cut(images[n][date]) for n in names])
        for one, other in ((edges(lambda i: i[:, -1]), edges(lambda i: i[:, 0])), (edges(lambda i: i[-1]), edges(lambda i: i[0]))):
            fit = one @ other.T
            np.fill_diagonal(fit, 0)
            best = fit.argmax(1)
            for a, b in enumerate(best):
                if fit[a, b] >= alike and fit[:, b].argmax() == a and group[names[a]] is not group[names[b]]:
                    merged = group[names[a]] | group[names[b]]
                    group.update({n: merged for n in merged})
    return list({id(g): g for g in group.values()}.values())


def hold_out(groups: List[Set[str]], share: float, seed: int = 0) -> Set[str]:
    """Whole groups, drawn at random until they hold `share` of the tiles."""
    order = np.random.default_rng(seed).permutation(len(groups))
    ordered, out, total = sorted(groups, key=lambda g: min(g)), set(), sum(map(len, groups))
    for i in order:
        if len(out) >= share * total:
            break
        out |= ordered[i]
    return out


def agreed(found: np.ndarray, truth: Sequence[Tuple[Any, int]], least: float = 0.5) -> List[Tuple[np.ndarray, int, int]]:
    """(the finder's box, level, index of the label) for each label the finder also outlined."""
    from scipy.optimize import linear_sum_assignment

    from sam_plat.detection import box_iou

    if not len(found) or not truth:
        return []
    iou = box_iou(found, np.array([b.box for b, _ in truth], dtype=float))
    return [(found[f], truth[t][1], int(t)) for f, t in zip(*linear_sum_assignment(-iou)) if iou[f, t] >= least]


def blue(image: Any, building: Any) -> float:
    """The share of a building that is tarpaulin blue."""
    hue, colour, light = (np.asarray(c).astype(int)[building.mask] for c in image.crop(building.box).convert("HSV").split())
    return float(((hue > 135) & (hue < 175) & (colour > 90) & (light > 70)).mean())


def finder_boxes(folder: Path, detector: str, cache: Path) -> Dict[str, np.ndarray]:
    from sam_plat import detection, modeling, segment
    from sam_plat.web import registered

    weights, _, number = registered(detector, "detector_weights")
    key = f"{detector}-v{number}-{segment.WINDOWING}"
    stored = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    boxes, model = stored.setdefault(key, {}), None
    for n, pair in enumerate(read_pairs(folder), 1):
        if pair.name in boxes or not pair.footprint.any():
            continue
        model = model or detection.load_detector(weights).to(modeling.pick_device())
        _, found, scores, _ = segment.detect(model, pair.before)
        boxes[pair.name] = found[scores >= LOWEST]
        if n % 100 == 0:
            cache.write_bytes(pickle.dumps(stored))
            print(f"  finder: {n} pairs", flush=True)
    cache.write_bytes(pickle.dumps(stored))
    return boxes


def cut(pair: Any, found: np.ndarray, crop: damage.Crop) -> Tuple[List[np.ndarray], List[int], List[bool]]:
    """Crops, levels and "newly blue roof" of one pair's agreed buildings; nothing if its images cannot be lined up."""
    truth = damage.labelled_buildings(pair.footprint, pair.levels)
    matches = agreed(found, truth)
    if not matches:
        return [], [], []
    shift = align.fit(pair.before, pair.after)
    if not shift.trusted:
        return [], [], []
    after = align.onto_before(pair.after, shift) if shift.moves else pair.after
    crops = [damage.crop_pair(pair.before, after, tuple(box), crop) for box, _, _ in matches]
    # measured on the image as delivered: the labels follow it, and a tarp covers enough of a roof to show through a few pixels' shift
    tarps = [blue(pair.after, truth[t][0]) > 0.15 and blue(pair.before, truth[t][0]) < 0.05 for _, _, t in matches]
    return crops, [level for _, level, _ in matches], tarps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ebd", type=Path, default=LOCAL_DIR / "ebd-candidates")
    parser.add_argument("--xbd", type=Path, default=LOCAL_DIR / "datasets" / "xbd-buildings")
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "datasets" / "xbd-ebd-buildings")
    parser.add_argument("--detector", default="building-detector-xbd-outlines")
    parser.add_argument("--held-out", type=float, default=0.3, help="share of Delta's tiles kept out of training")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    old = np.load(args.xbd / "train.npz")
    crop = damage.Crop(size=int(old["size"]), context=float(old["context"]))
    parts, levels, disasters = [], [], []
    for event, name in EVENTS.items():
        folder = args.ebd / event / event
        pairs = lambda: read_pairs(folder)
        reserved: Set[str] = set()
        if event == "HURRICANE-DELTA":
            groups = areas({p.name: [np.asarray(i.convert("L")) for i in (p.before, p.after)] for p in pairs()})
            reserved = hold_out(groups, args.held_out)
            print(f"{event}: {len(groups)} areas, the largest of {max(map(len, groups))} tiles; {len(reserved)} tiles held out")
        boxes = finder_boxes(folder, args.detector, args.out / f"boxes-{name}.pkl")
        work = lambda p: (p.name, cut(p, boxes.get(p.name, np.zeros((0, 4))), crop))
        with ThreadPoolExecutor(4) as pool:
            done = [(n, *rest) for n, rest in pool.map(work, pairs()) if rest[0]]
        for held in (False, True):
            mine = [d for d in done if (d[0] in reserved) == held]
            if not mine:
                continue
            crops, k = np.stack(sum((d[1] for d in mine), [])), np.array(sum((d[2] for d in mine), []))
            tarps, tiles = np.array(sum((d[3] for d in mine), [])), np.array([d[0] for d in mine for _ in d[1]])
            print(f"{event}, {'held out' if held else 'training'}: {np.bincount(k, minlength=4).tolist()} buildings by level, {tarps.sum()} newly blue, {len(mine)} tiles", flush=True)
            if held:
                np.savez(args.out / "delta-held-out.npz", crops=crops, levels=k, tarps=tarps, tiles=tiles)
            else:
                parts.append(crops)
                levels += k.tolist()
                disasters += [name] * len(k)

    source = np.load(args.xbd / "train.npy", mmap_mode="r")
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "|u1", "fortran_order": False, "shape": (len(source) + len(levels), *source.shape[1:])})
    with (args.out / "train.npy").open("wb") as target:
        target.write(header.getvalue())
        for start in range(0, len(source), 2000):  # in pieces: the crops do not fit comfortably in memory
            target.write(source[start : start + 2000].tobytes())
        for part in parts:
            target.write(part.tobytes())
    np.savez(args.out / "train.npz", levels=np.concatenate([old["levels"], np.array(levels, dtype=np.uint8)]), disasters=np.concatenate([old["disasters"], np.array(disasters)]), size=crop.size, context=crop.context)
    for suffix in ("npy", "npz"):
        link = args.out / f"validation.{suffix}"
        link.unlink(missing_ok=True)
        os.link(args.xbd / link.name, link)
    print(f"training: {len(source)} xBD crops and {len(levels)} from EBD")
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
