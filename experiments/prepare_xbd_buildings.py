"""Cut the damage classifier's training crops the way the app will cut them: from the finder's own boxes, one per building.

    uv run python experiments/prepare_xbd_buildings.py

Reads the pair dataset and any shards in `.local/xbd/more/` (extra disasters, for training only), runs the finder on every before
image, and writes `.local/datasets/xbd-buildings/{train,validation}.npy` (crops) and `.npz` (level and disaster of each):

- every building in xBD's original outlines, touching ones apart, cut from the finder's box where it found the building and from the outline
  where it did not;
- the finder's false alarms (nothing labelled there, not even a tiny building), labelled `damage.NOT_A_BUILDING`.

A quarter of the undamaged buildings and all others are kept for training; validation keeps everything. Pairs from `.local/xbd/fresh`
are refused: they are for reporting only. xBD, CC BY-NC-SA 4.0.
"""

import argparse
import io
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from sam_plat import damage
from sam_plat.outlines import UNGRADED, Outlines, scene_of
from sam_plat.platform import LOCAL_DIR

LOWEST = 0.4  # confidence: a little under what the app shows, so the borderline ones are learned too


def label(found: np.ndarray, outlined: np.ndarray, levels: List[int], anything: np.ndarray) -> List[Tuple[np.ndarray, int]]:
    """(box, level) of every training crop of one image. `anything` is every outline however small; `levels` go with `outlined`."""
    from scipy.optimize import linear_sum_assignment

    from sam_plat.detection import box_iou

    partner: Dict[int, int] = {}
    if len(found) and len(outlined):
        iou = box_iou(found, outlined)
        partner = {int(t): int(f) for f, t in zip(*linear_sum_assignment(-iou)) if iou[f, t] >= 0.5}
    items = [(found[partner[t]] if t in partner else outlined[t], level) for t, level in enumerate(levels) if level != UNGRADED]
    clear = box_iou(found, anything).max(1) < 0.1 if len(found) and len(anything) else np.ones(len(found), dtype=bool)
    return items + [(box, damage.NOT_A_BUILDING) for box in found[clear]]


def cut_group(job: Tuple[str, int, Dict[str, np.ndarray], damage.Crop]) -> Tuple[np.ndarray, List[int], List[str]]:
    """The crops of one row group of a pair parquet."""
    import pyarrow.parquet as pq
    from PIL import Image

    path, group, boxes, crop = job
    rows = pq.ParquetFile(path).read_row_group(group, columns=["image_name", "t1_image", "t2_image"]).to_pylist()
    outlines = Outlines([r["image_name"] for r in rows])
    crops, levels, disasters = [], [], []
    for row in rows:
        name = row["image_name"]
        before, after = (Image.open(io.BytesIO(row[k]["bytes"])).convert("RGB") for k in ("t1_image", "t2_image"))
        known = outlines.buildings(name, before.size)
        every = outlines.buildings(name, before.size, min_area=1)
        as_boxes = lambda items: np.array([b.box for b, _ in items], dtype=float).reshape(-1, 4)
        for box, level in label(boxes[name], as_boxes(known), [level for _, level in known], as_boxes(every)):
            crops.append(damage.crop_pair(before, after, tuple(box), crop))
            levels.append(level)
            disasters.append(damage.disaster_of(name))
    empty = np.zeros((0, 2, crop.size, crop.size, 3), dtype=np.uint8)
    return (np.stack(crops) if crops else empty), levels, disasters


def find_boxes(paths: List[Path], detector_name: str, cache: Path) -> Dict[str, np.ndarray]:
    """The finder's boxes for every before image, kept in `cache` so a rerun is quick."""
    from datasets import load_dataset

    from sam_plat import detection, modeling, segment
    from sam_plat.web import registered

    weights, _, number = registered(detector_name, "detector_weights")
    key = f"{detector_name}-v{number}-{segment.WINDOWING}"
    stored = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    boxes = stored.get(key, {})
    model = detection.load_detector(weights).to(modeling.pick_device())
    for path in paths:
        rows = load_dataset("parquet", data_files=str(path), split="train")
        todo = [i for i, n in enumerate(rows["image_name"]) if n not in boxes]
        for i in todo:
            _, found, scores, _ = segment.detect(model, rows[i]["t1_image"])
            boxes[rows[i]["image_name"]] = found[scores >= LOWEST]
        if todo:
            cache.write_bytes(pickle.dumps({**stored, key: boxes}))
        print(f"finder: {path.name} done ({len(todo)} new images)", flush=True)
    return boxes


def write_split(out: Path, split: str, paths: List[Path], boxes: Dict[str, np.ndarray], crop: damage.Crop, undamaged: float, workers: int) -> None:
    import pyarrow.parquet as pq

    names = {p: pq.ParquetFile(p) for p in paths}
    jobs = []
    for path, file in names.items():
        for group in range(file.num_row_groups):
            mine = file.read_row_group(group, columns=["image_name"])["image_name"].to_pylist()
            jobs.append((str(path), group, {n: boxes[n] for n in mine}, crop))
    rng = np.random.default_rng(0)
    levels, disasters, raw = [], [], out / f"{split}.raw"
    with raw.open("wb") as handle, ProcessPoolExecutor(workers) as pool:
        for crops, level, disaster in pool.map(cut_group, jobs):
            keep = np.array([k != 0 or rng.random() < undamaged for k in level], dtype=bool)
            handle.write(crops[keep].tobytes())
            levels += list(np.array(level, dtype=int)[keep])
            disasters += list(np.array(disaster, dtype=object)[keep])
    shape = (len(levels), 2, crop.size, crop.size, 3)
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "|u1", "fortran_order": False, "shape": shape})
    with (out / f"{split}.npy").open("wb") as target, raw.open("rb") as source:  # joined on disk: the crops do not fit comfortably in memory
        target.write(header.getvalue())
        while chunk := source.read(2**24):
            target.write(chunk)
    raw.unlink()
    np.savez(out / f"{split}.npz", levels=np.array(levels, dtype=np.uint8), disasters=np.array(disasters, dtype=str), size=crop.size, context=crop.context)
    counts = np.bincount(levels, minlength=damage.NOT_A_BUILDING + 1)
    print(f"{split}: " + ", ".join(f"{n} {name}" for n, name in zip(counts, [*damage.LEVELS, "not a building"])) + f"; {len(set(disasters))} disasters")


def main() -> None:
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=LOCAL_DIR / "datasets" / "xbd-pairs")
    parser.add_argument("--more", type=Path, default=LOCAL_DIR / "xbd" / "more", help="folder of extra shards to train on")
    parser.add_argument("--fresh", type=Path, default=LOCAL_DIR / "xbd" / "fresh", help="shards that must never be trained on")
    parser.add_argument("--detector", default="building-detector-xbd-outlines")
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--context", type=float, default=2.5)
    parser.add_argument("--undamaged", type=float, default=0.25, help="share of undamaged training buildings kept")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "datasets" / "xbd-buildings")
    args = parser.parse_args()

    splits = {"validation": [args.pairs / "validation.parquet"], "train": [args.pairs / "train.parquet", *sorted(args.more.glob("*.parquet"))]}
    scenes = lambda paths: {scene_of(n) for p in paths for n in pq.read_table(p, columns=["image_name"])["image_name"].to_pylist()}
    reserved = scenes([*args.fresh.glob("*.parquet"), args.pairs / "test.parquet"])
    for split, paths in splits.items():
        if clash := scenes(paths) & reserved:
            raise SystemExit(f"{len(clash)} {split} pairs are reserved for testing, for example {sorted(clash)[0]}")
    args.out.mkdir(parents=True, exist_ok=True)
    boxes = find_boxes(sum(splits.values(), []), args.detector, args.out / "boxes.pkl")
    crop = damage.Crop(size=args.crop_size, context=args.context)
    for split, paths in splits.items():
        write_split(args.out, split, paths, boxes, crop, args.undamaged if split == "train" else 1.0, args.workers)
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
