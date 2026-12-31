"""Cut a much bigger before-event training set for the xBD building finder from the pair dataset.

    uv run python experiments/prepare_xbd_detector.py [--train 1500 --val 300]

`prepare_xbd.py` built the first finder's data from one shard (100 train pairs, 214 tiles). The pair
dataset (`.local/datasets/xbd-pairs`, built by prepare_xbd_pairs.py from nine more shards) holds
1,471 train and 128 validation pairs that the finder has never seen. This cuts 512 px tiles from
their BEFORE images, with the footprint masks as labels, and keeps tiles that hold a building. It
writes `.local/datasets/xbd-detector/{train,validation}.parquet` (`image` and `mask`, 0/255) for
`configs/detector-xbd-more.yaml`.

`--splits test` instead cuts `test.parquet` from the 40 held-out pairs: the fixed yardstick that
`configs/detector-feedback-xbd-sim.yaml` gates retrains on (the finder is never trained on them).
Train and validation come from different pairs, so no scene is in two splits.

`--outlines` labels every building on its own, from xBD's original outlines (fetch_xbd_outlines.py). Without it the labels are
the connected regions of the footprint raster, where a third of the buildings are merged with a neighbour. `--side 256` cuts smaller
windows, which the finder sees enlarged. Give each variant its own `--out`:

    uv run python experiments/prepare_xbd_detector.py --outlines --out .local/datasets/xbd-detector-outlines
    uv run python experiments/prepare_xbd_detector.py --outlines --side 256 --train 3000 --val 600 --out .local/datasets/xbd-detector-zoom

`--more .local/xbd/more` adds the shards of other disasters to the training tiles (never to validation), and `--exclude` leaves disasters
out, for a finder that measures how it does on a place it has not seen:

    uv run python experiments/prepare_xbd_detector.py --outlines --more .local/xbd/more --train 4000 --per-pair 3 --exclude nepal-flooding --out .local/datasets/xbd-detector-new

Pairs in `.local/xbd/fresh` and the test split are refused as training or validation data. License of the imagery: xBD, CC BY-NC-SA 4.0.
"""

import argparse
import io
import os
import random
from pathlib import Path

import numpy as np

from sam_plat.detection import boxes_in
from sam_plat.damage import disaster_of
from sam_plat.outlines import Outlines, scene_of
from sam_plat.platform import LOCAL_DIR

SIDE = 512
MIN_COVER = 0.002  # a tile needs this share of building pixels to count as having a building


def png(array_or_image) -> dict:
    from PIL import Image

    image = array_or_image if hasattr(array_or_image, "save") else Image.fromarray(array_or_image)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return {"bytes": buffer.getvalue(), "path": None}


def tiles_of(image, footprint: np.ndarray, SIDE: int = SIDE):
    """(crop box, mask tile) of every SIDE x SIDE tile of one pair's before image that holds a building."""
    width, height = image.size
    for y in range(0, height - SIDE + 1, SIDE):
        for x in range(0, width - SIDE + 1, SIDE):
            mask = footprint[y : y + SIDE, x : x + SIDE]
            if (mask > 0).mean() >= MIN_COVER:
                yield (x, y, x + SIDE, y + SIDE), (mask > 0).astype(np.uint8) * 255


def main() -> None:
    import pyarrow.parquet as pq
    from datasets import Dataset, Features, Image, Sequence, Value, concatenate_datasets, load_dataset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(LOCAL_DIR / "datasets" / "xbd-pairs"))
    parser.add_argument("--train", type=int, default=1500, help="tiles")
    parser.add_argument("--val", type=int, default=300, help="tiles")
    parser.add_argument("--test", type=int, default=150, help="tiles, for --splits test")
    parser.add_argument("--splits", default="train,validation", help="comma-separated: train, validation and/or test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "datasets" / "xbd-detector")
    parser.add_argument("--side", type=int, default=SIDE, help="tile side in pixels")
    parser.add_argument("--outlines", action="store_true", help="one box per building, from xBD's original outlines")
    parser.add_argument("--more", type=Path, help="folder of extra pair shards to train on")
    parser.add_argument("--exclude", default="", help="comma-separated disasters to leave out of the training tiles")
    parser.add_argument("--per-pair", type=int, help="at most this many training tiles from one pair (default: three times the even share)")
    parser.add_argument("--fresh", type=Path, default=LOCAL_DIR / "xbd" / "fresh", help="shards that must never be trained on")
    args = parser.parse_args()

    scenes = lambda path: {scene_of(n) for n in pq.read_table(path, columns=["image_name"])["image_name"].to_pylist()}
    reserved = set().union(*(scenes(p) for p in args.fresh.glob("*.parquet")), scenes(Path(args.data) / "test.parquet"))
    args.out.mkdir(parents=True, exist_ok=True)
    for split, wanted in (("train", args.train), ("validation", args.val), ("test", args.test)):
        if split not in args.splits.split(","):
            continue
        rows = load_dataset(args.data, split=split)
        if split == "train" and args.more:
            extra = load_dataset("parquet", data_files=[str(p) for p in sorted(args.more.glob("*.parquet"))], split="train")
            rows = concatenate_datasets([rows, extra.select_columns(rows.column_names).cast(rows.features)])
        names = rows["image_name"]
        if split != "test" and (clash := {scene_of(n) for n in names} & reserved):
            raise SystemExit(f"{len(clash)} {split} pairs are reserved for testing, for example {sorted(clash)[0]}")
        left_out = set(filter(None, args.exclude.split(","))) if split == "train" else set()
        if unknown := left_out - {disaster_of(n) for n in names}:
            raise SystemExit(f"--exclude names disasters that are not in the data: {', '.join(sorted(unknown))}")
        order = [i for i, n in enumerate(names) if disaster_of(n) not in left_out]
        random.Random(args.seed).shuffle(order)
        per_pair = (args.per_pair if split == "train" else None) or max(1, -(-wanted // len(order)) * 3)  # spread the tiles over many pairs and disasters
        images, masks, boxes, used = [], [], [], 0
        outlines = Outlines(names) if args.outlines else None
        for i in order:
            if len(images) >= wanted:
                break
            row = rows[i]
            before = row["t1_image"].convert("RGB")
            found = list(tiles_of(before, np.asarray(row["t1_mask"]), args.side))
            if outlines:
                buildings = np.array([b.box for b, _ in outlines.buildings(row["image_name"], before.size)], dtype=float).reshape(-1, 4)
                found = [(box, mask) for box, mask in found if len(boxes_in(buildings, box))]
            random.Random(args.seed + i).shuffle(found)
            for box, mask in found[:per_pair]:
                images.append(png(before.crop(box)))
                masks.append(png(mask))
                if outlines:
                    boxes.append(boxes_in(buildings, box).tolist())
            used += 1
        images, masks = images[:wanted], masks[:wanted]
        columns, features = {"image": images, "mask": masks}, {"image": Image(), "mask": Image()}
        if outlines:
            columns["boxes"], features["boxes"] = boxes[:wanted], Sequence(Sequence(Value("float32")))
        data = Dataset.from_dict(columns, features=Features(features))
        data.to_parquet(str(args.out / f"{split}.parquet"))
        print(f"{split}: {len(data)} tiles from {used} of {len(order)} pairs, {len({disaster_of(names[i]) for i in order})} disasters", flush=True)
    print(f"written to {args.out}")
    os._exit(0)


if __name__ == "__main__":
    main()
