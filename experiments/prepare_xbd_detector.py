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
Train and validation come from different pairs, so no scene is in two splits. License of the
imagery: xBD, CC BY-NC-SA 4.0.
"""

import argparse
import io
import os
import random
from pathlib import Path

import numpy as np

from sam_plat.platform import LOCAL_DIR

SIDE = 512
MIN_COVER = 0.002  # a tile needs this share of building pixels to count as having a building


def png(array_or_image) -> dict:
    from PIL import Image

    image = array_or_image if hasattr(array_or_image, "save") else Image.fromarray(array_or_image)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return {"bytes": buffer.getvalue(), "path": None}


def tiles_of(image, footprint: np.ndarray):
    """(crop box, mask tile) of every SIDE x SIDE tile of one pair's before image that holds a building."""
    width, height = image.size
    for y in range(0, height - SIDE + 1, SIDE):
        for x in range(0, width - SIDE + 1, SIDE):
            mask = footprint[y : y + SIDE, x : x + SIDE]
            if (mask > 0).mean() >= MIN_COVER:
                yield (x, y, x + SIDE, y + SIDE), (mask > 0).astype(np.uint8) * 255


def main() -> None:
    from datasets import Dataset, Features, Image, load_dataset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(LOCAL_DIR / "datasets" / "xbd-pairs"))
    parser.add_argument("--train", type=int, default=1500, help="tiles")
    parser.add_argument("--val", type=int, default=300, help="tiles")
    parser.add_argument("--test", type=int, default=150, help="tiles, for --splits test")
    parser.add_argument("--splits", default="train,validation", help="comma-separated: train, validation and/or test")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "datasets" / "xbd-detector")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for split, wanted in (("train", args.train), ("validation", args.val), ("test", args.test)):
        if split not in args.splits.split(","):
            continue
        rows = load_dataset(args.data, split=split)
        order = list(range(len(rows)))
        random.Random(args.seed).shuffle(order)
        per_pair = max(1, -(-wanted // len(order)) * 3)  # spread the tiles over many pairs and disasters
        images, masks, used = [], [], 0
        for i in order:
            if len(images) >= wanted:
                break
            row = rows[i]
            before = row["t1_image"].convert("RGB")
            found = list(tiles_of(before, np.asarray(row["t1_mask"])))
            random.Random(args.seed + i).shuffle(found)
            for box, mask in found[:per_pair]:
                images.append(png(before.crop(box)))
                masks.append(png(mask))
            used += 1
        images, masks = images[:wanted], masks[:wanted]
        data = Dataset.from_dict({"image": images, "mask": masks}, features=Features({"image": Image(), "mask": Image()}))
        data.to_parquet(str(args.out / f"{split}.parquet"))
        print(f"{split}: {len(data)} tiles from {used} of {len(order)} pairs", flush=True)
    print(f"written to {args.out}")
    os._exit(0)


if __name__ == "__main__":
    main()
