"""Cut the downloaded xBD shard into 512 px before-event tiles the training pipelines can read.

    uv run python experiments/prepare_xbd.py [--train 100 --val 16]

Reads `.local/xbd/test-00000-of-00006.parquet` (see change_xbd.py; one shard of
kshitijrajsharma/xview2-xbd, 156 before/after pairs) and writes `.local/datasets/xbd/{train,validation,test}.parquet`
with `image` and `mask` columns (footprints, 0/255) from the BEFORE images only, so a detector
trained on them learns buildings, not rubble. Pairs are split as a whole, so no scene appears in two
splits; `pairs.json` records which pairs went where, and change_xbd.py scores its `test` pairs.

xBD (Gupta et al. 2019), Maxar imagery. License CC BY-NC-SA 4.0: non-commercial, share-alike.
"""

import argparse
import io
import json
import os
import random
from pathlib import Path

import numpy as np

from sam_plat.platform import LOCAL_DIR


def png(array_or_image) -> dict:
    from PIL import Image

    image = array_or_image if hasattr(array_or_image, "save") else Image.fromarray(array_or_image)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return {"bytes": buffer.getvalue(), "path": None}


def main() -> None:
    from datasets import Dataset, Features, Image, load_dataset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(LOCAL_DIR / "xbd" / "test-00000-of-00006.parquet"))
    parser.add_argument("--train", type=int, default=100)
    parser.add_argument("--val", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "datasets" / "xbd")
    args = parser.parse_args()

    rows = load_dataset("parquet", data_files=args.data, split="train")
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    split_of = {"train": order[: args.train], "validation": order[args.train : args.train + args.val], "test": order[args.train + args.val :]}

    args.out.mkdir(parents=True, exist_ok=True)
    names = {}
    for split, indices in split_of.items():
        images, masks = [], []
        for i in sorted(indices):
            row = rows[i]
            image, footprint = row["t1_image"].convert("RGB"), (np.asarray(row["t1_mask"]) > 0).astype(np.uint8) * 255
            width, height = image.size
            for y in range(0, height - 511, 512):
                for x in range(0, width - 511, 512):
                    images.append(png(image.crop((x, y, x + 512, y + 512))))
                    masks.append(png(footprint[y : y + 512, x : x + 512]))
        names[split] = sorted(rows[i]["image_name"] for i in indices)
        data = Dataset.from_dict({"image": images, "mask": masks}, features=Features({"image": Image(), "mask": Image()}))
        data.to_parquet(str(args.out / f"{split}.parquet"))
        print(f"{split}: {len(indices)} pairs -> {len(data)} tiles", flush=True)
    (args.out / "pairs.json").write_text(json.dumps(names, indent=1))
    print(f"written to {args.out}")
    os._exit(0)


if __name__ == "__main__":
    main()
