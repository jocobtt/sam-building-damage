"""Pool the downloaded xBD shards into before/after pair datasets for the damage pipeline.

    uv run python experiments/prepare_xbd_pairs.py [--val-fraction 0.08]

Reads every `.local/xbd/*.parquet` (shards of kshitijrajsharma/xview2-xbd) and writes
`.local/datasets/xbd-pairs/{train,validation,test}.parquet` with columns t1_image, t2_image,
t1_mask, t2_mask, image_name. `test` is the held-out pairs that prepare_xbd.py reserved (the detector
never saw them), so detector and damage classifier are both scored on the same unseen pairs; every
other pair is shuffled into train and validation. Pairs are split whole, but validation pairs can
come from the same disaster (even neighbouring tiles) as training ones, so validation scores are
a little optimistic; the test pairs are the honest number.

xBD (Gupta et al. 2019), Maxar imagery. License CC BY-NC-SA 4.0: non-commercial, share-alike.
"""

import argparse
import json
import os
import random
from pathlib import Path

from sam_plat.platform import LOCAL_DIR

COLUMNS = ["t1_image", "t2_image", "t1_mask", "t2_mask", "image_name"]


def main() -> None:
    from datasets import Dataset, Features, Image, Value, load_dataset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=Path, default=LOCAL_DIR / "xbd")
    parser.add_argument("--pairs-file", type=Path, default=LOCAL_DIR / "datasets" / "xbd" / "pairs.json")
    parser.add_argument("--val-fraction", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "datasets" / "xbd-pairs")
    args = parser.parse_args()

    held_out = set(json.loads(args.pairs_file.read_text())["test"])
    shards = [
        load_dataset("parquet", data_files=str(f), split="train").cast_column("t1_image", Image(decode=False))
        .cast_column("t2_image", Image(decode=False)).cast_column("t1_mask", Image(decode=False)).cast_column("t2_mask", Image(decode=False))
        for f in sorted(args.shards.glob("*.parquet"))
    ]  # fmt: skip
    where = {}  # image_name -> (shard, row)
    for s, shard in enumerate(shards):
        for r, name in enumerate(shard["image_name"]):
            where.setdefault(name, (s, r))
    names = sorted(where)
    if not held_out <= set(names):
        raise SystemExit("the held-out pairs listed in pairs.json are not all in the shards")
    pool = [n for n in names if n not in held_out]
    random.Random(args.seed).shuffle(pool)
    n_val = round(len(pool) * args.val_fraction)
    splits = {"train": pool[n_val:], "validation": pool[:n_val], "test": sorted(held_out)}

    features = Features({**{c: Image() for c in COLUMNS[:4]}, "image_name": Value("string")})
    args.out.mkdir(parents=True, exist_ok=True)
    for split, wanted in splits.items():
        def rows(wanted=wanted):
            for name in wanted:
                s, r = where[name]
                yield shards[s][r]
        Dataset.from_generator(rows, features=features).to_parquet(str(args.out / f"{split}.parquet"))
        print(f"{split}: {len(wanted)} pairs", flush=True)
    print(f"written to {args.out}")
    os._exit(0)


if __name__ == "__main__":
    main()
