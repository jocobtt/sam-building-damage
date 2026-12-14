"""Turn a random sample of the WHU Building dataset into a local dataset the pipeline can read.

    uv run python experiments/prepare_whu.py [--train 1500 --val 300 --test 400]

The Hugging Face copy keeps images and masks in separate folders, which `load_dataset`
cannot pair. This downloads only the sampled pairs (about 1.4 GB for the defaults, of 5.2 GB
in all), and writes `.local/datasets/whu/{train,validation,test}.parquet` with `image` and
`mask` columns (masks are 0/255). Use it with `configs/train-whu.yaml`.

WHU Building (Ji et al. 2019): 0.3 m aerial imagery of Christchurch, NZ. The Hugging Face
card says CC-BY 4.0; the original was released for academic use, so check before commercial use.
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np

from sam_plat.platform import LOCAL_DIR

REPO = "giswqs/WHU-Building-Dataset"
FOLDERS = {"train": "train", "validation": "val", "test": "test"}  # our split -> folder in the repo


def main() -> None:
    from datasets import Dataset, Features, Image
    from huggingface_hub import HfApi, snapshot_download

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=int, default=1500)
    parser.add_argument("--val", type=int, default=300)
    parser.add_argument("--test", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "datasets" / "whu")
    args = parser.parse_args()

    files = set(HfApi().list_repo_files(REPO, repo_type="dataset"))
    chosen = {}
    for split, count in (("train", args.train), ("validation", args.val), ("test", args.test)):
        folder = FOLDERS[split]
        names = sorted(f.rsplit("/", 1)[1] for f in files if f.startswith(f"{folder}/Image/"))
        names = [n for n in names if f"{folder}/Mask/{n}" in files]
        chosen[split] = sorted(random.Random(args.seed).sample(names, min(count, len(names))))
    patterns = [f"{FOLDERS[s]}/{kind}/{n}" for s, ns in chosen.items() for n in ns for kind in ("Image", "Mask")]
    root = Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns))

    args.out.mkdir(parents=True, exist_ok=True)
    for split, names in chosen.items():
        folder = root / FOLDERS[split]
        # The bytes are embedded, so the result does not depend on the Hugging Face cache.
        pair = lambda kind: [{"bytes": (folder / kind / n).read_bytes(), "path": n} for n in names]
        data = Dataset.from_dict(
            {"image": pair("Image"), "mask": pair("Mask")}, features=Features({"image": Image(), "mask": Image()})
        )
        data.to_parquet(str(args.out / f"{split}.parquet"))
        masks = [np.asarray(data[i]["mask"]) for i in range(0, len(data), max(1, len(data) // 40))]
        values = sorted({int(v) for m in masks for v in np.unique(m)})
        cover = np.mean([(m == 255).mean() for m in masks])
        print(f"{split}: {len(data)} tiles, image {data[0]['image'].size} {data[0]['image'].mode}, "
              f"mask values {values}, building cover {cover:.1%}", flush=True)  # fmt: skip
    print(f"written to {args.out}")
    os._exit(0)


if __name__ == "__main__":
    main()
