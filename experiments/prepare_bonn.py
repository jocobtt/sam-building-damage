"""Turn the Bonn Roof Material dataset into a local dataset the pipeline can read.

    uv run python experiments/prepare_bonn.py [--src .local/datasets/bonn-raw/bonn_roof_material_v2]

Download `bonn_roof_material_v2.zip` from figshare (doi 10.6084/m9.figshare.28713194, 189 MB) and extract it
first. The labels are one polygon per roof with a material class, in the YOLO segmentation format
(`class x1 y1 x2 y2 ...`, coordinates as fractions of the tile). SAM's decoder only needs to know where
roofs are, so every polygon is filled into one 0/255 mask per tile. This writes
`.local/datasets/bonn/{train,validation,test}.parquet` with `image` and `mask` columns, like `prepare_whu.py`.
Use it with `configs/train-bonn.yaml`.

The download's own split is not used: its tiles overlap by 96 px and were split at random, so most test tiles share
pixels with a training tile (96 of 113 do). Here the tiles are cut into square blocks of `BLOCK` tile-steps, whole
blocks go to one split, and a tile that overlaps a tile of a split that matters more (test, then validation) is dropped.

The imagery is Maxar open data (via OpenAerialMap) and the outlines come from OpenStreetMap; figshare lists no
license, so check the upstream terms before using this beyond experiments.
"""

import argparse
import io
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from sam_plat.platform import LOCAL_DIR

FOLDERS = ["train", "val", "test"]  # the download's own folders; pooled, then split again by area
SIDE = 384  # tile side in pixels
STEP = 288  # distance between neighbouring tiles (the side less the 96 px overlap)
BLOCK = 6  # blocks are BLOCK x BLOCK tile-steps
SHARES = (("train", 0.70), ("validation", 0.15), ("test", 0.15))


def origin(name: str) -> Tuple[int, int]:
    """The (x, y) pixel position encoded in a tile name such as patch_10368_17280."""
    x, y = (int(n) for n in re.findall(r"\d+", name))
    return x, y


def spatial_split(names: List[str], seed: int = 0) -> Dict[str, List[str]]:
    """Whole blocks of the map to one split, then drop tiles that share pixels with a tile of a more important split."""
    blocks = sorted({(origin(n)[0] // (STEP * BLOCK), origin(n)[1] // (STEP * BLOCK)) for n in names})
    order = np.random.default_rng(seed).permutation(len(blocks))
    cut, owner = 0.0, {}
    for split, share in SHARES:
        take = round(share * len(blocks)) if split != SHARES[-1][0] else len(blocks)
        for k in order[int(cut) : int(cut) + take]:
            owner[blocks[k]] = split
        cut += take
    out: Dict[str, List[str]] = {split: [] for split, _ in SHARES}
    for n in names:
        x, y = origin(n)
        out[owner[(x // (STEP * BLOCK), y // (STEP * BLOCK))]].append(n)

    def overlaps(n: str, others: List[str]) -> bool:
        x, y = origin(n)
        return any(abs(x - u) < SIDE and abs(y - v) < SIDE for u, v in map(origin, others))

    out["validation"] = [n for n in out["validation"] if not overlaps(n, out["test"])]
    out["train"] = [n for n in out["train"] if not overlaps(n, out["test"] + out["validation"])]
    return out


def polygons(text: str) -> List[np.ndarray]:
    """The polygons of one YOLO label file, each an (n, 2) array of fractions of the tile. Degenerate lines are skipped."""
    out = []
    for line in text.splitlines():
        numbers = line.split()[1:]  # the first is the material class, which we don't need
        if len(numbers) >= 6 and len(numbers) % 2 == 0:
            out.append(np.array(numbers, dtype=float).reshape(-1, 2))
    return out


def rasterize(polys: List[np.ndarray], width: int, height: int) -> np.ndarray:
    """A (height, width) uint8 mask: 255 inside any polygon, 0 elsewhere."""
    from PIL import Image, ImageDraw

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for poly in polys:
        draw.polygon([(float(x) * width, float(y) * height) for x, y in poly], fill=255)
    return np.asarray(mask)


def main() -> None:
    from datasets import Dataset, Features, Image
    from PIL import Image as PILImage

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=LOCAL_DIR / "datasets" / "bonn-raw" / "bonn_roof_material_v2")
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "datasets" / "bonn")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    paths = {p.stem: p for folder in FOLDERS for p in (args.src / "images" / folder).glob("*.png")}
    labels = {p.stem: p for folder in FOLDERS for p in (args.src / "labels" / folder).glob("*.txt")}
    names = sorted(n for n in paths if n in labels)
    chosen = spatial_split(names, args.seed)
    for split, picked in chosen.items():
        rows = {"image": [], "mask": []}
        cover = []
        for name in picked:
            width, height = PILImage.open(paths[name]).size
            mask = rasterize(polygons(labels[name].read_text()), width, height)
            buffer = io.BytesIO()
            PILImage.fromarray(mask).save(buffer, format="PNG")
            rows["image"].append({"bytes": paths[name].read_bytes(), "path": paths[name].name})
            rows["mask"].append({"bytes": buffer.getvalue(), "path": paths[name].name})
            cover.append((mask == 255).mean())
        data = Dataset.from_dict(rows, features=Features({"image": Image(), "mask": Image()}))
        data.to_parquet(str(args.out / f"{split}.parquet"))
        print(f"{split}: {len(data)} tiles, image {data[0]['image'].size} {data[0]['image'].mode}, "
              f"building cover {np.mean(cover):.1%} (empty masks: {sum(c == 0 for c in cover)})", flush=True)  # fmt: skip
    dropped = len(names) - sum(len(v) for v in chosen.values())
    print(f"{dropped} of {len(names)} tiles dropped for overlapping a tile of the test or validation split")
    print(f"written to {args.out}")
    os._exit(0)


if __name__ == "__main__":
    main()
