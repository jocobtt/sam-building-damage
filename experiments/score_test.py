"""Score registered decoders on a dataset's held-out test split, next to untrained SAM.

    uv run python experiments/score_test.py --decoder sam-buildings --decoder sam-buildings-whu \
        --dataset .local/datasets/whu

Run this once per model, after the settings are chosen: a test score is only honest if
nothing was tuned against it. Tiles are drawn evenly from the whole split (seed 0, as
validation is), encoded with the base model's encoder, and scored with tight box prompts.
Every decoder is the `production` version of a registry model, and must have been trained
on the same encoder as `--model`. Gains over untrained SAM, and of each later decoder over
the first, come with 95% intervals from resampling tiles. With `--group-column` the score
is also broken down by that column (for example a country).

Defaults: the Humanitarian OpenStreetMap building tiles (configs/train.yaml).
"""

import argparse
import os
import sys
from collections import defaultdict
from typing import List, Optional, Tuple

import numpy as np

from experiments.sweep import gain_interval, mean_dice
from sam_plat import modeling
from sam_plat.data import encode_image


def encode_tiles(args: argparse.Namespace, device: str) -> Tuple[list, List[Optional[str]]]:
    from datasets import load_dataset
    from transformers import SamProcessor

    processor = SamProcessor.from_pretrained(args.model)
    encoder = modeling.load_sam(args.model).to(device)
    images, groups = [], []
    for row in load_dataset(args.dataset, split=args.split).shuffle(seed=0):
        tile = encode_image(
            encoder, processor, row[args.image_column], row[args.mask_column],
            args.class_id, args.min_region_fraction, args.max_regions,
        )  # fmt: skip
        if tile is not None:
            images.append(tile)
            groups.append(row[args.group_column] if args.group_column else None)
            if len(images) == args.tiles:
                break
    return images, groups


def main() -> None:
    from zenml.client import Client

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--decoder", action="append", required=True, help="registry model name; its production version is scored")
    parser.add_argument("--dataset", default="hotosm/vhr-building-segmentation")
    parser.add_argument("--split", default="test")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--mask-column", default="mask")
    parser.add_argument("--group-column", default=None)
    parser.add_argument("--class-id", type=int, default=255)
    parser.add_argument("--model", default="facebook/sam-vit-base")
    parser.add_argument("--tiles", type=int, default=300)
    parser.add_argument("--max-regions", type=int, default=32)
    parser.add_argument("--min-region-fraction", type=float, default=0.002)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = modeling.pick_device(args.device)

    images, groups = encode_tiles(args, device)
    regions = sum(len(t.boxes) for t in images)
    print(f"\n{len(images)} {args.split} tiles of {args.dataset}, {regions} regions, encoder {args.model}")
    iou = lambda scores: float(np.concatenate([s["iou"] for s in scores]).mean())

    untrained = modeling.region_scores(modeling.load_sam(args.model).to(device), images)
    print(f"  untrained SAM            dice {mean_dice(untrained):.4f}  iou {iou(untrained):.4f}")
    client, results = Client(), []
    for name in args.decoder:
        version = client.get_model_version(name, "production")
        weights = version.get_artifact("decoder_weights").load()
        scores = modeling.region_scores(modeling.load_sam(args.model, weights).to(device), images)
        results.append((name, scores))
        low, high = gain_interval(untrained, scores)
        print(f"  {name + ' v' + str(version.number):<24} dice {mean_dice(scores):.4f}  iou {iou(scores):.4f}  "
              f"vs untrained {mean_dice(scores) - mean_dice(untrained):+.4f} (95% {low:+.4f} to {high:+.4f})")  # fmt: skip
    for name, scores in results[1:]:
        low, high = gain_interval(results[0][1], scores)
        print(f"  {name} vs {results[0][0]}: {mean_dice(scores) - mean_dice(results[0][1]):+.4f} (95% {low:+.4f} to {high:+.4f})")
    if args.group_column:
        print(f"  by {args.group_column} (regions, then dice: untrained, " + ", ".join(n for n, _ in results) + ")")
        by_group = defaultdict(list)
        for i, group in enumerate(groups):
            by_group[group].append(i)
        for group, ids in sorted(by_group.items(), key=lambda kv: str(kv[0])):
            cells = [np.concatenate([s[i]["dice"] for i in ids]).mean() for s in [untrained] + [r[1] for r in results]]
            count = sum(len(untrained[i]["dice"]) for i in ids)
            print(f"    {str(group):<14} {count:>4}  " + "  ".join(f"{c:.3f}" for c in cells))
    sys.stdout.flush()
    os._exit(0)  # MPS and streaming can crash at interpreter shutdown


if __name__ == "__main__":
    main()
