"""Does fine-tuning help on a dataset too small for a validation split?

    uv run python experiments/crossval.py --dataset Sai150/roof-top-dataset --image-column image \
        --label-column mask --class-id 255 --trial lr=1e-5,epochs=8 --trial lr=1e-4,epochs=8

K-fold cross-validation over contiguous blocks of rows: each fold trains a fresh decoder
on the other folds and scores its own block, so every image is scored once by a model
that never saw it. Rows next to the held-out block (`--buffer`) are left out of training
too, in case neighbours are near-duplicates. Each trial is compared with untrained SAM on
the same images, with a 95% interval from resampling images.

Trial settings: lr, epochs, jitter, and init=<registry model> to start from a registered decoder.
"""

import argparse
import os
import time
from typing import Dict, List

import numpy as np

from experiments.sweep import gain_interval, mean_dice
from sam_plat import modeling
from sam_plat.data import encode_image

DEFAULTS = {"lr": 1e-5, "epochs": 8, "jitter": 10.0, "init": ""}


def parse_trial(text: str) -> Dict:
    settings = dict(DEFAULTS)
    for part in text.split(","):
        key, _, value = part.partition("=")
        if key not in DEFAULTS:
            raise argparse.ArgumentTypeError(f"unknown setting '{key}', use {sorted(DEFAULTS)}")
        settings[key] = type(DEFAULTS[key])(value)
    return settings


def main() -> None:
    from datasets import load_dataset
    from transformers import SamProcessor
    from zenml.client import Client

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--model", default="facebook/sam-vit-base")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--buffer", type=int, default=2)
    parser.add_argument("--max-regions", type=int, default=32)
    parser.add_argument("--trial", type=parse_trial, action="append", required=True)
    args = parser.parse_args()

    device = modeling.pick_device("auto")
    processor = SamProcessor.from_pretrained(args.model)
    encoder = modeling.load_sam(args.model).to(device)
    rows = load_dataset(args.dataset, split=args.split)
    tiles = [
        encode_image(encoder, processor, r[args.image_column], r[args.label_column], args.class_id, 0.002, args.max_regions)
        for r in rows
    ]  # fmt: skip
    keep = [i for i, tile in enumerate(tiles) if tile is not None]
    tiles = [tiles[i] for i in keep]
    n = len(tiles)
    blocks = np.array_split(np.arange(n), args.folds)
    untrained = modeling.region_scores(encoder, tiles)
    print(f"{n} images, {args.folds} folds; untrained SAM dice {mean_dice(untrained):.4f}", flush=True)

    registry = Client()
    for trial in args.trial:
        name = ",".join(f"{k}={v}" for k, v in trial.items() if v != "")
        weights = None
        if trial["init"]:
            weights = registry.get_model_version(trial["init"], "production").get_artifact("decoder_weights").load()
        scores: List = [None] * n
        started = time.time()
        for fold, block in enumerate(blocks):
            lo, hi = block.min() - args.buffer, block.max() + args.buffer
            train = [tiles[i] for i in range(n) if not lo <= i <= hi]
            model = modeling.load_sam(args.model, weights).to(device)
            modeling.train_decoder(
                model, train, epochs=trial["epochs"], learning_rate=trial["lr"],
                box_jitter=trial["jitter"], seed=fold,
            )  # fmt: skip
            for i, s in zip(block, modeling.region_scores(model, [tiles[i] for i in block])):
                scores[i] = s
            del model
        low, high = gain_interval(untrained, scores)
        print(
            f"RESULT {name}: dice {mean_dice(scores):.4f}, vs untrained "
            f"{mean_dice(scores) - mean_dice(untrained):+.4f} (95% {low:+.4f} to {high:+.4f}), "
            f"{(time.time() - started) / 60:.1f} min", flush=True,
        )  # fmt: skip
    os._exit(0)


if __name__ == "__main__":
    main()
