"""Run a registered building detector on tiles and write answers for llm_compare.py to score.

    uv run python experiments/predict_detector.py --detector building-detector-whu \
        --split test --tiles 100 --out .local/llm/test-detector.jsonl
    uv run python experiments/llm_compare.py score --split test --tiles 100 \
        --llm .local/llm/test-detector.jsonl --decoder sam-buildings-whu --min-score <t>

Uses the `production` version of the detector. Its run metadata records the confidence threshold
that scored best on validation: pass that as `--min-score`. Tiles are the same ones
llm_compare.py uses, so the detector is compared with the LLM, OWLv2 and true boxes on equal terms.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from experiments.llm_compare import select_tiles
from sam_plat import detection, modeling


def main() -> None:
    from zenml.client import Client

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", required=True, help="registry model name; its production version is used")
    parser.add_argument("--dataset", default=".local/datasets/whu")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--tiles", type=int, default=100)
    parser.add_argument("--class-id", type=int, default=255)
    parser.add_argument("--min-region-fraction", type=float, default=0.002)
    parser.add_argument("--floor", type=float, default=0.05, help="lowest confidence written out")
    parser.add_argument("--out", default=".local/llm/detector.jsonl")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    version = Client().get_model_version(args.detector, "production")
    model = detection.load_detector(version.get_artifact("detector_weights").load()).to(modeling.pick_device(args.device))
    print(f"{args.detector} v{version.number}, best confidence on validation: {version.run_metadata.get('confidence_threshold')}")
    tiles = select_tiles(args)
    start = time.time()
    results = detection.predict_boxes(model, [np.asarray(image.convert("RGB")) for _, image, _ in tiles])
    seconds = round((time.time() - start) / max(len(tiles), 1), 3)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as out:
        for (index, _, _), (boxes, scores) in zip(tiles, results):
            keep = scores >= args.floor
            buildings = [{"box": [round(float(v), 1) for v in b], "score": round(float(s), 4)} for b, s in zip(boxes[keep], scores[keep])]
            row = {"tile": index, "mode": "boxes", "convention": "pixels", "model": f"{args.detector} v{version.number}",
                   "buildings": buildings, "seconds": seconds, "raw": None}  # fmt: skip
            out.write(json.dumps(row) + "\n")
    print(f"wrote {len(tiles)} tiles to {args.out} ({seconds}s per tile)")
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
