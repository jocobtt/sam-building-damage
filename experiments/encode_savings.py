"""What do lazy window encoding and an fp16 encoder buy on real images, with the registered models, and what do they cost in quality?

    uv run python experiments/encode_savings.py [--images 20] [--out result.json]

For each held-out xBD image (the `before` side of the test pairs; each is 1024 px, so a plain grid of 4 windows of 512 px,
plus overlapping ones for buildings on its seams):

  * windows: how many hold a box at the app's confidence threshold, i.e. how many the app now encodes instead of all of them
  * time: analyze + encoding the way the app did it before (every window) against the way it does now (windows with a box),
    in fp32 and with the fp16 encoder
  * quality: the buildings SAM outlines with the fp16 encoder against the fp32 ones, one mask per detected building, as
    intersection over union. Lazy encoding cannot change a mask (an unencoded window has no box to decode), and the tests check that;
    fp16 can, a little.

Uses the registry (`--detector`, `--decoder`, as in `python -m sam_plat.web`) and the xBD pairs. Run it with nothing else heavy open:
two copies of the models are loaded.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    from datasets import load_dataset

    from sam_plat import modeling, web
    from sam_plat.segment import Segmenter, confidence
    from sam_plat.segment import windows as grid

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=".local/datasets/xbd-pairs")
    parser.add_argument("--split", default="test")
    parser.add_argument("--detector", default="building-detector-xbd-outlines")
    parser.add_argument("--decoder", default="sam-buildings-xbd:1")
    parser.add_argument("--sam", default="facebook/sam-vit-base")
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out")
    args = parser.parse_args()

    device = modeling.pick_device(args.device)
    detector_weights, detector_meta, _ = web.registered(args.detector, "detector_weights")
    decoder_weights, decoder_meta, _ = web.registered(args.decoder, "decoder_weights")
    sam = decoder_meta.get("base_model", args.sam)
    threshold = confidence(detector_meta, 0.5)
    fp32 = Segmenter.from_weights(detector_weights, sam, decoder_weights, device, "fp32")
    fp16 = Segmenter.from_weights(detector_weights, sam, decoder_weights, device, "fp16") if device != "cpu" else None
    rows = load_dataset(args.data, split=args.split).select(range(args.images))
    print(f"{device}; {args.detector} + {args.decoder}; threshold {threshold}; {args.images} images", flush=True)

    def clock(segmenter: Segmenter, image, everything: bool) -> float:
        start = time.perf_counter()
        analysis = segmenter.analyze(image)
        if everything:
            segmenter.ensure(analysis, range(len(grid(*image.size))))  # what the app did before: every window of the plain grid, which comes first
        else:
            segmenter.ensure_for(analysis, threshold)
        return time.perf_counter() - start

    segmenter_ready = fp32.analyze(rows[0]["t1_image"].convert("RGB"))  # warm up kernels
    fp32.ensure(segmenter_ready, [0])
    if fp16:
        fp16.ensure(fp16.analyze(rows[0]["t1_image"].convert("RGB")), [0])

    windows, needed = [], []
    seconds = {"before: every window, fp32": [], "now: windows with a box, fp32": [], "now: windows with a box, fp16": []}
    ious: list = []
    counts_equal = True
    for n, row in enumerate(rows):
        image = row["t1_image"].convert("RGB")
        analysis = fp32.analyze(image)
        needs = {int(w) for w in analysis.window[analysis.scores >= threshold]}
        windows.append(len(grid(*image.size)))
        needed.append(len(needs))
        seconds["before: every window, fp32"].append(clock(fp32, image, True))
        seconds["now: windows with a box, fp32"].append(clock(fp32, image, False))
        if fp16:
            seconds["now: windows with a box, fp16"].append(clock(fp16, image, False))
            a16 = fp16.analyze(image)
            a32 = fp32.analyze(image)
            mine, theirs = fp16.instances(a16, threshold), fp32.instances(a32, threshold)
            counts_equal &= len(mine) == len(theirs)
            for x, y in zip(mine, theirs):
                if x.box == y.box:
                    a, b = np.zeros((1100, 1100), bool), np.zeros((1100, 1100), bool)
                    a[: x.mask.shape[0], : x.mask.shape[1]] = x.mask
                    b[: y.mask.shape[0], : y.mask.shape[1]] = y.mask
                    union = np.logical_or(a, b).sum()
                    ious.append(1.0 if union == 0 else float(np.logical_and(a, b).sum() / union))
        print(f"  {n + 1}/{args.images}: {len(needs)} windows encoded; the plain grid has {windows[-1]}", flush=True)

    total_windows, total_needed = sum(windows), sum(needed)
    print(f"\nwindows encoded: {total_needed} of {total_windows} ({100 * total_needed / total_windows:.0f} %); {sum(1 for w, k in zip(windows, needed) if k < w)} of {args.images} images encode fewer than the plain grid")
    base = statistics.mean(seconds["before: every window, fp32"])
    print(f"\n{'':44}{'s/image':>9}{'vs before':>11}")
    for name, values in seconds.items():
        if values:
            print(f"{name:44}{statistics.mean(values):9.2f}{base / statistics.mean(values):10.2f}x")
    if ious:
        print(f"\nfp16 vs fp32 masks over {len(ious)} detected buildings: mean IoU {statistics.mean(ious):.4f}, 5th percentile {np.percentile(ious, 5):.3f}, min {min(ious):.3f}; same number of buildings: {counts_equal}")
    if args.out:
        Path(args.out).write_text(json.dumps({"device": device, "threshold": threshold, "images": args.images, "windows": total_windows, "windows_encoded": total_needed,
                                              "seconds": {k: statistics.mean(v) for k, v in seconds.items() if v}, "fp16_mask_iou": {"n": len(ious), "mean": statistics.mean(ious) if ious else None,
                                              "p05": float(np.percentile(ious, 5)) if ious else None, "min": min(ious) if ious else None}, "same_building_count": counts_equal}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
