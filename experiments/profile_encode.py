"""Where does the app's time go, and what does a faster image encoder cost in quality?

    uv run python experiments/profile_encode.py [--images 3] [--repeat 5] [--out result.json]

The load test showed that about 93 % of a request's compute is the `encode` stage: SAM's image encoder, run on each 512 px window of
the image upscaled to 1024 px. This script times that stage the way `Segmenter.analyze` runs it and in a few cheaper ways
(batching the windows, half precision), and then checks what each does to the answer:

  * the embeddings' cosine similarity with the full-precision ones, and
  * the masks SAM draws from them for the real labelled buildings of the same images (the decoder stays full precision, as in
    the app): how much a mask differs from the one the full-precision embedding gives, as intersection over union.

A speed-up that changes the masks is a model change, not an optimisation, so the report says how much it changes them and leaves the
decision to a person. Needs the SAM weights (Hugging Face cache) and the xBD pairs; no registry, no network (set HF_HUB_OFFLINE=1).
Timings are wall-clock after a warm-up, with the accelerator synchronised so queued work is counted.
"""

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def sync(device: str) -> None:
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def timed(device: str, work: Callable[[], Any]) -> tuple:
    sync(device)
    start = time.perf_counter()
    result = work()
    sync(device)
    return result, time.perf_counter() - start


def accelerator_gib(device: str) -> float:
    """Memory the accelerator's allocator is holding (0 on CPU). On Apple silicon this is shared with the rest of the machine."""
    import torch

    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return 0.0


def free_accelerator(device: str) -> None:
    import gc

    import torch

    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def encoders(sam: Any, processor: Any, device: str, batch: int) -> Dict[str, Callable[[List[Any]], List[Any]]]:
    """Each way of turning a list of window crops into one fp32 CPU embedding per window."""
    import torch

    half = copy.deepcopy(sam).half().to(device)

    def per_window(model: Any, dtype: Any) -> Callable[[List[Any]], List[Any]]:
        def run(crops: List[Any]) -> List[Any]:
            out = []
            for crop in crops:
                pixels = processor(crop, return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
                with torch.no_grad():
                    out.append(model.get_image_embeddings(pixels).float().cpu())
            return out

        return run

    def batched(model: Any, dtype: Any) -> Callable[[List[Any]], List[Any]]:
        def run(crops: List[Any]) -> List[Any]:
            out: List[Any] = []
            for start in range(0, len(crops), batch):
                pixels = processor(crops[start : start + batch], return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
                with torch.no_grad():
                    out.extend(model.get_image_embeddings(pixels).float().cpu().split(1))
            return out

        return run

    # Cheapest first: the batched ones hold `batch` images' attention matrices at once, which on a Mac is memory shared with everything else.
    return {
        "fp32, one window at a time (the app today)": per_window(sam, torch.float32),
        "fp16, one window at a time": per_window(half, torch.float16),
        f"fp32, batches of {batch}": batched(sam, torch.float32),
        f"fp16, batches of {batch}": batched(half, torch.float16),
    }


def split_baseline(sam: Any, processor: Any, device: str, crops: List[Any]) -> Dict[str, float]:
    """The current path, with its three parts timed separately: CPU preprocessing, the encoder, and the copy back."""
    import torch

    pre = fwd = back = 0.0
    for crop in crops:
        pixels, t = timed(device, lambda: processor(crop, return_tensors="pt")["pixel_values"])
        pre += t
        pixels = pixels.to(device)
        with torch.no_grad():
            embedding, t = timed(device, lambda: sam.get_image_embeddings(pixels))
        fwd += t
        _, t = timed(device, lambda: embedding.cpu())
        back += t
    return {"preprocess": pre, "encoder": fwd, "copy_back": back}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def building_boxes(footprint: np.ndarray, frames: List[tuple]) -> List[np.ndarray]:
    """The labelled buildings of an image as boxes local to the window that holds their centre (float32 (k, 4) per window)."""
    from sam_plat import damage

    per_window: List[List[List[float]]] = [[] for _ in frames]
    for building, _ in damage.labelled_buildings(footprint, footprint):
        x0, y0, x1, y1 = building.box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for n, (wx0, wy0, wx1, wy1) in enumerate(frames):
            if wx0 <= cx < wx1 and wy0 <= cy < wy1:
                per_window[n].append([max(x0, wx0) - wx0, max(y0, wy0) - wy0, min(x1, wx1) - wx0, min(y1, wy1) - wy0])
                break
    return [np.array(p, dtype=np.float32).reshape(-1, 4) for p in per_window]


def main() -> int:
    import torch
    from datasets import load_dataset
    from transformers import SamProcessor

    from sam_plat import modeling, segment

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=".local/datasets/xbd-pairs")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", default="facebook/sam-vit-base")
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=5, help="timed repetitions per image and variant")
    parser.add_argument("--batch", type=int, default=2, help="windows per forward pass in the batched variants (memory grows with it)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out")
    args = parser.parse_args()

    device = modeling.pick_device(args.device)
    sam = modeling.load_sam(args.model).to(device)
    free_accelerator(device)
    processor = SamProcessor.from_pretrained(args.model)
    rows = load_dataset(args.data, split=args.split).select(range(args.images))
    variants = encoders(sam, processor, device, args.batch)
    names = list(variants)
    baseline = names[0]

    seconds: Dict[str, List[float]] = {n: [] for n in names}
    cosine: Dict[str, List[float]] = {n: [] for n in names}
    mask_iou: Dict[str, List[float]] = {n: [] for n in names}
    gib: Dict[str, float] = {n: 0.0 for n in names}
    split: List[Dict[str, float]] = []
    windows_per_image: List[int] = []

    for row in rows:
        image = row["t1_image"].convert("RGB")
        frames = segment.windows(*image.size)
        crops = [image.crop(f) for f in frames]
        windows_per_image.append(len(frames))
        boxes = building_boxes(np.asarray(row["t1_mask"]), frames)
        for run in variants.values():  # warm up: compile kernels, allocate
            run(crops)
        split.append(split_baseline(sam, processor, device, crops))

        reference = variants[baseline](crops)
        reference_masks = [
            np.concatenate(list(segment.sam_masks(sam, processor, c, e, b, device))) if len(b) else np.zeros((0, *c.size[::-1]), bool)
            for c, e, b in zip(crops, reference, boxes)
        ]
        for name, run in variants.items():
            free_accelerator(device)
            for _ in range(args.repeat):
                _, t = timed(device, lambda: run(crops))
                seconds[name].append(t)
            made = run(crops)
            gib[name] = max(gib[name], accelerator_gib(device))
            for ours, theirs in zip(made, reference):
                cosine[name].append(float(torch.nn.functional.cosine_similarity(ours.flatten(), theirs.flatten(), dim=0)))
            for c, e, b, ref in zip(crops, made, boxes, reference_masks):
                if len(b):
                    got = np.concatenate(list(segment.sam_masks(sam, processor, c, e, b, device)))
                    mask_iou[name].extend(iou(g, r) for g, r in zip(got, ref))
        print(f"  image done: {len(frames)} windows, {sum(len(b) for b in boxes)} labelled buildings", flush=True)

    base = statistics.mean(seconds[baseline])
    rows_out = []
    for name in names:
        ious = mask_iou[name] or [1.0]
        rows_out.append({
            "variant": name, "seconds_mean": statistics.mean(seconds[name]), "seconds_sd": statistics.pstdev(seconds[name]),
            "speedup": base / statistics.mean(seconds[name]), "embedding_cosine_min": min(cosine[name]),
            "mask_iou_mean": statistics.mean(ious), "mask_iou_p05": float(np.percentile(ious, 5)), "mask_iou_min": min(ious),
            "masks_compared": len(mask_iou[name]), "accelerator_gib": gib[name],
        })  # fmt: skip
    parts = {k: statistics.mean(s[k] for s in split) for k in split[0]}
    total = sum(parts.values())
    print(f"\ndevice {device}, {args.model}, {args.images} images of {statistics.mean(windows_per_image):.0f} windows, {args.repeat} repeats each\n")
    print("Where the current encode stage goes (per image):")
    for k, v in parts.items():
        print(f"  {k:12} {v:6.3f} s  {100 * v / total:4.0f} %")
    print(f"\n{'variant':46} {'s/image':>8} {'speed-up':>9} {'emb. cos min':>13} {'mask IoU mean':>14} {'p05':>6} {'min':>6} {'GiB':>5}")
    for r in rows_out:
        print(f"{r['variant']:46} {r['seconds_mean']:8.3f} {r['speedup']:8.2f}x {r['embedding_cosine_min']:13.5f} {r['mask_iou_mean']:14.4f} {r['mask_iou_p05']:6.3f} {r['mask_iou_min']:6.3f} {r['accelerator_gib']:5.1f}")
    print(f"\nmask IoU is against the masks the fp32 embeddings give, over {rows_out[0]['masks_compared']} labelled buildings; 1.0 means identical masks.")
    if args.out:
        Path(args.out).write_text(json.dumps({"device": device, "model": args.model, "images": args.images, "repeat": args.repeat, "stage_split": parts, "variants": rows_out}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
