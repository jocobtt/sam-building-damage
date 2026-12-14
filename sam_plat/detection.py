"""Building detector (RT-DETR): sampling, training, evaluation and weights (no ZenML imports).

SAM needs a box per object. This learns to supply them, so the whole pipeline can run on an
image with no ground truth. Targets are the connected regions of the class mask, the same
regions SAM is prompted with elsewhere in this project, so touching objects are one box.
"""

import io
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from sam_plat.data.prompts import binarize_mask, find_regions

DETECTOR_BASE = "PekingU/rtdetr_r18vd"  # Apache-2.0, 20M parameters, pretrained on COCO
SIZE = 640  # the detector's input side; tiles are resized to it
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)

Tile = Tuple[np.ndarray, np.ndarray]  # image uint8 (H, W, 3); boxes (K, 4) x_min, y_min, x_max, y_max


# ---- matching ----------------------------------------------------------------------------


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) intersection over union of two sets of boxes."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=-1)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=-1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def detection(predicted: np.ndarray, truth: np.ndarray, threshold: float = 0.5) -> Tuple[int, int, int]:
    """(true positives, predicted, truth): greedy one-to-one matching at IoU >= threshold."""
    if not len(predicted) or not len(truth):
        return 0, len(predicted), len(truth)
    ious, matched, hits = box_iou(predicted, truth), set(), 0
    for i in np.argsort(-ious.max(1)):
        j = int(np.argmax(np.where([k in matched for k in range(len(truth))], -1, ious[i])))
        if ious[i, j] >= threshold and j not in matched:
            matched.add(j)
            hits += 1
    return hits, len(predicted), len(truth)


# ---- data --------------------------------------------------------------------------------


def load_tiles(
    dataset: str,
    split: str,
    count: int,
    *,
    class_id: int,
    image_column: str = "image",
    label_column: str = "mask",
    min_region_fraction: float = 0.002,
    seed: int = 0,
) -> List[Tile]:
    """The first `count` tiles of the shuffled split that contain the class.

    The split is downloaded whole and shuffled, never streamed in order: datasets are often
    stored one area after another, and the first rows would all be from the same place.
    """
    from datasets import load_dataset

    tiles: List[Tile] = []
    for row in load_dataset(dataset, split=split).shuffle(seed=seed):
        _, boxes = find_regions(binarize_mask(row[label_column], class_id), min_region_fraction, 255)
        if len(boxes):
            boxes = boxes.astype(np.float32)
            boxes[:, 2:] += 1  # find_regions' boxes are inclusive
            tiles.append((np.asarray(row[image_column].convert("RGB")), boxes))
            if len(tiles) == count:
                break
    return tiles


def tiles_to_bytes(tiles: List[Tile]) -> bytes:
    """Serialize, with each image as lossless PNG."""
    from PIL import Image

    pngs = []
    for image, _ in tiles:
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        pngs.append(torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8))
    out = io.BytesIO()
    torch.save({"images": pngs, "boxes": [torch.from_numpy(boxes) for _, boxes in tiles]}, out)
    return out.getvalue()


def tiles_from_bytes(data: bytes) -> List[Tile]:
    from PIL import Image

    stored = torch.load(io.BytesIO(data), weights_only=True)
    return [
        (np.asarray(Image.open(io.BytesIO(png.numpy().tobytes())).convert("RGB")), boxes.numpy())
        for png, boxes in zip(stored["images"], stored["boxes"])
    ]


def to_input(image: np.ndarray) -> torch.Tensor:
    from PIL import Image

    resized = Image.fromarray(np.ascontiguousarray(image)).resize((SIZE, SIZE), Image.BILINEAR)
    return torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255  # RT-DETR takes 0-1, unnormalized


def to_target(boxes: np.ndarray, size: Tuple[int, int], flip_x: bool = False, flip_y: bool = False) -> dict:
    """Normalized (cx, cy, w, h) boxes for a (height, width) image, optionally flipped with it."""
    x0, y0, x1, y1 = (boxes / [size[1], size[0], size[1], size[0]]).T
    if flip_x:
        x0, x1 = 1 - x1, 1 - x0
    if flip_y:
        y0, y1 = 1 - y1, 1 - y0
    cxcywh = np.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], axis=1)
    return {"class_labels": torch.zeros(len(boxes), dtype=torch.long), "boxes": torch.from_numpy(cxcywh).float()}


# ---- model -------------------------------------------------------------------------------


def load_base(model_name: str = DETECTOR_BASE) -> Any:
    """A pretrained detector with a fresh one-class head."""
    from transformers import RTDetrForObjectDetection

    model = RTDetrForObjectDetection.from_pretrained(model_name, num_labels=1, ignore_mismatched_sizes=True)
    # The label map still describes the pretrained classes; a config rebuilt from it would size the head wrong.
    model.config.id2label, model.config.label2id = {0: "object"}, {"object": 0}
    return model


def weights_to_bytes(model: Any, state: Optional[Dict[str, torch.Tensor]] = None) -> bytes:
    """Config and weights together, so loading needs nothing from the Hub."""
    buffer = io.BytesIO()
    state = model.state_dict() if state is None else state
    torch.save({"config": model.config.to_json_string(), "state": {k: v.cpu() for k, v in state.items()}}, buffer)
    return buffer.getvalue()


def load_detector(weights: bytes) -> Any:
    from transformers import RTDetrConfig, RTDetrForObjectDetection

    stored = torch.load(io.BytesIO(weights), weights_only=True)
    model = RTDetrForObjectDetection(RTDetrConfig.from_dict(json.loads(stored["config"])))
    model.load_state_dict(stored["state"])
    return model.eval()


@torch.no_grad()
def predict_boxes(model: Any, images: List[np.ndarray], batch: int = 8) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Per image: every query's box in the image's own pixels, and its confidence."""
    model.eval()
    device = next(model.parameters()).device
    results = []
    for start in range(0, len(images), batch):
        chunk = images[start : start + batch]
        out = model(pixel_values=torch.stack([to_input(i) for i in chunk]).to(device))
        scores = out.logits.sigmoid().max(-1).values.cpu().numpy()
        cx, cy, w, h = out.pred_boxes.cpu().numpy().transpose(2, 0, 1)
        for i, image in enumerate(chunk):
            height, width = image.shape[:2]
            boxes = np.stack(
                [(cx[i] - w[i] / 2) * width, (cy[i] - h[i] / 2) * height, (cx[i] + w[i] / 2) * width, (cy[i] + h[i] / 2) * height], 1
            )  # fmt: skip
            results.append((np.clip(boxes, 0, [width, height, width, height]), scores[i]))
    return results


def detection_scores(model: Any, tiles: List[Tile]) -> Dict[str, float]:
    """Precision and recall at IoU 0.5, at the confidence threshold with the best F1."""
    if not tiles:
        raise ValueError("no tiles to evaluate")
    predictions = predict_boxes(model, [image for image, _ in tiles])
    best: Dict[str, float] = {"f1": -1.0}
    for threshold in THRESHOLDS:
        hits = guessed = total = 0
        for (boxes, scores), (_, truth) in zip(predictions, tiles):
            h, g, t = detection(boxes[scores >= threshold], truth)
            hits, guessed, total = hits + h, guessed + g, total + t
        precision, recall = hits / max(guessed, 1), hits / max(total, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best["f1"]:
            best = {"f1": f1, "precision": precision, "recall": recall, "threshold": threshold}
    return best


def train_detector(
    model: Any,
    train_tiles: List[Tile],
    val_tiles: List[Tile],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    eval_every: int = 3,
    on_epoch: Optional[Callable[[int, float, Optional[Dict[str, float]]], None]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Fine-tune on the tiles with random flips; return the weights of the best validation epoch.

    The best epoch is chosen on `val_tiles` (checked every `eval_every` epochs and at the end),
    so that score is slightly optimistic: score a held-out split for the honest number.
    """
    if epochs < 1 or not train_tiles or batch_size < 1 or len(train_tiles) < batch_size:
        raise ValueError("need at least one epoch and one full batch of training tiles")
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": learning_rate / 10}, {"params": rest, "lr": learning_rate}], weight_decay=1e-4
    )
    steps = epochs * (len(train_tiles) // batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.05, 1 - s / steps))

    best_state: Dict[str, torch.Tensor] = {}
    best: Dict[str, float] = {"f1": -1.0}
    for epoch in range(epochs):
        model.train()
        losses = []
        order = rng.permutation(len(train_tiles))
        for start in range(0, len(order) - batch_size + 1, batch_size):
            pixels, targets = [], []
            for i in order[start : start + batch_size]:
                image, boxes = train_tiles[i]
                flip_x, flip_y = bool(rng.integers(2)), bool(rng.integers(2))
                size = image.shape[:2]
                image = image[:, ::-1] if flip_x else image
                image = image[::-1] if flip_y else image
                pixels.append(to_input(image))
                targets.append({k: v.to(device) for k, v in to_target(boxes, size, flip_x, flip_y).items()})
            loss = model(pixel_values=torch.stack(pixels).to(device), labels=targets).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        scores = None
        if (epoch + 1) % eval_every == 0 or epoch + 1 == epochs:
            scores = detection_scores(model, val_tiles)
            if scores["f1"] > best["f1"]:
                best = scores
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if on_epoch:
            on_epoch(epoch, float(np.mean(losses)), scores)
    return best_state, best
