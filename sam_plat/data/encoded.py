"""Images pre-encoded by SAM's frozen vision encoder.

Only the mask decoder is trained, so each image needs the (slow) encoder exactly once;
training and evaluation then run on these cached embeddings.
"""

import io
import math
from dataclasses import dataclass, fields
from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from sam_plat.data.prompts import binarize_mask, find_regions

MASK_SIZE = 256  # SAM's low-resolution mask grid, a quarter of its 1024px input


@dataclass
class EncodedImage:
    embedding: torch.Tensor  # (256, 64, 64) float16: cast to float32 before use
    boxes: torch.Tensor  # (K, 4) float32, in the resized (longest side 1024) frame
    masks: torch.Tensor  # (K, 256, 256) bool, aligned with SAM's pred_masks
    resized_hw: Tuple[int, int]  # image size after resizing, before padding

    @property
    def valid_hw(self) -> Tuple[int, int]:
        """The part of the 256x256 grid that is image rather than padding."""
        h, w = self.resized_hw
        return math.ceil(h / 4), math.ceil(w / 4)


def encode_image(
    model: Any,
    processor: Any,
    image: Any,
    label_map: Any,
    class_id: int,
    min_area_fraction: float = 0.002,
    max_regions: int = 8,
) -> Optional[EncodedImage]:
    """Encode one image and its regions of ``class_id``; None if there are none."""
    region_map, boxes = find_regions(binarize_mask(label_map, class_id), min_area_fraction, max_regions)
    if not len(boxes):
        return None

    # The processor resizes the region map exactly like the image, so targets line up.
    inputs = processor(
        image.convert("RGB"),
        segmentation_maps=region_map,
        input_boxes=[boxes.tolist()],
        return_tensors="pt",
    )
    region_ids = torch.arange(1, len(boxes) + 1)
    masks = inputs["labels"][0] == region_ids[:, None, None]
    visible = masks.flatten(1).any(1)  # a thin region can vanish at 256x256
    if not visible.any():
        return None

    device = next(model.parameters()).device
    with torch.no_grad():
        embedding = model.get_image_embeddings(inputs["pixel_values"].to(device))[0]
    height, width = inputs["reshaped_input_sizes"][0].tolist()
    return EncodedImage(
        embedding=embedding.half().cpu(),  # half the memory, and hundreds are held at once
        boxes=inputs["input_boxes"][0].float()[visible],
        masks=masks[visible],
        resized_hw=(int(height), int(width)),
    )


def to_bytes(images: List[EncodedImage]) -> bytes:
    """Serialize, with the boolean masks packed to one bit per pixel."""
    items = []
    for image in images:
        item = {field.name: getattr(image, field.name) for field in fields(image)}
        item["masks"] = torch.from_numpy(np.packbits(image.masks.numpy(), axis=-1))
        items.append(item)
    buffer = io.BytesIO()
    torch.save(items, buffer)
    return buffer.getvalue()


def from_bytes(payload: bytes) -> List[EncodedImage]:
    items = torch.load(io.BytesIO(payload), weights_only=True)
    for item in items:
        masks = np.unpackbits(item["masks"].numpy(), axis=-1, count=MASK_SIZE)
        item["masks"] = torch.from_numpy(masks.astype(bool))
    return [EncodedImage(**item) for item in items]
