"""Turn a semantic label map into SAM box prompts: one per connected region of a class.

The first experiments drew one box around every pixel of the class, so two
sidewalks on opposite sides of a street produced a box covering most of the image.
Labels are also class ids (0..N), so the mask has to be binarized first; feeding ids
into the loss is what made it go negative.
"""

from typing import Tuple

import numpy as np
import torch
from scipy import ndimage


def binarize_mask(label_map: np.ndarray, class_id: int) -> np.ndarray:
    """uint8 {0, 1} mask that is 1 where ``label_map == class_id``."""
    return (np.asarray(label_map) == class_id).astype(np.uint8)


def find_regions(
    mask: np.ndarray, min_area_fraction: float = 0.002, max_regions: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    """Split a binary mask into its connected regions (diagonal neighbours count).

    Regions smaller than ``min_area_fraction`` of the image are label noise and are
    dropped; of the rest, the ``max_regions`` largest are kept.

    Returns:
        region_map: uint8, 0 for background and 1..K for the kept regions.
        boxes: float32 (K, 4) as ``[x_min, y_min, x_max, y_max]``, inclusive.
    """
    if not 1 <= max_regions <= 255:
        raise ValueError("max_regions must be between 1 and 255")
    components, count = ndimage.label(mask, structure=np.ones((3, 3)))
    areas = np.bincount(components.ravel(), minlength=count + 1)[1:]
    min_area = max(1, int(min_area_fraction * mask.size))
    largest_first = np.argsort(-areas, kind="stable")
    keep = [i + 1 for i in largest_first if areas[i] >= min_area][:max_regions]

    region_map = np.zeros(mask.shape, dtype=np.uint8)
    boxes = []
    slices = ndimage.find_objects(components)
    for new_id, component in enumerate(keep, start=1):
        rows, cols = slices[component - 1]
        region_map[components == component] = new_id
        boxes.append([cols.start, rows.start, cols.stop - 1, rows.stop - 1])
    return region_map, np.array(boxes, dtype=np.float32).reshape(-1, 4)


def jitter_boxes(
    boxes: torch.Tensor,
    jitter: float,
    size_hw: Tuple[int, int],
    generator: torch.Generator,
) -> torch.Tensor:
    """Grow each side of each box by a random 0..``jitter`` pixels, staying in the image.

    Teaches the decoder to cope with imprecise prompts. Evaluation uses tight boxes.
    """
    h, w = size_hw
    noise = torch.rand(boxes.shape, generator=generator) * jitter
    grown = boxes + noise * torch.tensor([-1.0, -1.0, 1.0, 1.0])
    upper = torch.tensor([w - 1, h - 1, w - 1, h - 1], dtype=boxes.dtype)
    return torch.minimum(grown.clamp(min=0), upper)
