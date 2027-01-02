"""Compare the buildings of two co-registered images of the same place (no ZenML or web imports).

Each image goes through the building finder (sam_plat.segment), which gives one mask per
building. Buildings are then paired across the two dates by how much their masks overlap:

    unchanged  paired, overlap (IoU) >= `same`
    altered    paired, overlap between `partial` and `same`: grown, shrunk, partly gone, shifted
    removed    in the first image, nothing in the second overlapping at least `partial`
    added      the reverse

This needs no labels, but it only sees footprints. A roof torn off in place, or rubble the
detector still calls a building, looks "unchanged". It also assumes the images line up; a
shift of a few pixels between dates is tolerated, a different viewing angle is not.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from sam_plat.segment import Instance

SAME = 0.5
PARTIAL = 0.2
INSIDE = 0.5  # an outline with this share of itself in a larger one of the same image is probably of the same building


def intersection(a: Instance, b: Instance) -> int:
    """Pixels both masks cover."""
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    if x0 >= x1 or y0 >= y1:
        return 0
    return int((a.mask[y0 - ay0 : y1 - ay0, x0 - ax0 : x1 - ax0] & b.mask[y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0]).sum())


def nested(found: Sequence[Instance], least: float = INSIDE) -> List[Tuple[int, int]]:
    """(smaller, larger) for every outline of one image with at least `least` of itself in a larger one."""
    if not found:
        return []
    boxes, areas, out = np.array([i.box for i in found]), np.array([i.area for i in found]), []
    for i in range(len(found) - 1):
        rest = boxes[i + 1 :]
        sides = np.minimum(boxes[i, 2:], rest[:, 2:]) - np.maximum(boxes[i, :2], rest[:, :2])
        room = np.prod(np.clip(sides, 0, None), axis=1)  # what the masks share is at most what their boxes do
        for j in np.flatnonzero(room >= least * np.minimum(areas[i], areas[i + 1 :])) + i + 1:
            small, large = (i, int(j)) if areas[i] <= areas[j] else (int(j), i)
            if intersection(found[i], found[j]) >= least * areas[small]:
                out.append((small, large))
    return out


def groups(found: Sequence[Instance], least: float = INSIDE) -> List[List[int]]:
    """The outlines of one image, with those that are `nested` together: each group is probably one building, drawn whole and in pieces.

    Nothing is dropped, because neither the whole nor the pieces are reliably the right ones (docs/evaluation.md, section 17).
    """
    first = list(range(len(found)))

    def root(i: int) -> int:
        while first[i] != i:
            i = first[i]
        return i

    for a, b in nested(found, least):
        low, high = sorted((root(a), root(b)))
        first[high] = low
    out: Dict[int, List[int]] = {}
    for i in range(len(found)):
        out.setdefault(root(i), []).append(i)
    return list(out.values())


def overlap_matrix(first: List[Instance], second: List[Instance]) -> np.ndarray:
    """(len(first), len(second)) IoU of every pair; pairs whose boxes miss each other are 0."""
    areas_a = np.array([i.area for i in first])
    areas_b = np.array([i.area for i in second])
    iou = np.zeros((len(first), len(second)))
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            inter = intersection(a, b)
            if inter:
                iou[i, j] = inter / (areas_a[i] + areas_b[j] - inter)
    return iou


@dataclass
class Comparison:
    first: List[Instance] = field(repr=False)
    second: List[Instance] = field(repr=False)
    pairs: List[Tuple[int, int, float]]  # (index in first, index in second, IoU) for every pairing
    same: float = SAME
    partial: float = PARTIAL

    @property
    def unchanged(self) -> List[Tuple[int, int, float]]:
        return [p for p in self.pairs if p[2] >= self.same]

    @property
    def altered(self) -> List[Tuple[int, int, float]]:
        return [p for p in self.pairs if self.partial <= p[2] < self.same]

    @property
    def removed(self) -> List[int]:
        paired = {i for i, _, iou in self.pairs if iou >= self.partial}
        return [i for i in range(len(self.first)) if i not in paired]

    @property
    def added(self) -> List[int]:
        paired = {j for _, j, iou in self.pairs if iou >= self.partial}
        return [j for j in range(len(self.second)) if j not in paired]

    def best_overlap(self) -> np.ndarray:
        """Per building of the first image, its IoU with its partner (0 if none): low means changed."""
        best = np.zeros(len(self.first))
        for i, _, iou in self.pairs:
            best[i] = iou
        return best

    def counts(self) -> Dict[str, int]:
        return {
            "before": len(self.first),
            "after": len(self.second),
            "unchanged": len(self.unchanged),
            "altered": len(self.altered),
            "removed": len(self.removed),
            "added": len(self.added),
        }

    def masks(self, shape: Tuple[int, int]) -> Dict[str, np.ndarray]:
        """(height, width) bool maps for drawing: removed (as before), added (as after), altered and unchanged (as after)."""
        out = {k: np.zeros(shape, dtype=bool) for k in ("removed", "added", "altered", "unchanged")}

        def paint(name: str, item: Instance) -> None:
            x0, y0, x1, y1 = item.box
            out[name][y0:y1, x0:x1] |= item.mask

        for i in self.removed:
            paint("removed", self.first[i])
        for j in self.added:
            paint("added", self.second[j])
        for _, j, _ in self.altered:
            paint("altered", self.second[j])
        for _, j, _ in self.unchanged:
            paint("unchanged", self.second[j])
        return out


def compare(first: List[Instance], second: List[Instance], same: float = SAME, partial: float = PARTIAL) -> Comparison:
    """Pair buildings one-to-one by overlap (Hungarian matching on IoU)."""
    from scipy.optimize import linear_sum_assignment

    pairs: List[Tuple[int, int, float]] = []
    if first and second:
        iou = overlap_matrix(first, second)
        rows, cols = linear_sum_assignment(-iou)
        pairs = [(int(i), int(j), float(iou[i, j])) for i, j in zip(rows, cols) if iou[i, j] > 0]
    return Comparison(first, second, pairs, same, partial)
