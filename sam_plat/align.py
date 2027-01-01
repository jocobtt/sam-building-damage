"""Line up two images of one place (no ZenML or web imports).

Satellite images of two dates often sit a few pixels apart. The damage grades hardly mind, but the footprint comparison
(sam_plat/change.py) does: at 12 px most untouched houses stop counting as "unchanged". `fit` measures one shift for the whole pair
from the images' fine detail, and says when it found no match at all, as for photos of two different places.

It finds a shift only: not a rotation, a different scale, or the lean of tall buildings seen from another angle.
The limits below were chosen on xBD validation pairs (docs/evaluation.md, section 12).
"""

from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np

from sam_plat.segment import Instance, crop_to_content

REACH = 40  # the largest shift looked for, in pixels each way
LEAST = 4  # smaller shifts are left alone: they change neither grades nor footprints much
TRUST = 0.06  # the least match that counts, for images of 1024 px and up; pairs of different places reach 0.031 there
SIDE = 2048  # larger images are judged by their middle


@dataclass(frozen=True)
class Fit:
    dx: int  # how far right of the before image the after image lies
    dy: int  # and how far down
    match: float  # how alike the fine detail is there, up to 1
    trusted: bool  # False: no shift makes these two images match

    @property
    def moves(self) -> bool:
        """Whether the after image should be moved."""
        return self.trusted and float(np.hypot(self.dx, self.dy)) >= LEAST


def detail(image: Any) -> np.ndarray:
    """Edges and texture, without brightness or colour, which differ between dates. 0 where the image is blank."""
    from scipy import ndimage

    width, height = image.size
    x, y = max(0, (width - SIDE) // 2), max(0, (height - SIDE) // 2)
    pixels = np.asarray(image.convert("RGB").crop((x, y, min(width, x + SIDE), min(height, y + SIDE))))
    grey = pixels.astype(np.float32).mean(-1)
    out = ndimage.gaussian_filter(grey, 1) - ndimage.gaussian_filter(grey, 8)
    out *= ndimage.binary_erosion(pixels.max(-1) > 0, iterations=12, border_value=1)  # the edge of a blank area is not detail
    return np.clip(out / (out.std() + 1e-6), -3, 3)


def fit(before: Any, after: Any) -> Fit:
    """The shift between two PIL images of the same size."""
    from scipy import fft

    if before.size != after.size:
        raise ValueError("lining up needs two images of the same size")
    a, b = detail(before), detail(after)
    scale = float(np.sqrt((a**2).sum() * (b**2).sum()))
    if scale == 0:
        return Fit(0, 0, 0.0, False)
    reach = min(REACH, (min(a.shape) - 1) // 2)
    match = fft.irfft2(fft.rfft2(b) * np.conj(fft.rfft2(a)), s=a.shape) / scale
    match = np.roll(match, (reach, reach), (0, 1))[: 2 * reach + 1, : 2 * reach + 1]
    row, column = np.unravel_index(match.argmax(), match.shape)
    best = float(match[row, column])
    needed = TRUST * max(1.0, 1024 / float(np.sqrt(a.size)))  # chance matches are stronger in small images
    return Fit(int(column) - reach, int(row) - reach, best, best >= needed)


def onto_before(after: Any, shift: Fit) -> Any:
    """The after image moved back onto the before image, black along the edges it no longer covers."""
    from PIL import Image

    out = Image.new("RGB", after.size)
    out.paste(after.convert("RGB"), (-shift.dx, -shift.dy))
    return out


def moved(items: List[Instance], shift: Fit, size: Tuple[int, int]) -> List[Instance]:
    """Buildings of the after image, moved with it and cut at the image's edge; those pushed right out are dropped."""
    width, height = size
    out = []
    for item in items:
        x0, y0, x1, y1 = (int(v) for v in item.box)
        x, y = x0 - shift.dx, y0 - shift.dy
        left, top, right, bottom = max(x, 0), max(y, 0), min(x + x1 - x0, width), min(y + y1 - y0, height)
        if left < right and top < bottom:
            tight = crop_to_content(item.mask[top - y : bottom - y, left - x : right - x])
            if tight is not None:
                out.append(Instance(left + tight[0], top + tight[1], tight[2], item.score))
    return out


def covered(items: List[Instance], shift: Fit, size: Tuple[int, int]) -> List[bool]:
    """Which before-buildings the moved after image still mostly shows: the others can't be graded."""
    width, height = size
    out = []
    for item in items:
        rows, columns = np.nonzero(item.mask)
        x, y = columns + item.x0 + shift.dx, rows + item.y0 + shift.dy
        out.append(bool(((x >= 0) & (x < width) & (y >= 0) & (y < height)).mean() > 0.5))
    return out
