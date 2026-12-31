"""xBD's original outlines: every building on its own, where the footprint raster merges buildings that touch.

`experiments/fetch_xbd_outlines.py` writes the file this reads. No ZenML, web or model imports.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sam_plat.damage import MIN_AREA
from sam_plat.platform import LOCAL_DIR
from sam_plat.segment import Instance

OUTLINES = LOCAL_DIR / "xbd" / "outlines" / "outlines.parquet"
SHIFT = 0.5  # pixels: with it the filled outlines match xBD's own rasters best (IoU 0.98, against 0.94 without)
UNGRADED = 4  # the outline file's code for a building nobody could grade; 0-3 are damage.LEVELS


def scene_of(image_name: str) -> str:
    """'tier3/images/joplin-tornado_00000012' -> 'joplin-tornado_00000012'."""
    return image_name.split("/")[-1]


def fill(ring: np.ndarray, size: Tuple[int, int]) -> Optional[Instance]:
    """The pixels inside one ring ((n, 2) x, y), clipped to a (width, height) image; None if nothing of it is inside."""
    from PIL import Image, ImageDraw

    width, height = size
    ring = ring + SHIFT
    x0, y0 = max(0, int(np.floor(ring[:, 0].min()))), max(0, int(np.floor(ring[:, 1].min())))
    x1, y1 = min(width, int(np.ceil(ring[:, 0].max())) + 1), min(height, int(np.ceil(ring[:, 1].max())) + 1)
    if len(ring) < 3 or x1 <= x0 or y1 <= y0:
        return None
    canvas = Image.new("1", (x1 - x0, y1 - y0))
    ImageDraw.Draw(canvas).polygon([(x - x0, y - y0) for x, y in ring.tolist()], fill=1)
    mask = np.asarray(canvas)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return None
    return Instance(x0 + int(cols[0]), y0 + int(rows[0]), mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].copy(), 1.0)


class Outlines:
    """Buildings by scene. `scenes` limits what is kept in memory (all of xBD is 425,000 buildings)."""

    def __init__(self, scenes: Optional[Sequence[str]] = None, path: Path = OUTLINES):
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        if not path.exists():
            raise SystemExit(f"{path} is missing: run `uv run python experiments/fetch_xbd_outlines.py` (about 60 MB)")
        table = pq.read_table(path, columns=["source_file", "damage", "polygon_xy", "polygon_len"])
        if scenes is not None:
            import pyarrow as pa

            table = table.filter(pc.is_in(table["source_file"], value_set=pa.array(sorted({scene_of(s) for s in scenes}))))
        self._rows: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for name, level, xy, length in zip(*(table[c] for c in ("source_file", "damage", "polygon_xy", "polygon_len"))):
            self._rows[name.as_py()] = tuple(
                np.zeros(0) if v.values is None else v.values.to_numpy(zero_copy_only=False) for v in (level, xy, length)
            )  # fmt: skip

    def __contains__(self, image_name: str) -> bool:
        return scene_of(image_name) in self._rows

    def buildings(self, image_name: str, size: Tuple[int, int] = (1024, 1024), min_area: int = MIN_AREA) -> List[Tuple[Instance, int]]:
        """Every outlined building of at least `min_area` pixels with its level, `UNGRADED` ones included."""
        levels, xy, lengths = self._rows[scene_of(image_name)]
        rings = np.split(xy.reshape(-1, 2), np.cumsum(lengths.astype(int))[:-1]) if len(lengths) else []
        found = [(fill(ring, size), int(level)) for ring, level in zip(rings, levels)]
        return [(b, level) for b, level in found if b is not None and b.area >= min_area]

    def graded(self, image_name: str, size: Tuple[int, int] = (1024, 1024)) -> List[Tuple[Instance, int]]:
        """What `damage.labelled_buildings` gives, with touching buildings kept apart: the ones that have a right answer."""
        return [(b, level) for b, level in self.buildings(image_name, size) if level != UNGRADED]
