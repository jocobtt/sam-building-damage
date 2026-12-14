"""Building masks as GeoJSON polygons (no ZenML or web imports).

Outlines are traced with OpenCV and simplified (`epsilon` pixels of tolerance), so a roof becomes a
handful of vertices rather than a staircase of pixels. If the image is a GeoTIFF with a simple
north-up transform, vertices are written in its coordinates; otherwise they stay in image pixels
(x right, y down). Only the outer ring of each building is kept, holes such as courtyards are filled.
Pixel coordinates follow OpenCV's convention: a vertex is the centre of a boundary pixel.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sam_plat.segment import Instance

MODEL_PIXEL_SCALE, MODEL_TIEPOINT, GEO_KEYS = 33550, 33922, 34735
PROJECTED_CRS_KEY, GEOGRAPHIC_CRS_KEY = 3072, 2048


@dataclass
class Georef:
    """pixel (col, row) -> (x, y) = (origin_x + col * dx, origin_y - row * dy), in EPSG:`epsg`."""

    origin_x: float
    origin_y: float
    dx: float
    dy: float
    epsg: Optional[int]
    geographic: bool

    def point(self, col: float, row: float) -> Tuple[float, float]:
        return self.origin_x + col * self.dx, self.origin_y - row * self.dy


def georeference(image: Any) -> Optional[Georef]:
    """The georeferencing of a PIL-opened GeoTIFF, or None (any other image, or a rotated/tilted transform)."""
    tags = getattr(image, "tag_v2", None)
    if tags is None or MODEL_PIXEL_SCALE not in tags or MODEL_TIEPOINT not in tags:
        return None
    scale, tie = tags[MODEL_PIXEL_SCALE], tags[MODEL_TIEPOINT]
    if len(scale) < 2 or len(tie) < 6:
        return None
    epsg, geographic = None, False
    keys = list(tags.get(GEO_KEYS, ()))
    for k in range(4, len(keys) - 3, 4):
        key, location, _, value = keys[k : k + 4]
        if location == 0 and key in (PROJECTED_CRS_KEY, GEOGRAPHIC_CRS_KEY) and value not in (0, 32767):
            epsg, geographic = int(value), key == GEOGRAPHIC_CRS_KEY
    col, row, _, x, y, _ = tie[:6]
    return Georef(x - col * scale[0], y + row * scale[1], float(scale[0]), float(scale[1]), epsg, geographic)


def outline(item: Instance, epsilon: float = 1.5) -> Optional[np.ndarray]:
    """(n, 2) vertices in image pixels of the building's largest blob, simplified; None if too small."""
    import cv2

    padded = np.pad(item.mask.astype(np.uint8), 1)  # so blobs touching the edge close
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    ring = cv2.approxPolyDP(biggest, epsilon, True)[:, 0, :].astype(float)
    if len(ring) < 3:
        return None
    return ring - 1 + [item.x0, item.y0]  # undo the padding, place in the image


def shoelace(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def to_geojson(
    items: List[Instance], georef: Optional[Georef] = None, epsilon: float = 1.5, extra: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """A FeatureCollection with one polygon per building; `extra[i]` adds properties to the i-th building."""
    features = []
    for n, item in enumerate(items):
        ring = outline(item, epsilon)
        if ring is None:
            continue
        properties: Dict[str, Any] = {"score": round(item.score, 3), "area_pixels": item.area, **(extra[n] if extra else {})}
        if georef is not None:
            ring = np.array([georef.point(x, y) for x, y in ring])
            if not georef.geographic:
                properties["area"] = round(item.area * georef.dx * georef.dy, 2)  # CRS units squared
        coordinates = ring.tolist() + [ring[0].tolist()]
        features.append({"type": "Feature", "properties": properties, "geometry": {"type": "Polygon", "coordinates": [coordinates]}})
    collection: Dict[str, Any] = {"type": "FeatureCollection", "features": features}
    if georef is None:
        collection["properties"] = {"coordinates": "image pixels (x right, y down), not georeferenced"}
    elif georef.epsg is not None and georef.epsg != 4326:
        collection["crs"] = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{georef.epsg}"}}
    return collection
