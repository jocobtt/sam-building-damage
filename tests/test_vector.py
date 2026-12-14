"""Outlines and GeoJSON from masks."""

import numpy as np
import pytest
from PIL import Image

from sam_plat import vector
from sam_plat.segment import Instance


def block(x0=5, y0=7, h=12, w=20):
    return Instance(x0, y0, np.ones((h, w), dtype=bool), 0.8)


def test_rectangle_becomes_four_vertices_in_image_coordinates():
    ring = vector.outline(block())
    assert len(ring) == 4
    assert ring[:, 0].min() == 5 and ring[:, 0].max() == 24 and ring[:, 1].min() == 7 and ring[:, 1].max() == 18


def test_noisy_edge_is_simplified():
    mask = np.ones((40, 40), dtype=bool)
    mask[::2, 0] = False  # a jagged left edge
    assert len(vector.outline(Instance(0, 0, mask, 1.0), epsilon=2.0)) <= 6


def test_geojson_without_georeference():
    out = vector.to_geojson([block(), Instance(0, 0, np.zeros((3, 3), dtype=bool), 0.5)])
    assert len(out["features"]) == 1  # the empty mask has no outline
    ring = out["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and len(ring) == 5
    assert out["features"][0]["properties"] == {"score": 0.8, "area_pixels": 240}
    assert "not georeferenced" in out["properties"]["coordinates"]


def test_geojson_with_projected_georeference():
    geo = vector.Georef(origin_x=1000.0, origin_y=5000.0, dx=0.5, dy=0.5, epsg=2193, geographic=False)
    out = vector.to_geojson([block()], geo)
    xs = [p[0] for p in out["features"][0]["geometry"]["coordinates"][0]]
    ys = [p[1] for p in out["features"][0]["geometry"]["coordinates"][0]]
    assert (min(xs), max(xs)) == (1002.5, 1012.0) and (min(ys), max(ys)) == (4991.0, 4996.5)  # y flips
    assert out["features"][0]["properties"]["area"] == 60.0  # 240 px * 0.25 m^2
    assert out["crs"]["properties"]["name"] == "urn:ogc:def:crs:EPSG::2193"


def test_geographic_georeference_has_no_crs_member_for_wgs84():
    geo = vector.Georef(170.0, -43.0, 1e-5, 1e-5, 4326, True)
    out = vector.to_geojson([block()], geo)
    assert "crs" not in out and "area" not in out["features"][0]["properties"]


def test_georeference_read_from_geotiff_tags(tmp_path):
    from PIL import TiffImagePlugin

    image = Image.new("RGB", (30, 20))
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[vector.MODEL_PIXEL_SCALE] = (0.3, 0.3, 0.0)
    info[vector.MODEL_TIEPOINT] = (0.0, 0.0, 0.0, 1570000.0, 5180000.0, 0.0)
    info[vector.GEO_KEYS] = (1, 1, 0, 1, vector.PROJECTED_CRS_KEY, 0, 1, 2193)
    path = tmp_path / "geo.tif"
    image.save(path, tiffinfo=info)
    geo = vector.georeference(Image.open(path))
    assert geo is not None and geo.epsg == 2193 and not geo.geographic
    assert geo.point(10, 10) == pytest.approx((1570003.0, 5179997.0))
    assert vector.georeference(Image.new("RGB", (4, 4))) is None
