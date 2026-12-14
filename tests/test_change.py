"""Pairing buildings across two dates (synthetic masks), and per-building masks from the finder."""

import numpy as np
import pytest

from sam_plat import change, segment
from sam_plat.segment import Instance


def square(x, y, size=20):
    return Instance(x, y, np.ones((size, size), dtype=bool), 0.9)


def test_overlap_of_shifted_squares():
    a, b = square(0, 0), square(10, 0)
    assert change.intersection(a, b) == 200
    assert change.overlap_matrix([a], [b])[0, 0] == pytest.approx(200 / 600)
    assert change.intersection(a, square(50, 50)) == 0


def test_every_kind_of_change():
    before = [square(0, 0), square(100, 0), square(200, 0), square(300, 0)]
    after = [
        square(1, 1),  # barely moved
        square(110, 0),  # shifted by half a width: IoU 1/3, altered
        square(500, 500),  # new
    ]  # the buildings at x=200 and x=300 are gone
    result = change.compare(before, after)
    assert [(i, j) for i, j, _ in result.unchanged] == [(0, 0)]
    assert [(i, j) for i, j, _ in result.altered] == [(1, 1)]
    assert result.removed == [2, 3]
    assert result.added == [2]
    assert result.counts() == {"before": 4, "after": 3, "unchanged": 1, "altered": 1, "removed": 2, "added": 1}
    assert result.best_overlap()[0] > 0.8 and result.best_overlap()[3] == 0


def test_pairing_is_one_to_one():
    result = change.compare([square(0, 0), square(2, 0)], [square(1, 0)])
    assert len(result.pairs) == 1
    assert len(result.removed) + len(result.unchanged) + len(result.altered) == 2


def test_empty_sides():
    assert change.compare([], []).counts()["before"] == 0
    only_after = change.compare([], [square(0, 0)])
    assert only_after.added == [0] and only_after.removed == []
    assert change.compare([square(0, 0)], []).removed == [0]


def test_masks_for_drawing():
    result = change.compare([square(0, 0), square(100, 0)], [square(0, 0), square(300, 0)])
    maps = result.masks((50, 400))
    assert maps["unchanged"][:20, :20].all() and maps["removed"][:20, 100:120].all()
    assert maps["added"][:20, 300:320].all() and not maps["altered"].any()


def test_crop_to_content():
    mask = np.zeros((10, 10), dtype=bool)
    mask[3:5, 6:9] = True
    x0, y0, cut = segment.crop_to_content(mask)
    assert (x0, y0, cut.shape) == (6, 3, (2, 3))
    assert segment.crop_to_content(np.zeros((4, 4), dtype=bool)) is None


def test_instances_match_the_union(tiny_sam, tiny_detector):
    from PIL import Image
    from transformers import RTDetrForObjectDetection

    from sam_plat import detection

    weights = detection.weights_to_bytes(RTDetrForObjectDetection.from_pretrained(tiny_detector))
    finder = segment.Segmenter.from_weights(weights, tiny_sam, None, "cpu")
    image = Image.fromarray(np.random.default_rng(1).integers(0, 255, (300, 600, 3), dtype=np.uint8))
    analysis = finder.analyze(image)

    found = finder.instances(analysis, segment.FLOOR)
    union = np.zeros((300, 600), dtype=bool)
    for item in found:
        x0, y0, x1, y1 = item.box
        assert 0 <= x0 < x1 <= 600 and 0 <= y0 < y1 <= 300 and item.mask.any()
        union[y0:y1, x0:x1] |= item.mask
    assert (union == finder.mask(analysis, segment.FLOOR)).all()
    assert [i.score for i in found] == sorted((i.score for i in found), reverse=True)
