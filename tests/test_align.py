"""Lining up two dates of one place, on made-up ground."""

import numpy as np
import pytest
from PIL import Image

from sam_plat import align, assess
from sam_plat.segment import Analysis, Instance


def ground(seed=0, size=320):
    noise = np.random.default_rng(seed).integers(1, 255, (size // 8, size // 8, 3), dtype=np.uint8)
    return Image.fromarray(noise).resize((size, size), 3)


def pushed(image, dx, dy):
    out = Image.new("RGB", image.size)
    out.paste(image, (dx, dy))
    return out


def test_a_shift_is_measured_and_undone_in_different_light():
    before = ground()
    after = pushed(before.point(lambda v: 20 + v // 2), 9, -6)
    shift = align.fit(before, after)
    assert (shift.dx, shift.dy) == (9, -6) and shift.trusted and shift.moves
    back = np.asarray(align.onto_before(after, shift))
    assert np.array_equal(back[10:-10, :-10], np.asarray(before.point(lambda v: 20 + v // 2))[10:-10, :-10])


def test_small_shifts_are_left_alone_and_unrelated_or_blank_images_are_not_trusted():
    before = ground()
    small = align.fit(before, pushed(before, 2, 1))
    assert (small.dx, small.dy) == (2, 1) and small.trusted and not small.moves
    unrelated = align.fit(before, ground(seed=1))
    assert not unrelated.trusted and not unrelated.moves
    assert not align.fit(before, Image.new("RGB", before.size)).trusted
    with pytest.raises(ValueError, match="same size"):
        align.fit(before, ground(size=160))


def test_buildings_move_with_the_image_and_are_cut_at_its_edge():
    square = lambda x, y: Instance(x, y, np.ones((20, 20), dtype=bool), 0.9)
    shift = align.Fit(10, 5, 0.5, True)
    items = align.moved([square(50, 50), square(0, 50), square(5, 50)], shift, (100, 100))
    assert [i.box for i in items] == [(40, 45, 60, 65), (0, 45, 10, 65), (0, 45, 15, 65)]
    assert align.moved([square(0, 0)], align.Fit(30, 0, 0.5, True), (100, 100)) == []
    # the after image now ends 10 px short of the right edge, 5 short of the bottom
    assert align.covered([square(50, 50), square(75, 50)], shift, (100, 100)) == [True, True]
    assert align.covered([square(80, 50)], align.Fit(15, 0, 0.5, True), (100, 100)) == [False]


class FakeClassifier:
    from sam_plat.damage import Crop

    crop = Crop(size=16)


def test_an_assessment_grades_the_moved_image_in_the_before_images_pixels(monkeypatch):
    seen = []
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: np.eye(4)[[0] * len(crops)])
    monkeypatch.setattr("sam_plat.damage.crop_pair", lambda b, a, box, crop, **kw: seen.append(a) or np.zeros((2, 16, 16, 3), dtype=np.uint8))
    square = lambda x, y: Instance(x, y, np.ones((20, 20), dtype=bool), 0.9)
    analysis = lambda image: Analysis(image, np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int), [], [])
    first, second = analysis(ground()), analysis(pushed(ground(), 15, 0))
    find = lambda a, t: [square(100, 100), square(300, 100)] if a is first else [square(115, 100)]

    as_is = assess.assess(first, second, 0.5, FakeClassifier(), find)
    assert as_is.status == ["removed", "removed"] and "alignment" not in as_is.counts()

    seen.clear()
    result = assess.assess(first, second, 0.5, FakeClassifier(), find, alignment=align.fit(first.image, second.image))
    assert result.status == ["unchanged"] and result.before[0].box == (100, 100, 120, 120)  # the other fell off the after image
    assert np.array_equal(np.asarray(seen[0])[:, :300], np.asarray(first.image)[:, :300])
    report = result.counts()["alignment"]
    assert report["moved"] and (report["dx"], report["dy"], report["off_edge"]) == (15, 0, 1)
