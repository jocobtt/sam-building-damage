import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

from sam_plat import damage
from sam_plat.segment import Instance

SPEC = importlib.util.spec_from_file_location("damage_cues", Path(__file__).parent.parent / "experiments" / "damage_cues.py")
cues = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cues)


def scene():
    rng = np.random.default_rng(0)
    before = Image.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8))
    after = Image.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8))
    building = Instance(80, 80, np.ones((40, 40), dtype=bool), 1.0)  # a square in the middle
    return before, after, building


def test_building_only_greys_the_surroundings_and_keeps_the_building():
    before, after, building = scene()
    crop = damage.Crop(size=64, context=2.0)
    full = damage.crop_pair(before, after, building.box, crop)
    kept = cues.masked_crop(before, after, building, crop, keep_inside=True)
    assert (kept[:, 0, 0] == cues.GREY).all() and (kept[:, 63, 63] == cues.GREY).all()  # corners are surroundings
    assert (kept[:, 32, 32] == full[:, 32, 32]).all()  # the middle is the building


def test_surroundings_greys_the_building_and_keeps_what_is_around_it():
    before, after, building = scene()
    crop = damage.Crop(size=64, context=2.0)
    full = damage.crop_pair(before, after, building.box, crop)
    kept = cues.masked_crop(before, after, building, crop, keep_inside=False)
    assert (kept[:, 32, 32] == cues.GREY).all()
    assert (kept[:, 0, 0] == full[:, 0, 0]).all() and (kept[:, 63, 63] == full[:, 63, 63]).all()
    # and the two views together cover every pixel exactly once, give or take the edge of the footprint
    inside = cues.masked_crop(before, after, building, crop, keep_inside=True)
    grey_in, grey_out = (inside == cues.GREY).all(axis=(0, 3)), (kept == cues.GREY).all(axis=(0, 3))
    assert not (grey_in & grey_out).any()


def test_interval_resamples_whole_pairs_and_brackets_the_value():
    spec = importlib.util.spec_from_file_location("score_structural", Path(__file__).parent.parent / "experiments" / "score_structural.py")
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)
    pairs = np.repeat(np.arange(10), 20)  # ten pairs of twenty buildings
    right = np.tile(np.array([1.0] * 15 + [0.0] * 5), 10)  # 75% right in every pair
    value, low, high = scoring.interval(pairs, lambda idx: float(right[idx].mean()), rounds=200)
    assert value == 0.75 and low == high == 0.75  # identical pairs: nothing to resample
    varied = np.concatenate([np.ones(20) if p < 5 else np.zeros(20) for p in range(10)])  # five perfect pairs, five hopeless
    value, low, high = scoring.interval(pairs, lambda idx: float(varied[idx].mean()), rounds=400)
    assert value == 0.5 and low < 0.5 < high and low >= 0.1 and high <= 0.9
