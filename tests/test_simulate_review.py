import importlib.util
from pathlib import Path

import numpy as np

from sam_plat.segment import Instance

SPEC = importlib.util.spec_from_file_location("simulate_review", Path(__file__).parent.parent / "experiments" / "simulate_review.py")
sim = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sim)


def building(x, y, w=10, h=10):
    return Instance(x, y, np.ones((h, w), dtype=bool), 1.0)


def test_partner_needs_enough_overlap_and_picks_the_best():
    truth = [(building(0, 0), 1), (building(50, 0), 3)]
    assert sim.partner([1, 0, 11, 10], truth) == 0
    assert sim.partner([50, 0, 60, 10], truth) == 1
    assert sim.partner([7, 0, 17, 10], truth) is None  # a sliver of overlap is not the same building
    assert sim.partner([0, 0, 10, 10], []) is None


def test_click_points_are_inside_both_the_label_and_the_found_box_and_centre_first():
    region = building(0, 0, 20, 20)
    box = [5, 5, 15, 15]
    points = sim.click_points(box, region)
    assert points and points[0] in [(9, 9), (9, 10), (10, 9), (10, 10)]  # the middle of the box
    assert all(5 <= x < 15 and 5 <= y < 15 for x, y in points) and len(points) <= sim.TRIES
    assert sim.click_points([100, 100, 110, 110], region) == []  # the box misses the label entirely


def test_it_refuses_to_touch_the_test_shard(monkeypatch):
    import pytest

    monkeypatch.setattr("sys.argv", ["simulate_review.py", "--data", ".local/xbd/test-00000-of-00006.parquet"])
    with pytest.raises(SystemExit):
        sim.main()


def test_false_alarms_and_misses_use_overlap_with_the_labels():
    truth = np.zeros((60, 60), dtype=bool)
    truth[5:20, 5:20] = True  # labelled and shown
    truth[40:55, 40:55] = True  # labelled but not shown: a miss
    shown = np.zeros_like(truth)
    shown[5:20, 5:20] = True
    shown[30:38, 5:15] = True  # shown but not labelled: a false alarm
    alarms = sim.false_alarms(shown, truth, min_area=20)
    missed = sim.misses(shown, truth, min_area=20)
    assert len(alarms) == 1 and alarms[0][33, 8] and not alarms[0][10, 10]
    assert len(missed) == 1 and missed[0][45, 45]
    assert sim.false_alarms(shown, truth, min_area=10**6) == []  # tiny slivers are not worth a click


def test_click_point_is_inside_a_bent_region_and_the_box_is_padded_but_clipped():
    ring = np.zeros((40, 40), dtype=bool)
    ring[5:35, 5:35] = True
    ring[10:30, 10:30] = False  # the centroid is in the hole
    x, y = sim.inside_point(ring)
    assert ring[y, x]
    assert sim.padded_box(ring, pad=3) == [2.0, 2.0, 38.0, 38.0]
    assert sim.padded_box(ring, pad=10) == [0.0, 0.0, 40.0, 40.0]
