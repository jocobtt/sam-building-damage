"""The encoder benchmark's own helpers (the benchmark itself needs the real SAM weights and the xBD pairs)."""

import importlib.util
from pathlib import Path

import numpy as np

from sam_plat import segment, synthetic

SPEC = importlib.util.spec_from_file_location("profile_encode", Path(__file__).parent.parent / "experiments" / "profile_encode.py")
profile_encode = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile_encode)


def test_iou_is_one_for_equal_masks_zero_for_disjoint_and_one_for_two_empty_ones():
    a = np.zeros((10, 10), bool)
    a[:5] = True
    b = np.zeros((10, 10), bool)
    b[5:] = True
    c = a.copy()
    c[0] = False  # 4 of a's 5 rows
    assert profile_encode.iou(a, a) == 1.0 and profile_encode.iou(a, b) == 0.0
    assert profile_encode.iou(a, c) == 0.8 and profile_encode.iou(np.zeros((3, 3), bool), np.zeros((3, 3), bool)) == 1.0


def test_labelled_buildings_become_boxes_local_to_the_window_that_holds_their_centre():
    made = synthetic.scene(2)  # 200 px scene: four squares of 30 px
    frames = [(0, 0, 100, 200), (100, 0, 200, 200)]
    boxes = profile_encode.building_boxes(made["footprint"], frames)
    assert [b.shape for b in boxes] == [(2, 4), (2, 4)] and all(b.dtype == np.float32 for b in boxes)
    squares = synthetic.positions()  # x = 10, 55, 100, 145
    assert sorted(boxes[0][:, 0].tolist()) == [10.0, 55.0]  # left window: x as is
    assert sorted(boxes[1][:, 0].tolist()) == [0.0, 45.0]  # right window: x minus 100, a box starting at the seam is clipped to it
    assert all((b[:, 2] <= 100).all() and (b[:, 0] >= 0).all() for b in boxes) and len(squares) == 4


def test_a_window_with_no_buildings_gives_an_empty_box_array_of_the_right_shape():
    footprint = np.zeros((1024, 1024), np.uint8)
    footprint[10:60, 10:60] = 1
    boxes = profile_encode.building_boxes(footprint, segment.windows(1024, 1024))
    assert [len(b) for b in boxes] == [1, 0, 0, 0] and boxes[1].shape == (0, 4)
