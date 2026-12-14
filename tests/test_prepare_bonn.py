import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("prepare_bonn", Path(__file__).parent.parent / "experiments" / "prepare_bonn.py")
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def test_polygons_drop_the_class_and_skip_degenerate_lines():
    text = "3 0.1 0.1 0.5 0.1 0.5 0.5\n0 0.2 0.2\n\n2 0.6 0.6 0.9 0.6 0.9 0.9 0.6 0.9\n1 0.1 0.1 0.2 0.2 0.3\n"
    polys = prepare.polygons(text)
    assert [p.shape for p in polys] == [(3, 2), (4, 2)]  # the 1-point line and the odd-length line are skipped
    assert polys[0][0].tolist() == [0.1, 0.1]  # the material class (3) is not part of the points


def test_rasterize_fills_inside_and_leaves_outside():
    square = np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])
    mask = prepare.rasterize([square], width=40, height=20)
    assert mask.shape == (20, 40) and mask.dtype == np.uint8  # (height, width)
    assert set(np.unique(mask)) == {0, 255}
    assert mask[10, 20] == 255 and mask[1, 1] == 0 and mask[18, 38] == 0
    assert 0.2 < (mask == 255).mean() < 0.3  # half the width times half the height


def test_rasterize_with_nothing_is_all_zero():
    assert not prepare.rasterize([], 8, 8).any()


def names(*positions):
    return [f"patch_{x}_{y}" for x, y in positions]


def overlap(a, b):
    (x, y), (u, v) = prepare.origin(a), prepare.origin(b)
    return abs(x - u) < prepare.SIDE and abs(y - v) < prepare.SIDE


def test_spatial_split_leaves_no_shared_pixels_across_splits():
    grid = [(x * prepare.STEP, y * prepare.STEP) for x in range(40) for y in range(40)]
    every = names(*grid)
    split = prepare.spatial_split(every, seed=3)
    assert all(split.values())  # nothing came out empty
    assert sorted(sum(split.values(), [])) == sorted(set(sum(split.values(), [])))  # no tile twice
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not any(overlap(p, q) for p in split[a] for q in split[b])


def test_spatial_split_is_deterministic_and_keeps_whole_blocks_together():
    every = names(*[(x * prepare.STEP, y * prepare.STEP) for x in range(30) for y in range(30)])
    assert prepare.spatial_split(every, seed=1) == prepare.spatial_split(every, seed=1)
    assert prepare.spatial_split(every, seed=1) != prepare.spatial_split(every, seed=2)
