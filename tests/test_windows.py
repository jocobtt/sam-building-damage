import numpy as np
import pytest

from sam_plat import detection, segment


@pytest.mark.parametrize("length", [100, 256, 257, 512, 513, 1000, 1024, 4096])
@pytest.mark.parametrize("tile", [256, 512])
def test_overlapping_windows_cover_the_image_and_share_at_least_a_quarter(length, tile):
    frames = segment.overlapping_windows(length, 50, tile)
    assert frames[0][0] == 0 and frames[-1][2] == length
    for a, b in zip(frames, frames[1:]):
        assert a[2] - b[0] >= tile // 4 - 1 and b[2] - b[0] == tile


def test_a_box_is_cut_only_by_an_edge_inside_the_image():
    boxes = np.array([[0, 10, 50, 50], [470, 10, 512, 50], [100, 100, 150, 150]], dtype=float)
    assert segment.cut_by_edge(boxes, (0, 0, 512, 512), 1024, 512).tolist() == [False, True, False]
    assert segment.cut_by_edge(boxes, (0, 0, 512, 512), 512, 512).tolist() == [False, False, False]


def test_a_building_seen_whole_replaces_its_halves_even_if_a_half_scored_higher():
    boxes = np.array([[480, 0, 512, 60], [512, 0, 560, 60], [480, 0, 560, 60]], dtype=float)
    assert segment.merge(boxes, np.array([0.9, 0.8, 0.6]), np.array([True, True, False])).tolist() == [2]


def test_a_building_no_window_holds_whole_is_still_reported():
    boxes = np.array([[100, 0, 512, 60], [256, 0, 700, 60]], dtype=float)
    assert len(segment.merge(boxes, np.array([0.9, 0.8]), np.array([True, True]))) >= 1
    assert segment.merge(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=bool)).tolist() == []


def test_sam_gets_the_whole_building_and_the_plain_grid_when_that_will_do():
    boxes = np.array([[100, 100, 140, 140], [490, 100, 540, 140], [0, 0, 30, 30]], dtype=float)
    frames, home = segment.home_windows(boxes, 1024, 1024)
    assert frames[:4] == segment.windows(1024, 1024) and home[0] == 0 and home[2] == 0
    x0, y0, x1, y1 = frames[home[1]]
    assert home[1] >= 4 and x0 <= 490 - segment.MARGIN and x1 >= 540 + segment.MARGIN


def test_only_the_windows_a_threshold_needs_are_encoded():
    calls = []
    boxes, scores = np.array([[10, 10, 50, 50], [600, 600, 650, 650]], dtype=float), np.array([0.9, 0.3])
    frames, home = segment.home_windows(boxes, 1024, 1024)
    analysis = segment.Analysis(None, boxes, scores, home, frames, [None] * len(frames), encode=lambda n: calls.append(n) or n)
    segmenter = segment.Segmenter.__new__(segment.Segmenter)
    for threshold in (0.5, 0.5, 0.2):
        segmenter.ensure_for(analysis, threshold)
    assert calls == [0, 3]


def test_the_window_side_travels_with_the_weights(tiny_detector):
    model = detection.load_base(str(tiny_detector))
    assert detection.window_side(model) == 512  # not recorded: a detector from before this existed
    tiles = [(np.zeros((256, 256, 3), dtype=np.uint8), np.array([[10, 10, 60, 60]], dtype=np.float32))] * 2
    state, _ = detection.train_detector(model, tiles, tiles, epochs=1, batch_size=2, learning_rate=1e-4, seed=0)
    assert detection.window_side(detection.load_detector(detection.weights_to_bytes(model, state))) == 256


@pytest.mark.parametrize("view", segment.VIEWS)
def test_a_box_found_in_a_turned_image_comes_back_to_where_the_building_is(view):
    from PIL import Image

    pixels = np.zeros((60, 100, 3), dtype=np.uint8)
    pixels[10:25, 70:90] = 255  # off-centre in an oblong image, so a wrong turn cannot land on it by luck
    seen = np.asarray(segment.turned(Image.fromarray(pixels), view))[..., 0] > 0
    rows, cols = np.flatnonzero(seen.any(1)), np.flatnonzero(seen.any(0))
    box = np.array([[cols[0], rows[0], cols[-1] + 1, rows[-1] + 1]], dtype=float)
    assert segment.turned_back(box, view, 100, 60).tolist() == [[70, 10, 90, 25]]


def test_looks_that_agree_keep_a_building_and_one_that_stands_alone_loses_confidence():
    house, ghost = [10, 10, 30, 30], [60, 60, 80, 80]
    looks = [(np.array([house, ghost], dtype=float), np.array([0.8, 0.8]))] + [(np.array([[12, 10, 32, 30]], dtype=float), np.array([0.8]))] * 3
    boxes, scores = segment.vote(looks)
    assert scores == pytest.approx([0.8, 0.2]) and boxes[0] == pytest.approx([11.5, 10, 31.5, 30]) and boxes[1].tolist() == ghost
    empty = (np.zeros((0, 4)), np.zeros(0))
    assert segment.vote([empty] * 4)[0].shape == (0, 4)


def test_two_neighbours_each_get_their_own_votes():
    pair = np.array([[0, 0, 20, 20], [20, 0, 40, 20]], dtype=float)
    boxes, scores = segment.vote([(pair, np.array([0.9, 0.7])), (pair[::-1], np.array([0.7, 0.9]))])
    assert len(boxes) == 2 and scores.tolist() == pytest.approx([0.9, 0.7])


def test_the_recommended_confidence_allows_for_the_vote(monkeypatch):
    assert segment.confidence({"confidence_threshold": 0.5}, 0.6) == 0.46 and segment.confidence({}, 0.6) == 0.56
    monkeypatch.setattr(segment, "VIEWS", segment.VIEWS[:1])
    assert segment.confidence({"confidence_threshold": 0.5}, 0.6) == 0.5


@pytest.mark.parametrize("iou", [0.3, 0.5, 0.8])
def test_neighbours_finds_what_comparing_every_pair_does(iou):
    rng = np.random.default_rng(0)
    corner = rng.uniform(0, 120, (400, 2))
    boxes = np.concatenate([corner, corner + rng.uniform(0, 60, (400, 2))], axis=1)
    boxes = np.concatenate([boxes, boxes[:100] + rng.normal(0, 2, (100, 4)), boxes[:5]])  # near copies, and exact ones
    every = detection.box_iou(boxes, boxes)
    alike = segment.neighbours(boxes, iou)
    for i in range(len(boxes)):
        near, overlap = alike(i)
        assert near.tolist() == np.flatnonzero(every[i] >= iou).tolist()
        assert np.array_equal(overlap, every[i][near])


def test_a_crowded_image_does_not_compare_every_box_with_every_other(monkeypatch):
    compared, real = [], detection.box_iou
    monkeypatch.setattr(detection, "box_iou", lambda a, b: compared.append(len(a) * len(b)) or real(a, b))
    x, y = np.meshgrid(np.arange(0, 1500, 30.0), np.arange(0, 1500, 30.0))
    boxes = np.stack([x.ravel(), y.ravel(), x.ravel() + 20, y.ravel() + 20], axis=1)
    found, scores = segment.vote([(boxes, np.full(len(boxes), 0.9))] * 4)
    assert len(found) == len(boxes) and np.allclose(scores, 0.9)
    assert sum(compared) < (4 * len(boxes)) ** 2 / 100
