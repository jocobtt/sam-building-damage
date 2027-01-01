"""SAM's image encoder is nearly all of a request's compute, so it runs only on windows a threshold needs, and only once."""

import numpy as np
import pytest

from sam_plat import segment
from sam_plat.segment import Analysis, Segmenter
from tests.test_web import photo, segmenter  # noqa: F401  (the fixture)


@pytest.fixture()
def counted(segmenter, monkeypatch):  # noqa: F811
    """The segmenter, with a record of which windows were encoded."""
    calls = []
    real = segmenter._encode

    def record(crop):
        calls.append(crop.size)
        return real(crop)

    monkeypatch.setattr(segmenter, "_encode", record)
    return segmenter, calls


def with_scores(analysis, window_scores):
    """The analysis with its boxes replaced: (window, score) pairs, each box a small square in its window."""
    boxes, scores, owner = [], [], []
    for window, score in window_scores:
        x0, y0, *_ = analysis.windows[window]
        boxes.append([x0 + 10, y0 + 10, x0 + 60, y0 + 60])
        scores.append(score)
        owner.append(window)
    return Analysis(analysis.image, np.array(boxes, np.float32), np.array(scores), np.array(owner), analysis.windows, [None] * len(analysis.windows), encode=analysis.encode)


def encoded(analysis):
    return [n for n, e in enumerate(analysis.embeddings) if e is not None]


def test_analysis_encodes_nothing_until_a_threshold_needs_it(counted):
    seg, calls = counted
    analysis = seg.analyze(photo(1024, 1024))
    # the plain grid of four, then the overlapping windows for buildings on its seams; none encoded yet
    assert analysis.windows[:4] == segment.windows(1024, 1024) and len(analysis.windows) == 9
    assert analysis.embeddings == [None] * 9 and calls == []


def test_only_windows_with_a_box_above_the_threshold_are_encoded_and_each_only_once(counted):
    seg, calls = counted
    analysis = with_scores(seg.analyze(photo(1024, 1024)), [(0, 0.9), (0, 0.8), (3, 0.3)])  # windows 1 and 2 hold nothing
    seg.ensure_for(analysis, 0.5)
    assert encoded(analysis) == [0] and len(calls) == 1
    seg.ensure_for(analysis, 0.5)
    assert len(calls) == 1  # already there
    seg.mask(analysis, 0.5)
    assert len(calls) == 1  # the decoder reuses it

    seg.instances(analysis, 0.2)  # a lower threshold now needs window 3, and only that
    assert encoded(analysis) == [0, 3] and len(calls) == 2
    assert analysis.embeddings[0].shape == (1, 256, 64, 64) and analysis.embeddings[0].dtype.is_floating_point


def test_a_threshold_above_every_score_encodes_nothing_and_draws_nothing(counted):
    seg, calls = counted
    analysis = with_scores(seg.analyze(photo(1024, 1024)), [(1, 0.4)])
    assert not seg.mask(analysis, 0.9).any() and seg.instances(analysis, 0.9) == [] and calls == []


def test_a_box_drawn_by_hand_encodes_the_window_it_falls_in(counted):
    seg, calls = counted
    analysis = seg.analyze(photo(1024, 1024))
    seg.instance_from_box(analysis, (700, 700, 760, 760))  # bottom-right window
    assert encoded(analysis) == [3] and len(calls) == 1


def test_masks_are_the_same_whether_encoded_up_front_or_on_demand(counted):
    seg, _ = counted
    image = photo(600, 300, seed=4)
    lazy = seg.analyze(image)
    eager = seg.analyze(image)
    seg.ensure(eager, range(len(eager.windows)))
    assert np.array_equal(seg.mask(lazy, segment.FLOOR), seg.mask(eager, segment.FLOOR))


def test_the_precision_option_is_checked(segmenter):  # noqa: F811
    with pytest.raises(ValueError, match="fp32 or fp16"):
        Segmenter(segmenter.detector, segmenter.sam, segmenter.processor, "cpu", "bf16")
    with pytest.raises(ValueError, match="accelerator"):
        Segmenter(segmenter.detector, segmenter.sam, segmenter.processor, "cpu", "fp16")
    assert segmenter.encoder_precision == "fp32"
