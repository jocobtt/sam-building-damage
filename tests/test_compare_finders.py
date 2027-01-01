"""Scoring finders against each other: one box per building, and the same yardstick for both."""

import numpy as np
import pytest

from experiments import compare_finders as cf


def test_each_building_is_found_once_and_a_better_pairing_is_not_lost_to_a_greedy_one():
    truth = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], dtype=float)
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [20, 0, 30, 10]], dtype=float)
    out = cf.count(boxes, np.array([0.9, 0.8, 0.3]), truth)
    at = lambda c: out[int(np.flatnonzero(cf.CUTS == c)[0])].tolist()
    assert at(0.2) == [2, 3, 2] and at(0.5) == [1, 2, 2]  # the duplicate is a false alarm; the unsure one goes at 0.5
    assert cf.count(np.zeros((0, 4)), np.zeros(0), truth)[0].tolist() == [0, 0, 2]


def test_the_confidence_that_matches_a_precision_is_the_lowest_that_does():
    total = np.zeros((len(cf.CUTS), 3))
    total[:, 1], total[:, 2] = 100, 100
    total[:, 0] = np.linspace(40, 90, len(cf.CUTS))
    k = cf.at_precision(total, 0.7)
    assert total[k, 0] >= 70 > total[k - 1, 0]


def test_which_disasters_a_finder_has_not_seen_comes_from_its_config():
    assert cf.excluded("building-detector-xbd-events-a") == ["tuscaloosa-tornado", "nepal-flooding", "woolsey-fire", "lower-puna-volcano"]
    with pytest.raises(SystemExit, match="left out no disaster"):
        cf.excluded("building-detector-xbd-outlines")


def test_the_worth_checking_mark_never_counts_a_building_already_graded_damaged():
    from experiments.score_finder import marks

    proba = np.array([[0.9, 0.1, 0, 0], [0.7, 0.2, 0.1, 0], [0.4, 0.5, 0.1, 0], [0.75, 0.25, 0, 0]])
    assert marks(proba).tolist() == [0, 1, 2, 1]
