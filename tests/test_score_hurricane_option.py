import numpy as np

from experiments.score_hurricane_option import called, difference


def test_missed_buildings_count_against_the_share_and_the_difference_is_over_all_pairs():
    # rows: true level; columns: the four grades, then not found
    one = np.array([[8, 1, 0, 0, 1], [2, 1, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
    two = np.array([[8, 1, 0, 0, 1], [0, 2, 1, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
    old, new = np.stack([one] * 4), np.stack([two] * 4)
    assert called(old, slice(1, 4)).tolist() == [[1, 4]] * 4 and called(old, slice(0, 1)).tolist() == [[1, 10]] * 4
    assert difference(called(new, slice(1, 4)), called(old, slice(1, 4))) == (0.5, 0.5, 0.5)
