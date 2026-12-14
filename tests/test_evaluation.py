import numpy as np

from sam_plat import evaluation
from sam_plat.segment import Instance


def square(x, y, side=10):
    return Instance(x, y, np.ones((side, side), dtype=bool), 1.0)


def test_match_is_one_to_one_and_respects_the_threshold():
    truth = [square(0, 0), square(100, 0)]
    found = [square(1, 0), square(300, 300)]  # the first overlaps truth[0] a lot, the second nothing
    partner, iou = evaluation.match(truth, found)
    assert partner == [0, -1]
    assert iou[0, 0] > 0.8 and iou[1, 1] == 0
    # one found building cannot serve two labelled ones, even when it overlaps both
    partner, _ = evaluation.match([square(0, 0), square(2, 0)], [square(1, 0)])
    assert sorted(partner) == [-1, 0]
    # a weak overlap is below the 0.5 line
    assert evaluation.match([square(0, 0)], [square(7, 0)])[0] == [-1]


def test_a_missed_building_is_a_wrong_answer_and_a_spurious_severe_call_hurts_precision():
    truth = [square(0, 0), square(100, 0), square(200, 0)]
    levels = [3, 3, 0]
    found = [square(0, 0), square(100, 0), square(500, 500)]  # the third finds nothing real
    grades = [3, 1, 3]  # right, wrong grade, and a false severe call
    r = evaluation.score_pair(truth, levels, found, grades)
    assert r.confusion[3, 3] == 1 and r.confusion[3, 1] == 1 and r.confusion[0, evaluation.MISSED] == 1
    assert r.found == 3 and r.matched == 2 and r.spurious_severe == 1
    m = evaluation.metrics([r])
    assert m["found_recall"] == 2 / 3 and m["found_precision"] == 2 / 3
    assert m["grade_accuracy_on_found"] == 1 / 2 and m["end_to_end_accuracy"] == 1 / 3
    assert m["severe_recall"] == 1 / 2  # one of the two destroyed buildings was found and called severe
    assert m["severe_precision"] == 1 / 2  # two severe calls: the correct one and the spurious one


def test_severe_precision_counts_every_severe_call():
    truth = [square(0, 0)]
    r = evaluation.score_pair(truth, [2], [square(0, 0), square(300, 300), square(600, 600)], [3, 2, 0])
    m = evaluation.metrics([r])
    assert m["severe_recall"] == 1.0  # found, and graded major or destroyed (3 counts as severe too)
    assert m["severe_precision"] == 1 / 2  # two severe calls: the real one and the spurious one


def test_bootstrap_range_contains_the_value_and_is_deterministic():
    pairs = []
    for k in range(12):
        t = [square(0, 0), square(50, 0)]
        pairs.append(evaluation.score_pair(t, [0, 3], [square(0, 0)] + ([square(50, 0)] if k % 3 else []), [0, 3]))
    out = evaluation.bootstrap(pairs, rounds=300)
    for value, low, high in out.values():
        assert low <= value <= high or np.isnan(value)
    assert out == evaluation.bootstrap(pairs, rounds=300)
    diff = evaluation.paired_difference(pairs, pairs, "found_recall", rounds=200)
    assert diff == (0.0, 0.0, 0.0)
