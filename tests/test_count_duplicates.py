import numpy as np

from experiments.count_duplicates import count
from sam_plat.change import groups, intersection, nested
from sam_plat.segment import Instance


def box(x, y, w, h):
    return Instance(x, y, np.ones((h, w), dtype=bool), 0.9)


WHOLE, LEFT, RIGHT, ALONE = box(10, 10, 40, 20), box(10, 10, 20, 20), box(30, 10, 20, 20), box(100, 100, 20, 20)


def test_shared_pixels_follow_the_masks_and_not_their_boxes():
    assert intersection(WHOLE, LEFT) == 400 and intersection(LEFT, RIGHT) == 0 and intersection(WHOLE, ALONE) == 0
    corner = Instance(10, 10, np.eye(20, dtype=bool), 0.9)
    assert intersection(corner, LEFT) == 20


def test_pieces_are_inside_the_whole_whatever_the_order():
    assert sorted(nested([WHOLE, LEFT, RIGHT, ALONE])) == [(1, 0), (2, 0)]
    assert sorted(nested([LEFT, ALONE, WHOLE, RIGHT])) == [(0, 2), (3, 2)]


def test_pieces_are_grouped_through_the_whole_they_share_and_nothing_is_lost():
    assert groups([LEFT, ALONE, RIGHT, WHOLE]) == [[0, 2, 3], [1]]
    assert groups([LEFT, RIGHT, ALONE]) == [[0], [1], [2]]  # touching is not overlapping
    assert groups([]) == []


def test_a_building_found_whole_and_in_pieces_has_the_pieces_as_extras():
    # the left piece is half of the whole, so either could be matched to it alone: the whole fits better
    c = count([WHOLE, LEFT, RIGHT, ALONE], [WHOLE, ALONE])
    assert (c["outlines"], c["right"], c["inside another"], c["in an overlap"], c["extras"]) == (4, 2, 2, 3, 2)
    assert c["only the larger right"] == 2 and (c["holding one"], c["holding several"]) == (0, 1)


def test_two_houses_drawn_as_one_as_well_have_the_whole_as_the_extra():
    c = count([WHOLE, LEFT, RIGHT], [LEFT, RIGHT])
    assert c["extras"] == 1 and c["only the smaller right"] == 2
    assert (c["entries"], c["entries with several right"], c["right, sharing an entry"]) == (1, 1, 1)  # the price of grouping
    assert c["a click in the middle picks another"] == 1  # the whole's


def test_nothing_overlapping_and_nothing_found_count_as_nothing():
    assert count([LEFT, RIGHT, ALONE], [LEFT])["in an overlap"] == 0
    assert count([], [LEFT])["extras"] == 0
