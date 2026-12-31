import numpy as np

from experiments.compare_damage import gain, verdict


def test_the_range_resamples_tiles_not_buildings():
    tiles = np.repeat(["a", "b", "c", "d"], 50)
    one_tile = tiles == "a"  # all of the gain is in one tile, so it may be luck
    value, low, high = gain(one_tile, np.zeros(200, dtype=bool), tiles)
    assert value == 0.25 and low == 0 and high >= 0.5


def test_every_rule_can_fail():
    fine = {"accuracy": 0.0, "macro_f1": -0.005}
    assert verdict((0.2, 0.1, 0.3), 0.01, fine) == []
    assert len(verdict((0.2, -0.1, 0.3), 0.03, {"accuracy": -0.02, "macro_f1": 0.0})) == 3
