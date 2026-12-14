"""The synthetic scenes and the scripted finder that the lifecycle demo is built on."""

import numpy as np

from sam_plat import damage, synthetic
from sam_plat.segment import Analysis


def test_a_scene_has_a_square_per_level_that_the_damage_code_reads_back():
    made = synthetic.scene(3, (0, 1, 2, 3))
    found = damage.labelled_buildings(made["footprint"], made["damage"])
    assert [level for _, level in sorted(found, key=lambda f: f[0].x0)] == [0, 1, 2, 3]
    assert [b.box[:2] for b, _ in sorted(found, key=lambda f: f[0].x0)] == synthetic.positions()


def test_a_higher_level_darkens_its_square_more_so_it_can_be_learned():
    made = synthetic.scene(1, (0, 1, 2, 3))
    before, after = np.asarray(made["before"]).astype(float), np.asarray(made["after"]).astype(float)
    ratios = [after[y : y + 30, x : x + 30].mean() / before[y : y + 30, x : x + 30].mean() for x, y in synthetic.positions()]
    assert ratios == sorted(ratios, reverse=True) and ratios[0] > 0.95 and ratios[3] < 0.3


def test_levels_rotate_by_seed_so_every_level_meets_every_position():
    assert synthetic.rotated(0) == (0, 1, 2, 3) and synthetic.rotated(1) == (1, 2, 3, 0) and synthetic.rotated(4) == (0, 1, 2, 3)
    assert {synthetic.rotated(s)[0] for s in range(4)} == {0, 1, 2, 3}


def test_written_pairs_are_a_dataset_the_damage_code_samples(tmp_path):
    path = synthetic.write_pairs(tmp_path / "pairs", {"train": 3, "validation": 2, "test": 1})
    crops, levels = damage.sample_buildings(path, "train", None, 0, crop=damage.Crop(size=16, context=1.6, min_side=20))
    assert crops.shape == (12, 2, 16, 16, 3) and sorted(set(levels.tolist())) == [0, 1, 2, 3]
    assert len(damage.sample_buildings(path, "validation", None, 0, crop=damage.Crop(size=16, context=1.6, min_side=20))[1]) == 8


def test_the_scripted_finder_places_the_known_squares_only_on_scenes_of_the_right_size():
    class Real:
        device = "cpu"

    finder = synthetic.ScriptedSegmenter(Real())
    made = synthetic.scene(0)
    analysis = Analysis(made["before"], np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int), [], [])
    found = finder.instances(analysis, 0.5)
    assert [i.box[:2] for i in found] == synthetic.positions() and finder.device == "cpu"  # anything else is the real finder's
    assert len(finder.instances(analysis, 0.82)) == 3  # the threshold still applies
    small = Analysis(made["before"].resize((50, 50)), np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int), [], [])
    assert finder.instances(small, 0.0) == []
