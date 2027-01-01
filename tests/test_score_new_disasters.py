import numpy as np
from PIL import Image

from experiments import score_new_disasters as new


def write_pair(folder, name="A_1", blank=0):
    image = np.full((60, 80, 3), 90, dtype=np.uint8)
    after = image.copy()
    after[:, :blank] = 0  # the satellite's strip ends here
    footprint, levels = np.zeros((60, 80), dtype=np.uint8), np.zeros((60, 80), dtype=np.uint8)
    footprint[10:30, 5:25], levels[10:30, 5:25] = 255, 1
    footprint[10:30, 50:70], levels[10:30, 50:70] = 255, 3
    for part, when, data in (("images", "pre", image), ("images", "post", after), ("masks", "pre", footprint), ("masks", "post", levels)):
        (folder / part).mkdir(parents=True, exist_ok=True)
        Image.fromarray(data).save(folder / part / f"{name}_{when}_disaster.png")


def test_pairs_are_read_with_their_labels(tmp_path):
    write_pair(tmp_path)
    (pair,) = new.read_pairs(tmp_path)
    assert pair.name == "A_1" and pair.before.size == (80, 60)
    assert [(b.box, level) for b, level in new.labelled(pair, new.pictured(pair))] == [((5, 10, 25, 30), 0), ((50, 10, 70, 30), 2)]


def test_a_building_where_an_image_is_blank_is_not_scored(tmp_path):
    write_pair(tmp_path, blank=20)
    (pair,) = new.read_pairs(tmp_path)
    assert [level for _, level in new.labelled(pair, new.pictured(pair))] == [2]


def test_ranking_is_one_when_every_damaged_building_looks_worse_and_a_half_when_guessing():
    proba = np.array([[0.9, 0.1, 0, 0], [0.8, 0.2, 0, 0], [0.4, 0.6, 0, 0], [0.1, 0, 0.9, 0]])
    assert new.ranking(proba, np.array([0, 0, 1, 2])) == 1.0
    assert new.ranking(np.full((4, 4), 0.25), np.array([0, 0, 1, 2])) == 0.5
    assert np.isnan(new.ranking(proba, np.zeros(4, dtype=int)))


def test_the_chain_report_counts_missed_buildings_as_wrong():
    square = lambda x: new.segment.Instance(x, 0, np.ones((10, 10), dtype=bool), 1.0)
    scores = new.Scores()
    truth = [(square(0), 0), (square(20), 2), (square(40), 1)]
    proba = np.array([[0.9, 0.1, 0, 0], [0.6, 0.4, 0, 0]])  # finds the first and the last; the last is graded intact, but unsure
    scores.add(truth, [square(0), square(40)], proba)
    report = scores.report()
    assert report["end_to_end_accuracy"][0] == report["always_undamaged"] == 1 / 3
    assert report["found_by_level"] == [1, 1, 0, 0]
    assert report["worth_checking"]["marked"] == report["worth_checking"]["damaged"] == 1


def test_a_shifted_before_image_is_moved_back_onto_the_after_image():
    noise = Image.fromarray(np.random.default_rng(0).integers(1, 255, (30, 30, 3), dtype=np.uint8)).resize((240, 240))
    after = new.moved(noise, (7, -5))
    assert new.offset(noise, after) == (7, -5)
    assert np.array_equal(np.asarray(new.moved(noise, (7, -5))), np.asarray(after))
    blank = new.Pair("AOI3-tile_1-1", noise, noise, None, None)
    pairs = [new.Pair(f"AOI3-tile_1-{k}", noise, after, None, None) for k in range(2, 5)]
    assert new.area_offsets(iter([blank, *pairs])) == {"AOI3": (7, -5)}  # one tile that disagrees does not move the area
