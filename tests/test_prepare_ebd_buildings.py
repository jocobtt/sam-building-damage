import numpy as np
from PIL import Image

from experiments import prepare_ebd_buildings as ebd
from experiments.score_new_disasters import Pair
from sam_plat import damage
from sam_plat.segment import Instance


def test_touching_tiles_are_one_area_and_areas_are_held_out_whole():
    rng = np.random.default_rng(0)
    smooth = lambda: np.asarray(Image.fromarray(rng.integers(0, 255, (16, 16), dtype=np.uint8)).resize((128, 128), 3))
    one, two = smooth(), smooth()
    tiles = {"9": [one[:, :64]], "2": [one[:, 64:]], "5": [two[:64]], "7": [two[64:]], "1": [smooth()[:64, :64].repeat(2, 1)]}
    tiles = {n: [np.asarray(Image.fromarray(i)) for i in v] for n, v in tiles.items()}
    square = {n: [v[0]] for n, v in tiles.items() if n in "92"}
    assert ebd.areas(square) == [{"9", "2"}]
    assert ebd.areas({n: tiles[n] for n in "57"}) == [{"5", "7"}]
    groups = [{"a", "b", "c"}, {"d"}, {"e", "f"}]
    held = ebd.hold_out(groups, 0.4)
    assert len(held) >= 3 and all(g <= held or not g & held for g in groups)


def test_only_buildings_the_finder_agrees_with_are_cut_and_tarps_are_noticed():
    ground = np.asarray(Image.fromarray(np.random.default_rng(1).integers(60, 160, (64, 64, 3), dtype=np.uint8)).resize((512, 512), 3))
    before = ground.copy()
    before[100:140, 100:140] = 120
    after = before.copy()
    after[100:140, 100:140] = (40, 80, 220)
    footprint, levels = np.zeros((512, 512), dtype=np.uint8), np.zeros((512, 512), dtype=np.uint8)
    footprint[100:140, 100:140], levels[100:140, 100:140] = 255, 2
    footprint[300:400, 300:400], levels[300:400, 300:400] = 255, 1  # a whole block; the finder sees one house in it
    found = np.array([[101, 100, 141, 140], [310, 310, 340, 340]], dtype=float)
    pair = Pair("x", Image.fromarray(before), Image.fromarray(after), footprint, levels)
    crops, graded, tarps = ebd.cut(pair, found, damage.Crop(size=32))
    assert len(crops) == 1 and graded == [1] and tarps == [True]
    cloud = pair._replace(after=Image.new("RGB", (512, 512), (200, 200, 200)))
    assert ebd.cut(cloud, found, damage.Crop(size=32)) == ([], [], [])


def test_a_grey_roof_is_not_blue():
    item = Instance(0, 0, np.ones((10, 10), dtype=bool), 1.0)
    assert ebd.blue(Image.new("RGB", (10, 10), (120, 120, 125)), item) == 0 and ebd.blue(Image.new("RGB", (10, 10), (40, 80, 220)), item) == 1
