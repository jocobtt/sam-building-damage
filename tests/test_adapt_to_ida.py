import json
import sys

import numpy as np
import pytest

from experiments import adapt_to_ida as ida
from experiments.adapt_to_event import Group


def test_labels_are_spread_over_images():
    images = np.repeat([f"i{k}" for k in range(40)], 100)
    rows = ida.few_from_each(200, images, np.random.default_rng(0))
    assert len(set(rows.tolist())) == 200 and set(np.unique(images[rows], return_counts=True)[1]) == {8}
    rows = ida.few_from_each(500, images, np.random.default_rng(0))
    assert len(set(rows.tolist())) == 500 and len(set(images[rows])) == 40
    few = np.array(["a"] * 3 + ["b"] * 30)
    assert sorted(ida.few_from_each(33, few, np.random.default_rng(0))) == list(range(33))
    with pytest.raises(ValueError):
        ida.few_from_each(34, few, np.random.default_rng(0))


def test_it_must_rise_enough_in_both_areas_and_not_by_luck():
    assert ida.passes((0.06, 0.01, 0.1), [0.02, 0.1])
    assert not ida.passes((0.06, -0.01, 0.1), [0.02, 0.1])
    assert not ida.passes((0.06, 0.01, 0.1), [-0.02, 0.14])
    assert not ida.passes((0.04, 0.01, 0.1), [0.04, 0.04])


def test_nothing_of_ida_is_read_without_the_flag_nor_before_the_repeats_hold_nor_twice(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ida, "ida", lambda *_: pytest.fail("read Ida"))
    run = lambda *flags: (monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path), *flags]), ida.main())
    run()
    assert "one look" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="stays closed"):
        run("--look")
    (tmp_path / "repeats.json").write_text(json.dumps({"holds": False}))
    with pytest.raises(SystemExit, match="stays closed"):
        run("--look")
    (tmp_path / "repeats.json").write_text(json.dumps({"holds": True}))
    (tmp_path / "ida.json").write_text("{}")
    with pytest.raises(SystemExit, match="had its look"):
        run("--look")


def test_the_whole_experiment_on_made_up_areas(tmp_path, monkeypatch):
    from transformers import ResNetConfig, ResNetModel

    from sam_plat import damage

    config = ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic")
    weights = damage.weights_to_bytes(damage.DamageNet(ResNetModel(config), crop=damage.Crop(size=16)))
    rng = np.random.default_rng(0)
    area = lambda n: Group(rng.integers(0, 255, (n, 2, 16, 16, 3), dtype=np.uint8), np.arange(n) % 4, np.repeat(np.arange(n // 10), 10).astype(str))
    monkeypatch.setattr(ida, "DRAWS", {8: 1, ida.DECIDING: 2})
    areas = {"A": area(220), "B": area(240)}
    out = ida.experiment(areas, weights, tmp_path, steps=2, batch=4)
    assert len(np.load(tmp_path / "ida-A-200-1.npy")) == 240  # labels from A, scores on B
    result = out["adapted"]["200"]
    assert result["gain"][0] == pytest.approx((result["A"]["gain"] + result["B"]["gain"]) / 2)
    assert out["passed"] in (True, False)
    json.dumps(out)


def test_only_buildings_the_finder_outlined_are_cut_and_each_keeps_its_area_and_label(tmp_path):
    import pickle

    from PIL import Image

    from experiments.score_new_disasters import area_offsets, read_pairs
    from sam_plat import damage
    from sam_plat.segment import Instance

    for part in ("images", "masks"):
        (tmp_path / "ida" / part).mkdir(parents=True)
    rng, found = np.random.default_rng(0), {}
    for name, level in (("AOI1-tile_1", 1), ("AOI3-tile_1", 3)):
        ground = np.asarray(Image.fromarray(rng.integers(60, 160, (64, 64, 3), dtype=np.uint8)).resize((256, 256), 3))
        footprint, levels = np.zeros((256, 256), dtype=np.uint8), np.zeros((256, 256), dtype=np.uint8)
        for x in (40, 160):  # two labelled buildings; the finder has only the first
            footprint[100:130, x : x + 30], levels[100:130, x : x + 30] = 1, level
        for part, before, after in (("images", ground, ground), ("masks", footprint, levels)):
            Image.fromarray(before).save(tmp_path / "ida" / part / f"{name}_pre_disaster.png")
            Image.fromarray(after).save(tmp_path / "ida" / part / f"{name}_post_disaster.png")
        found[f"{name}(0, 0)"] = [Instance(41, 100, np.ones((30, 30), dtype=bool), 0.9)]
    assert set(area_offsets(read_pairs(tmp_path / "ida")).values()) == {(0, 0)}
    (tmp_path / "found-x.pkl").write_bytes(pickle.dumps(found))
    areas = ida.ida(tmp_path, damage.Crop(size=16))
    assert {a: (g.levels.tolist(), g.crops.shape) for a, g in areas.items()} == {"AOI1": ([0], (1, 2, 16, 16, 3)), "AOI3": ([2], (1, 2, 16, 16, 3))}
