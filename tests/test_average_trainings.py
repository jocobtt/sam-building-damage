import numpy as np
import yaml

from experiments import average_trainings as at
from sam_plat.platform import ROOT


def test_the_three_trainings_differ_only_in_their_seed():
    settings = []
    for name in at.TRAININGS:
        config = yaml.safe_load((ROOT / "configs" / f"{name.removeprefix('building-')}.yaml").read_text())
        assert config["model"]["name"] == name
        settings.append({k: v for k, v in config["parameters"].items() if k != "seed"})
    assert settings[0] == settings[1] == settings[2]


def test_averaging_cancels_independent_mistakes_and_changes_nothing_when_all_agree():
    rng = np.random.default_rng(0)
    damaged, tiles = rng.random(600) < 0.3, np.repeat(np.arange(60), 10)

    def noisy():
        p = 1 / (1 + np.exp(-(1.0 * damaged + rng.normal(0, 1, 600))))
        return np.stack([1 - p, p, 0 * p, 0 * p], 1)

    gain, low, _ = at.over_one([noisy(), noisy(), noisy()], damaged, tiles, rounds=100)
    assert gain > 0.03 and low > 0
    same = noisy()
    assert np.allclose(at.over_one([same] * 3, damaged, tiles, rounds=20), 0)


def test_every_part_of_the_rule_can_fail_it():
    gains = {"delta": (0.02, 0.01, 0.03), "laura": (0.01, 0.002, 0.02)}
    fine = {"damaged_called_damaged": 0.0, "intact_called_damaged": 0.0}
    storms, xbd = {"delta": fine, "laura": fine}, {"accuracy": 0.0, "macro_f1": 0.0}
    assert at.verdict(gains, storms, xbd) == []
    assert len(at.verdict({**gains, "laura": (0.01, -0.001, 0.02)}, storms, xbd)) == 1
    assert len(at.verdict({**gains, "delta": (0.005, 0.001, 0.01)}, storms, xbd)) == 1
    assert len(at.verdict(gains, {**storms, "laura": {**fine, "damaged_called_damaged": -0.02}}, xbd)) == 1
    assert len(at.verdict(gains, {**storms, "laura": {**fine, "intact_called_damaged": 0.02}}, xbd)) == 1
    assert len(at.verdict(gains, storms, {**xbd, "macro_f1": -0.02})) == 1


def test_the_average_is_compared_with_the_mean_of_its_members():
    rows = {name: {"auroc": v} for name, v in zip((*at.TRAININGS, "average"), (0.7, 0.8, 0.9, 0.85))}
    assert np.isclose(at.change(rows)["auroc"], 0.05)


def test_the_list_is_read_one_image_at_a_time():
    damaged = np.array([True, False, False, False, True, False, False, False])
    tiles = np.array(["a"] * 4 + ["b"] * 2 + ["c"] * 2)  # c has no damage, so no list to judge
    perfect = at.one_image_at_a_time(damaged * 1.0, damaged, tiles)
    assert perfect["images"] == 2 and perfect["auroc"] == 1 and np.isclose(perfect["to_check"], 2 / 6)
    assert np.isclose(perfect["at_random"], (2.5 + 1.5) / 6)
    assert np.isclose(at.one_image_at_a_time(-1.0 * damaged, damaged, tiles)["to_check"], 1.0)
