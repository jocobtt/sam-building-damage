import numpy as np
import yaml

from experiments import compare_backbones as cb
from sam_plat.platform import ROOT


def test_the_left_out_disasters_are_those_of_the_classifiers_compared_with():
    for fold, gone in cb.FOLDS.items():
        config = yaml.safe_load((ROOT / "configs" / f"damage-xbd-events-{fold}.yaml").read_text())
        assert set(config["parameters"]["exclude"]) == set(gone)


def test_no_disaster_crowds_out_the_rest_and_false_alarms_are_left_out():
    levels, disasters = np.repeat([0, 1, 4, 0], [500, 5, 100, 20]), np.repeat(["x", "x", "x", "y"], [500, 5, 100, 20])
    rows = cb.choose(levels, disasters, 50)
    assert len(set(rows.tolist())) == len(rows) == 50 + 5 + 20 and (levels[rows] < 4).all()


def test_heads_are_scored_only_on_disasters_they_never_saw(monkeypatch):
    names = ["palu-tsunami", *cb.FOLDS["a"], *cb.FOLDS["b"]]
    disasters, seen = np.repeat(names, 4), []

    def spy(x, levels, seed):
        seen.append(set(x[:, 0].astype(int)))
        return lambda rows: rows[:, 0]

    monkeypatch.setattr(cb, "train_head", spy)
    index = np.array([names.index(d) for d in disasters], dtype=float)[:, None]
    out = cb.left_out_scores(index, np.tile([0, 1, 2, 3], len(names)), disasters, 0)
    assert np.isnan(out[:4]).all() and not np.isnan(out[4:]).any()
    for trained, gone in zip(seen, cb.FOLDS.values()):
        assert not trained & {names.index(d) for d in gone} and len(trained) == len(names) - len(gone)


def test_a_head_learns_and_the_rules_judge():
    rng = np.random.default_rng(0)
    levels = rng.integers(0, 4, 900)
    x = rng.normal(size=(900, 12)).astype(np.float16)
    x[:, 0] += 2 * (levels > 0)
    assert cb.auroc(cb.train_head(x[:600], levels[:600], 0, epochs=5)(x[600:]), levels[600:] > 0) > 0.8

    base = {str(k): 0.7 for k in range(8)}
    better = cb.compare({k: v + 0.05 for k, v in base.items()}, base)
    assert cb.worth_training(better) and cb.worth_asking(better) and better["higher_in"] == 8
    one_event = cb.compare({**base, "0": 1.0}, base)  # +0.0375 on average, all of it from one disaster
    assert one_event["gain"] > 0.03 and not cb.worth_training(one_event)
    assert not cb.worth_asking(cb.compare({k: v + 0.005 for k, v in base.items()}, base))


def test_disasters_with_too_few_damaged_buildings_do_not_count():
    name, other = cb.FOLDS["a"][:2]
    disasters = np.repeat([name, other], 100)
    levels = np.concatenate([np.tile([0, 1], 50), np.repeat([0, 1], [95, 5])])
    assert cb.by_disaster([levels.astype(float)], levels, disasters) == {name: 1.0}
