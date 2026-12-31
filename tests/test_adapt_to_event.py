import numpy as np
import pytest

from experiments import adapt_to_event as adapt


def test_scores_that_need_no_threshold():
    damaged = np.array([True, True, False, False, False])
    assert adapt.auroc(np.array([5, 4, 3, 2, 1.0]), damaged) == 1.0
    assert adapt.auroc(np.zeros(5), damaged) == 0.5
    assert adapt.to_check(np.array([5, 4, 3, 2, 1.0]), damaged) == pytest.approx(2 / 5)
    assert adapt.to_check(np.array([5, 1, 3, 2, 4.0]), damaged) == 1.0
    assert adapt.caught(np.array([5, 1, 3, 2, 4.0]), damaged) == 0.5


def test_each_pick_grades_the_number_asked_for_without_repeats():
    tiles, served = np.repeat([f"t{i}" for i in range(60)], 10), np.random.default_rng(0).normal(size=600)
    for pick in adapt.PICKS:
        rows = adapt.graded_rows(pick, 50, 0, tiles, served)
        assert len(set(rows.tolist())) == 50
        assert np.array_equal(rows, adapt.graded_rows(pick, 50, 0, tiles, served))
        assert not np.array_equal(rows, adapt.graded_rows(pick, 50, 1, tiles, served))
    assert len(set(tiles[adapt.graded_rows("whole tiles", 50, 0, tiles, served)])) == 5
    ranks = np.argsort(np.argsort(served))[adapt.graded_rows("spread", 50, 0, tiles, served)]
    assert np.array_equal(np.sort(ranks) // 12, np.arange(50))


def made_up(n, seed):
    """Damage shows in one feature that the served score ignores."""
    rng = np.random.default_rng(seed)
    damaged = rng.random(n) < 0.3
    x = rng.normal(size=(n, 40))
    x[:, 0] += 3 * damaged
    return x, rng.normal(size=n) + 0.5 * damaged, damaged


def test_a_correction_learns_what_the_served_score_misses_and_is_nothing_when_held_firmly():
    (x, s, y), (z, t, truth) = made_up(400, 0), made_up(1000, 1)
    x, z = adapt.scaled(x, z)
    better = adapt.corrected(x, z, s, t, y, np.arange(200), 0)
    assert adapt.auroc(better, truth) > adapt.auroc(t, truth) + 0.1
    w, _ = adapt.fit_correction(x, s, y, 1e6)
    assert np.abs(z @ w).max() < 1e-3
    one_kind = np.flatnonzero(y)[:20]
    assert np.array_equal(adapt.corrected(x, z, s, t, y, one_kind, 0), t)


def test_the_way_is_chosen_without_the_judging_half():
    truth = np.tile([True, False], 20)
    choosing = np.arange(40) < 20
    good, bad = truth.astype(float), 1 - truth.astype(float)
    table = {("a", "p", 200): np.where(choosing, good, bad)[None], ("b", "p", 200): np.where(choosing, bad, good)[None], ("b", "p", 500): good[None]}
    assert adapt.best_way(table, truth, choosing) == ("a", "p")


def test_the_rule_needs_a_gain_that_is_large_and_not_luck():
    truth, tiles = np.tile([True, False], 100), np.repeat(np.arange(20), 10)
    noise = np.random.default_rng(0).normal(size=200)
    assert adapt.passes(adapt.gain(np.stack([noise + 3 * truth] * 3), noise, truth, tiles, rounds=200))
    same = adapt.gain(np.stack([noise] * 3), noise, truth, tiles, rounds=200)
    assert same == pytest.approx((0, 0, 0), abs=1e-12) and not adapt.passes(same)
    assert not adapt.passes((0.04, 0.01, 0.07)) and not adapt.passes((0.08, -0.01, 0.15))


def test_the_network_is_adapted_and_its_features_are_what_the_head_reads():
    from transformers import ResNetConfig, ResNetModel

    from sam_plat import damage

    config = ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic")
    weights = damage.weights_to_bytes(damage.DamageNet(ResNetModel(config), crop=damage.Crop(size=16)))
    crops = np.random.default_rng(0).integers(0, 255, (12, 2, 16, 16, 3), dtype=np.uint8)
    score, features = adapt.served_outputs(weights, crops, batch=5)
    assert score.shape == (12,) and features.shape == (12, 48)
    model = adapt.fine_tune(weights, crops, np.arange(12) % 4, seed=0, steps=2, batch=4)
    before = damage.load_classifier(weights).state_dict()
    after = {k: v.cpu() for k, v in model.state_dict().items()}
    assert any(not np.allclose(before[k], after[k]) for k in before if k.startswith("head"))
    assert all(np.array_equal(before[k], after[k]) for k in before if "running_mean" in k)
