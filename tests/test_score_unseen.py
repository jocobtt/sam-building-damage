import numpy as np
import pytest

from experiments import score_unseen
from sam_plat import damage, evaluation
from sam_plat.segment import Instance


def square(x, y, side=10):
    return Instance(x, y, np.ones((side, side), dtype=bool), 1.0)


def pair(right: bool) -> evaluation.PairResult:
    return evaluation.score_pair([square(0, 0)], [0], [square(0, 0)] if right else [], [0] if right else [])


def record(name: str, right: bool):
    proba = np.eye(4)[[0 if right else 3]]
    return {"name": name, "levels": np.array([0]), "chain": pair(right), "overall": proba, "structural": proba}


def test_a_pair_the_models_have_used_stops_the_run_even_under_another_split_name():
    score_unseen.refuse_used(["tier3/images/joplin-tornado_00000001"], ["train/images/socal-fire_00000001"])
    with pytest.raises(SystemExit, match="socal-fire_00000001"):
        score_unseen.refuse_used(["test/images/socal-fire_00000001"], ["train/images/socal-fire_00000001"])


def test_a_disaster_counts_as_unseen_only_if_it_was_not_trained_on():
    assert score_unseen.group_of("test/images/socal-fire_00000001", {"socal-fire"}) == "familiar"
    assert score_unseen.group_of("tier3/images/joplin-tornado_00000001", {"socal-fire"}) == "unseen"
    assert damage.kind_of("tier3/images/joplin-tornado_00000001") == "wind"


def test_group_mean_counts_each_disaster_once_however_many_pairs_it_has():
    groups = {"big": [pair(True)] * 30, "small": [pair(False)] * 2}
    value, low, high = evaluation.group_mean(groups, "end_to_end_accuracy", rounds=200)
    assert value == 0.5
    assert (low, high) == (0.0, 1.0)  # two disasters that disagree completely say almost nothing about a third
    assert evaluation.group_mean(groups, "end_to_end_accuracy", rounds=200) == (value, low, high)


def test_the_report_keeps_familiar_and_unseen_apart(capsys):
    records = [record(f"test/images/socal-fire_{i:08d}", True) for i in range(4)] + [record(f"tier3/images/woolsey-fire_{i:08d}", False) for i in range(4)]
    out = score_unseen.report(records, {"socal-fire"})
    assert out["chain"]["familiar"]["end_to_end_accuracy"][0] == 1.0
    assert out["chain"]["unseen"]["end_to_end_accuracy"][0] == 0.0
    assert out["by_disaster"]["woolsey-fire"]["group"] == "unseen"
    assert out["classifier"]["overall: accuracy"]["unseen"][0] == 0.0
    assert "socal-fire" in capsys.readouterr().out


def test_buildings_nobody_could_grade_are_neither_scored_nor_false_alarms():
    footprint, labels = np.zeros((60, 60), dtype=np.uint8), np.zeros((60, 60), dtype=np.uint8)
    footprint[0:20, 0:20] = footprint[0:20, 40:60] = 1
    labels[0:20, 0:20], labels[0:20, 40:60] = 4, damage.UNCLASSIFIED
    assert [(b.box, level) for b, level in damage.labelled_buildings(footprint, labels)] == [((0, 0, 20, 20), 3)]
    kept = score_unseen.without_ungraded([square(0, 0, 20), square(40, 0, 20), square(20, 40, 20)], labels)
    assert [b.box for b in kept] == [(0, 0, 20, 20), (20, 40, 40, 60)]  # a building on bare ground is still a false alarm
