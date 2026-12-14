"""Listing versions and moving the production stage: rollback goes to the last version that passed its gate."""

import pytest
import yaml

from sam_plat import registry
from sam_plat.cli import main
from tests.test_damage import pairs_dir  # noqa: F401  (the fixture)

NAME = "test-registry-damage"


@pytest.fixture(scope="module")
def two_versions(zenml_client, local_stack, tiny_resnet, pairs_dir, tmp_path_factory):  # noqa: F811
    """v1 passes its gate and is promoted; the same run again makes v2, which does not beat v1, so the gate refuses it."""
    config = tmp_path_factory.mktemp("registry") / "damage.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": NAME},
        "parameters": {"dataset_name": pairs_dir, "model_name": tiny_resnet, "val_split": "validation", "max_per_class": 4, "epochs": 2, "batch_size": 4, "min_macro_f1": 0.0, "device": "cpu"},
    }))  # fmt: skip
    main(["damage", "--stack", local_stack, "--config", str(config)])
    main(["damage", "--stack", local_stack, "--config", str(config)])
    return zenml_client


def current(client):
    return client.get_model_version(NAME, "production").number


def test_list_shows_each_version_its_stage_and_whether_it_passed_its_gate(two_versions, capsys):
    found = registry.versions(NAME)
    assert [v.number for v in found] == [2, 1]  # newest first
    assert [v.is_production for v in found] == [False, True] and [v.gate for v in found] == [False, True]
    assert all(v.score.startswith("macro_f1 ") for v in found)
    assert registry.main(["list", NAME]) == 0
    out = capsys.readouterr().out
    assert "passed" in out and "refused" in out and "production" in out


def test_with_nothing_earlier_that_passed_a_gate_a_rollback_is_refused_and_says_so(two_versions, capsys):
    assert registry.main(["rollback", NAME]) == 1
    assert "no version before v1 passed a gate" in capsys.readouterr().err
    assert current(two_versions) == 1


def test_a_version_the_gate_refused_needs_force_and_a_dry_run_changes_nothing(two_versions, capsys):
    assert registry.main(["promote", NAME, "--to", "2"]) == 1
    assert "refused by its gate" in capsys.readouterr().err
    assert registry.main(["promote", NAME, "--to", "2", "--force", "--dry-run"]) == 0
    assert "dry run" in capsys.readouterr().out and current(two_versions) == 1


def test_promote_by_hand_then_roll_back_to_the_last_version_that_passed_and_the_moves_are_recorded(two_versions, capsys):
    assert registry.main(["promote", NAME, "--to", "2", "--force", "--reason", "trying v2 in the demo"]) == 0
    assert current(two_versions) == 2
    meta = two_versions.get_model_version(NAME, 2).run_metadata
    assert meta["moved_from"] == 1 and meta["moved_reason"] == "trying v2 in the demo" and meta["moved_at"].endswith("+00:00")
    assert "restart it" in capsys.readouterr().out  # the running app is not touched, and the output says so

    assert registry.main(["rollback", NAME]) == 0  # v1 is the latest earlier version that passed its gate
    assert current(two_versions) == 1
    back = two_versions.get_model_version(NAME, 1).run_metadata
    assert back["moved_from"] == 2 and back["moved_reason"] == "rollback from the command line"
    assert two_versions.get_model_version(NAME, 2).stage != "production"  # retired, not deleted


def test_unknown_models_and_versions_and_moving_to_production_itself_are_refused(two_versions, capsys):
    assert registry.main(["list", "no-such-model-anywhere"]) == 1
    assert "no model called" in capsys.readouterr().err  # or no versions
    assert registry.main(["rollback", NAME, "--to", "9"]) == 1
    assert "there is no version 9" in capsys.readouterr().err
    assert registry.main(["rollback", NAME, "--to", str(current(two_versions))]) == 1
    assert "already production" in capsys.readouterr().err


def test_rollback_target_skips_candidates_that_never_passed_a_gate_and_versions_without_weights():
    class Fake:
        def __init__(self, weights):
            self.weights = weights

        def get_artifact(self, name):
            return object() if self.weights and name == "classifier_weights" else None

    def v(number, stage=None, gate=True, weights=True):
        return registry.Version(number, stage, gate, "", "", "", Fake(weights))

    found = [v(5), v(4, "production"), v(3, gate=False), v(2, weights=False), v(1)]
    assert registry.rollback_target(found).number == 1  # not 3 (refused) and not 2 (no weights)
    assert registry.rollback_target(found, to=3).number == 3  # a person can still choose one
    with pytest.raises(ValueError, match="nothing is production"):
        registry.rollback_target([v(2), v(1)])
    with pytest.raises(ValueError, match="pick one with --to"):
        registry.rollback_target([v(2, "production"), v(1, gate=False)])
    with pytest.raises(ValueError, match="no weights artifact"):
        registry.move("m", v(2, weights=False), None, "x")
