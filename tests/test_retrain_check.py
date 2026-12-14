"""When is a retrain worth starting? The decision, what it is told, and the exports it reads."""

import json

import pytest

from sam_plat import damage_feedback, feedback
from sam_plat.feedback import Store
from sam_plat.retrain_check import State, damage_data, decide, detector_data, run_checks
from tests.test_damage_feedback import reviewed_pair
from tests.test_feedback import reviewed_image

BASE = dict(name="m", unit="tiles", reviews=60, eligible=25, required=20, fingerprint="new")


def verdict(**overrides):
    return decide(**(BASE | overrides))


def test_retrain_when_the_gate_could_pass_and_the_reviews_changed():
    result = verdict()
    assert result["action"] == "retrain" and "25 validation tiles against the 20" in result["reasons"][0]


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        (dict(reviews=0, eligible=0), "Nothing has been reviewed"),
        (dict(eligible=8), "8 of the 20 reviewed tiles the gate needs"),
        (dict(eligible=0), "0 of the 20"),
        (dict(last={"fingerprint": "new", "time": "2026-12-01T06:00:00-0500", "outcome": "ran; not promoted"}), "No new reviews since the last attempt on 2026-12-01 (ran; not promoted)"),
    ],
)
def test_each_reason_to_wait_is_named(overrides, fragment):
    result = verdict(**overrides)
    assert result["action"] == "wait" and fragment in result["reasons"][0]


def test_waiting_for_more_data_estimates_how_much_more():
    assert "about 90 more reviews" in verdict(reviews=60, eligible=8, required=20)["reasons"][0]  # 60 reviews gave 8; 20 needs ~150


def test_a_changed_fingerprint_retrains_even_after_an_earlier_attempt_and_says_what_happened_then():
    result = verdict(last={"fingerprint": "old", "time": "2026-11-01T06:00:00-0500", "outcome": "promoted (v1 -> v2)"})
    assert result["action"] == "retrain" and "Last attempt: 2026-11-01, promoted (v1 -> v2)." in result["reasons"]


def test_damage_needs_enough_corrections_not_just_enough_buildings():
    few = verdict(unit="buildings", eligible=300, required=200, corrected=4, min_corrected=10)
    assert few["action"] == "wait" and "changed only 4 of the 300 validation buildings" in few["reasons"][0]
    assert verdict(unit="buildings", eligible=300, required=200, corrected=12, min_corrected=10)["action"] == "retrain"


def test_drift_is_reported_but_never_starts_or_stops_a_retrain():
    for status in ("watch", "drift"):
        shifted = verdict(drift=status)
        assert shifted["action"] == "retrain" and any("shifted" in n for n in shifted["notes"])
        assert verdict(drift=status, reviews=0, eligible=0)["action"] == "wait"
    assert verdict(drift="ok")["notes"] == [] and verdict(drift=None)["notes"] == []


def test_state_remembers_each_model_and_survives_a_missing_or_damaged_file(tmp_path):
    state = State(tmp_path / "sub" / "state.json")
    assert state.last("m") is None
    state.record("m", "abc", "ran; not promoted")
    state.record("other", "def", "promoted (v1 -> v2)")
    assert state.last("m")["fingerprint"] == "abc" and state.last("other")["outcome"].startswith("promoted")
    (tmp_path / "sub" / "state.json").write_text("{broken")
    assert state.last("m") is None


# ---- what it reads ---------------------------------------------------------------------------


def test_detector_data_counts_the_validation_tiles_the_gate_will_see_and_changes_with_the_reviews(tmp_path):
    store, out = Store(tmp_path / "fb"), tmp_path / "out"
    assert detector_data(store, out) == {"unit": "tiles", "reviews": 0, "eligible": 0, "fingerprint": "empty"}
    for seed in range(6):
        reviewed_image(store, seed)
    first = detector_data(store, out, val_fraction=0.5)
    counts = feedback.export_tiles(store, tmp_path / "again", val_fraction=0.5)
    assert first["reviews"] == 6 and first["eligible"] == counts["validation_with_buildings"] > 0
    assert detector_data(store, out, val_fraction=0.5)["fingerprint"] == first["fingerprint"]  # nothing new: the same
    for seed in range(6, 12):
        reviewed_image(store, seed)
    assert detector_data(store, out, val_fraction=0.5)["fingerprint"] != first["fingerprint"]


def pair_with_corrections(store, seed, corrected):
    """A reviewed pair whose record says `corrected` of its buildings were regraded."""
    b, a = reviewed_pair(store, seed, levels=(0, 1, 2, 3))
    last = store.events()[-1]
    last["buildings"] = [{"predicted": 0, "final": 1 if k < corrected else 0} for k in range(4)]
    lines = store.log.read_text().splitlines()
    lines[-1] = json.dumps(last)
    store.log.write_text("\n".join(lines) + "\n")


def test_damage_data_counts_validation_buildings_and_how_many_the_reviewer_changed(tmp_path):
    store, out = Store(tmp_path / "fb"), tmp_path / "out"
    assert damage_data(store, out)["eligible"] == 0
    for seed in range(8):
        pair_with_corrections(store, seed, corrected=2)
    data = damage_data(store, out, val_fraction=1.0)  # every pair on the validation side
    assert data["reviews"] == 8 and data["eligible"] == 32 and data["corrected"] == 16 and data["unit"] == "buildings"
    assert damage_data(store, tmp_path / "out2", val_fraction=0.0)["corrected"] == 0  # corrections only count where the gate looks


# ---- stale files -----------------------------------------------------------------------------


def test_an_export_removes_the_file_of_a_split_that_is_now_empty(tmp_path):
    store, out = Store(tmp_path / "fb"), tmp_path / "out"
    for seed in range(3):
        reviewed_image(store, seed)
    feedback.export_tiles(store, out, val_fraction=1.0)
    assert (out / "validation.parquet").exists() and not (out / "train.parquet").exists()
    feedback.export_tiles(store, out, val_fraction=0.0)
    assert (out / "train.parquet").exists() and not (out / "validation.parquet").exists()


def test_a_damage_export_removes_the_file_of_a_split_that_is_now_empty(tmp_path):
    store, out = Store(tmp_path / "fb"), tmp_path / "out"
    for seed in range(3):
        reviewed_pair(store, seed)
    damage_feedback.export_pairs(store, out, val_fraction=1.0)
    assert (out / "validation.parquet").exists() and not (out / "train.parquet").exists()
    damage_feedback.export_pairs(store, out, val_fraction=0.0)
    assert (out / "train.parquet").exists() and not (out / "validation.parquet").exists()


# ---- running it ------------------------------------------------------------------------------


def items(tmp_path, detector_required=2, damage_required=2):
    return [
        {"name": "det", "kind": "detector", "pipeline": "detector-feedback", "feedback_dir": tmp_path / "d", "required": detector_required},
        {"name": "dmg", "kind": "damage", "pipeline": "damage-feedback", "feedback_dir": tmp_path / "p", "required": damage_required, "min_corrected": 1},
    ]


def stocked(tmp_path, images=8, pairs=8):
    store = Store(tmp_path / "fb")
    for seed in range(images):
        reviewed_image(store, seed)
    for seed in range(pairs):
        pair_with_corrections(store, seed, corrected=1)
    return store


def test_a_report_runs_nothing_and_says_what_it_would_run(tmp_path):
    lines = []
    ok = run_checks(items(tmp_path), stocked(tmp_path), State(tmp_path / "s.json"), out=lines.append)
    text = "\n".join(lines)
    assert ok and text.count("RETRAIN") == 2 and "run: uv run python run.py detector-feedback" in text and "run: uv run python run.py damage-feedback" in text
    assert not (tmp_path / "s.json").exists()


def test_run_starts_only_the_recommended_retrains_records_the_outcome_and_then_waits(tmp_path):
    store, state, started = stocked(tmp_path), State(tmp_path / "s.json"), []
    versions = {"det": 1, "dmg": 4}

    def execute(item):
        started.append(item["name"])
        if item["name"] == "det":
            versions["det"] += 1  # promoted

    lines = []
    ok = run_checks(items(tmp_path), store, state, execute=execute, production=versions.get, out=lines.append)
    assert ok and started == ["det", "dmg"]
    assert state.last("det")["outcome"] == "promoted (v1 -> v2)" and state.last("dmg")["outcome"] == "ran; not promoted"

    again = []
    run_checks(items(tmp_path), store, state, execute=execute, production=versions.get, out=again.append)
    assert started == ["det", "dmg"]  # nothing new: no second run
    assert "\n".join(again).count("No new reviews since the last attempt") == 2


def test_a_model_with_too_little_review_data_is_not_run(tmp_path):
    started = []
    run_checks(items(tmp_path, detector_required=10_000), stocked(tmp_path), State(tmp_path / "s.json"), execute=lambda i: started.append(i["name"]))
    assert started == ["dmg"]


def test_a_failed_run_is_recorded_and_does_not_stop_the_other_model(tmp_path):
    state, started = State(tmp_path / "s.json"), []

    def execute(item):
        started.append(item["name"])
        if item["name"] == "det":
            raise RuntimeError("out of memory")

    ok = run_checks(items(tmp_path), stocked(tmp_path), state, execute=execute)
    assert not ok and started == ["det", "dmg"]
    assert state.last("det")["outcome"] == "failed: RuntimeError" and state.last("dmg")["outcome"] == "ran; not promoted"


def test_a_failed_attempt_is_not_repeated_until_the_reviews_change(tmp_path):
    store, state, started = stocked(tmp_path, pairs=0), State(tmp_path / "s.json"), []
    one = [items(tmp_path)[0]]

    def execute(item):
        started.append(1)
        raise RuntimeError("boom")

    run_checks(one, store, state, execute=execute)
    run_checks(one, store, state, execute=execute)
    assert len(started) == 1
    for seed in range(20, 30):  # more reviews: a different export
        reviewed_image(store, seed)
    run_checks(one, store, state, execute=execute)
    assert len(started) == 2


def test_the_drift_status_is_attached_only_to_the_detector_it_is_about(tmp_path):
    lines = []
    drift = {"status": "drift", "detector": "det v2", "when": "2026-12-13"}
    run_checks(items(tmp_path), stocked(tmp_path), State(tmp_path / "s.json"), drift=drift, out=lines.append)
    text = "\n".join(lines)
    assert text.count("Uploads have shifted (drift)") == 1
    other = []
    run_checks(items(tmp_path), stocked(tmp_path), State(tmp_path / "s.json"), drift={**drift, "detector": "other v1"}, out=other.append)
    assert "shifted" not in "\n".join(other)
