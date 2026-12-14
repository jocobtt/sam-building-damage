"""Drift monitoring: what is measured, what is logged, and when a shift is called a shift."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image

from sam_plat import monitoring
from sam_plat.monitoring import FEATURES, Log, compare, ks, ks_pvalue, profile


def picture(level=128, noise=0.0, size=(200, 120), seed=0):
    rng = np.random.default_rng(seed)
    array = np.clip(level + noise * rng.standard_normal((size[1], size[0], 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(array)


BOXES = np.array([[0, 0, 20, 30], [50, 50, 90, 80], [10, 10, 14, 14]], dtype=float)
SCORES = np.array([0.9, 0.7, 0.2])


def test_profile_has_every_number_and_reads_brightness_contrast_and_size():
    dark, bright = profile(picture(40), BOXES, SCORES, 0.5), profile(picture(220), BOXES, SCORES, 0.5)
    assert list(dark) == list(FEATURES)
    assert dark["brightness"] < 0.2 < 0.8 < bright["brightness"]
    assert dark["contrast"] < 0.01 and profile(picture(128, noise=60), BOXES, SCORES, 0.5)["contrast"] > 0.1
    assert dark["megapixels"] == pytest.approx(200 * 120 / 1e6)


def test_sharpness_separates_noise_from_a_smooth_image():
    assert profile(picture(128, noise=40), BOXES, SCORES, 0.5)["sharpness"] > 100 * profile(picture(128), BOXES, SCORES, 0.5)["sharpness"] + 1e-9


def test_detection_numbers_count_only_buildings_at_the_operating_confidence():
    found = profile(picture(), BOXES, SCORES, 0.5)
    assert found["density"] == pytest.approx(2 / (200 * 120 / 1e6))
    assert found["mean_score"] == pytest.approx(0.8)
    assert found["median_side"] == pytest.approx(np.median([20, 30]))  # the smaller side of each box kept
    assert found["uncertain_share"] == pytest.approx(1 / 3)


def test_an_image_with_no_detections_has_a_density_of_zero_and_no_other_detection_numbers():
    nothing = profile(picture(), np.zeros((0, 4)), np.zeros(0), 0.5)
    assert nothing["density"] == 0 and nothing["mean_score"] is None and nothing["median_side"] is None and nothing["uncertain_share"] is None


def test_a_large_image_is_measured_on_a_thumbnail_but_keeps_its_true_size():
    big = profile(picture(100, size=(3000, 2000)), BOXES, SCORES, 0.5)
    assert big["megapixels"] == pytest.approx(6.0) and big["brightness"] == pytest.approx(100 / 255, abs=0.01)


# ---- the log ---------------------------------------------------------------------------------


def stats(**overrides):
    return {name: 0.5 for name in FEATURES} | overrides


def test_log_keeps_only_numbers_and_filters_by_source_detector_and_time(tmp_path):
    log = Log(tmp_path / "m")
    log.append("upload", "det v1", 0.5, stats(density=3.0))
    log.append("sample", "det v1", 0.5, stats())
    log.append("upload", "det v2", 0.5, stats(mean_score=None))
    line = json.loads((tmp_path / "m" / "predictions.jsonl").read_text().splitlines()[0])
    assert set(line) == {"time", "source", "detector", "threshold", "stats"}  # no path, name, location or pixels
    assert [r["detector"] for r in log.rows()] == ["det v1", "det v2"]
    assert [r["detector"] for r in log.rows(detector="det v2")] == ["det v2"]
    assert len(log.rows(source="sample")) == 1
    assert log.rows(since=datetime.now(timezone.utc) + timedelta(days=1)) == []
    assert log.rows()[1]["stats"]["mean_score"] is None


def test_log_skips_damaged_lines_and_an_absent_file_is_empty(tmp_path):
    assert Log(tmp_path / "none").rows() == []
    log = Log(tmp_path)
    log.append("upload", "d", 0.5, stats())
    with log.path.open("a") as handle:
        handle.write("{not json\n" + json.dumps({"source": "upload"}) + "\n")
    assert len(log.rows()) == 1


# ---- the statistics --------------------------------------------------------------------------


def test_ks_is_zero_for_identical_data_one_for_no_overlap_and_in_between_for_a_shift():
    a = np.arange(100.0)
    assert ks(a, a) == 0 and ks(a, a + 1000) == 1.0
    assert 0.4 < ks(a, a + 50) < 0.6


def test_ks_pvalue_says_a_gap_is_real_only_when_there_is_enough_data_for_it():
    assert ks_pvalue(0.0, 50, 50) == 1.0
    assert ks_pvalue(0.3, 40, 128) < 0.01  # 0.3 apart over 168 values is unlikely by chance
    assert ks_pvalue(0.3, 8, 8) > 0.3  # the same gap over 16 values is not
    assert ks_pvalue(0.05, 5000, 5000) < 0.01  # a tiny gap is real once there is a great deal of data
    assert ks_pvalue(0.4, 40, 128) < ks_pvalue(0.3, 40, 128)


def test_ks_pvalue_is_calibrated_on_data_from_one_distribution():
    rng = np.random.default_rng(0)
    p = [ks_pvalue(ks(rng.normal(size=128), rng.normal(size=40)), 128, 40) for _ in range(1000)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.08  # about 5% at the 5% level


# ---- the comparison --------------------------------------------------------------------------


def rows(n, seed, shift=None):
    rng = np.random.default_rng(seed)
    shift = shift or {}
    return [{"stats": {name: float(rng.normal(0.5 + shift.get(name, 0), 0.1)) for name in FEATURES}} for _ in range(n)]


def test_same_distribution_is_ok_even_with_few_rows():
    for n in (30, 60, 300):
        report = compare(rows(400, 0), rows(n, 1))
        assert report["status"] == "ok", (n, [f for f in report["features"] if f["level"] != "ok"])


def test_a_shifted_number_is_called_out_and_the_others_are_not():
    report = compare(rows(400, 0), rows(120, 1, shift={"brightness": -0.25}))
    by_name = {f["name"]: f for f in report["features"]}
    assert report["status"] == "drift" and by_name["brightness"]["level"] == "drift"
    assert all(f["level"] == "ok" for n, f in by_name.items() if n != "brightness")
    assert any("brightness" in note and "lower" in note for note in report["notes"])


def test_how_big_a_shift_is_decides_watch_or_drift():
    levels = {compare(rows(2000, 0), rows(2000, 1, shift={"density": d}))["features"][5]["level"] for d in (0.0, 0.06, 0.2)}
    assert levels == {"ok", "watch", "drift"}  # KS about 0.03, 0.24 and 0.68


def test_a_gap_too_small_to_matter_is_not_flagged_however_much_data_proves_it_real():
    report = compare(rows(20000, 0), rows(20000, 1, shift={"density": 0.01}))  # real, but KS about 0.04
    assert report["features"][5]["level"] == "ok"


def test_nothing_is_judged_below_the_minimum_and_it_says_so():
    report = compare(rows(400, 0), rows(10, 1, shift={"brightness": -0.4}))
    assert report["status"] == "insufficient" and "at least 30" in report["notes"][0]
    assert all(f["level"] == "too_few" for f in report["features"])


def test_a_number_missing_from_most_rows_is_not_judged_while_the_rest_are():
    live = rows(60, 1)
    for row in live[:50]:
        row["stats"]["mean_score"] = None
    by_name = {f["name"]: f for f in compare(rows(400, 0), live)["features"]}
    assert by_name["mean_score"]["level"] == "too_few" and by_name["mean_score"]["n_live"] == 10
    assert by_name["brightness"]["level"] != "too_few"


def test_the_markdown_report_states_the_status_and_the_caveat():
    text = monitoring.report_markdown(compare(rows(400, 0), rows(120, 1, shift={"density": 0.5})), "det v1")
    assert "Status: drift" in text and "det v1" in text and "not that the model got worse" in text
    assert text.count("|") > 20
