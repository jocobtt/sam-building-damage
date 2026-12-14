"""Retraining the detector on the original data plus reviewed images, and when it may replace production."""

import numpy as np
import pytest
import yaml
from datasets import Dataset, Image
from PIL import Image as PILImage

from sam_plat import detection, feedback
from sam_plat.cli import main
from sam_plat.feedback import Store
from sam_plat.steps.detector import retrain_verdict
from tests.test_feedback import reviewed_image

BENCH = {"candidate_f1": 0.80, "production_f1": 0.80}
GAIN = {"feedback_candidate_f1": 0.70, "feedback_production_f1": 0.60}


def verdict(benchmark=BENCH, feedback_scores=GAIN, tiles=30, **overrides):
    settings = dict(min_f1=0.5, tolerance=0.01, min_feedback_tiles=20) | overrides
    return retrain_verdict(benchmark, feedback_scores, tiles, **settings)


def test_promoted_when_it_holds_the_benchmark_and_gains_on_the_reviewed_images():
    promoted, reason = verdict()
    assert promoted and "0.700 against 0.600" in reason


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        (dict(benchmark={"candidate_f1": 0.4, "production_f1": 0.3}), "below the floor"),
        (dict(benchmark={"candidate_f1": 0.75, "production_f1": 0.80}), "benchmark F1 fell"),
        (dict(tiles=19), "only 19 reviewed validation tiles"),
        (dict(feedback_scores={"feedback_candidate_f1": 0.6, "feedback_production_f1": 0.6}), "no gain"),
        (dict(feedback_scores={"feedback_candidate_f1": 0.5, "feedback_production_f1": 0.6}), "no gain"),
    ],
)
def test_each_way_of_failing_is_named(kwargs, fragment):
    promoted, reason = verdict(**kwargs)
    assert not promoted and fragment in reason


def test_a_small_loss_on_the_benchmark_is_within_tolerance_and_a_big_one_is_not():
    assert verdict(benchmark={"candidate_f1": 0.795, "production_f1": 0.80})[0]
    assert not verdict(benchmark={"candidate_f1": 0.78, "production_f1": 0.80})[0]


def test_without_a_production_detector_only_the_floor_applies():
    promoted, reason = retrain_verdict({"candidate_f1": 0.6}, {}, 0, min_f1=0.5, tolerance=0.01, min_feedback_tiles=20)
    assert promoted and "no production" in reason
    assert not retrain_verdict({"candidate_f1": 0.4}, {}, 0, min_f1=0.5, tolerance=0.01, min_feedback_tiles=20)[0]


def test_the_fingerprint_changes_with_the_files_and_an_empty_folder_has_its_own(tmp_path):
    assert feedback.fingerprint(tmp_path / "missing") == "empty"
    store = Store(tmp_path / "fb")
    for seed in range(4):
        reviewed_image(store, seed, size=(300, 200))
    feedback.export_tiles(store, tmp_path / "out", val_fraction=0.5)
    first = feedback.fingerprint(tmp_path / "out")
    assert first == feedback.fingerprint(tmp_path / "out") != "empty"
    reviewed_image(store, 99, size=(300, 200))
    feedback.export_tiles(store, tmp_path / "out", val_fraction=0.5)
    assert feedback.fingerprint(tmp_path / "out") != first


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory):
    """A tiny detector dataset with train, validation and test splits."""
    rng = np.random.default_rng(0)
    images, labels = [], []
    for _ in range(8):
        label = np.zeros((96, 128), dtype=np.uint8)
        label[50:80, 10:50] = 255
        label[20:60, 80:110] = 255
        images.append(PILImage.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)))
        labels.append(PILImage.fromarray(label))
    path = tmp_path_factory.mktemp("retrain-base")
    data = Dataset.from_dict({"image": images, "mask": labels}).cast_column("image", Image()).cast_column("mask", Image())
    data.to_parquet(str(path / "train.parquet"))
    data.select(range(4)).to_parquet(str(path / "validation.parquet"))
    data.select(range(4, 8)).to_parquet(str(path / "test.parquet"))
    return str(path)


def export_reviews(store, out, count):
    """Review images until both sides of the split have at least two tiles with a building."""
    seed = 0
    while True:
        reviewed_image(store, seed, size=(300, 200))
        seed += 1
        counts = feedback.export_tiles(store, out, val_fraction=0.5)
        if seed >= count and counts["train_with_buildings"] >= 2 and counts["validation_with_buildings"] >= 2:
            return counts
        assert seed < 40, "could not get both splits"


def test_retraining_pipeline_mixes_in_the_reviews_and_caches_by_their_content(zenml_client, local_stack, tiny_detector, base_dir, tmp_path):
    store, out = Store(tmp_path / "fb"), tmp_path / "reviewed"
    export_reviews(store, out, 4)
    config = tmp_path / "retrain.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "test-retrain"},
        "parameters": {
            "dataset_name": base_dir, "model_name": tiny_detector, "class_id": 255, "val_split": "validation", "test_split": "test",
            "feedback_dir": str(out), "n_train": 4, "n_val": 2, "n_test": 2, "feedback_repeat": 2, "epochs": 2, "batch_size": 2,
            "eval_every": 1, "min_f1": 0.0, "min_feedback_tiles": 1, "tolerance": 1.0, "device": "cpu",
        },
    }))  # fmt: skip
    argv = ["detector-feedback", "--stack", local_stack, "--config", str(config)]

    main(argv)
    first = zenml_client.get_model_version("test-retrain", "production")
    meta = first.run_metadata
    assert meta["promoted"] is True and meta["retrained_on_feedback"] is True and "no production" in meta["promotion_reason"]
    assert meta["base_model"] == tiny_detector and meta["class_id"] == 255
    assert "candidate_f1" in meta and "feedback_candidate_f1" in meta and meta["confidence_threshold"] in detection.THRESHOLDS
    run = zenml_client.get_pipeline("detector_feedback_pipeline").last_run
    assert run.status == "completed"
    combined = detection.tiles_from_bytes(run.steps["combine_tiles"].outputs["combined_tiles"][0].load())
    reviewed = detection.tiles_from_bytes(run.steps["load_feedback_tiles"].outputs["feedback_train_tiles"][0].load())
    assert len(combined) == 4 + 2 * len(reviewed)  # the base tiles, then each reviewed tile twice

    main(argv)  # nothing changed: the data steps are reused, and now there is a production detector to compare with
    run = zenml_client.get_pipeline("detector_feedback_pipeline").last_run
    for name in ("sample_tiles", "sample_benchmark", "load_feedback_tiles", "combine_tiles", "train_detector"):
        assert run.steps[name].status == "cached", name
    for name in ("fingerprint_feedback", "promote_retrained_if_better"):
        assert run.steps[name].status == "completed", name
    scored = [s for n, s in run.steps.items() if n.startswith("evaluate_detector")]
    assert len(scored) == 2 and all(s.status == "completed" for s in scored)
    second = zenml_client.get_model_version("test-retrain", "latest")
    assert "production_f1" in second.run_metadata and "feedback_production_f1" in second.run_metadata
    assert second.run_metadata["promotion_reason"]

    # More reviews arrive. Images are split by hash, so keep adding until one lands on the training side.
    before = feedback.export_tiles(store, out, val_fraction=0.5)["train_with_buildings"]
    seed = 100
    while feedback.export_tiles(store, out, val_fraction=0.5)["train_with_buildings"] == before:
        reviewed_image(store, seed, size=(300, 200))
        seed += 1
        assert seed < 140
    main(argv)
    run = zenml_client.get_pipeline("detector_feedback_pipeline").last_run
    assert run.steps["load_feedback_tiles"].status == "completed"  # new content, new fingerprint
    assert run.steps["sample_tiles"].status == "cached" and run.steps["sample_benchmark"].status == "cached"
    assert run.steps["train_detector"].status == "completed"  # a new training tile means retraining

    main(argv)  # and unchanged reviews are reused again
    run = zenml_client.get_pipeline("detector_feedback_pipeline").last_run
    assert run.steps["load_feedback_tiles"].status == "cached" and run.steps["train_detector"].status == "cached"


def test_too_few_reviewed_images_stop_the_run_with_a_clear_message(zenml_client, local_stack, tiny_detector, base_dir, tmp_path):
    empty = tmp_path / "none"
    config = tmp_path / "retrain.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "test-retrain-empty"},
        "parameters": {
            "dataset_name": base_dir, "model_name": tiny_detector, "class_id": 255, "val_split": "validation", "test_split": "test",
            "feedback_dir": str(empty), "n_train": 4, "n_val": 2, "n_test": 2, "epochs": 1, "batch_size": 2, "device": "cpu",
        },
    }))  # fmt: skip
    with pytest.raises(Exception):
        main(["detector-feedback", "--stack", local_stack, "--config", str(config)])
