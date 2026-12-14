"""Retraining the damage classifier on the original pairs plus reviewed comparisons, and when it may replace production."""

import numpy as np
import pytest
import yaml
from datasets import Dataset, Image
from PIL import Image as PILImage

from sam_plat import damage, damage_feedback
from sam_plat.cli import main
from sam_plat.feedback import Store
from sam_plat.steps.damage import retrain_verdict, same_crop
from tests.test_damage_feedback import reviewed_pair

BENCH = {"candidate_macro_f1": 0.70, "production_macro_f1": 0.70}
GAIN = {"feedback_buildings": 300.0, "feedback_candidate_macro_f1": 0.70, "feedback_production_macro_f1": 0.60, "feedback_production_accuracy": 0.90}


def verdict(benchmark=BENCH, feedback=GAIN, **overrides):
    settings = dict(min_macro_f1=0.3, tolerance=0.01, min_feedback_buildings=200, min_feedback_errors=10) | overrides
    return retrain_verdict(benchmark, feedback, **settings)


def test_promoted_when_it_holds_the_benchmark_and_gains_on_the_reviewed_buildings():
    promoted, reason = verdict()
    assert promoted and "0.700 against 0.600" in reason


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        (dict(benchmark={"candidate_macro_f1": 0.2, "production_macro_f1": 0.1}), "below the floor"),
        (dict(benchmark={"candidate_macro_f1": 0.65, "production_macro_f1": 0.70}), "benchmark macro-F1 fell"),
        (dict(feedback=GAIN | {"feedback_buildings": 150.0}), "only 150 reviewed validation buildings"),
        (dict(feedback=GAIN | {"feedback_production_accuracy": 0.98}), "disagrees with the reviewers on only 6 of 300"),
        (dict(feedback=GAIN | {"feedback_candidate_macro_f1": 0.60}), "no gain"),
        (dict(feedback=GAIN | {"feedback_candidate_macro_f1": 0.50}), "no gain"),
    ],
)
def test_each_way_of_failing_is_named(kwargs, fragment):
    promoted, reason = verdict(**kwargs)
    assert not promoted and fragment in reason


def test_a_small_loss_on_the_benchmark_is_within_tolerance_and_a_big_one_is_not():
    assert verdict(benchmark={"candidate_macro_f1": 0.695, "production_macro_f1": 0.70})[0]
    assert not verdict(benchmark={"candidate_macro_f1": 0.68, "production_macro_f1": 0.70})[0]


def test_without_a_production_classifier_only_the_floor_applies():
    assert verdict(benchmark={"candidate_macro_f1": 0.5}, feedback={})[0]
    assert not verdict(benchmark={"candidate_macro_f1": 0.2}, feedback={})[0]


def test_a_production_classifier_that_reads_another_crop_is_refused(tiny_resnet):
    narrow = damage.load_base(tiny_resnet, damage.Crop(size=32))
    wide = damage.load_base(tiny_resnet, damage.Crop(size=48))
    same_crop(narrow, damage.load_base(tiny_resnet, damage.Crop(size=32)))
    with pytest.raises(ValueError, match="unfair"):
        same_crop(narrow, wide)


@pytest.fixture(scope="module")
def pairs_base(tmp_path_factory):
    """Pairs shaped like xBD's, with train, validation and test splits."""
    rng = np.random.default_rng(0)
    columns = {"t1_image": [], "t2_image": [], "t1_mask": [], "t2_mask": [], "image_name": []}
    for i in range(8):
        footprint = np.zeros((128, 128), dtype=np.uint8)
        levels = np.zeros((128, 128), dtype=np.uint8)
        for k, (y, x) in enumerate([(10, 10), (10, 70), (70, 10), (70, 70)]):
            footprint[y : y + 30, x : x + 30] = 1
            levels[y : y + 30, x : x + 30] = 1 + (k + i) % 4
        for name in ("t1_image", "t2_image"):
            columns[name].append(PILImage.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)))
        columns["t1_mask"].append(PILImage.fromarray(footprint))
        columns["t2_mask"].append(PILImage.fromarray(levels))
        columns["image_name"].append(f"pair_{i}")
    data = Dataset.from_dict(columns)
    for column in ("t1_image", "t2_image", "t1_mask", "t2_mask"):
        data = data.cast_column(column, Image())
    path = tmp_path_factory.mktemp("damage-base")
    data.to_parquet(str(path / "train.parquet"))
    data.select(range(2)).to_parquet(str(path / "validation.parquet"))
    data.select(range(2, 4)).to_parquet(str(path / "test.parquet"))
    return str(path)


def export_reviews(store, out, minimum):
    """Review pairs until both sides of the split have at least one."""
    seed = 0
    while True:
        reviewed_pair(store, seed)
        seed += 1
        counts = damage_feedback.export_pairs(store, out, val_fraction=0.5)
        if seed >= minimum and counts["train"] >= 1 and counts["validation"] >= 1:
            return counts
        assert seed < 40, "could not get both splits"


def config(path, tiny, base, reviewed, name, crop_size=32):
    path.write_text(yaml.safe_dump({
        "model": {"name": name},
        "parameters": {
            "dataset_name": base, "model_name": tiny, "val_split": "validation", "test_split": "test", "feedback_dir": str(reviewed),
            "max_per_class": 4, "feedback_repeat": 2, "epochs": 2, "batch_size": 4, "crop_size": crop_size, "context": 1.6,
            "min_macro_f1": 0.0, "tolerance": 1.0, "min_feedback_buildings": 1, "min_feedback_errors": 0, "device": "cpu",
        },
    }))  # fmt: skip
    return path


def test_retraining_pipeline_mixes_in_the_reviews_and_caches_by_their_content(zenml_client, local_stack, tiny_resnet, pairs_base, tmp_path, caplog):
    store, reviewed = Store(tmp_path / "fb"), tmp_path / "reviewed"
    export_reviews(store, reviewed, 3)
    cfg = config(tmp_path / "retrain.yaml", tiny_resnet, pairs_base, reviewed, "test-damage-retrain")
    argv = ["damage-feedback", "--stack", local_stack, "--config", str(cfg)]

    main(argv)
    first = zenml_client.get_model_version("test-damage-retrain", "production")
    meta = first.run_metadata
    assert meta["promoted"] is True and meta["retrained_on_feedback"] is True and "no production" in meta["promotion_reason"]
    assert meta["base_model"] == tiny_resnet and "candidate_macro_f1" in meta and "feedback_candidate_macro_f1" in meta
    assert meta["feedback_buildings"] >= 1
    run = zenml_client.get_pipeline("damage_feedback_pipeline").last_run
    assert run.status == "completed"
    base = damage.data_from_bytes(run.steps["sample_buildings"].outputs["train_buildings"][0].load())[1]
    extra = damage.data_from_bytes(run.steps["load_feedback_buildings"].outputs["feedback_train_buildings"][0].load())[1]
    combined = damage.data_from_bytes(run.steps["combine_buildings"].outputs["combined_buildings"][0].load())[1]
    assert len(combined) == len(base) + 2 * len(extra)

    main(argv)  # nothing changed: the data steps are reused, and now there is a production classifier to compare with
    run = zenml_client.get_pipeline("damage_feedback_pipeline").last_run
    for name in ("sample_buildings", "sample_benchmark_buildings", "load_feedback_buildings", "combine_buildings", "train_classifier"):
        assert run.steps[name].status == "cached", name
    for name in ("fingerprint_feedback", "promote_retrained_classifier_if_better"):
        assert run.steps[name].status == "completed", name
    scored = [s for n, s in run.steps.items() if n.startswith("evaluate_classifier")]
    assert len(scored) == 2 and all(s.status == "completed" for s in scored)
    latest = zenml_client.get_model_version("test-damage-retrain", "latest").run_metadata
    assert "production_macro_f1" in latest and "feedback_production_macro_f1" in latest and latest["promotion_reason"]

    # More reviews arrive. Pairs are split by hash, so keep adding until one lands on the training side.
    before = damage_feedback.export_pairs(store, reviewed, val_fraction=0.5)["train"]
    seed = 100
    while damage_feedback.export_pairs(store, reviewed, val_fraction=0.5)["train"] == before:
        reviewed_pair(store, seed)
        seed += 1
        assert seed < 140
    main(argv)
    run = zenml_client.get_pipeline("damage_feedback_pipeline").last_run
    assert run.steps["load_feedback_buildings"].status == "completed" and run.steps["train_classifier"].status == "completed"
    assert run.steps["sample_buildings"].status == "cached" and run.steps["sample_benchmark_buildings"].status == "cached"

    wrong = config(tmp_path / "wrong.yaml", tiny_resnet, pairs_base, reviewed, "test-damage-retrain", crop_size=48)
    with pytest.raises(Exception):  # production reads 32 px crops; this run cuts 48
        main(["damage-feedback", "--stack", local_stack, "--config", str(wrong)])
    run = zenml_client.get_pipeline("damage_feedback_pipeline").last_run
    assert run.status == "failed" and run.steps["evaluate_classifier"].status == "failed"
    assert "unfair" in caplog.text  # it is the crop guard that stopped it, and promotion never ran
    assert "promote_retrained_classifier_if_better" not in run.steps or run.steps["promote_retrained_classifier_if_better"].status != "completed"


def test_an_empty_feedback_folder_stops_the_run(zenml_client, local_stack, tiny_resnet, pairs_base, tmp_path):
    cfg = config(tmp_path / "retrain.yaml", tiny_resnet, pairs_base, tmp_path / "none", "test-damage-retrain-empty")
    with pytest.raises(Exception):
        main(["damage-feedback", "--stack", local_stack, "--config", str(cfg)])
