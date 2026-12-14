"""The whole training pipeline, offline: tiny SAM, generated dataset, local stack."""

import numpy as np
import pytest
import yaml
from datasets import Dataset, Image
from PIL import Image as PILImage

from sam_plat.cli import CONFIG_DIR, main
from sam_plat.steps.data import encode_dataset
from sam_plat.steps.promote import is_better


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    rng = np.random.default_rng(0)
    images, labels = [], []
    for i in range(10):
        label = np.zeros((96, 128), dtype=np.uint8)
        label[50:80, 10:50] = 1
        label[20:60, 80:110] = 1
        if i == 1:  # one image without the class, to be skipped
            label[:] = 0
        images.append(PILImage.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)))
        labels.append(PILImage.fromarray(label))
    path = tmp_path_factory.mktemp("data")
    data = Dataset.from_dict({"image": images, "label": labels}).cast_column("image", Image())
    data = data.cast_column("label", Image())
    data.to_parquet(str(path / "train.parquet"))
    data.select(range(3)).to_parquet(str(path / "validation.parquet"))
    return str(path)


def test_train_pipeline_trains_registers_and_promotes_once(
    zenml_client, local_stack, tiny_sam, dataset_dir, tmp_path
):
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "test-decoder"},
        "parameters": {
            "dataset_name": dataset_dir, "model_name": tiny_sam, "class_id": 1,
            "image_column": "image", "label_column": "label",
            "n_train": 4, "n_val": 2, "split_gap": 1, "epochs": 2,
            "min_dice_gain": -1.0, "device": "cpu",
        },
    }))  # fmt: skip
    argv = ["train", "--stack", local_stack, "--config", str(config)]

    main(argv)
    first = zenml_client.get_model_version("test-decoder", "production")
    assert first.run_metadata["class_id"] == 1 and first.run_metadata["promoted"] is True
    assert first.get_artifact("decoder_onnx").load()[:4]  # exported

    main(argv)
    run = zenml_client.get_pipeline("train_pipeline").last_run
    assert run.status == "completed"
    # expensive steps are reused; the ones that depend on what is in production are not
    for name in ("encode_dataset", "train_decoder", "export_onnx"):
        assert run.steps[name].status == "cached", name
    for name in ("evaluate_decoder", "promote_if_better"):
        assert run.steps[name].status == "completed", name
    assert "production_dice" in run.steps["evaluate_decoder"].outputs["metrics"][0].load()
    assert run.steps["promote_if_better"].outputs["promoted"][0].load() is False
    assert zenml_client.get_model_version("test-decoder", "production").number == first.number


@pytest.mark.parametrize("streaming", [True, False])
def test_validation_can_come_from_its_own_split(zenml_client, local_stack, tiny_sam, dataset_dir, tmp_path, streaming):
    config = tmp_path / "split.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "test-split-decoder"},
        "parameters": {
            "dataset_name": dataset_dir, "model_name": tiny_sam, "class_id": 1,
            "image_column": "image", "label_column": "label", "val_split": "validation",
            "streaming": streaming, "shuffle_buffer": 5 if streaming else 0, "n_train": 4, "n_val": 2, "epochs": 1, "device": "cpu",
        },
    }))  # fmt: skip
    main(["train", "--stack", local_stack, "--config", str(config)])
    run = zenml_client.get_pipeline("train_pipeline").last_run
    assert run.status == "completed"
    assert run.steps["encode_dataset"].run_metadata["val_images"] == 2


def test_shuffling_without_a_validation_split_is_refused():
    with pytest.raises(ValueError, match="val_split"):
        encode_dataset.entrypoint(
            dataset_name="x", model_name="x", class_id=1, n_train=1, n_val=1, split_gap=0,
            image_column="image", label_column="label", min_region_fraction=0.0,
            max_regions=1, device="cpu", shuffle_buffer=5,
        )  # fmt: skip
    with pytest.raises(ValueError, match="val_split"):
        encode_dataset.entrypoint(
            dataset_name="x", model_name="x", class_id=1, n_train=1, n_val=1, split_gap=0,
            image_column="image", label_column="label", min_region_fraction=0.0,
            max_regions=1, device="cpu", streaming=False,
        )  # fmt: skip


@pytest.mark.parametrize(
    "metrics, expected",
    [
        ({"baseline_dice": 0.80, "candidate_dice": 0.82}, True),
        ({"baseline_dice": 0.80, "candidate_dice": 0.801}, False),  # not enough over base SAM
        ({"baseline_dice": 0.80, "candidate_dice": 0.82, "production_dice": 0.82}, False),
        ({"baseline_dice": 0.80, "candidate_dice": 0.83, "production_dice": 0.82}, True),
    ],
)
def test_promotion_gate(metrics, expected):
    assert is_better(metrics, min_dice_gain=0.005) is expected


def test_run_configs_do_not_override_step_caching():
    """A pipeline-level `enable_cache` silently overrides `enable_cache=False` on steps."""
    for path in CONFIG_DIR.glob("*.yaml"):
        assert "enable_cache" not in yaml.safe_load(path.read_text()), path.name
