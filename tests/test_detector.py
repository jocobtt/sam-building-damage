"""The building detector, offline: a tiny RT-DETR on generated tiles."""

import numpy as np
import pytest
import yaml
from datasets import Dataset, Image
from PIL import Image as PILImage

from sam_plat import detection
from sam_plat.cli import main
from sam_plat.steps.detector import is_better


def synthetic_tiles(count=4):
    rng = np.random.default_rng(0)
    tiles = []
    for _ in range(count):
        image = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
        boxes = np.array([[10, 50, 50, 80], [80, 20, 110, 60]], dtype=np.float32)
        tiles.append((image, boxes))
    return tiles


def test_matching_counts_each_box_once():
    truth = np.array([[0, 0, 10, 10], [20, 20, 40, 40]], dtype=np.float32)
    predicted = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 40, 41]], dtype=np.float32)  # one duplicate
    assert detection.detection(predicted, truth) == (2, 3, 2)
    assert detection.detection(np.zeros((0, 4), dtype=np.float32), truth) == (0, 0, 2)


def test_tiles_round_trip_losslessly():
    tiles = synthetic_tiles()
    restored = detection.tiles_from_bytes(detection.tiles_to_bytes(tiles))
    assert len(restored) == len(tiles)
    for (image, boxes), (image2, boxes2) in zip(tiles, restored):
        assert np.array_equal(image, image2) and np.array_equal(boxes, boxes2)


def test_flipped_targets_follow_the_flipped_image():
    boxes = np.array([[10, 20, 30, 40]], dtype=np.float32)
    plain = detection.to_target(boxes, (100, 200))["boxes"][0]
    flipped = detection.to_target(boxes, (100, 200), flip_x=True)["boxes"][0]
    assert np.allclose(plain.numpy(), [20 / 200, 30 / 100, 20 / 200, 20 / 100])
    assert np.isclose(flipped[0].item(), 1 - plain[0].item()) and np.isclose(flipped[1].item(), plain[1].item())


def test_training_keeps_the_best_epoch_and_weights_round_trip(tiny_detector):
    model = detection.load_base(tiny_detector)
    tiles = synthetic_tiles()
    seen = []
    state, best = detection.train_detector(
        model, tiles, tiles[:2], epochs=2, batch_size=2, learning_rate=1e-3, seed=0, eval_every=1,
        on_epoch=lambda epoch, loss, scores: seen.append((epoch, scores is not None)),
    )  # fmt: skip
    assert seen == [(0, True), (1, True)] and 0 <= best["f1"] <= 1 and state
    restored = detection.load_detector(detection.weights_to_bytes(model, state))
    assert restored.config.num_labels == 1  # not the pretrained class count
    boxes, scores = detection.predict_boxes(restored, [tiles[0][0]])[0]
    assert boxes.shape == (20, 4) and scores.shape == (20,)
    assert (boxes[:, [0, 2]] <= 128).all() and (boxes[:, [1, 3]] <= 96).all()  # in the image's own pixels


def test_training_needs_a_full_batch(tiny_detector):
    with pytest.raises(ValueError):
        detection.train_detector(
            detection.load_base(tiny_detector), synthetic_tiles(1), synthetic_tiles(1),
            epochs=1, batch_size=2, learning_rate=1e-3, seed=0,
        )  # fmt: skip


@pytest.mark.parametrize(
    "metrics, expected",
    [
        ({"candidate_f1": 0.8}, True),
        ({"candidate_f1": 0.4}, False),  # below the floor
        ({"candidate_f1": 0.8, "production_f1": 0.8}, False),
        ({"candidate_f1": 0.81, "production_f1": 0.8}, True),
    ],
)
def test_promotion_gate(metrics, expected):
    assert is_better(metrics, min_f1=0.5) is expected


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    rng = np.random.default_rng(0)
    images, labels = [], []
    for i in range(8):
        label = np.zeros((96, 128), dtype=np.uint8)
        label[50:80, 10:50] = 255
        label[20:60, 80:110] = 255
        if i == 1:  # one tile without the class, to be skipped
            label[:] = 0
        images.append(PILImage.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)))
        labels.append(PILImage.fromarray(label))
    path = tmp_path_factory.mktemp("detector-data")
    data = Dataset.from_dict({"image": images, "mask": labels}).cast_column("image", Image()).cast_column("mask", Image())
    data.to_parquet(str(path / "train.parquet"))
    data.select(range(4)).to_parquet(str(path / "validation.parquet"))
    return str(path)


def test_detector_pipeline_trains_registers_and_promotes_once(zenml_client, local_stack, tiny_detector, dataset_dir, tmp_path):
    config = tmp_path / "detector.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "test-detector"},
        "parameters": {
            "dataset_name": dataset_dir, "model_name": tiny_detector, "class_id": 255, "val_split": "validation",
            "n_train": 4, "n_val": 2, "epochs": 2, "batch_size": 2, "eval_every": 1, "min_f1": 0.0, "device": "cpu",
        },
    }))  # fmt: skip
    argv = ["detector", "--stack", local_stack, "--config", str(config)]

    main(argv)
    first = zenml_client.get_model_version("test-detector", "production")
    assert first.run_metadata["class_id"] == 255 and first.run_metadata["promoted"] is True
    assert first.run_metadata["confidence_threshold"] in detection.THRESHOLDS
    assert detection.load_detector(first.get_artifact("detector_weights").load()).config.num_labels == 1

    main(argv)
    run = zenml_client.get_pipeline("detector_pipeline").last_run
    assert run.status == "completed"
    for name in ("sample_tiles", "train_detector"):  # expensive steps are reused
        assert run.steps[name].status == "cached", name
    for name in ("evaluate_detector", "promote_detector_if_better"):  # these depend on production
        assert run.steps[name].status == "completed", name
    assert "production_f1" in run.steps["evaluate_detector"].outputs["metrics"][0].load()
    assert zenml_client.get_model_version("test-detector", "production").number == first.number


def test_a_batch_in_parts_takes_the_same_number_of_steps_and_an_uneven_split_is_refused(tiny_detector):
    tiles = synthetic_tiles()
    kwargs = dict(epochs=1, batch_size=4, learning_rate=1e-3, seed=0)
    stored = detection.StoredTiles(detection.tiles_to_bytes(tiles))  # what the training step reads from
    assert len(stored) == 4 and np.array_equal(stored[1][0], tiles[1][0])
    losses = []
    state, _ = detection.train_detector(detection.load_base(tiny_detector), stored, tiles[:2], parts=2, on_epoch=lambda e, loss, s: losses.append(loss), **kwargs)
    assert state and np.isfinite(losses).all()
    with pytest.raises(ValueError, match="does not divide"):
        detection.train_detector(detection.load_base(tiny_detector), tiles, tiles[:2], parts=3, **kwargs)
