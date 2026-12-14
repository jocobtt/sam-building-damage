"""The damage classifier, offline: crops, a tiny ResNet and a generated pair dataset."""

import numpy as np
import pytest
import torch
import yaml
from datasets import Dataset, Image
from PIL import Image as PILImage

from sam_plat import damage
from sam_plat.cli import main
from sam_plat.segment import Instance
from sam_plat.steps.damage import is_better


def test_labelled_buildings_use_the_commonest_label_and_skip_slivers():
    footprint = np.zeros((100, 100), dtype=np.uint8)
    levels = np.zeros((100, 100), dtype=np.uint8)
    footprint[10:30, 10:30] = 1
    levels[10:30, 10:30] = 4  # destroyed...
    levels[10:15, 10:30] = 2  # ...with a minor-damage strip (a quarter of the pixels)
    footprint[60:62, 60:62] = 1  # a 4 px sliver
    levels[60:62, 60:62] = 1
    footprint[50:80, 40:46] = 1  # 180 px, labelled 1 (no damage)
    levels[50:80, 40:46] = 1
    found = damage.labelled_buildings(footprint, levels)
    assert sorted(level for _, level in found) == [0, 3]
    building = next(b for b, level in found if level == 3)
    assert building.box == (10, 10, 30, 30)


def test_crop_pair_cuts_the_same_window_from_both_images():
    before = PILImage.fromarray(np.full((200, 200, 3), 10, dtype=np.uint8))
    after_array = np.full((200, 200, 3), 200, dtype=np.uint8)
    after = PILImage.fromarray(after_array)
    crops = damage.crop_pair(before, after, (90, 90, 110, 110))
    assert crops.shape == (2, damage.Crop().size, damage.Crop().size, 3) and crops.dtype == np.uint8
    assert (crops[0] == 10).all() and (crops[1] == 200).all()
    near_edge = damage.crop_pair(before, after, (0, 0, 10, 10))  # window runs off the image: padded, not an error
    assert near_edge.shape == crops.shape


def test_crop_settings_change_the_window_and_travel_with_the_weights(tiny_resnet):
    before = PILImage.fromarray(np.zeros((200, 200, 3), dtype=np.uint8))
    after_array = np.zeros((200, 200, 3), dtype=np.uint8)
    after_array[85:115, 85:115] = 255  # a white square: wider context sees more black around it
    after = PILImage.fromarray(after_array)
    tight = damage.crop_pair(before, after, (90, 90, 110, 110), damage.Crop(size=32, context=1.0, min_side=20))
    wide = damage.crop_pair(before, after, (90, 90, 110, 110), damage.Crop(size=32, context=3.0, min_side=20))
    assert tight.shape == wide.shape == (2, 32, 32, 3)
    assert tight[1].mean() > wide[1].mean()

    model = damage.load_base(tiny_resnet, damage.Crop(size=32, context=2.5))
    restored = damage.load_classifier(damage.weights_to_bytes(model))
    assert restored.crop == damage.Crop(size=32, context=2.5) and restored.crop.input == 64
    assert damage.predict_proba(restored, np.zeros((2, 2, 32, 32, 3), dtype=np.uint8)).shape == (2, 4)


def test_scores_count_every_level_equally():
    levels = np.array([0, 0, 0, 0, 1, 2, 3])
    proba = np.eye(4)[[0, 0, 0, 0, 1, 1, 3]]  # level 2 is missed
    result = damage.scores(proba, levels)
    assert result["accuracy"] == pytest.approx(6 / 7)
    assert result["recall_major"] == 0 and result["recall_destroyed"] == 1
    assert result["macro_f1"] == pytest.approx(np.mean([1.0, 2 * 0.5 * 1 / 1.5, 0.0, 1.0]))


def synthetic(count=24, seed=0):
    rng = np.random.default_rng(seed)
    levels = np.arange(count) % 4
    crops = rng.integers(0, 255, (count, 2, damage.Crop().size, damage.Crop().size, 3), dtype=np.uint8)
    crops[levels == 3, 1] = 0  # "destroyed": the after crop goes black, so the task is learnable
    return crops, levels


def test_color_jitter_changes_each_crop_independently_and_stays_in_range():
    rng = np.random.default_rng(0)
    crops = damage.to_tensor(synthetic(6)[0])
    assert damage.jitter_colors(crops, 0.0, rng) is crops  # off: untouched
    out = damage.jitter_colors(crops, 0.3, rng)
    assert out.shape == crops.shape and out.min() >= 0 and out.max() <= 1
    assert not torch.allclose(out, crops)
    ratio = (out[:, 0].mean() - out[:, 1].mean()) - (crops[:, 0].mean() - crops[:, 1].mean())
    assert abs(float(ratio)) > 0  # before and after were not shifted alike


def test_data_round_trip():
    crops, levels = synthetic(8)
    restored = damage.data_from_bytes(damage.data_to_bytes(crops, levels))
    assert np.array_equal(restored[0], crops) and np.array_equal(restored[1], levels)


def test_training_keeps_the_best_epoch_and_weights_round_trip(tiny_resnet):
    model = damage.load_base(tiny_resnet)
    data = synthetic()
    seen = []
    state, best = damage.train_classifier(
        model, data, data, epochs=3, batch_size=8, learning_rate=3e-3, seed=0, jitter=0.2,
        on_epoch=lambda epoch, loss, result: seen.append(epoch),
    )  # fmt: skip
    assert seen == [0, 1, 2] and 0 <= best["macro_f1"] <= 1 and state
    restored = damage.load_classifier(damage.weights_to_bytes(model, state))
    proba = damage.predict_proba(restored, data[0][:5])
    assert proba.shape == (5, 4) and np.allclose(proba.sum(1), 1, atol=1e-5)


def test_training_needs_a_full_batch(tiny_resnet):
    with pytest.raises(ValueError):
        damage.train_classifier(damage.load_base(tiny_resnet), synthetic(4), synthetic(4), epochs=1, batch_size=8, learning_rate=1e-3, seed=0)


@pytest.mark.parametrize(
    "metrics, expected",
    [
        ({"candidate_macro_f1": 0.5}, True),
        ({"candidate_macro_f1": 0.2}, False),  # below the floor
        ({"candidate_macro_f1": 0.5, "production_macro_f1": 0.5}, False),
        ({"candidate_macro_f1": 0.51, "production_macro_f1": 0.5}, True),
    ],
)
def test_promotion_gate(metrics, expected):
    assert is_better(metrics, min_macro_f1=0.3) is expected


@pytest.fixture(scope="module")
def pairs_dir(tmp_path_factory):
    """Pairs shaped like xBD's: a footprint mask, and a damage mask (0 background, 1-4) for the after image."""
    rng = np.random.default_rng(0)
    columns = {"t1_image": [], "t2_image": [], "t1_mask": [], "t2_mask": [], "image_name": []}
    for i in range(6):
        footprint = np.zeros((128, 128), dtype=np.uint8)
        damage_mask = np.zeros((128, 128), dtype=np.uint8)
        for k, (y, x) in enumerate([(10, 10), (10, 70), (70, 10), (70, 70)]):
            footprint[y : y + 30, x : x + 30] = 1
            damage_mask[y : y + 30, x : x + 30] = 1 + (k + i) % 4
        for name, array in (("t1_image", rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)), ("t2_image", rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))):
            columns[name].append(PILImage.fromarray(array))
        columns["t1_mask"].append(PILImage.fromarray(footprint))
        columns["t2_mask"].append(PILImage.fromarray(damage_mask))
        columns["image_name"].append(f"train/images/{'hurricane-harvey' if i % 2 == 0 else 'hurricane-michael'}_{i:08d}")  # flood, wind, flood...
    data = Dataset.from_dict(columns)
    for column in ("t1_image", "t2_image", "t1_mask", "t2_mask"):
        data = data.cast_column(column, Image())
    path = tmp_path_factory.mktemp("pairs")
    data.to_parquet(str(path / "train.parquet"))
    data.select(range(2)).to_parquet(str(path / "validation.parquet"))
    return str(path)


def test_sampling_caps_each_level(pairs_dir):
    crops, levels = damage.sample_buildings(pairs_dir, "train", max_per_class=3, seed=0)
    assert crops.shape == (12, 2, damage.Crop().size, damage.Crop().size, 3)
    assert np.bincount(levels).tolist() == [3, 3, 3, 3]
    assert len(damage.sample_buildings(pairs_dir, "train", None, 0)[1]) == 24


def test_damage_pipeline_trains_registers_and_promotes_once(zenml_client, local_stack, tiny_resnet, pairs_dir, tmp_path):
    config = tmp_path / "damage.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "test-damage"},
        "parameters": {
            "dataset_name": pairs_dir, "model_name": tiny_resnet, "val_split": "validation", "max_per_class": 4,
            "epochs": 2, "batch_size": 4, "min_macro_f1": 0.0, "device": "cpu",
        },
    }))  # fmt: skip
    argv = ["damage", "--stack", local_stack, "--config", str(config)]

    main(argv)
    first = zenml_client.get_model_version("test-damage", "production")
    assert first.run_metadata["promoted"] is True and first.run_metadata["base_model"] == tiny_resnet
    assert 0 <= first.run_metadata["candidate_macro_f1"] <= 1
    assert damage.load_classifier(first.get_artifact("classifier_weights").load())

    main(argv)
    run = zenml_client.get_pipeline("damage_pipeline").last_run
    assert run.status == "completed"
    for name in ("sample_buildings", "train_classifier"):
        assert run.steps[name].status == "cached", name
    for name in ("evaluate_classifier", "promote_classifier_if_better"):
        assert run.steps[name].status == "completed", name
    assert "production_macro_f1" in run.steps["evaluate_classifier"].outputs["metrics"][0].load()
    assert zenml_client.get_model_version("test-damage", "production").number == first.number


def test_a_building_only_crop_greys_everything_outside_the_footprint_and_needs_the_footprint():
    rng = np.random.default_rng(1)
    before = PILImage.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8))
    after = PILImage.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8))
    building = Instance(80, 80, np.ones((40, 40), dtype=bool), 1.0)
    crop = damage.Crop(size=64, context=2.0, focus="building")
    plain = damage.crop_pair(before, after, building.box, damage.Crop(size=64, context=2.0))
    focused = damage.crop_pair(before, after, building.box, crop, footprint=building)
    assert (focused[:, 0, 0] == damage.GREY).all() and (focused[:, 63, 63] == damage.GREY).all()  # surroundings
    assert (focused[:, 32, 32] == plain[:, 32, 32]).all()  # the building itself is untouched
    with pytest.raises(ValueError, match="footprint"):
        damage.crop_pair(before, after, building.box, crop)  # refuses to guess what the building is
    with pytest.raises(ValueError, match="focus"):
        damage.Crop(focus="roof")


def test_focus_travels_with_the_weights_and_old_weights_without_it_still_load(tiny_resnet):
    import io

    model = damage.load_base(tiny_resnet, damage.Crop(size=32, context=1.3, focus="building"))
    restored = damage.load_classifier(damage.weights_to_bytes(model))
    assert restored.crop.focus == "building" and restored.crop.context == 1.3
    stored = torch.load(io.BytesIO(damage.weights_to_bytes(model)), weights_only=True)
    del stored["crop"]["focus"]  # a classifier saved before the setting existed
    buffer = io.BytesIO()
    torch.save(stored, buffer)
    assert damage.load_classifier(buffer.getvalue()).crop.focus == "all"


def test_kinds_keep_only_pairs_of_those_disasters_and_a_focus_greys_the_crops(pairs_dir):
    assert damage.kind_of("test/images/hurricane-michael_00000007") == "wind"
    assert damage.kind_of("train/images/santa-rosa-wildfire_00000001") == "fire"
    assert damage.kind_of("train/images/somewhere-new_00000001") == "other"
    wind, wind_levels = damage.sample_buildings(pairs_dir, "train", None, 0, kinds=["wind"])
    flood, _ = damage.sample_buildings(pairs_dir, "train", None, 0, kinds=["flood and rain"])
    both, _ = damage.sample_buildings(pairs_dir, "train", None, 0, kinds=["wind", "flood and rain"])
    assert len(wind) == len(flood) == 12 and len(both) == 24  # three pairs of each kind, four buildings each
    with pytest.raises(ValueError, match="fire"):
        damage.sample_buildings(pairs_dir, "train", None, 0, kinds=["fire"])
    greyed, _ = damage.sample_buildings(pairs_dir, "train", None, 0, crop=damage.Crop(size=32, context=2.0, focus="building"), kinds=["wind"])
    assert (greyed == damage.GREY).all(axis=-1).mean() > 0.3  # most of a 2x window around a building is not the building
