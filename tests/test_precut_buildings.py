import numpy as np
import pytest
import torch
import yaml

from experiments.prepare_xbd_buildings import label
from experiments.score_events import ROOT, held_out_by
from run import main
from sam_plat import damage


@pytest.fixture()
def folder(tmp_path):
    levels = np.array([0] * 40 + [3] * 8 + [damage.NOT_A_BUILDING] * 8, dtype=np.uint8)
    disasters = np.array(["fire", "flood"] * 28)
    crops = np.repeat(np.arange(56, dtype=np.uint8), 2 * 8 * 8 * 3).reshape(56, 2, 8, 8, 3)
    np.save(tmp_path / "train.npy", crops)
    np.savez(tmp_path / "train.npz", levels=levels, disasters=disasters, size=8, context=2.0)
    return tmp_path


def test_a_level_is_capped_and_no_disaster_gives_more_than_a_quarter_of_the_cap(folder):
    crops, levels = damage.precut_buildings(folder, "train", 16, 0, damage.Crop(8, 2.0))
    assert np.bincount(levels).tolist() == [8, 0, 0, 8, 8]  # four from each of two disasters
    assert len(crops) == 24 and all((c == c.flat[0]).all() for c in crops)


def test_an_excluded_disaster_is_not_in_the_training_crops(folder):
    crops, _ = damage.precut_buildings(folder, "train", None, 0, damage.Crop(8, 2.0), exclude=["flood"])
    assert len(crops) == 28 and (crops[:, 0, 0, 0, 0] % 2 == 0).all()


def test_crops_cut_another_way_are_refused(folder):
    with pytest.raises(ValueError, match="prepare it again"):
        damage.precut_buildings(folder, "train", None, 0, damage.Crop(8, 2.5))


def test_labels_use_the_finders_box_and_leave_ungraded_and_tiny_buildings_out():
    outlined = np.array([[0, 0, 20, 20], [50, 50, 70, 70], [100, 0, 120, 20]], dtype=float)
    tiny = np.array([[200, 200, 206, 206]], dtype=float)
    found = np.array([[1, 0, 21, 20], [100, 0, 121, 20], [199, 199, 207, 207], [300, 300, 320, 320]], dtype=float)
    items = [(box.tolist(), level) for box, level in label(found, outlined, [3, 0, 4], np.concatenate([outlined, tiny]))]
    assert items == [([1, 0, 21, 20], 3), ([50, 50, 70, 70], 0), ([300, 300, 320, 320], damage.NOT_A_BUILDING)]


def test_the_extra_class_and_the_bias_travel_with_the_weights_and_never_reach_the_app(tiny_resnet):
    crop = damage.Crop(16, 2.0)
    plain = damage.load_base(str(tiny_resnet), crop, classes=5)
    crops = np.random.default_rng(0).integers(0, 255, (6, 2, 16, 16, 3), dtype=np.uint8)
    before = damage.predict_proba(plain.eval(), crops)
    plain.undamaged_bias = 2.0
    loaded = damage.load_classifier(damage.weights_to_bytes(plain))
    after = damage.predict_proba(loaded, crops)
    assert before.shape == after.shape == (6, 4) and np.allclose(after.sum(1), 1)
    odds = lambda p: np.log(p[:, 0] / p[:, 1])
    assert np.allclose(odds(after) - odds(before), 2.0, atol=1e-3)


def test_vary_keeps_the_shape_and_range_and_treats_the_dates_differently():
    crops = torch.full((4, 2, 3, 16, 16), 0.5)
    out = damage.vary(crops, np.random.default_rng(0))
    assert out.shape == crops.shape and out.min() >= 0 and out.max() <= 1
    assert not torch.allclose(out[:, 0], out[:, 1])


def test_scores_leave_out_what_is_no_building():
    proba = np.eye(4)[[0, 3, 2]]
    assert damage.scores(proba, np.array([0, 3, damage.NOT_A_BUILDING]))["accuracy"] == 1.0


def test_the_measuring_models_leave_out_every_unseen_disaster_once_and_share_the_served_recipe():
    load = lambda name: yaml.safe_load((ROOT / "configs" / name).read_text())["parameters"]
    paths = [ROOT / "configs" / f"damage-xbd-events-{v}.yaml" for v in "ab"]
    assert len(held_out_by(paths)) == 9
    served = load("damage-xbd-events.yaml")
    for path in paths:
        measured = load(path.name)
        assert measured.pop("exclude") and measured == served
    retrain = load("damage-feedback.yaml")
    assert all(retrain[k] == served[k] for k in served)
    with pytest.raises(ValueError, match="two models"):
        held_out_by([paths[0], paths[0]])


def test_the_pipeline_trains_on_precut_crops_and_registers_the_recipe(zenml_client, local_stack, tiny_resnet, folder, tmp_path):
    stored = dict(np.load(folder / "train.npz"))
    stored["levels"] = np.repeat(np.arange(5), 12)[:56].astype(np.uint8)  # the pipeline wants some of every level
    for split in ("train", "validation"):
        np.savez(folder / f"{split}.npz", **stored)
    (folder / "validation.npy").write_bytes((folder / "train.npy").read_bytes())
    config = tmp_path / "precut.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": "test-damage-precut"},
        "parameters": {
            "dataset_name": str(folder), "model_name": str(tiny_resnet), "val_split": "validation", "precut": True, "exclude": ["flood"], "varied": True,
            "undamaged_bias": 1.5, "max_per_class": 8, "epochs": 1, "batch_size": 4, "crop_size": 8, "context": 2.0, "min_macro_f1": 0.0, "device": "cpu",
        },
    }))  # fmt: skip
    main(["damage", "--stack", local_stack, "--config", str(config)])
    version = zenml_client.get_model_version("test-damage-precut", "production")
    model = damage.load_classifier(version.get_artifact("classifier_weights").load())
    assert (model.classes, model.undamaged_bias, model.crop) == (5, 1.5, damage.Crop(8, 2.0))
    run = zenml_client.get_pipeline("damage_pipeline").last_run
    crops, _ = damage.data_from_bytes(run.steps["sample_buildings"].outputs["train_buildings"][0].load())
    assert (crops[:, 0, 0, 0, 0] % 2 == 0).all()  # the excluded disaster's crops are the odd ones
