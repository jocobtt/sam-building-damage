import pytest
import torch

from sam_plat import modeling
from sam_plat.data import EncodedImage


def synthetic_images(count=3):
    generator = torch.Generator().manual_seed(1)
    images = []
    for _ in range(count):
        masks = torch.zeros(2, 256, 256, dtype=torch.bool)
        masks[0, 80:130, 20:100] = True
        masks[1, 60:140, 150:230] = True
        boxes = torch.tensor([[80.0, 320.0, 399.0, 519.0], [600.0, 240.0, 919.0, 559.0]])
        embedding = torch.randn(256, 64, 64, generator=generator).half()  # as cached
        images.append(EncodedImage(embedding, boxes, masks, (576, 1024)))
    return images


def train(model, images, epochs=4):
    return modeling.train_decoder(
        model, images, epochs=epochs, learning_rate=1e-3, box_jitter=5, seed=0
    )


def test_training_lowers_loss_and_only_touches_the_decoder(tiny_sam):
    model = modeling.load_sam(tiny_sam)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    history = train(model, synthetic_images())
    assert history[-1] < history[0]
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all(k.startswith("mask_decoder.") for k in changed)


def test_decoder_weights_round_trip(tiny_sam):
    model = modeling.load_sam(tiny_sam)
    images = synthetic_images()
    train(model, images, epochs=1)
    restored = modeling.load_sam(tiny_sam, modeling.decoder_to_bytes(model))
    assert modeling.evaluate(restored, images) == modeling.evaluate(model, images)


def test_evaluate_reports_every_region(tiny_sam):
    scores = modeling.evaluate(modeling.load_sam(tiny_sam), synthetic_images())
    assert scores["regions"] == 6
    assert 0 <= scores["iou"] <= scores["dice"] <= 1


def test_training_needs_data(tiny_sam):
    with pytest.raises(ValueError):
        train(modeling.load_sam(tiny_sam), [])


def test_onnx_export_matches_and_a_wrong_export_is_caught(tiny_sam):
    model = modeling.load_sam(tiny_sam)
    images = synthetic_images()
    onnx_model = modeling.export_decoder_onnx(model)
    assert modeling.check_onnx(model, onnx_model, images)["mismatched_pixel_fraction"] <= 1e-4

    other = modeling.load_sam(tiny_sam)
    train(other, images)
    assert modeling.check_onnx(other, onnx_model, images)["mismatched_pixel_fraction"] > 1e-4


class Fake:
    calls = []

    def __init__(self, cached):
        self.cached = cached

    def from_pretrained(self, name, local_files_only=False):
        Fake.calls.append((name, local_files_only))
        if local_files_only and not self.cached:
            raise OSError("not in the cache")
        return f"model:{name}"


def test_a_model_in_the_cache_is_loaded_without_asking_the_hub():
    Fake.calls = []
    assert modeling.pretrained(Fake(cached=True), "org/name") == "model:org/name"
    assert Fake.calls == [("org/name", True)]


def test_a_model_not_in_the_cache_is_downloaded_the_first_time():
    Fake.calls = []
    assert modeling.pretrained(Fake(cached=False), "org/name") == "model:org/name"
    assert Fake.calls == [("org/name", True), ("org/name", False)]


def test_the_real_library_says_a_missing_cache_entry_is_an_oserror():
    """What the fallback relies on: transformers raises OSError (not something else) for a local-only load of a repo that is not cached."""
    from transformers import SamProcessor

    with pytest.raises(OSError):
        SamProcessor.from_pretrained("sam-plat-tests/never-cached", local_files_only=True)
