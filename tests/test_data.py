import numpy as np
import pytest
import torch
from PIL import Image
from transformers import SamProcessor

from sam_plat import modeling
from sam_plat.data import binarize_mask, encode_image, find_regions, from_bytes, jitter_boxes, to_bytes


def two_blobs():
    """Class 7 on opposite sides, plus a speck and a different class."""
    label = np.zeros((100, 200), dtype=np.uint8)
    label[60:90, 10:50] = 7
    label[50:95, 130:190] = 7
    label[2, 2] = 7
    label[0:10, 80:120] = 3
    return label


def test_one_box_per_region_not_one_around_everything():
    region_map, boxes = find_regions(binarize_mask(two_blobs(), 7), min_area_fraction=0.001)
    assert boxes.tolist() == [[130, 50, 189, 94], [10, 60, 49, 89]]  # largest first
    assert region_map[70, 150] == 1 and region_map[70, 20] == 2
    assert region_map[2, 2] == 0 and region_map[5, 100] == 0  # speck and other class


def test_diagonal_neighbours_are_one_region():
    mask = np.eye(10, dtype=np.uint8)
    _, boxes = find_regions(mask, min_area_fraction=0.0)
    assert boxes.tolist() == [[0, 0, 9, 9]]


def test_max_regions_keeps_the_largest():
    _, boxes = find_regions(binarize_mask(two_blobs(), 7), min_area_fraction=0.001, max_regions=1)
    assert boxes.tolist() == [[130, 50, 189, 94]]


def test_absent_class_has_no_regions():
    region_map, boxes = find_regions(binarize_mask(two_blobs(), 9))
    assert boxes.shape == (0, 4) and not region_map.any()


def test_jitter_only_grows_and_stays_inside():
    boxes = torch.tensor([[0.0, 5.0, 99.0, 49.0], [20.0, 20.0, 30.0, 30.0]])
    generator = torch.Generator().manual_seed(0)
    first = jitter_boxes(boxes, 20, (50, 100), generator)
    assert (first[:, :2] <= boxes[:, :2]).all() and (first[:, 2:] >= boxes[:, 2:]).all()
    assert first.min() >= 0 and first[:, [0, 2]].max() <= 99 and first[:, [1, 3]].max() <= 49
    assert not torch.equal(first, jitter_boxes(boxes, 20, (50, 100), generator))


def test_binarized_loss_is_bounded():
    """The old bug: BCE on raw class ids goes negative as predictions approach 1."""
    p = torch.full((4,), 0.999)
    bce = lambda gt: (-gt * torch.log(p) - (1 - gt) * torch.log(1 - p)).mean()  # noqa: E731
    assert bce(torch.tensor([0.0, 3.0, 7.0, 34.0])) < 0
    assert bce(torch.tensor([0.0, 0.0, 1.0, 0.0])) > 0


@pytest.fixture(scope="module")
def sam(tiny_sam):
    return modeling.load_sam(tiny_sam), SamProcessor.from_pretrained(tiny_sam)


def test_targets_are_aligned_with_sam_output(sam):
    """1080x1920 resizes to 576x1024 and is padded; a plain 256x256 resize would be wrong."""
    label = np.zeros((1080, 1920), dtype=np.uint8)
    label[540:, :] = 7
    image = Image.fromarray(np.zeros((1080, 1920, 3), dtype=np.uint8))
    encoded = encode_image(*sam, image, label, class_id=7)

    assert encoded.resized_hw == (576, 1024) and encoded.valid_hw == (144, 256)
    assert encoded.embedding.shape == (256, 64, 64) and encoded.masks.shape == (1, 256, 256)
    rows = encoded.masks[0].any(1).nonzero()
    assert (int(rows.min()), int(rows.max())) == (72, 143)
    # the box is in the same resized frame as the mask
    assert encoded.boxes[0].tolist() == pytest.approx([0, 288, 1023, 575], abs=1)


def test_every_region_gets_a_matching_box_and_mask(sam):
    image = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    encoded = encode_image(*sam, image, two_blobs(), class_id=7, min_area_fraction=0.001)
    assert len(encoded.boxes) == len(encoded.masks) == 2
    for box, mask in zip(encoded.boxes, encoded.masks):
        ys, xs = mask.nonzero(as_tuple=True)
        mask_box = torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) * 4.0
        assert torch.allclose(box, mask_box, atol=8)

    restored = from_bytes(to_bytes([encoded]))[0]
    assert torch.equal(restored.masks, encoded.masks) and restored.resized_hw == encoded.resized_hw
    assert restored.masks.dtype == torch.bool and restored.embedding.dtype == torch.float16
    assert torch.equal(restored.embedding, encoded.embedding) and torch.equal(restored.boxes, encoded.boxes)


def test_image_without_the_class_is_skipped(sam):
    image = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    assert encode_image(*sam, image, two_blobs(), class_id=9) is None
