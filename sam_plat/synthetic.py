"""Synthetic stand-ins for models and data, so the platform can be exercised end to end offline (no downloads, no GPU).

Used by the tests and by `experiments/lifecycle_demo.py`. Nothing here is a good model or real data: the tiny networks have
random weights, and the "buildings" are squares whose darkening in the after image encodes a damage level, just enough for a
small classifier to learn a little. What it is good for is checking the plumbing: registry, gates, serving, feedback, rollback.
"""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SIDE = 200  # size of a synthetic scene
SQUARE = 30  # side of a synthetic building
LEVELS = (0, 1, 2, 3)  # xBD's four damage levels, as indices


def tiny_sam(path: str) -> str:
    """A randomly initialised SAM with a one-layer vision encoder, saved like a Hub model."""
    import torch
    from transformers import SamConfig, SamImageProcessor, SamModel, SamProcessor, SamVisionConfig

    torch.manual_seed(0)
    vision = SamVisionConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2, mlp_dim=64,
        output_channels=256, global_attn_indexes=[],
    )  # fmt: skip
    SamModel(SamConfig(vision_config=vision.to_dict())).save_pretrained(path)
    SamProcessor(image_processor=SamImageProcessor()).save_pretrained(path)
    return path


def tiny_detector(path: str) -> str:
    """A randomly initialised RT-DETR with tiny layers, saved like a Hub model."""
    import torch
    from transformers import RTDetrConfig, RTDetrForObjectDetection, RTDetrResNetConfig

    torch.manual_seed(0)
    backbone = RTDetrResNetConfig(
        embedding_size=8, hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1], layer_type="basic",
        out_features=["stage2", "stage3", "stage4"], downsample_in_first_stage=False,
    )  # fmt: skip
    config = RTDetrConfig(
        backbone_config=backbone.to_dict(), encoder_hidden_dim=32, encoder_in_channels=[16, 32, 64],
        feat_strides=[8, 16, 32], encode_proj_layers=[2], encoder_layers=1, encoder_ffn_dim=64,
        encoder_attention_heads=2, decoder_in_channels=[32, 32, 32], d_model=32, num_queries=20,
        decoder_layers=1, decoder_ffn_dim=64, decoder_attention_heads=2, decoder_n_points=2,
        num_denoising=0, num_labels=3, use_pretrained_backbone=False, anchor_image_size=None,
    )  # fmt: skip
    RTDetrForObjectDetection(config).save_pretrained(path)
    return path


def tiny_resnet(path: str) -> str:
    """A randomly initialised ResNet with narrow layers, saved like a Hub model."""
    import torch
    from transformers import ResNetConfig, ResNetModel

    torch.manual_seed(0)
    ResNetModel(ResNetConfig(embedding_size=8, hidden_sizes=[8, 8, 16, 16], depths=[1, 1, 1, 1], layer_type="basic")).save_pretrained(path)
    return path


def positions(count: int = 4) -> List[Tuple[int, int]]:
    """Top-left corners of the squares in a synthetic scene: spread out so they never touch."""
    return [(10 + 45 * k, 10 + 8 * k) for k in range(count)]


def scene(seed: int, levels: Sequence[int] = LEVELS, side: int = SIDE) -> Dict[str, Any]:
    """A before/after pair with a square per level. A higher level darkens its square more in the after image, so the level can be learned.

    Returns PIL `before` and `after`, the `footprint` mask (1 inside squares) and the `damage` mask (1 + level inside squares), as xBD has.
    """
    from PIL import Image

    rng = np.random.default_rng(seed)
    before = rng.integers(90, 170, (side, side, 3), dtype=np.uint8)
    after = np.clip(before.astype(int) + rng.integers(-12, 12, before.shape), 0, 255).astype(np.uint8)
    footprint = np.zeros((side, side), dtype=np.uint8)
    damage = np.zeros((side, side), dtype=np.uint8)
    for (x, y), level in zip(positions(len(levels)), levels):
        footprint[y : y + SQUARE, x : x + SQUARE] = 1
        damage[y : y + SQUARE, x : x + SQUARE] = 1 + level
        patch = after[y : y + SQUARE, x : x + SQUARE].astype(float)
        after[y : y + SQUARE, x : x + SQUARE] = (patch * (1 - 0.27 * level)).astype(np.uint8)
    return {"before": Image.fromarray(before), "after": Image.fromarray(after), "footprint": footprint, "damage": damage, "levels": list(levels)}


def rotated(seed: int) -> Tuple[int, ...]:
    """The four levels in a different order for each seed, so every level appears at every position over a few scenes."""
    shift = seed % len(LEVELS)
    return LEVELS[shift:] + LEVELS[:shift]


def write_pairs(path: Path, counts: Dict[str, int], seed: int = 0) -> str:
    """A pair dataset shaped like xBD's (`t1_image`, `t2_image`, `t1_mask`, `t2_mask`, `image_name`), one parquet file per split."""
    from datasets import Dataset, Image
    from PIL import Image as PILImage

    path.mkdir(parents=True, exist_ok=True)
    offset = seed
    for split, n in counts.items():
        columns: Dict[str, list] = {"t1_image": [], "t2_image": [], "t1_mask": [], "t2_mask": [], "image_name": []}
        for i in range(n):
            made = scene(offset, rotated(offset))
            columns["t1_image"].append(made["before"])
            columns["t2_image"].append(made["after"])
            columns["t1_mask"].append(PILImage.fromarray(made["footprint"]))
            columns["t2_mask"].append(PILImage.fromarray(made["damage"]))
            columns["image_name"].append(f"{split}/images/synthetic_{offset:05d}")
            offset += 1
        data = Dataset.from_dict(columns)
        for column in ("t1_image", "t2_image", "t1_mask", "t2_mask"):
            data = data.cast_column(column, Image())
        data.to_parquet(str(path / f"{split}.parquet"))
    return str(path)


class ScriptedSegmenter:
    """The real (tiny, random) finder for the image work, but with the buildings placed where `scene` puts them.

    A random network finds random boxes, which would make a demo of grading and corrections meaningless. `analyze` still runs
    the real models, so the stage timings and metrics are genuine; `instances` answers with the known squares.
    """

    def __init__(self, real: Any):
        self._real = real

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def instances(self, analysis: Any, threshold: float) -> list:
        from sam_plat.segment import Instance

        if analysis.image.size != (SIDE, SIDE):
            return []
        return [Instance(x, y, np.ones((SQUARE, SQUARE), dtype=bool), 0.95 - 0.05 * k) for k, (x, y) in enumerate(positions()) if 0.95 - 0.05 * k >= threshold]


def png_bytes(image: Any) -> bytes:
    import io

    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()

