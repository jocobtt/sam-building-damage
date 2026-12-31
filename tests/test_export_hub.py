import re

import numpy as np
from PIL import Image

from experiments import export_hub


def test_an_exported_finder_reads_back_the_same(tmp_path):
    import torch
    from transformers import RTDetrConfig, RTDetrForObjectDetection, RTDetrResNetConfig

    from sam_plat import detection

    torch.manual_seed(0)
    backbone = RTDetrResNetConfig(embedding_size=8, hidden_sizes=[8, 8, 16, 16], depths=[1, 1, 1, 1], layer_type="basic", out_features=["stage2", "stage3", "stage4"])
    config = RTDetrConfig(backbone_config=backbone, encoder_in_channels=[8, 16, 16], encoder_hidden_dim=16, d_model=16, decoder_in_channels=[16, 16, 16], encoder_ffn_dim=16,
                          decoder_ffn_dim=16, encoder_attention_heads=2, decoder_attention_heads=2, encoder_layers=1, decoder_layers=1, num_queries=10, num_denoising=0, num_labels=1)  # fmt: skip
    weights = detection.weights_to_bytes(RTDetrForObjectDetection(config).eval())
    export_hub.write_finder(weights, "some/base", tmp_path)
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)).resize((512, 512))
    assert export_hub.check_finder(weights, tmp_path, image) < 0.02


def test_cards_state_the_licence_and_leave_nothing_unfilled():
    for card in (export_hub.FINDER_CARD, export_hub.DECODER_CARD):
        text = card.format(task="t", base="b", folder="f")
        assert text.startswith("---\nlicense: cc-by-nc-sa-4.0\n") and "non-commercial" in text and "xBD" in text
        assert not re.search(r"\{\w+\}|<your", text)
