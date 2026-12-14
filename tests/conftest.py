"""Every test runs against a throwaway ZenML store, never your real client config/server."""

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="sam-plat-tests-"))
# Must be set before zenml is imported anywhere.
os.environ["ZENML_CONFIG_PATH"] = str(_TMP / "zenml-config")
os.environ["ZENML_REPOSITORY_PATH"] = str(_TMP / "repo")  # ignore the project's .zen
os.environ["ZENML_ANALYTICS_OPT_IN"] = "false"
os.environ["ZENML_LOGGING_VERBOSITY"] = "WARN"
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"  # local file tracker for the pipeline test only
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"  # tests never reach the Hub or use a stored token
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
(_TMP / "repo").mkdir()

import pytest  # noqa: E402

TMP_ROOT = _TMP


@pytest.fixture(scope="session")
def zenml_client():
    from zenml.client import Client

    return Client()


@pytest.fixture(scope="session")
def local_stack(zenml_client):
    """Default orchestrator/artifact store + file-backed MLflow, and the `hf` secret."""
    from zenml.enums import StackComponentType as T

    zenml_client.create_stack_component(
        "t-mlflow", "mlflow", T.EXPERIMENT_TRACKER, {"tracking_uri": f"file://{TMP_ROOT / 'mlruns'}"}
    )
    zenml_client.create_stack(
        "t-local",
        components={T.ORCHESTRATOR: "default", T.ARTIFACT_STORE: "default", T.EXPERIMENT_TRACKER: "t-mlflow"},
    )
    zenml_client.create_secret("hf", values={"HF_TOKEN": "not-a-real-token"})
    return "t-local"


@pytest.fixture(scope="session")
def tiny_sam(tmp_path_factory):
    """A randomly initialised SAM with a one-layer vision encoder, saved like a Hub model."""
    import torch
    from transformers import SamConfig, SamImageProcessor, SamModel, SamProcessor, SamVisionConfig

    torch.manual_seed(0)
    vision = SamVisionConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2, mlp_dim=64,
        output_channels=256, global_attn_indexes=[],
    )  # fmt: skip
    path = str(tmp_path_factory.mktemp("tiny-sam"))
    SamModel(SamConfig(vision_config=vision.to_dict())).save_pretrained(path)
    SamProcessor(image_processor=SamImageProcessor()).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_detector(tmp_path_factory):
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
    path = str(tmp_path_factory.mktemp("tiny-detector"))
    RTDetrForObjectDetection(config).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_resnet(tmp_path_factory):
    """A randomly initialised ResNet with narrow layers, saved like a Hub model."""
    import torch
    from transformers import ResNetConfig, ResNetModel

    torch.manual_seed(0)
    config = ResNetConfig(embedding_size=8, hidden_sizes=[8, 8, 16, 16], depths=[1, 1, 1, 1], layer_type="basic")
    path = str(tmp_path_factory.mktemp("tiny-resnet"))
    ResNetModel(config).save_pretrained(path)
    return path
