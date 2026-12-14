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
    from sam_plat import synthetic

    return synthetic.tiny_sam(str(tmp_path_factory.mktemp("tiny-sam")))


@pytest.fixture(scope="session")
def tiny_detector(tmp_path_factory):
    """A randomly initialised RT-DETR with tiny layers, saved like a Hub model."""
    from sam_plat import synthetic

    return synthetic.tiny_detector(str(tmp_path_factory.mktemp("tiny-detector")))


@pytest.fixture(scope="session")
def tiny_resnet(tmp_path_factory):
    """A randomly initialised ResNet with narrow layers, saved like a Hub model."""
    from sam_plat import synthetic

    return synthetic.tiny_resnet(str(tmp_path_factory.mktemp("tiny-resnet")))
