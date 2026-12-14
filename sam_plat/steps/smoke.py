"""Steps for the stack smoke test (see sam_plat.pipelines.smoke)."""

import os
import platform
from typing import Annotated, Dict

import numpy as np
from zenml import log_metadata, step


@step
def make_array(size: int = 64) -> Annotated[np.ndarray, "smoke_array"]:
    """Write an artifact so the next step has to read it back from the artifact store."""
    return np.random.default_rng(0).random((size, size), dtype=np.float32)


@step(experiment_tracker=True)
def inspect_environment(arr: np.ndarray) -> Annotated[Dict[str, str], "smoke_report"]:
    """Log to the tracker and report what the step's runtime looks like."""
    import mlflow
    import torch

    mlflow.log_metric("smoke_array_mean", float(arr.mean()))
    report = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "cuda_available": str(torch.cuda.is_available()),
        "hf_token_present": str(bool(os.environ.get("HF_TOKEN"))),  # never the value
        "array_shape": str(arr.shape),
    }
    log_metadata(metadata=report)
    return report
