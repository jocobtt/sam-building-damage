"""Stack smoke test: proves each stack component works before the real SAM pipeline.

* artifact store      - an array is written by one step and read by the next
* experiment tracker  - a metric is logged to MLflow
* secrets             - HF_TOKEN reaches the step (presence only)
* image/orchestrator  - on sam-k8s the steps run in pods built from this project
"""

from zenml import pipeline

from sam_plat.steps.smoke import inspect_environment, make_array


@pipeline
def smoke_pipeline(size: int = 64) -> None:
    inspect_environment(make_array(size=size))
