"""Score the new decoder against base SAM and the current production decoder."""

from typing import Annotated, Dict, Optional

from zenml import get_step_context, step
from zenml.client import Client
from zenml.enums import ModelStages

from sam_plat import modeling
from sam_plat.data import encoded


def production_weights(
    registry_name: str, model_name: str, class_id: Optional[int], artifact_name: str = "decoder_weights"
) -> Optional[bytes]:
    """Weights of the production version, if there is one for the same base model and class."""
    try:
        version = Client().get_model_version(registry_name, ModelStages.PRODUCTION)
    except KeyError:
        return None
    metadata = version.run_metadata
    recorded = (metadata.get("base_model"), metadata.get("class_id"))
    if recorded != (model_name, class_id):
        raise ValueError(
            f"production version {version.number} of '{registry_name}' records base model/class "
            f"{recorded}, this run is {(model_name, class_id)}. Use a separate model name in the "
            "run config for each (a version promoted by hand has no record)."
        )
    artifact = version.get_artifact(artifact_name)
    return artifact.load() if artifact else None


# Never cached: what is in production can change without any input changing.
@step(experiment_tracker=True, enable_cache=False)
def evaluate_decoder(
    val_set: bytes,
    decoder_weights: bytes,
    model_name: str,
    class_id: int,
    device: str,
) -> Annotated[Dict[str, float], "metrics"]:
    import mlflow

    device = modeling.pick_device(device)
    images = encoded.from_bytes(val_set)
    candidates = {"baseline": None, "candidate": decoder_weights}
    production = production_weights(get_step_context().model.name, model_name, class_id)
    if production is not None:
        candidates["production"] = production

    metrics: Dict[str, float] = {}
    for label, weights in candidates.items():
        scores = modeling.evaluate(modeling.load_sam(model_name, weights).to(device), images)
        metrics[f"{label}_iou"] = scores["iou"]
        metrics[f"{label}_dice"] = scores["dice"]
    mlflow.log_metrics(metrics)
    print("  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics
