"""Move the new model version to production only if it earned it."""

from typing import Annotated, Dict

from zenml import get_step_context, log_metadata, step
from zenml.enums import ModelStages


def is_better(metrics: Dict[str, float], min_dice_gain: float) -> bool:
    """Beats base SAM by `min_dice_gain` and, if there is one, beats production."""
    dice = metrics["candidate_dice"]
    return dice >= metrics["baseline_dice"] + min_dice_gain and dice > metrics.get(
        "production_dice", float("-inf")
    )


# Never cached: promotion is a side effect.
@step(enable_cache=False)
def promote_if_better(
    metrics: Dict[str, float],
    decoder_onnx: bytes,
    model_name: str,
    class_id: int,
    min_dice_gain: float,
) -> Annotated[bool, "promoted"]:
    """`decoder_onnx` is an input so nothing is promoted unless the export succeeded."""
    promoted = is_better(metrics, min_dice_gain)
    if promoted:
        get_step_context().model.set_stage(ModelStages.PRODUCTION, force=True)
    # Written here, not in earlier steps: a cached step does not run, so it would leave the
    # new version without them.
    log_metadata(
        metadata={**metrics, "base_model": model_name, "class_id": class_id, "promoted": promoted},
        infer_model=True,
    )
    print("promoted to production" if promoted else "not promoted")
    return promoted
