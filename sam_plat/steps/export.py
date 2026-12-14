"""Export the fine-tuned prompt encoder + mask decoder to ONNX and check it."""

from typing import Annotated

from zenml import log_metadata, step
from zenml.config import CachePolicy

from sam_plat import modeling
from sam_plat.data import encoded


@step(cache_policy=CachePolicy(source_dependencies=["sam_plat.modeling"]))
def export_onnx(
    decoder_weights: bytes,
    val_set: bytes,
    model_name: str,
    max_mismatch: float = 1e-4,
) -> Annotated[bytes, "decoder_onnx"]:
    model = modeling.load_sam(model_name, decoder_weights)
    onnx_model = modeling.export_decoder_onnx(model)
    check = modeling.check_onnx(model, onnx_model, encoded.from_bytes(val_set))
    if check["mismatched_pixel_fraction"] > max_mismatch:
        raise ValueError(f"ONNX masks disagree with PyTorch: {check} (limit {max_mismatch})")
    log_metadata(metadata={"onnx_bytes": len(onnx_model), **check})
    return onnx_model
