"""Fine-tune SAM's mask decoder for one class and promote it if it beats what we have.

encode_dataset -> train_decoder -> evaluate_decoder -> export_onnx -> promote_if_better
"""

from typing import Optional

from zenml import Model, pipeline

from sam_plat.steps.data import encode_dataset
from sam_plat.steps.evaluate import evaluate_decoder
from sam_plat.steps.export import export_onnx
from sam_plat.steps.promote import promote_if_better
from sam_plat.steps.train import train_decoder


# The run config overrides the model name: use one per base model + class.
@pipeline(model=Model(name="sam-decoder"))
def train_pipeline(
    dataset_name: str,
    class_id: int,
    model_name: str = "facebook/sam-vit-base",
    image_column: str = "pixel_values",
    label_column: str = "label",
    n_train: int = 40,
    n_val: int = 10,
    split_gap: int = 20,
    val_split: Optional[str] = None,
    shuffle_buffer: int = 0,
    streaming: bool = True,
    min_region_fraction: float = 0.002,
    max_regions: int = 8,
    epochs: int = 10,
    learning_rate: float = 1e-5,
    box_jitter: float = 10.0,
    seed: int = 0,
    min_dice_gain: float = 0.005,
    device: str = "auto",
) -> None:
    train_set, val_set = encode_dataset(
        dataset_name=dataset_name, model_name=model_name, class_id=class_id,
        n_train=n_train, n_val=n_val, split_gap=split_gap,
        image_column=image_column, label_column=label_column,
        min_region_fraction=min_region_fraction, max_regions=max_regions, device=device,
        val_split=val_split, shuffle_buffer=shuffle_buffer, seed=seed, streaming=streaming,
    )  # fmt: skip
    weights = train_decoder(
        train_set=train_set, model_name=model_name, epochs=epochs,
        learning_rate=learning_rate, box_jitter=box_jitter, seed=seed, device=device,
    )  # fmt: skip
    metrics = evaluate_decoder(
        val_set=val_set, decoder_weights=weights, model_name=model_name,
        class_id=class_id, device=device,
    )  # fmt: skip
    decoder_onnx = export_onnx(decoder_weights=weights, val_set=val_set, model_name=model_name)
    promote_if_better(
        metrics=metrics, decoder_onnx=decoder_onnx, model_name=model_name,
        class_id=class_id, min_dice_gain=min_dice_gain,
    )  # fmt: skip
