"""Train a building detector that supplies SAM's boxes, and promote it if it beats what we have.

sample_tiles -> train_detector -> evaluate_detector -> promote_detector_if_better
"""

from zenml import Model, pipeline

from sam_plat.detection import DETECTOR_BASE
from sam_plat.steps.detector import evaluate_detector, promote_detector_if_better, sample_tiles, train_detector


# The run config overrides the model name: use one per class and dataset.
@pipeline(model=Model(name="building-detector"))
def detector_pipeline(
    dataset_name: str,
    class_id: int,
    val_split: str,
    model_name: str = DETECTOR_BASE,
    image_column: str = "image",
    label_column: str = "mask",
    n_train: int = 600,
    n_val: int = 150,
    min_region_fraction: float = 0.002,
    epochs: int = 12,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    eval_every: int = 3,
    seed: int = 0,
    min_f1: float = 0.5,
    device: str = "auto",
    parts: int = 1,
) -> None:
    train_tiles, val_tiles = sample_tiles(
        dataset_name=dataset_name, class_id=class_id, image_column=image_column,
        label_column=label_column, n_train=n_train, n_val=n_val, val_split=val_split,
        min_region_fraction=min_region_fraction, seed=seed,
    )  # fmt: skip
    weights = train_detector(
        train_tiles=train_tiles, val_tiles=val_tiles, model_name=model_name, epochs=epochs,
        batch_size=batch_size, learning_rate=learning_rate, eval_every=eval_every,
        seed=seed, device=device, parts=parts,
    )  # fmt: skip
    metrics = evaluate_detector(
        val_tiles=val_tiles, detector_weights=weights, model_name=model_name,
        class_id=class_id, device=device,
    )  # fmt: skip
    promote_detector_if_better(
        metrics=metrics, detector_weights=weights, model_name=model_name,
        class_id=class_id, min_f1=min_f1,
    )  # fmt: skip
