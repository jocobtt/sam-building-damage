"""Retrain the building detector on the original data plus the images people reviewed in the app.

    sample_tiles + load_feedback_tiles -> combine_tiles -> train_detector
    -> evaluate (fixed benchmark) + evaluate (reviewed images) -> promote_retrained_if_better

The candidate replaces the production detector (same registry name, so the app picks it up on its
next start) only if it doesn't lose ground on a held-out split that training never touches, and
does better on the reviewed images' own held-out tiles. See the README, "Feedback".
"""

from zenml import Model, pipeline

from sam_plat.detection import DETECTOR_BASE
from sam_plat.steps.detector import (
    combine_tiles,
    evaluate_detector,
    load_feedback_tiles,
    promote_retrained_if_better,
    sample_benchmark,
    sample_tiles,
    train_detector,
)
from sam_plat.steps.feedback import fingerprint_feedback


# The run config sets the model name: it must be the production detector this one may replace.
@pipeline(model=Model(name="building-detector"))
def detector_feedback_pipeline(
    dataset_name: str,
    class_id: int,
    val_split: str,
    test_split: str,
    feedback_dir: str = ".local/datasets/feedback",
    model_name: str = DETECTOR_BASE,
    image_column: str = "image",
    label_column: str = "mask",
    n_train: int = 600,
    n_val: int = 150,
    n_test: int = 150,
    feedback_repeat: int = 2,
    min_region_fraction: float = 0.002,
    epochs: int = 12,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    eval_every: int = 3,
    seed: int = 0,
    min_f1: float = 0.5,
    tolerance: float = 0.01,
    min_feedback_tiles: int = 20,
    device: str = "auto",
) -> None:
    columns = dict(class_id=class_id, image_column=image_column, label_column=label_column, min_region_fraction=min_region_fraction, seed=seed)
    train_tiles, val_tiles = sample_tiles(dataset_name=dataset_name, n_train=n_train, n_val=n_val, val_split=val_split, **columns)
    benchmark_tiles = sample_benchmark(dataset_name=dataset_name, split=test_split, n=n_test, **columns)
    fingerprint = fingerprint_feedback(feedback_dir=feedback_dir)
    feedback_train, feedback_val = load_feedback_tiles(feedback_dir=feedback_dir, fingerprint=fingerprint, **columns)
    combined = combine_tiles(base=train_tiles, extra=feedback_train, repeat=feedback_repeat)
    weights = train_detector(
        train_tiles=combined, val_tiles=val_tiles, model_name=model_name, epochs=epochs,
        batch_size=batch_size, learning_rate=learning_rate, eval_every=eval_every,
        seed=seed, device=device,
    )  # fmt: skip
    benchmark = evaluate_detector(val_tiles=benchmark_tiles, detector_weights=weights, model_name=model_name, class_id=class_id, device=device)
    reviewed = evaluate_detector(
        val_tiles=feedback_val, detector_weights=weights, model_name=model_name, class_id=class_id, device=device, prefix="feedback_"
    )
    promote_retrained_if_better(
        benchmark=benchmark, feedback=reviewed, detector_weights=weights, model_name=model_name, class_id=class_id,
        min_f1=min_f1, tolerance=tolerance, min_feedback_tiles=min_feedback_tiles,
    )  # fmt: skip
