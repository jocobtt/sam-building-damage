"""Retrain the damage classifier on the original data plus the comparisons people reviewed in the app.

    sample_buildings + load_feedback_buildings -> combine_buildings -> train_classifier
    -> evaluate (fixed benchmark) + evaluate (reviewed buildings) -> promote_retrained_classifier_if_better

The candidate replaces the production classifier (same registry name, so the app serves it on its
next start) only if it doesn't lose ground on a held-out split that training never touches, and
does better on the reviewed comparisons' own held-out buildings. It must use the same crop settings
as production. See the README, "Feedback".
"""

from typing import Optional

from zenml import Model, pipeline

from sam_plat.damage import BASE
from sam_plat.steps.damage import (
    combine_buildings,
    evaluate_classifier,
    load_feedback_buildings,
    promote_retrained_classifier_if_better,
    sample_benchmark_buildings,
    sample_buildings,
    train_classifier,
)
from sam_plat.steps.feedback import fingerprint_feedback


# The run config sets the model name: it must be the production classifier this one may replace.
@pipeline(model=Model(name="building-damage"))
def damage_feedback_pipeline(
    dataset_name: str,
    val_split: str,
    test_split: str,
    feedback_dir: str = ".local/datasets/feedback-damage",
    model_name: str = BASE,
    max_per_class: int = 3000,
    max_val_per_class: Optional[int] = None,
    feedback_repeat: int = 2,
    epochs: int = 8,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    jitter: float = 0.0,
    crop_size: int = 64,
    context: float = 1.6,
    seed: int = 0,
    min_macro_f1: float = 0.3,
    tolerance: float = 0.01,
    min_feedback_buildings: int = 200,
    min_feedback_errors: int = 10,
    device: str = "auto",
    precut: bool = False,
    varied: bool = False,
    undamaged_bias: float = 0.0,
    test_dataset_name: Optional[str] = None,
) -> None:
    """`test_dataset_name` holds `test_split` when that is not in `dataset_name` (a folder of ready-cut buildings has no test split)."""
    train, val = sample_buildings(
        dataset_name=dataset_name, val_split=val_split, max_per_class=max_per_class,
        max_val_per_class=max_val_per_class, crop_size=crop_size, context=context, seed=seed, precut=precut,
    )  # fmt: skip
    benchmark_buildings = sample_benchmark_buildings(dataset_name=test_dataset_name or dataset_name, split=test_split, crop_size=crop_size, context=context, seed=seed)
    fingerprint = fingerprint_feedback(feedback_dir=feedback_dir)
    feedback_train, feedback_val = load_feedback_buildings(
        feedback_dir=feedback_dir, fingerprint=fingerprint, crop_size=crop_size, context=context, seed=seed
    )  # fmt: skip
    combined = combine_buildings(base=train, extra=feedback_train, repeat=feedback_repeat)
    weights = train_classifier(
        train_buildings=combined, val_buildings=val, model_name=model_name, epochs=epochs,
        batch_size=batch_size, learning_rate=learning_rate, jitter=jitter, crop_size=crop_size, context=context, seed=seed, device=device,
        varied=varied, undamaged_bias=undamaged_bias,
    )  # fmt: skip
    benchmark = evaluate_classifier(val_buildings=benchmark_buildings, classifier_weights=weights, model_name=model_name, device=device)
    reviewed = evaluate_classifier(
        val_buildings=feedback_val, classifier_weights=weights, model_name=model_name, device=device, prefix="feedback_"
    )  # fmt: skip
    promote_retrained_classifier_if_better(
        benchmark=benchmark, feedback=reviewed, classifier_weights=weights, model_name=model_name,
        min_macro_f1=min_macro_f1, tolerance=tolerance, min_feedback_buildings=min_feedback_buildings,
        min_feedback_errors=min_feedback_errors,
    )  # fmt: skip
