"""Train a classifier that grades a building's damage from its before and after crops, and promote it if it beats what we have.

sample_buildings -> train_classifier -> evaluate_classifier -> promote_classifier_if_better
"""

from typing import List, Optional

from zenml import Model, pipeline

from sam_plat.damage import BASE
from sam_plat.steps.damage import evaluate_classifier, promote_classifier_if_better, sample_buildings, train_classifier


# The run config overrides the model name: use one per imagery source.
@pipeline(model=Model(name="building-damage"))
def damage_pipeline(
    dataset_name: str,
    val_split: str,
    model_name: str = BASE,
    max_per_class: int = 3000,
    max_val_per_class: Optional[int] = None,
    epochs: int = 8,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    jitter: float = 0.0,
    crop_size: int = 64,
    context: float = 1.6,
    seed: int = 0,
    min_macro_f1: float = 0.3,
    device: str = "auto",
    focus: str = "all",
    kinds: Optional[List[str]] = None,
    precut: bool = False,
    exclude: Optional[List[str]] = None,
    varied: bool = False,
    undamaged_bias: float = 0.0,
) -> None:
    train, val = sample_buildings(
        dataset_name=dataset_name, val_split=val_split, max_per_class=max_per_class,
        max_val_per_class=max_val_per_class, crop_size=crop_size, context=context, seed=seed,
        focus=focus, kinds=kinds, precut=precut, exclude=exclude,
    )  # fmt: skip
    weights = train_classifier(
        train_buildings=train, val_buildings=val, model_name=model_name, epochs=epochs,
        batch_size=batch_size, learning_rate=learning_rate, jitter=jitter, crop_size=crop_size, context=context, seed=seed, device=device, focus=focus,
        varied=varied, undamaged_bias=undamaged_bias,
    )  # fmt: skip
    metrics = evaluate_classifier(val_buildings=val, classifier_weights=weights, model_name=model_name, device=device)
    promote_classifier_if_better(metrics=metrics, classifier_weights=weights, model_name=model_name, min_macro_f1=min_macro_f1)
