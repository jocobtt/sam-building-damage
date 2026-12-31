"""Steps of the damage pipeline: sample buildings, train, score, promote."""

from typing import Annotated, Dict, List, Optional, Tuple

import numpy as np
from zenml import get_step_context, log_metadata, step
from zenml.config import CachePolicy
from zenml.enums import ModelStages

from sam_plat import damage
from sam_plat.steps.evaluate import production_weights

# ZenML's cache only sees the step's own source, so name the helpers it depends on.
CODE = ["sam_plat.damage", "sam_plat.segment"]


def same_crop(candidate: damage.DamageNet, production: damage.DamageNet) -> None:
    """Both classifiers are scored on the same pre-cut crops, so they must read the same window.

    A production classifier trained at another crop size or context would be scored on pictures it
    never saw the like of, which understates it and lets a worse candidate through.
    """
    if candidate.crop != production.crop:
        raise ValueError(
            f"the production classifier reads crops {production.crop} but this run cuts {candidate.crop}, so scoring "
            "production on these crops would be unfair. Use the same crop_size and context as production, or a separate model name."
        )


def counts(levels: np.ndarray) -> Dict[str, int]:
    return {name: int((levels == k).sum()) for k, name in enumerate(damage.LEVELS)}


@step(cache_policy=CachePolicy(source_dependencies=CODE))
def sample_buildings(
    dataset_name: str,
    val_split: str,
    max_per_class: int,
    max_val_per_class: Optional[int],
    crop_size: int,
    context: float,
    seed: int,
    focus: str = "all",
    kinds: Optional[List[str]] = None,
    precut: bool = False,
    exclude: Optional[List[str]] = None,
) -> Tuple[Annotated[bytes, "train_buildings"], Annotated[bytes, "val_buildings"]]:
    """Before/after crops of buildings from the train and validation pairs, at most `max_per_class` of each level for training.

    `kinds` keeps only some kinds of disaster (see damage.KIND), and `focus="building"` greys out everything but each footprint.
    `precut` reads a folder of crops from experiments/prepare_xbd_buildings.py instead of pairs; `exclude` then leaves disasters out of training.
    """
    crop = damage.Crop(size=crop_size, context=context, focus=focus)
    if precut:
        train = damage.precut_buildings(dataset_name, "train", max_per_class, seed, crop, exclude or ())
        val = damage.precut_buildings(dataset_name, val_split, max_val_per_class, seed, crop)
    else:
        train = damage.sample_buildings(dataset_name, "train", max_per_class, seed, crop=crop, kinds=kinds)
        val = damage.sample_buildings(dataset_name, val_split, max_val_per_class, seed, crop=crop, kinds=kinds)
    missing = [name for name, n in counts(train[1]).items() if n < 2]
    if missing:
        raise ValueError(f"{dataset_name} has almost no training buildings with damage level(s) {missing}")
    log_metadata(metadata={"train_buildings": counts(train[1]), "val_buildings": counts(val[1])})
    return damage.data_to_bytes(*train), damage.data_to_bytes(*val)


@step(experiment_tracker=True, cache_policy=CachePolicy(source_dependencies=CODE))
def train_classifier(
    train_buildings: bytes,
    val_buildings: bytes,
    model_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    jitter: float,
    crop_size: int,
    context: float,
    seed: int,
    device: str,
    focus: str = "all",
    varied: bool = False,
    undamaged_bias: float = 0.0,
) -> Annotated[bytes, "classifier_weights"]:
    import mlflow

    from sam_plat import modeling

    device = modeling.pick_device(device)
    train = damage.data_from_bytes(train_buildings)
    classes = max(len(damage.LEVELS), int(train[1].max()) + 1)  # one more if the data shows things that are no building
    model = damage.load_base(model_name, damage.Crop(size=crop_size, context=context, focus=focus), classes, undamaged_bias).to(device)
    mlflow.log_params(
        {"model_name": model_name, "epochs": epochs, "batch_size": batch_size,
         "learning_rate": learning_rate, "jitter": jitter, "crop_size": crop_size, "context": context, "seed": seed, "device": device,
         "varied": varied, "undamaged_bias": undamaged_bias, "classes": classes}  # fmt: skip
    )

    def on_epoch(epoch: int, loss: float, result: Dict[str, float]) -> None:
        mlflow.log_metrics({"train_loss": loss, "val_macro_f1": result["macro_f1"], "val_accuracy": result["accuracy"]}, step=epoch)
        print(f"epoch {epoch + 1}/{epochs}  loss {loss:.3f}  val macro-F1 {result['macro_f1']:.3f}  accuracy {result['accuracy']:.3f}")

    best_state, best = damage.train_classifier(
        model, train, damage.data_from_bytes(val_buildings),
        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed, jitter=jitter, varied=varied, on_epoch=on_epoch,
    )  # fmt: skip
    log_metadata(metadata={"best_val_macro_f1": best["macro_f1"]})
    return damage.weights_to_bytes(model, best_state)


# Never cached: what is in production can change without any input changing.
@step(experiment_tracker=True, enable_cache=False)
def evaluate_classifier(
    val_buildings: bytes,
    classifier_weights: bytes,
    model_name: str,
    device: str,
    prefix: str = "",
) -> Annotated[Dict[str, float], "metrics"]:
    """Accuracy, macro-F1 and per-level recall of the new classifier and the production one, on the given buildings. `prefix` names the metrics."""
    import mlflow

    from sam_plat import modeling

    device = modeling.pick_device(device)
    crops, levels = damage.data_from_bytes(val_buildings)
    candidates = {"candidate": classifier_weights}
    production = production_weights(get_step_context().model.name, model_name, None, "classifier_weights")
    if production is not None:
        candidates["production"] = production

    metrics: Dict[str, float] = {}
    loaded = {label: damage.load_classifier(weights) for label, weights in candidates.items()}
    if "production" in loaded:
        same_crop(loaded["candidate"], loaded["production"])
    for label, model in loaded.items():
        proba = damage.predict_proba(model.to(device), crops)
        metrics.update({f"{prefix}{label}_{key}": value for key, value in damage.scores(proba, levels).items()})
    metrics[f"{prefix}buildings"] = float(len(levels))
    mlflow.log_metrics(metrics)
    print("  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics


def is_better(metrics: Dict[str, float], min_macro_f1: float) -> bool:
    """Reaches `min_macro_f1` and, if there is a production classifier, beats it."""
    score = metrics["candidate_macro_f1"]
    return score >= min_macro_f1 and score > metrics.get("production_macro_f1", float("-inf"))


# Never cached: promotion is a side effect.
@step(enable_cache=False)
def promote_classifier_if_better(
    metrics: Dict[str, float],
    classifier_weights: bytes,
    model_name: str,
    min_macro_f1: float,
) -> Annotated[bool, "promoted"]:
    """`classifier_weights` is an input so the run is tied to the version being promoted."""
    promoted = is_better(metrics, min_macro_f1)
    if promoted:
        get_step_context().model.set_stage(ModelStages.PRODUCTION, force=True)
    log_metadata(metadata={**metrics, "base_model": model_name, "promoted": promoted}, infer_model=True)
    print("promoted to production" if promoted else "not promoted")
    return promoted


# ---- retraining from the grades corrected in the app ----------------------------------------
# See sam_plat/pipelines/damage_feedback.py and the README ("Feedback").


@step(cache_policy=CachePolicy(source_dependencies=CODE))
def load_feedback_buildings(
    feedback_dir: str, fingerprint: str, crop_size: int, context: float, seed: int
) -> Tuple[Annotated[bytes, "feedback_train_buildings"], Annotated[bytes, "feedback_val_buildings"]]:
    """Every labelled building in an `export_feedback.py --kind damage` folder, cut at the run's crop. `fingerprint` only invalidates the cache."""
    crop = damage.Crop(size=crop_size, context=context)
    sides = {}
    for split in ("train", "validation"):
        try:
            sides[split] = damage.sample_buildings(feedback_dir, split, None, seed, crop=crop)
        except (FileNotFoundError, ValueError) as error:  # no parquet for the split, or no buildings in it to stack
            raise ValueError(
                f"{feedback_dir} has no usable '{split}' buildings ({error}). Review more comparisons in the app, "
                "then run `experiments/export_feedback.py --kind damage` again."
            ) from error
    log_metadata(
        metadata={
            "feedback_train_buildings": counts(sides["train"][1]), "feedback_val_buildings": counts(sides["validation"][1]),
            "feedback_fingerprint": fingerprint,
        }  # fmt: skip
    )
    return damage.data_to_bytes(*sides["train"]), damage.data_to_bytes(*sides["validation"])


@step(cache_policy=CachePolicy(source_dependencies=CODE))
def combine_buildings(base: bytes, extra: bytes, repeat: int) -> Annotated[bytes, "combined_buildings"]:
    """The base buildings followed by the extra ones, `repeat` times over."""
    if repeat < 1:
        raise ValueError("feedback_repeat must be at least 1")
    (crops, levels), (more_crops, more_levels) = damage.data_from_bytes(base), damage.data_from_bytes(extra)
    log_metadata(metadata={"train_buildings_total": int(len(levels) + repeat * len(more_levels)), "feedback_repeat": repeat})
    return damage.data_to_bytes(
        np.concatenate([crops] + [more_crops] * repeat), np.concatenate([levels] + [more_levels] * repeat)
    )  # fmt: skip


@step(cache_policy=CachePolicy(source_dependencies=CODE))
def sample_benchmark_buildings(
    dataset_name: str, split: str, crop_size: int, context: float, seed: int
) -> Annotated[bytes, "benchmark_buildings"]:
    """Every labelled building in a split that training never touches: the fixed yardstick for promotion."""
    crops, levels = damage.sample_buildings(dataset_name, split, None, seed, crop=damage.Crop(size=crop_size, context=context))
    log_metadata(metadata={"benchmark_buildings": counts(levels)})
    return damage.data_to_bytes(crops, levels)


def retrain_verdict(
    benchmark: Dict[str, float],
    feedback: Dict[str, float],
    *,
    min_macro_f1: float,
    tolerance: float,
    min_feedback_buildings: int,
    min_feedback_errors: int,
) -> Tuple[bool, str]:
    """Whether to promote, and why. Each must hold, and the reason names the first that doesn't.

    1. it reaches `min_macro_f1` on the fixed benchmark;
    2. against production, it loses no more than `tolerance` there;
    3. on the reviewed comparisons' held-out buildings there are enough buildings, and enough of
       them where reviewers disagreed with production, for a gain to mean anything; and it beats
       production's macro-F1 on them.
    With no production classifier, only the first applies.
    """
    score = benchmark["candidate_macro_f1"]
    if score < min_macro_f1:
        return False, f"benchmark macro-F1 {score:.3f} is below the floor {min_macro_f1}"
    if "production_macro_f1" not in benchmark:
        return True, "no production classifier to beat; it clears the floor"
    if score < benchmark["production_macro_f1"] - tolerance:
        return False, f"benchmark macro-F1 fell from {benchmark['production_macro_f1']:.3f} to {score:.3f} (more than {tolerance} allowed)"
    n = int(feedback["feedback_buildings"])
    if n < min_feedback_buildings:
        return False, f"only {n} reviewed validation buildings; at least {min_feedback_buildings} are needed to judge a gain"
    errors = round((1 - feedback["feedback_production_accuracy"]) * n)
    if errors < min_feedback_errors:
        return False, f"production disagrees with the reviewers on only {errors} of {n} validation buildings; at least {min_feedback_errors} are needed for a gain to show"
    candidate, production = feedback["feedback_candidate_macro_f1"], feedback["feedback_production_macro_f1"]
    if candidate <= production:
        return False, f"no gain on the reviewed buildings: macro-F1 {candidate:.3f} against production's {production:.3f}"
    return True, f"benchmark macro-F1 {score:.3f} (production {benchmark['production_macro_f1']:.3f}); reviewed buildings {candidate:.3f} against {production:.3f}"


# Never cached: promotion is a side effect.
@step(enable_cache=False)
def promote_retrained_classifier_if_better(
    benchmark: Dict[str, float],
    feedback: Dict[str, float],
    classifier_weights: bytes,
    model_name: str,
    min_macro_f1: float,
    tolerance: float,
    min_feedback_buildings: int,
    min_feedback_errors: int,
) -> Annotated[bool, "promoted"]:
    """`classifier_weights` is an input so the run is tied to the version being promoted."""
    promoted, reason = retrain_verdict(
        benchmark, feedback, min_macro_f1=min_macro_f1, tolerance=tolerance,
        min_feedback_buildings=min_feedback_buildings, min_feedback_errors=min_feedback_errors,
    )  # fmt: skip
    if promoted:
        get_step_context().model.set_stage(ModelStages.PRODUCTION, force=True)
    # Unprefixed keys are the benchmark's, as in the damage pipeline.
    log_metadata(
        metadata={**benchmark, **feedback, "base_model": model_name, "promoted": promoted, "promotion_reason": reason, "retrained_on_feedback": True},
        infer_model=True,
    )  # fmt: skip
    print(("promoted to production: " if promoted else "not promoted: ") + reason)
    return promoted

