"""Steps of the detector pipeline: sample tiles, train, score, promote."""

from typing import Annotated, Dict, Tuple

from zenml import get_step_context, log_metadata, step
from zenml.config import CachePolicy
from zenml.enums import ModelStages

from sam_plat import detection
from sam_plat.steps.evaluate import production_weights

# ZenML's cache only sees the step's own source, so name the helpers it depends on.
CODE = ["sam_plat.detection", "sam_plat.data.prompts"]


@step(cache_policy=CachePolicy(source_dependencies=CODE))
def sample_tiles(
    dataset_name: str,
    class_id: int,
    image_column: str,
    label_column: str,
    n_train: int,
    n_val: int,
    val_split: str,
    min_region_fraction: float,
    seed: int,
) -> Tuple[Annotated[bytes, "train_tiles"], Annotated[bytes, "val_tiles"]]:
    """`n_train` and `n_val` random tiles that contain the class, from the train and val splits."""
    if n_train < 1 or n_val < 1:
        raise ValueError("n_train and n_val must both be at least 1")
    kwargs = dict(
        class_id=class_id, image_column=image_column, label_column=label_column,
        min_region_fraction=min_region_fraction, seed=seed,
    )  # fmt: skip
    train = detection.load_tiles(dataset_name, "train", n_train, **kwargs)
    val = detection.load_tiles(dataset_name, val_split, n_val, **kwargs)
    if len(train) < n_train or len(val) < n_val:
        raise ValueError(
            f"{dataset_name} only yielded {len(train)}/{n_train} train and {len(val)}/{n_val} val "
            f"tiles containing class {class_id}"
        )
    log_metadata(
        metadata={
            "train_tiles": len(train), "train_boxes": sum(len(b) for _, b in train),
            "val_tiles": len(val), "val_boxes": sum(len(b) for _, b in val),
        }  # fmt: skip
    )
    return detection.tiles_to_bytes(train), detection.tiles_to_bytes(val)


@step(experiment_tracker=True, cache_policy=CachePolicy(source_dependencies=CODE))
def train_detector(
    train_tiles: bytes,
    val_tiles: bytes,
    model_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    eval_every: int,
    seed: int,
    device: str,
    parts: int = 1,
) -> Annotated[bytes, "detector_weights"]:
    import mlflow

    from sam_plat import modeling

    device = modeling.pick_device(device)
    model = detection.load_base(model_name).to(device)
    mlflow.log_params(
        {"model_name": model_name, "epochs": epochs, "batch_size": batch_size,
         "learning_rate": learning_rate, "seed": seed, "device": device}  # fmt: skip
    )

    def on_epoch(epoch: int, loss: float, scores) -> None:
        mlflow.log_metric("train_loss", loss, step=epoch)
        line = f"epoch {epoch + 1}/{epochs}  loss {loss:.3f}"
        if scores:
            mlflow.log_metric("val_f1", scores["f1"], step=epoch)
            line += f"  val F1 {scores['f1']:.3f} at confidence {scores['threshold']}"
        print(line)

    best_state, best = detection.train_detector(
        model, detection.StoredTiles(train_tiles), detection.tiles_from_bytes(val_tiles),
        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed,
        eval_every=eval_every, parts=parts, on_epoch=on_epoch,
    )  # fmt: skip
    log_metadata(metadata={"best_val_f1": best["f1"]})
    return detection.weights_to_bytes(model, best_state)


# Never cached: what is in production can change without any input changing.
@step(experiment_tracker=True, enable_cache=False)
def evaluate_detector(
    val_tiles: bytes,
    detector_weights: bytes,
    model_name: str,
    class_id: int,
    device: str,
    prefix: str = "",
) -> Annotated[Dict[str, float], "metrics"]:
    """Precision, recall and F1 (IoU 0.5) at each model's best confidence threshold. `prefix` names the metrics."""
    import mlflow

    from sam_plat import modeling

    device = modeling.pick_device(device)
    tiles = detection.tiles_from_bytes(val_tiles)
    candidates = {"candidate": detector_weights}
    production = production_weights(get_step_context().model.name, model_name, class_id, "detector_weights")
    if production is not None:
        candidates["production"] = production

    metrics: Dict[str, float] = {}
    for label, weights in candidates.items():
        scores = detection.detection_scores(detection.load_detector(weights).to(device), tiles)
        metrics.update({f"{prefix}{label}_{key}": value for key, value in scores.items()})
    metrics[f"{prefix}tiles"] = float(len(tiles))
    mlflow.log_metrics(metrics)
    print("  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics


def is_better(metrics: Dict[str, float], min_f1: float) -> bool:
    """Reaches `min_f1` and, if there is a production detector, beats it."""
    f1 = metrics["candidate_f1"]
    return f1 >= min_f1 and f1 > metrics.get("production_f1", float("-inf"))


# Never cached: promotion is a side effect.
@step(enable_cache=False)
def promote_detector_if_better(
    metrics: Dict[str, float],
    detector_weights: bytes,
    model_name: str,
    class_id: int,
    min_f1: float,
) -> Annotated[bool, "promoted"]:
    """`detector_weights` is an input so the run is tied to the version being promoted."""
    promoted = is_better(metrics, min_f1)
    if promoted:
        get_step_context().model.set_stage(ModelStages.PRODUCTION, force=True)
    # `confidence_threshold` is what serving should use: the one that scored best.
    log_metadata(
        metadata={
            **metrics, "base_model": model_name, "class_id": class_id, "promoted": promoted,
            "confidence_threshold": metrics["candidate_threshold"],
        },  # fmt: skip
        infer_model=True,
    )
    print("promoted to production" if promoted else "not promoted")
    return promoted


# ---- retraining from the corrections made in the app ---------------------------------------
# See sam_plat/pipelines/detector_feedback.py and the README ("Feedback").


@step(cache_policy=CachePolicy(source_dependencies=CODE))
def load_feedback_tiles(
    feedback_dir: str,
    fingerprint: str,
    class_id: int,
    image_column: str,
    label_column: str,
    min_region_fraction: float,
    seed: int,
) -> Tuple[Annotated[bytes, "feedback_train_tiles"], Annotated[bytes, "feedback_val_tiles"]]:
    """Every tile with a building from an `export_feedback.py` folder. `fingerprint` is only there to invalidate the cache."""
    kwargs = dict(
        class_id=class_id, image_column=image_column, label_column=label_column,
        min_region_fraction=min_region_fraction, seed=seed,
    )  # fmt: skip
    everything = 10**9
    train = detection.load_tiles(feedback_dir, "train", everything, **kwargs)
    val = detection.load_tiles(feedback_dir, "validation", everything, **kwargs)
    if not train or not val:
        raise ValueError(
            f"{feedback_dir} has {len(train)} train and {len(val)} validation tiles with a building. "
            "Review more images in the app, then run experiments/export_feedback.py again."
        )
    log_metadata(metadata={"feedback_train_tiles": len(train), "feedback_val_tiles": len(val), "feedback_fingerprint": fingerprint})
    return detection.tiles_to_bytes(train), detection.tiles_to_bytes(val)


@step(cache_policy=CachePolicy(source_dependencies=CODE))
def combine_tiles(base: bytes, extra: bytes, repeat: int) -> Annotated[bytes, "combined_tiles"]:
    """The base tiles followed by the extra ones, `repeat` times over (the reviewed tiles are few, so they can count for more)."""
    if repeat < 1:
        raise ValueError("feedback_repeat must be at least 1")
    tiles = detection.tiles_from_bytes(base) + detection.tiles_from_bytes(extra) * repeat
    log_metadata(metadata={"train_tiles_total": len(tiles), "feedback_repeat": repeat})
    return detection.tiles_to_bytes(tiles)


@step(cache_policy=CachePolicy(source_dependencies=CODE))
def sample_benchmark(
    dataset_name: str,
    split: str,
    n: int,
    class_id: int,
    image_column: str,
    label_column: str,
    min_region_fraction: float,
    seed: int,
) -> Annotated[bytes, "benchmark_tiles"]:
    """`n` tiles with a building from a split that training never touches: the fixed yardstick for promotion."""
    tiles = detection.load_tiles(
        dataset_name, split, n, class_id=class_id, image_column=image_column, label_column=label_column,
        min_region_fraction=min_region_fraction, seed=seed,
    )  # fmt: skip
    if len(tiles) < n:
        raise ValueError(f"{dataset_name} '{split}' only yielded {len(tiles)}/{n} tiles containing class {class_id}")
    log_metadata(metadata={"benchmark_tiles": len(tiles), "benchmark_boxes": sum(len(b) for _, b in tiles)})
    return detection.tiles_to_bytes(tiles)


def retrain_verdict(
    benchmark: Dict[str, float],
    feedback: Dict[str, float],
    feedback_tiles: int,
    *,
    min_f1: float,
    tolerance: float,
    min_feedback_tiles: int,
) -> Tuple[bool, str]:
    """Whether to promote, and why. Three things must hold, and the reason names the first that doesn't.

    1. it reaches `min_f1` on the fixed benchmark;
    2. against production, it is no worse than `tolerance` on the benchmark (it must not trade
       the original task for the new one);
    3. against production, it is better on the reviewed images' held-out tiles, and there are at
       least `min_feedback_tiles` of them (a handful of tiles can't tell better from lucky).
    With no production detector, only the first applies.
    """
    f1 = benchmark["candidate_f1"]
    if f1 < min_f1:
        return False, f"benchmark F1 {f1:.3f} is below the floor {min_f1}"
    if "production_f1" not in benchmark:
        return True, "no production detector to beat; it clears the floor"
    if f1 < benchmark["production_f1"] - tolerance:
        return False, f"benchmark F1 fell from {benchmark['production_f1']:.3f} to {f1:.3f} (more than {tolerance} allowed)"
    if feedback_tiles < min_feedback_tiles:
        return False, f"only {feedback_tiles} reviewed validation tiles; at least {min_feedback_tiles} are needed to judge a gain"
    candidate, production = feedback["feedback_candidate_f1"], feedback["feedback_production_f1"]
    if candidate <= production:
        return False, f"no gain on the reviewed images: {candidate:.3f} against production's {production:.3f}"
    return True, f"benchmark F1 {f1:.3f} (production {benchmark['production_f1']:.3f}); reviewed images {candidate:.3f} against {production:.3f}"


# Never cached: promotion is a side effect.
@step(enable_cache=False)
def promote_retrained_if_better(
    benchmark: Dict[str, float],
    feedback: Dict[str, float],
    detector_weights: bytes,
    model_name: str,
    class_id: int,
    min_f1: float,
    tolerance: float,
    min_feedback_tiles: int,
) -> Annotated[bool, "promoted"]:
    """`detector_weights` is an input so the run is tied to the version being promoted."""
    promoted, reason = retrain_verdict(
        benchmark, feedback, int(feedback["feedback_tiles"]), min_f1=min_f1, tolerance=tolerance, min_feedback_tiles=min_feedback_tiles
    )
    if promoted:
        get_step_context().model.set_stage(ModelStages.PRODUCTION, force=True)
    # Unprefixed keys are the benchmark's, as in the detector pipeline: the app shows `candidate_f1` and uses `confidence_threshold`.
    log_metadata(
        metadata={
            **benchmark, **feedback, "base_model": model_name, "class_id": class_id, "promoted": promoted, "promotion_reason": reason,
            "confidence_threshold": benchmark["candidate_threshold"], "retrained_on_feedback": True,
        },  # fmt: skip
        infer_model=True,
    )
    print(("promoted to production: " if promoted else "not promoted: ") + reason)
    return promoted

