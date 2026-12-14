"""Try training settings on the already-encoded images of the last `train` run.

    uv run python experiments/sweep.py --trial lr=1e-4 --trial lr=5e-4,jitter=0 --epochs 15

Nothing is re-encoded or registered. Every epoch is scored on the validation images and
logged to the local MLflow database (`make mlflow-ui`, experiment "sweep"). The gap to
base SAM (and to the first trial) comes with a 95% interval from resampling whole images; a
range that includes zero is noise. The pipeline keeps the last epoch, so compare "final";
"best" is picked using the validation images and flatters itself. Keep the dataset's test split out of this: check it once, at the end.
"""

import argparse
import time
from typing import Dict, List, Tuple

import numpy as np

from sam_plat import modeling
from sam_plat.data import from_bytes
from sam_plat.platform import LOCAL_DIR

DEFAULTS = {"lr": 1e-5, "jitter": 10.0, "seed": 0}


def encoded_sets() -> Tuple[list, list]:
    from zenml.client import Client

    outputs = Client().get_pipeline("train_pipeline").last_run.steps["encode_dataset"].outputs
    return tuple(from_bytes(outputs[name][0].load()) for name in ("train_set", "val_set"))


def mean_dice(scores: List[Dict[str, np.ndarray]]) -> float:
    return float(np.concatenate([s["dice"] for s in scores]).mean())


def gain_interval(base: list, other: list, samples: int = 2000) -> Tuple[float, float]:
    """95% bootstrap interval of the Dice gain, resampling images (regions within one correlate)."""
    gains = np.array([(o["dice"] - b["dice"]).sum() for b, o in zip(base, other)])
    counts = np.array([len(b["dice"]) for b in base])
    picks = np.random.default_rng(0).integers(0, len(base), (samples, len(base)))
    means = gains[picks].sum(1) / counts[picks].sum(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def parse_trial(text: str) -> Dict[str, float]:
    settings = dict(DEFAULTS)
    for part in text.split(","):
        key, _, value = part.partition("=")
        if key not in DEFAULTS:
            raise argparse.ArgumentTypeError(f"unknown setting '{key}', use {sorted(DEFAULTS)}")
        settings[key] = type(DEFAULTS[key])(value)
    return settings


def main() -> None:
    import mlflow

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=parse_trial, action="append", required=True, help="e.g. lr=1e-4,jitter=0")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--model", default="facebook/sam-vit-base")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    LOCAL_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{LOCAL_DIR / 'mlflow.db'}")
    mlflow.set_experiment("sweep")
    device = modeling.pick_device(args.device)
    train, val = encoded_sets()
    base = modeling.region_scores(modeling.load_sam(args.model).to(device), val)
    print(f"{len(train)} train / {len(val)} val images, base SAM dice {mean_dice(base):.4f}", flush=True)

    reference = None
    for trial in args.trial:
        name = ",".join(f"{k}={v:g}" for k, v in trial.items())
        model = modeling.load_sam(args.model).to(device)
        best, last = (0.0, 0), base
        with mlflow.start_run(run_name=name):
            mlflow.log_params({**trial, "epochs": args.epochs, "train_images": len(train)})
            started = time.time()

            def on_epoch(epoch: int, loss: float) -> None:
                nonlocal best, last
                last = scores = modeling.region_scores(model, val)
                dice = mean_dice(scores)
                mlflow.log_metrics({"train_loss": loss, "val_dice": dice}, step=epoch)
                if dice > best[0]:
                    best = (dice, epoch + 1)
                print(f"{name}  epoch {epoch + 1:>2}  loss {loss:.4f}  val dice {dice:.4f}", flush=True)

            modeling.train_decoder(
                model, train, epochs=args.epochs, learning_rate=trial["lr"],
                box_jitter=trial["jitter"], seed=trial["seed"], on_epoch=on_epoch,
            )  # fmt: skip
            final = mean_dice(last)
            mlflow.log_metrics({"best_val_dice": best[0], "best_epoch": best[1], "final_val_dice": final})

            def versus(other: list) -> str:
                low, high = gain_interval(other, last)
                return f"{final - mean_dice(other):+.4f} (95% {low:+.4f} to {high:+.4f})"

            line = f"RESULT {name}: final {final:.4f}, best {best[0]:.4f} at epoch {best[1]}, vs base {versus(base)}"
            if reference is not None:
                line += f", vs first trial {versus(reference)}"
            reference = last if reference is None else reference
            print(f"{line}, {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
