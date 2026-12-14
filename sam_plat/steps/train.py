"""Fine-tune the mask decoder on the encoded training images."""

from typing import Annotated

from zenml import log_metadata, step
from zenml.config import CachePolicy

from sam_plat import modeling
from sam_plat.data import encoded


CODE = ["sam_plat.modeling", "sam_plat.data.encoded", "sam_plat.data.prompts"]


@step(experiment_tracker=True, cache_policy=CachePolicy(source_dependencies=CODE))
def train_decoder(
    train_set: bytes,
    model_name: str,
    epochs: int,
    learning_rate: float,
    box_jitter: float,
    seed: int,
    device: str,
) -> Annotated[bytes, "decoder_weights"]:
    import mlflow

    device = modeling.pick_device(device)
    model = modeling.load_sam(model_name).to(device)
    mlflow.log_params(
        {"model_name": model_name, "epochs": epochs, "learning_rate": learning_rate,
         "box_jitter": box_jitter, "seed": seed, "device": device}  # fmt: skip
    )

    def on_epoch(epoch: int, loss: float) -> None:
        mlflow.log_metric("train_loss", loss, step=epoch)
        print(f"epoch {epoch + 1}/{epochs}  loss {loss:.4f}")

    history = modeling.train_decoder(
        model, encoded.from_bytes(train_set),
        epochs=epochs, learning_rate=learning_rate, box_jitter=box_jitter,
        seed=seed, on_epoch=on_epoch,
    )  # fmt: skip
    log_metadata(metadata={"first_loss": history[0], "last_loss": history[-1]})
    return modeling.decoder_to_bytes(model)
