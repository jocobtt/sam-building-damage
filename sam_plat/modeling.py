"""SAM decoder fine-tuning, evaluation and ONNX export (no ZenML imports)."""

import io
import os
import tempfile
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from sam_plat.data import EncodedImage, jitter_boxes


def pretrained(cls: Any, name: str) -> Any:
    """`cls.from_pretrained(name)`, from the local cache when it is there and from the Hub only when it is not.

    A plain `from_pretrained` asks the Hub on every start whether the cached copy is current, which costs a few round trips
    in the pod's cold start and makes a Hub outage a reason the app cannot start, with the weights already on its volume.
    A name that is a pinned repo does not change under us; to take a newer copy, delete it from the cache ($HF_HOME) or
    run once with HF_HUB_OFFLINE unset and a different name.
    """
    try:
        return cls.from_pretrained(name, local_files_only=True)
    except OSError:  # not cached yet (the first start on an empty volume): download it
        return cls.from_pretrained(name)


def pick_device(device: str = "auto") -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        # Asked for by name, so do not quietly fall back to the CPU: on a GPU node that means the image has CPU-only torch,
        # the pod did not get a GPU (no `nvidia.com/gpu` limit, or no device plugin), or the node's driver is older than the
        # CUDA this torch was built for (`nvidia-smi` on the node shows its driver).
        raise RuntimeError(
            f"--device {device} was requested but torch {torch.__version__} (CUDA {torch.version.cuda or 'none'}) sees no GPU. "
            "Check the image was built with a CUDA torch (TORCH_BACKEND), the pod requests nvidia.com/gpu, and the node's NVIDIA driver is new enough."
        )
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_sam(model_name: str, decoder_weights: Optional[bytes] = None) -> Any:
    """SAM with everything frozen except the mask decoder, optionally with new decoder weights."""
    from transformers import SamModel

    model = pretrained(SamModel, model_name)
    model.requires_grad_(False)
    model.mask_decoder.requires_grad_(True)
    if decoder_weights is not None:
        state = torch.load(io.BytesIO(decoder_weights), weights_only=True)
        model.mask_decoder.load_state_dict(state)
    return model.eval()


def decoder_to_bytes(model: Any) -> bytes:
    buffer = io.BytesIO()
    torch.save({k: v.cpu() for k, v in model.mask_decoder.state_dict().items()}, buffer)
    return buffer.getvalue()


def predict_logits(model: Any, embedding: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """(K, 256, 256) mask logits for K box prompts on one encoded image."""
    device = next(model.parameters()).device
    outputs = model(
        image_embeddings=embedding[None].to(device).float(),
        input_boxes=boxes[None].to(device),
        multimask_output=False,
    )
    return outputs.pred_masks[0, :, 0]


def train_decoder(
    model: Any,
    images: List[EncodedImage],
    *,
    epochs: int,
    learning_rate: float,
    box_jitter: float,
    seed: int,
    on_epoch: Optional[Callable[[int, float], None]] = None,
) -> List[float]:
    """Train the mask decoder in place; returns the mean loss of each epoch."""
    from monai.losses import DiceCELoss

    if not images:
        raise ValueError("no training images")
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    loss_fn = DiceCELoss(sigmoid=True, squared_pred=True)
    optimizer = torch.optim.AdamW(model.mask_decoder.parameters(), lr=learning_rate)

    history = []
    for epoch in range(epochs):
        model.mask_decoder.train()  # on_epoch may have evaluated, which switches to eval
        losses = []
        for index in torch.randperm(len(images), generator=generator).tolist():
            image = images[index]
            boxes = jitter_boxes(image.boxes, box_jitter, image.resized_hw, generator)
            height, width = image.valid_hw
            # Crop off the padding: predictions there are discarded at inference.
            logits = predict_logits(model, image.embedding, boxes)[:, :height, :width]
            target = image.masks[:, :height, :width].to(device).float()
            loss = loss_fn(logits[:, None], target[:, None])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        if on_epoch:
            on_epoch(epoch, history[-1])
    model.mask_decoder.eval()
    return history


@torch.no_grad()
def region_scores(model: Any, images: List[EncodedImage]) -> List[Dict[str, np.ndarray]]:
    """IoU and Dice of every region, grouped by image, with tight box prompts.

    Measured on SAM's 256x256 grid (padding excluded), not at full image resolution,
    so very fine boundaries are not reflected.
    """
    model.eval()
    scores = []
    for image in images:
        height, width = image.valid_hw
        predicted = predict_logits(model, image.embedding, image.boxes)[:, :height, :width] > 0
        target = image.masks[:, :height, :width].to(predicted.device)
        overlap = (predicted & target).flatten(1).sum(1).float()
        union = (predicted | target).flatten(1).sum(1).float()
        total = predicted.flatten(1).sum(1).float() + target.flatten(1).sum(1).float()
        scores.append({
            "iou": (overlap / union.clamp(min=1)).cpu().numpy(),
            "dice": (2 * overlap / total.clamp(min=1)).cpu().numpy(),
        })
    return scores


def evaluate(model: Any, images: List[EncodedImage]) -> Dict[str, float]:
    """Mean IoU and Dice over all regions (see `region_scores`)."""
    scores = region_scores(model, images)
    if not scores:
        raise ValueError("no regions to evaluate")
    dice = np.concatenate([s["dice"] for s in scores])
    return {
        "iou": float(np.concatenate([s["iou"] for s in scores]).mean()),
        "dice": float(dice.mean()),
        "regions": len(dice),
    }


class BoxDecoder(torch.nn.Module):
    """The servable half of fine-tuned SAM: (image embedding, boxes) -> mask logits.

    The vision encoder is unchanged from the base model, so it is not part of this.
    """

    def __init__(self, model: Any) -> None:
        super().__init__()
        self.model = model

    def forward(self, image_embeddings: torch.Tensor, input_boxes: torch.Tensor) -> torch.Tensor:
        outputs = self.model(
            image_embeddings=image_embeddings, input_boxes=input_boxes, multimask_output=False
        )
        return outputs.pred_masks.squeeze(2)


def _example_inputs() -> tuple:
    embedding = torch.randn(1, 256, 64, 64, generator=torch.Generator().manual_seed(0))
    boxes = torch.tensor([[[50.0, 300.0, 300.0, 480.0], [600.0, 400.0, 900.0, 530.0]]])
    return embedding, boxes


def export_decoder_onnx(model: Any) -> bytes:
    """Single-file ONNX model; the number of boxes is dynamic (1..64)."""
    wrapper = BoxDecoder(model.cpu()).eval()
    program = torch.onnx.export(
        wrapper,
        _example_inputs(),
        dynamo=True,
        verbose=False,
        input_names=["image_embeddings", "input_boxes"],
        output_names=["pred_masks"],
        dynamic_shapes={
            "image_embeddings": None,
            "input_boxes": {1: torch.export.Dim("num_boxes", min=1, max=64)},
        },
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "decoder.onnx")
        program.save(path, external_data=False)
        with open(path, "rb") as f:
            return f.read()


def check_onnx(model: Any, onnx_model: bytes, images: List[EncodedImage]) -> Dict[str, float]:
    """Compare ONNX Runtime with PyTorch on real encoded images.

    What matters is whether the masks agree, so this reports the fraction of pixels that
    differ after thresholding. Raw logits differ by float rounding that grows with their
    size, which makes a fixed tolerance on random inputs fail for a correct export.
    """
    import onnxruntime

    if not images:
        raise ValueError("no images to check the export against")
    wrapper = BoxDecoder(model.cpu()).eval()
    session = onnxruntime.InferenceSession(onnx_model, providers=["CPUExecutionProvider"])
    mismatched = total = 0
    worst = 0.0
    for image in images:
        embedding = image.embedding[None].float()
        # As given, and doubled, so a box count other than the traced one is exercised.
        for boxes in (image.boxes[None], image.boxes.repeat(2, 1)[None]):
            with torch.no_grad():
                expected = wrapper(embedding, boxes).numpy()
            actual = session.run(
                None, {"image_embeddings": embedding.numpy(), "input_boxes": boxes.numpy()}
            )[0]
            mismatched += int(((actual > 0) != (expected > 0)).sum())
            total += expected.size
            worst = max(worst, float(np.abs(actual - expected).max()))
    return {"mismatched_pixel_fraction": mismatched / total, "max_logit_difference": worst}
