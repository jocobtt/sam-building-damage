"""Pick images that contain the target class and pre-encode them."""

from typing import Annotated, Optional, Tuple

from zenml import log_metadata, step
from zenml.config import CachePolicy

from sam_plat import modeling
from sam_plat.data import encoded


def class_name(dataset_name: str, class_id: int) -> str:
    """Best-effort label name from the dataset's id2label.json, to catch a wrong class_id."""
    import json

    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(dataset_name, "id2label.json", repo_type="dataset")
        with open(path) as f:
            return json.load(f).get(str(class_id), "unknown")
    except Exception:  # local datasets and datasets without the file
        return "unknown"


# ZenML's cache only sees the step's own source, so name the helpers it depends on.
# (Strings, so nothing has to be resolved at import time.)
@step(cache_policy=CachePolicy(source_dependencies=["sam_plat.data.encoded", "sam_plat.data.prompts"]))
def encode_dataset(
    dataset_name: str,
    model_name: str,
    class_id: int,
    n_train: int,
    n_val: int,
    split_gap: int,
    image_column: str,
    label_column: str,
    min_region_fraction: float,
    max_regions: int,
    device: str,
    val_split: Optional[str] = None,
    shuffle_buffer: int = 0,
    seed: int = 0,
    streaming: bool = True,
) -> Tuple[Annotated[bytes, "train_set"], Annotated[bytes, "val_set"]]:
    """Encode the first `n_train` and `n_val` dataset images that contain the class.

    Without `val_split`, both come from "train" in order, with `split_gap` images between:
    street datasets are often consecutive video frames, and a random split would put
    near-identical frames on both sides. Use `val_split` when the dataset ships a proper
    split; only then can rows be mixed, for datasets stored one area after another:
    `shuffle_buffer` mixes nearby rows while streaming, `streaming=False` downloads the
    whole dataset and samples evenly from all of it.
    """
    from itertools import islice

    import numpy as np
    from datasets import load_dataset
    from transformers import SamProcessor

    if n_train < 1 or n_val < 1:
        raise ValueError("n_train and n_val must both be at least 1")
    if (shuffle_buffer or not streaming) and not val_split:
        raise ValueError("shuffling needs val_split: it would mix train and val neighbours")
    processor = SamProcessor.from_pretrained(model_name)
    model = modeling.load_sam(model_name).to(modeling.pick_device(device))

    def rows(split: str):
        stream = load_dataset(dataset_name, split=split, streaming=streaming)
        if not streaming:
            stream = stream.shuffle(seed=seed)
        elif shuffle_buffer:
            stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)
        return iter(stream)

    def take(stream, count: int) -> list:
        taken = []
        for row in stream:
            if not (np.asarray(row[label_column]) == class_id).any():
                continue
            example = encoded.encode_image(
                model, processor, row[image_column], row[label_column],
                class_id, min_region_fraction, max_regions,
            )  # fmt: skip
            if example is not None:
                taken.append(example)
                if len(taken) == count:
                    break
        return taken

    train_stream = rows("train")
    train = take(train_stream, n_train)
    if val_split:
        val_stream = rows(val_split)
    else:
        val_stream = train_stream
        next(islice(val_stream, split_gap, split_gap), None)  # skip the gap
    val = take(val_stream, n_val)

    if len(train) < n_train or len(val) < n_val:
        raise ValueError(
            f"{dataset_name} only yielded {len(train)}/{n_train} train and {len(val)}/{n_val} val "
            f"images containing class {class_id}"
        )
    log_metadata(
        metadata={
            "class_name": class_name(dataset_name, class_id),
            "train_images": len(train),
            "train_regions": sum(len(e.boxes) for e in train),
            "val_images": len(val),
            "val_regions": sum(len(e.boxes) for e in val),
        }
    )
    return encoded.to_bytes(train), encoded.to_bytes(val)
