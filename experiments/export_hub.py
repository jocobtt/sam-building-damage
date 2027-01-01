"""Write the building finder and the outline decoder as Hugging Face model folders, to look over. Uploads nothing.

    uv run python -m experiments.export_hub    # .local/hub/<model>/

Each folder loads with `transformers` alone: the finder as RTDetrForObjectDetection, the decoder as a whole SamModel with the fine-tuned mask
decoder in place. Each is loaded back and must give what the registry's weights give before the folder counts as done.

Both were trained on xBD (CC BY-NC-SA 4.0), so the cards say non-commercial, attribution, share alike (docs/data-and-licenses.md). The WHU
models are left out until the WHU group's terms are known, and the damage classifier until its next version is settled.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from sam_plat.platform import LOCAL_DIR

FINDER, DECODER = "building-detector-xbd-outlines", "sam-buildings-xbd"

HEAD = """---
license: cc-by-nc-sa-4.0
library_name: transformers
pipeline_tag: {task}
base_model: {base}
tags: [building-detection, satellite-imagery, remote-sensing, xbd]
---

"""

TERMS = """
## License

CC BY-NC-SA 4.0 (non-commercial), following the license of the xBD training data. The base model, [`{base}`](https://huggingface.co/{base}), is Apache 2.0.

## Citation

If you use this model, please cite the xBD dataset:

```bibtex
@article{{gupta2019xbd,
  title={{xBD: A Dataset for Assessing Building Damage from Satellite Imagery}},
  author={{Gupta, Ritwik and Hosfelt, Richard and Sajeev, Sandra and Patel, Nirav and Goodman, Bryce and Doshi, Jigar and Heim, Eric and Choset, Howie and Gaston, Matthew}},
  journal={{arXiv preprint arXiv:1911.09296}},
  year=2019
}}
```

Project code: [jocobtt/sam-building-damage](https://github.com/jocobtt/sam-building-damage)
"""

FINDER_CARD = HEAD + """# RT-DETR for building detection in satellite images

This model detects individual buildings in satellite images with a resolution of about 0.5 m per pixel. It is [`{base}`](https://huggingface.co/{base}) (RT-DETR with a ResNet-18 backbone),
fine-tuned on the [xBD](https://xview2.org/) dataset. It has one class, `building`.

## Intended uses

- Detecting buildings in satellite images similar to xBD.
- Providing box prompts for a segmentation model such as [`jbrazzy/sam-buildings-xbd`](https://huggingface.co/jbrazzy/sam-buildings-xbd).

## How to use

The model expects 512 x 512 px tiles at the image's original resolution. Split larger images into tiles first.

```python
import torch
from PIL import Image
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

name = "jbrazzy/{folder}"
model = RTDetrForObjectDetection.from_pretrained(name).eval()
processor = RTDetrImageProcessor.from_pretrained(name)

tile = Image.open("tile.png").convert("RGB")  # 512 x 512
with torch.no_grad():
    out = model(**processor(tile, return_tensors="pt"))
found = processor.post_process_object_detection(out, threshold=0.5, target_sizes=[tile.size[::-1]])[0]
print(found["boxes"], found["scores"])
```

## Training

- **Data:** 1,500 tiles (512 x 512 px) from the pre-disaster images of 664 xBD training pairs, with boxes taken from the individual building outlines
- **Epochs:** 10
- **Learning rate:** 1e-4

## Evaluation

A detection counts as correct when it overlaps a labeled building with an IoU of at least 0.5.

**This model on its own** (300 validation tiles, confidence threshold 0.5):

| Precision | Recall | F1 |
|---|---|---|
| 0.72 | 0.74 | 0.73 |

**As part of the full pipeline**, which adds overlapping tiles, test-time augmentation and SAM outlines, with a threshold of 0.46:

| Test images | Precision | Recall |
|---|---|---|
| New images from the 10 disasters seen in training | 0.72 | 0.73 |
| 9 disasters not seen in training | 0.75 | 0.72 |
| Hurricane Ida (Ida-BD, a different dataset) | 0.70 | 0.85 |

Ida-BD labels merge touching buildings, so its scores are not directly comparable with the other rows.

## Limitations

- **Small buildings:** recall drops to 0.41 for buildings under 400 px in area (roughly 10 x 10 m).
- **Location:** recall varies by region. It was lowest on images from the Sunda Strait tsunami (0.27), Mexico City (0.49) and Nepal (0.53).
- **Image type:** it has not been tested on other sensors or on higher-resolution aerial photos.
- **Accuracy:** it misses about 3 in 10 buildings, so it should not be used for exact building counts or for decisions without human review.
""" + TERMS

DECODER_CARD = HEAD + """# SAM for building segmentation in satellite images

This model outlines buildings in satellite images with a resolution of about 0.5 m per pixel, given a bounding box around each one. It is [`{base}`](https://huggingface.co/{base})
with its mask decoder fine-tuned on the [xBD](https://xview2.org/) dataset. The image encoder is unchanged.

## Intended uses

- Segmenting buildings in satellite images similar to xBD.
- Turning detected boxes into outlines. The boxes can come from a detector such as [`jbrazzy/building-detector-xbd-outlines`](https://huggingface.co/jbrazzy/building-detector-xbd-outlines).

## How to use

```python
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

name = "jbrazzy/{folder}"
model = SamModel.from_pretrained(name).eval()
processor = SamProcessor.from_pretrained(name)

tile = Image.open("tile.png").convert("RGB")  # 512 x 512
boxes = [[[100.0, 120.0, 150.0, 170.0]]]  # x0, y0, x1, y1 of each building
inputs = processor(tile, input_boxes=boxes, return_tensors="pt")
with torch.no_grad():
    out = model(**inputs, multimask_output=False)
masks = processor.image_processor.post_process_masks(out.pred_masks, inputs["original_sizes"], inputs["reshaped_input_sizes"])[0]
```

## Training

- **Data:** 600 tiles (512 x 512 px) from xBD pre-disaster images
- **Fine-tuned part:** mask decoder only, with one box prompt per building
- **Epochs:** 8
- **Learning rate:** 1e-5

## Evaluation

Measured on 150 validation tiles, using boxes taken from the labels:

| Model | Dice | IoU |
|---|---|---|
| **This model** | **0.886** | **0.800** |
| Original SAM ViT-B | 0.851 | 0.751 |

The validation tiles were also used to select the model, so expect slightly lower scores on new images. Boxes from a detector are less accurate than labeled ones, which also lowers the scores.

## Limitations

- **Needs boxes:** it does not find buildings by itself.
- **Small or touching buildings:** outlines can be rough.
- **Image type:** it is not intended for higher-resolution aerial photos (about 0.3 m per pixel).
""" + TERMS


def write_finder(weights: bytes, base: str, folder: Path) -> None:
    from transformers import RTDetrImageProcessor

    from sam_plat import detection

    model = detection.load_detector(weights)
    model.config.id2label, model.config.label2id = {0: "building"}, {"building": 0}
    model.save_pretrained(folder)
    side = {"height": detection.SIZE, "width": detection.SIZE}
    RTDetrImageProcessor(do_resize=True, size=side, resample=2, do_rescale=True, do_normalize=False, do_pad=False).save_pretrained(folder)
    (folder / "README.md").write_text(FINDER_CARD.format(task="object-detection", base=base, folder=folder.name))


def write_decoder(weights: bytes, base: str, folder: Path) -> None:
    from transformers import SamProcessor

    from sam_plat import modeling

    modeling.load_sam(base, weights).save_pretrained(folder)
    SamProcessor.from_pretrained(base).save_pretrained(folder)
    (folder / "README.md").write_text(DECODER_CARD.format(task="mask-generation", base=base, folder=folder.name))


def check_finder(weights: bytes, folder: Path, image: Any) -> float:
    """The largest difference in confidence from the registry's weights with this project's own preprocessing, reading the folder as the card says to."""
    import torch
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

    from sam_plat import detection

    with torch.no_grad():
        ours = detection.load_detector(weights)(pixel_values=detection.to_input(np.asarray(image))[None]).logits.sigmoid()
        theirs = RTDetrForObjectDetection.from_pretrained(folder).eval()(**RTDetrImageProcessor.from_pretrained(folder)(image, return_tensors="pt")).logits.sigmoid()
    # queries are ranked by confidence, so nearly equal ones can swap places
    return float((ours.flatten().sort().values - theirs.flatten().sort().values).abs().max())


def check_decoder(weights: bytes, base: str, folder: Path) -> bool:
    """Every weight in the folder is the released SAM's, or the fine-tuned decoder's."""
    import torch
    from transformers import SamModel

    from sam_plat import modeling

    ours, theirs = modeling.load_sam(base, weights).state_dict(), SamModel.from_pretrained(folder).state_dict()
    return ours.keys() == theirs.keys() and all(torch.equal(v, theirs[k]) for k, v in ours.items())


def sample_tile() -> Any:
    from datasets import load_dataset

    return load_dataset(str(LOCAL_DIR / "datasets" / "xbd-detector-outlines"), split="validation")[0]["image"].convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "hub")
    args = parser.parse_args()

    from sam_plat.web import registered

    weights, meta, number = registered(FINDER, "detector_weights")
    folder = args.out / FINDER
    write_finder(weights, meta["base_model"], folder)
    gap = check_finder(weights, folder, sample_tile())
    print(f"{folder}: v{number}, confidences within {gap:.4f} of the registry's")
    if gap > 0.02:
        raise SystemExit("the exported finder does not give what the registry's does: do not publish it")

    weights, meta, number = registered(DECODER, "decoder_weights")
    folder = args.out / DECODER
    write_decoder(weights, meta["base_model"], folder)
    if not check_decoder(weights, meta["base_model"], folder):
        raise SystemExit("the exported decoder's weights differ from the registry's: do not publish it")
    print(f"{folder}: v{number}, weights the same as the registry's")
    print("nothing was uploaded")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
