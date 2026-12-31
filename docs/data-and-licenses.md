# Data and licences

This repository holds code, configs and docs. It holds no datasets and no model weights: both live under `.local/` and in the
ZenML registry on the machine that ran the pipelines, and `.local/` is git-ignored. Nothing here is legal advice. Where a
question is open, this page says so, and anyone who plans to use or publish the weights commercially should ask the data owners.

## The code

Apache License 2.0 (`LICENSE`). It matches the licences of SAM, RT-DETR and ResNet below.

## Data used

| Data | What it is here | Licence as stated by the source | Used for |
|---|---|---|---|
| [xBD](https://xview2.org/) (Gupta et al. 2019), via the Hugging Face mirror `kshitijrajsharma/xview2-xbd`; the original building outlines via `isp-uv-es/xview2-taco` | Satellite before/after pairs with building footprints and a four-level damage grade; 10 disasters, and 9 more that only the served damage classifier trained on | CC BY-NC-SA 4.0: attribution, **non-commercial**, share-alike | the xBD finder, the xBD decoder, both damage classifiers, the end-to-end evaluation, the simulated reviewer |
| [Ida-BD](https://doi.org/10.17603/ds2-pd9h-6k05) (Lee, Kaur, Mahdavi-Amiri, Mostafavi 2022), DesignSafe PRJ-3563 | 87 before/after pairs of Hurricane Ida near New Orleans, buildings outlined and graded by people | Open Data Commons Attribution | **testing only** (evaluation, section 11) |
| [EBD](https://doi.org/10.6084/m9.figshare.25285009) (Wang, Zhang, Wu 2024): the Turkey earthquake and Texas tornadoes for testing; Hurricanes Laura and Delta for training `building-damage-xbd-ebd`, which is not served | Maxar before/after tiles; labels drawn by a model trained on xBD and corrected by people | the Figshare record lists none; a repackaging states CC BY-NC 4.0 for Maxar's images and CC BY 4.0 for the labels | **testing only**, grades alone |
| [HOT `hotosm/vhr-building-segmentation`](https://huggingface.co/datasets/hotosm/vhr-building-segmentation) | Aerial building footprints from many mapping projects | imagery CC BY 4.0 (OpenAerialMap), labels ODbL 1.0 (OpenStreetMap): credit both | the default decoder `sam-buildings` |
| WHU Building, via `giswqs/WHU-Building-Dataset` | 0.3 m aerial photos of Christchurch, NZ, with masks | The Hugging Face mirror is tagged CC BY 4.0; the upstream imagery comes from Land Information New Zealand, which publishes it under CC BY 4.0. **The WHU group's own page states no licence I could find**: check it before redistributing | `sam-buildings-whu` and the WHU-trained finder `building-detector` |
| `Sai150/roof-top-dataset` | 50 photos of single roofs | MIT; the card does not say where the imagery comes from | a small experiment (`configs/train-roofs.yaml`) |
| Bonn Roof Material (figshare) | Maxar tiles of Bonn with OpenStreetMap roof outlines | **No licence listed**: check the upstream terms | a decoder experiment; the raw download was deleted after use |

## Models used as starting points

| Model | Licence | Role |
|---|---|---|
| [`facebook/sam-vit-base`](https://huggingface.co/facebook/sam-vit-base) (also `sam-vit-large` for one experiment) | Apache-2.0 | the image encoder, frozen, and the mask decoder that is fine-tuned |
| [`PekingU/rtdetr_r18vd`](https://huggingface.co/PekingU/rtdetr_r18vd) | Apache-2.0 per its model card (the original RT-DETR repository has its own licence, not checked) | the building finder |
| `microsoft/resnet-18` (and `resnet-50` for one experiment) | noted as Apache-2.0 in `sam_plat/damage.py`; not re-checked | the damage classifiers |
| `google/owlv2-base-patch16-ensemble` and a local vision LLM | not used in any shipped model | comparison in `experiments/llm_compare.py` only |

## What follows for the trained weights

- **Anything trained on xBD is derived from non-commercial, share-alike data.** That covers `building-detector-xbd`,
  `building-detector-xbd-more`, `building-detector-xbd-outlines`, `building-detector-xbd-zoom`, `sam-buildings-xbd`, `building-damage-xbd-events`, `building-damage-xbd-context-e4`, `building-damage-structural`
  and the other damage classifiers. Whether a trained model counts as an "adaptation" under CC BY-NC-SA is unsettled; I found no
  authoritative answer. The safe reading, and the one these docs take, is: **non-commercial use, with attribution, and share
  alike if you publish the weights.**
- The HOT decoder carries attribution to OpenAerialMap and OpenStreetMap (ODbL share-alike applies to the labels' database,
  which the weights are probably not, but credit both).
- WHU-trained weights: attribute WHU and LINZ, and confirm the WHU terms before publishing.
- Published weights should ship with the matching model card (`model-cards.md`) and this page.

## Hosting a demo

The app has no login and must not be exposed on a public network as it is. A public demo using the xBD-trained models should
say it is non-commercial and show the xBD attribution. A demo using only `sam-buildings-whu` and the WHU finder avoids the NC
clause but not the open WHU question above.

## Personal data and privacy

xBD and WHU are overhead imagery of buildings, not of people. The app keeps an image only when you fix or review it: the image is
copied to `.local/feedback` on the machine running it, and the page says so beside the button. The monitoring log
(`.local/monitor`) keeps a handful of numbers about each upload, never the image, its name or its location. Nothing is sent to
another service. No Hugging Face token is needed for any default config, and none belongs in this repository.
