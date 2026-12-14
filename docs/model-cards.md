# Model cards

Cards for the models the browser app serves, written from the registry's recorded metadata and the held-out scores in the
[manual](manual.md) and [evaluation](evaluation.md). Every score below is on data the model did not train on, unless it says
"validation", and validation scores are a weaker yardstick because validation picked the settings. The 40 held-out xBD pairs were never trained
on but were used to compare configurations, so their scores are slightly optimistic. The registry holds each model
as a ZenML model with a `production` version that only moves when a gate passes.

All models: imagery only, no personal data. Everything trained on xBD is **non-commercial** (see
[data-and-licenses.md](data-and-licenses.md)). None is a safety-critical tool: the damage grades are screening aids that a person
should check, and the end-to-end numbers below say how often they are wrong.

## Where the pieces sit

```
image -> finder (boxes) -> SAM with a fine-tuned mask decoder (one mask per box) -> before/after crops -> damage classifier(s)
```

A decoder only works with the encoder it was trained on (`facebook/sam-vit-base` for every model here).

---

## `building-detector-xbd-more` v1: the building finder for satellite imagery

| | |
|---|---|
| What | RT-DETR (`PekingU/rtdetr_r18vd`) fine-tuned to put one box on each building |
| Use | proposing boxes for SAM on 0.5 m-class satellite imagery like xBD's |
| Not for | aerial photos at 0.3 m (use `building-detector`, trained on WHU), other sensors, counting buildings |
| Trained on | 1,500 tiles of 512 px cut from the before images of 662 xBD train pairs; 10 epochs, lr 1e-4 (`configs/detector-xbd-more.yaml`) |
| Registry | artifact `detector_weights`; recommended confidence 0.6 (stored as `confidence_threshold`; the app uses it as its default) |

**Validation** (300 tiles, confidence 0.6): precision 0.79, recall 0.65, F1 0.71.

**Held-out** (40 xBD pairs, 1,428 labelled buildings, with the WHU decoder, a building is found at IoU 0.5, one to one), against
the first xBD finder `building-detector-xbd` v2 (trained on 214 tiles), pair by pair:

| | this finder | first finder | difference (95%) |
|---|---|---|---|
| labelled buildings found | 0.55 | 0.53 | +0.020 (-0.001 to +0.044) |
| returned buildings that are real | 0.59 | 0.50 | +0.096 (+0.072 to +0.129) |

**Known failures.** It finds fewer of the small buildings: recall at IoU 0.5 is 0.33 under 400 px of area, 0.5 for 400 to 800 px and
0.6 above. Buildings that touch merge into one labelled region in xBD's raster masks, so the finder is scored against merged
labels in places. About 4 labelled buildings in 10 are still missed by the whole chain. Not checked outside xBD's ten disasters.

---

## `sam-buildings-xbd` v1: the mask decoder for satellite imagery

| | |
|---|---|
| What | SAM ViT-B's mask decoder fine-tuned (encoder frozen) on xBD building masks; one box prompt per building |
| Use | outlining buildings from the finder's boxes on xBD-like satellite imagery, for before/after work |
| Not for | 0.3 m aerial photos: `sam-buildings-whu` is better there |
| Trained on | 600 tiles from the xBD detector dataset (validation 150), 8 epochs, lr 1e-5 (`configs/train-xbd.yaml`); about 28 minutes on an Apple Silicon Mac |
| Registry | artifact `decoder_weights`; also exported as ONNX (`decoder_onnx`) and checked against PyTorch |

**Validation:** Dice 0.886 against 0.851 for untrained SAM (IoU 0.800 against 0.751).

**Held-out chain** (40 pairs), swapping only the decoder with finder v2: outline IoU of found buildings +0.040 (+0.030 to +0.053), labelled
buildings found +0.025 (+0.016 to +0.034), grade right of all +0.015 (+0.004 to +0.026). With the new finder as well: outline IoU 0.76, grade
right of all labelled buildings 0.46 (0.38 to 0.56), +0.031 over the baseline chain.

**Known failures.** Outlines of small or touching buildings are rough. Trained on 600 tiles of one dataset.

---

## `sam-buildings-whu` v1: the mask decoder for 0.3 m aerial photos

| | |
|---|---|
| What | the same decoder fine-tuned on WHU Building (Christchurch, NZ) |
| Use | outlining buildings in sharp aerial photos |
| Not for | satellite imagery: decoders did not transfer between datasets in these experiments (the HOT decoder scored below untrained SAM on WHU) |
| Trained on | 600 tiles (validation 150) from a 2,200-tile sample, 8 epochs, lr 1e-5 (`configs/train-whu.yaml`) |

**Held-out** (317 WHU test tiles): Dice **0.943** against 0.909 for untrained SAM (+0.034, 95% +0.032 to +0.035). The test tiles come from the same
city and imagery source as training, so this does not show how it does elsewhere. On Bonn roofs (a different city, similar scale) it scores 0.819
against 0.685 untrained, and a decoder trained on Bonn adds +0.049 more.

---

## `building-damage-xbd-context-e4` v1: the overall damage classifier

| | |
|---|---|
| What | one shared ResNet-18 reads a building's before and after crops; a small head sees both feature vectors and their difference; outputs xBD's four levels (no damage, minor, major, destroyed) |
| Use | grading each building found in a before image from its before/after pair, in the app's overall view |
| Not for | other imagery or disasters than xBD's, a different pixel size, or any decision about people |
| Crop | 96 px from a window 2.5x the building (at least 40 px), so the **surroundings are visible** (saved with the weights) |
| Trained on | 1,471 train pairs and 128 validation pairs from 9 of xBD's 17 train shards; at most 6,000 buildings of each level; 4 epochs, lr 3e-4; about 18 minutes (`configs/damage-xbd-context-e4.yaml`) |

**Held-out** (40 pairs, 1,428 buildings, true footprints): accuracy 0.80, macro-F1 0.76; recall no damage 0.78, minor 0.62, major 0.81, destroyed 0.93;
destroyed against no damage AUROC 0.98; major or destroyed against the rest 0.95. Validation macro-F1 is lower (0.64) because few middle-level buildings
are in validation, so do not compare the two.

**By kind of disaster** (validation and test pairs together, 5,897 buildings): tsunami and fire grades are right about 9 times in 10; flood and rain
0.74 (macro-F1 0.49); **wind 0.49**, with recall of "major" at Hurricane Michael only 0.23.

**Known failures.**
- **In floods it reads the water, not the building.** Fed only the building (surroundings greyed out) its damaged-versus-none AUROC in flood scenes drops to 0.57;
  fed only the surroundings it keeps 0.93. xBD's own scale counts a structure surrounded by water as damaged, so the labels reward this, but it is not roof or wall damage.
- Wind damage to roofs and walls is graded poorly (the structural classifier below is a modest improvement).
- In the whole chain, a building the finder misses counts as wrongly graded: only 0.46 of labelled buildings end up with the right grade.
- A ResNet-50 backbone scored no better (accuracy 0.795 against 0.796) and took 49 minutes instead of 18.

---

## `building-damage-structural` v1: the roofs-and-walls classifier

| | |
|---|---|
| What | the same network, but every pixel outside the building's footprint is greyed out before it reads the crop (`Crop.focus = "building"`) |
| Use | a second opinion on structural damage (roofs, walls, burn marks) in the app's "Roofs and walls" view |
| Not for | **floods**: it cannot see water, and scored near chance there (AUROC 0.42 to 0.65). Also not a replacement for the overall grade |
| Crop | 96 px, window 1.3x the building; needs each building's footprint, and refuses to run without one |
| Trained on | wind, fire and earthquake pairs only (flood and tsunami pairs excluded); 4 epochs, lr 3e-4 (`configs/damage-structural.yaml`) |

**Wind pairs against the overall classifier**, on true footprints:

| | buildings (pairs) | accuracy overall → structural | difference (95%) | AUROC damaged vs none |
|---|---|---|---|---|
| validation | 1,174 (19) | 0.48 → 0.57 | +0.095 (+0.041 to +0.139) | 0.81 → 0.85 |
| test | 158 (9) | 0.61 → 0.66 | +0.051 (-0.102 to +0.155) | 0.87 → 0.89 |

**Known failures.** About 6 in 10 wind buildings are graded right; "minor" is the hard level (recall 0.50 to 0.59). The test gain is inside the noise (nine
pairs), and validation chose the best epoch, so the validation gain is slightly flattering. Wind comes from two hurricanes (Michael and Matthew). Untuned: one
configuration, one run.

---

## Other registered models

| Name | What | Status |
|---|---|---|
| `building-detector` | RT-DETR finder trained on WHU | for 0.3 m aerial photos |
| `building-detector-xbd` v2 | first xBD finder (214 tiles) | superseded by `-more`; the baseline in the evaluation |
| `sam-buildings` v4 | decoder trained on HOT imagery (the default config) | Dice 0.862 on 300 held-out tiles from unseen projects against 0.799 untrained |
| `building-damage-xbd-r50-context-e4` | ResNet-50 variant | no gain; kept for the comparison |
| `building-damage-xbd-context-e4` v2 | a retrain on simulated-review data | **not production**: failed its gate |
