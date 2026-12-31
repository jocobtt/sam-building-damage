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

## `building-detector-xbd-outlines` v1: the building finder for satellite imagery

| | |
|---|---|
| What | RT-DETR (`PekingU/rtdetr_r18vd`) fine-tuned to put one box on each building, touching ones included |
| Use | proposing boxes for SAM on 0.5 m-class satellite imagery like xBD's |
| Not for | aerial photos at 0.3 m (use a WHU-trained finder), other sensors, counting buildings |
| Trained on | 1,500 tiles of 512 px from the before images of 664 xBD train pairs, labelled with xBD's original outlines; 10 epochs, lr 1e-4; about 32 minutes (`configs/detector-xbd-outlines.yaml`) |
| Registry | artifact `detector_weights`; recommended confidence 0.5 (stored as `confidence_threshold`; the app uses it as its default) |

**Validation** (300 tiles, confidence 0.5): precision 0.72, recall 0.74, F1 0.73, on separate buildings.

**Fresh pairs, in the whole chain** (a building is found at IoU 0.5, one to one), against `building-detector-xbd-more` with the windows it used:

| | familiar disasters | unseen disasters |
|---|---|---|
| labelled buildings found | 0.42 → **0.71** | 0.51 → **0.69** |
| returned buildings that are real | 0.77 → 0.71 | 0.82 → 0.75 |
| grade right, of all labelled buildings | 0.31 → **0.56** | 0.38 → **0.50** |

**Four looks.** The app has it look at each image four ways and averages the scores, which finds 0.73 and 0.72 (from 0.71 and 0.69) with as few false buildings. It then shows boxes from 0.46, not the 0.5 stored with
the weights. The figures above are from one look.

**Known failures.** About 3 buildings in 10 are missed, more among small ones (validation recall 0.41 under 400 px), and in some places most: it finds 0.27 at the Sunda tsunami, 0.49 in Mexico City,
0.53 in Nepal. It returns more false buildings than the finder it replaces, which made more of the chain's "major or destroyed" flags wrong; `building-damage-xbd-events` was trained with those false buildings in view.

---

## `building-detector-xbd-more` v1: the previous finder

Replaced by the one above. Its labels merged buildings that touch, so it draws one box around a row of houses. The figures below use those merged labels.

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

**Fresh pairs** (with the xBD decoder): finds 0.62 of labelled buildings in familiar disasters and 0.61 in nine unseen ones, but only 0.14 at the Sunda tsunami, 0.23 in
Mexico City and 0.29 in Nepal.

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

## `building-damage-xbd-events` v1: the overall damage classifier

| | |
|---|---|
| What | one shared ResNet-18 reads a building's before and after crops; a small head sees both feature vectors and their difference; outputs xBD's four levels (no damage, minor, major, destroyed) |
| Use | grading each building found in a before image from its before/after pair, in the app's overall view |
| Not for | finding **minor** damage (it mostly calls it none), imagery unlike xBD's, a different pixel size, or any decision about people |
| Crop | 96 px from a window 2.5x the building (at least 40 px), so the **surroundings are visible** (saved with the weights) |
| Trained on | buildings from 1,471 + 644 xBD pairs of 19 disasters, cut from the finder's own boxes, at most 5,000 of each level; the finder's false alarms as a fifth class that is dropped when predicting; 4 epochs, lr 3e-4; about 20 minutes (`configs/damage-xbd-events.yaml`) |
| Saved with it | `undamaged_bias` 2.0: added to the log-odds of "no damage", because training over-represents damage |

**Fresh pairs, in the whole chain**, against `building-damage-xbd-context-e4` with the same finder (one look; with four, the grade is right for 0.64 and 0.63). Unseen disasters are graded by two sister models trained without them, because this one has seen all of xBD's:

| | familiar disasters | unseen disasters |
|---|---|---|
| grade right, of all labelled buildings | 0.56 → **0.63** | 0.50 → **0.60** |
| flagged major or destroyed that are | 0.47 → **0.58** | 0.43 → **0.65** |
| major or destroyed: found and flagged | 0.67 → 0.62 | 0.54 → 0.52 |
| minor: found and graded right | 0.50 → **0.21** | 0.37 → **0.16** |

**Known failures.**
- **Outside xBD** (Hurricane Ida, 87 pairs): 0.21 of damaged buildings were graded as damaged and 0.03 of major or destroyed ones as such; the grades were worth nothing over always answering "no damage". Roofs under blue tarps are mostly called undamaged
  ([evaluation.md](evaluation.md), section 11).
- Minor damage, above. The app marks buildings it graded "no damage" without being sure as *worth checking*: with those, 0.63 of minor damage in familiar disasters and 0.51 in unseen ones is drawn to someone's
  attention (0.40 and 0.25 without), but only 1 marked building in 5 is damaged. The earlier classifier is still registered: `make app-damage DAMAGE=building-damage-xbd-context-e4`.
- About 4 in 10 severe flags are still wrong in familiar disasters, and about half of severe buildings in a new one are missed or graded lower.
- It sees the same crops as its predecessor, whose flood grades came from the **water around** a building. That was not measured again for this model; assume it holds.
- Its probabilities include the bias, so they lean to "no damage" by design.

---

## `building-damage-xbd-context-e4` v1: the previous overall classifier

No longer the app's default. Kept because it finds more minor damage, and as the baseline in the evaluation.

| | |
|---|---|
| What | one shared ResNet-18 reads a building's before and after crops; a small head sees both feature vectors and their difference; outputs xBD's four levels (no damage, minor, major, destroyed) |
| Use | grading each building found in a before image from its before/after pair, in the app's overall view |
| Not for | imagery unlike xBD's, telling minor from major damage in a new disaster, a different pixel size, or any decision about people |
| Crop | 96 px from a window 2.5x the building (at least 40 px), so the **surroundings are visible** (saved with the weights) |
| Trained on | 1,471 train pairs and 128 validation pairs from 9 of xBD's 17 train shards; at most 6,000 buildings of each level; 4 epochs, lr 3e-4; about 18 minutes (`configs/damage-xbd-context-e4.yaml`) |

**Held-out** (40 pairs, 1,428 buildings, true footprints): accuracy 0.80, macro-F1 0.76; recall no damage 0.78, minor 0.62, major 0.81, destroyed 0.93;
destroyed against no damage AUROC 0.98; major or destroyed against the rest 0.95. Validation macro-F1 is lower (0.64) because few middle-level buildings
are in validation, so do not compare the two.

**Fresh pairs, true footprints** (`experiments/score_unseen.py`): macro-F1 0.65 (0.59 to 0.69) on 12,326 buildings in familiar disasters, **0.53** (0.49 to 0.56) on 9,296 in nine
disasters it never trained on, where recall is 0.75 no damage, 0.47 minor, 0.38 major, 0.81 destroyed. Accuracy is 0.76 and 0.73; always answering "no damage"
would get 0.79 and 0.82. The 40-pair figures above are the flattering ones.

**By kind of disaster** (validation and test pairs together, 5,897 buildings): tsunami and fire grades are right about 9 times in 10; flood and rain
0.74 (macro-F1 0.49); **wind 0.49**, with recall of "major" at Hurricane Michael only 0.23.

**Known failures.**
- **In floods it reads the water, not the building.** Fed only the building (surroundings greyed out) its damaged-versus-none AUROC in flood scenes drops to 0.57;
  fed only the surroundings it keeps 0.93. xBD's own scale counts a structure surrounded by water as damaged, so the labels reward this, but it is not roof or wall damage.
- Wind damage to roofs and walls is graded poorly (the structural classifier below is a modest improvement).
- In the whole chain, a building the finder misses counts as wrongly graded: 0.56 of labelled buildings end up with the right grade in familiar disasters, 0.50 in unseen ones.
- It was trained on footprint regions, where touching buildings are one, and now grades them one by one.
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
| fresh, familiar hurricanes | 2,135 (51) | | +0.052 (+0.010 to +0.089) | |
| **fresh, three unseen tornadoes** | 4,569 (61) | | **+0.151** (+0.103 to +0.203) | |

**Known failures.** About 6 in 10 wind buildings are graded right on the older pairs; "minor" is the hard level (recall 0.50 to 0.59). The nine-pair test gain is inside the
noise; the fresh pairs settle it. Validation chose the best epoch, so the validation gain is slightly flattering. Its wind training data comes from two hurricanes (Michael and Matthew). Untuned: one
configuration, one run.

---

## Other registered models

| Name | What | Status |
|---|---|---|
| `building-detector` | RT-DETR finder trained on WHU | for 0.3 m aerial photos |
| `building-detector-xbd` v2 | first xBD finder (214 tiles) | superseded by `-more`; the baseline in the evaluation |
| `sam-buildings` v4 | decoder trained on HOT imagery (the default config) | Dice 0.862 on 300 held-out tiles from unseen projects against 0.799 untrained |
| `building-damage-xbd-r50-context-e4` | ResNet-50 variant | no gain; kept for the comparison |
| `building-detector-xbd-events-a` | the finder on twice the tiles and 15 disasters | no better; kept for the record, never served |
| `building-damage-xbd-events-a`, `-b` | the events classifier without 4 and 5 of the disasters | for measuring only, never served |
| `building-damage-xbd-context-e4` v2 | a retrain on simulated-review data | **not production**: failed its gate |
