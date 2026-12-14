# What measuring this honestly taught me

`sam_plat` fine-tunes Segment Anything (SAM) to outline buildings, grades each building's damage from before and after satellite
images, and serves the chain in a browser app that keeps people's corrections and decides, with gates, whether to retrain. The
engineering is in the [README](../README.md). This page is about the part that changed what I built: evaluating each piece, and
then the whole chain, on data the models had never seen, with error bars.

The headline is plain. Every stage looked fine on its own. The chain, run the way a user runs it, gets the right damage grade
on **46% of labelled buildings** (95% range 38% to 56%). Most of what follows is how I found out why, and what that changed.

## How the numbers are made

- **Held out by pair, never by tile.** xBD's before/after pairs are split before anything is cut into tiles, so no pair has crops in both
  train and test. 40 pairs (1,428 labelled buildings, 8 disasters) were never trained on. They *were* looked at repeatedly to compare
  configurations (the 4-epoch damage default was picked after seeing it tie the 8-epoch run on them), so they are held out from training but not
  pristine: treat the scores as slightly optimistic. The structural classifier and the simulated reviews were never tuned on them.
  `experiments/simulate_review.py` refuses any path containing `test-`.
- **Ranges resample whole pairs**, because the buildings in one image are not independent. Differences between two models are
  taken pair by pair on the same pairs (`sam_plat/evaluation.py`, `experiments/score_structural.py`).
- **The end-to-end metric charges for misses.** A labelled building is found if a returned one overlaps it at IoU 0.5, one to
  one (Hungarian matching); a building the finder missed counts as a wrong grade. A user never sees "the grade, given that it was found".
- **Validation is not test.** Validation picks epochs and settings, so its scores run flattering. Where a claim rests only on
  validation, the docs say so.
- **A gate decides what serves.** A candidate becomes the `production` version only if it beats the current one on the same
  held-out images by a margin (the gates are in the manual). Several candidates in this project were refused, and that was the gate working.

## 1. A random split leaked, and the score hid it

Bonn Roof Material came with its own train/test split. 96 of its 113 test tiles share pixels with a training tile. A decoder
trained on that split would have scored well and meant little. I re-split by map area and dropped overlapping tiles (421 train, 94
validation, 127 test tiles), then retrained. On the clean split the decoder scores Dice **0.869** against 0.685 for untrained SAM
(+0.184, 95% +0.173 to +0.194). The leak changed the number very little in the end, but I only know that because I checked.
*What I kept:* `experiments/prepare_bonn.py` splits by area and has a test that no tile overlaps across splits.

## 2. Decoders did not transfer, so datasets get their own models

The decoder trained on one aerial dataset scored *below* untrained SAM on another: the HOT-trained decoder gets 0.900 on WHU
tiles against 0.909 untrained, and the WHU decoder is worse than untrained SAM on close-up roofs (-0.022). A decoder trained on
the target imagery beats untrained SAM on WHU by +0.034 (0.943 against 0.909, 317 held-out tiles). *What I kept:* a registry name per
dataset (`sam-buildings`, `-whu`, `-xbd`), never one model reused across imagery, and a note in each model card saying where it does not apply.

## 3. Bigger was not better, three times

- SAM ViT-L looked better on validation (0.869 against 0.863) and tied on test (0.863 against 0.862), for a 2x slower encode and a
  3x bigger encoder to serve.
- A ResNet-50 damage classifier matched the ResNet-18 (accuracy 0.795 against 0.796; macro-F1 0.747 against 0.761) and took 49
  minutes instead of 18.
- Colour jitter scored higher on validation and the same on test.

*What I kept:* the small models, and the habit of reading the held-out column before the validation one.

## 4. The pieces were fine; the chain was not

On the 40 held-out pairs the damage classifier alone gets 0.80 accuracy, and given a *found* building the chain grades it right 0.80 of the
time. But the finder returns only about half the labelled buildings (found 0.53) and about half of what it returns is real (0.50), so
the right grade reaches **0.43 of all labelled buildings**. A bigger classifier is not the lever. The finder is, and then the outlines.

| change, pair by pair on the same 40 pairs | found | real of returned | outline IoU | grade right, of all |
|---|---|---|---|---|
| more finder data (214 → 1,500 tiles) | +0.020 (-0.001 to +0.044) | **+0.096** (+0.072 to +0.129) | +0.003 | +0.013 (n.s.) |
| a decoder trained on xBD | **+0.025** (+0.016 to +0.034) | **+0.023** | **+0.040** (+0.030 to +0.053) | **+0.015** (+0.004 to +0.026) |
| both | **+0.047** (+0.012 to +0.086) | **+0.125** (+0.091 to +0.163) | **+0.045** | **+0.031** (+0.004 to +0.059) |

More data fixed the finder's false alarms but not its misses. The decoder fixed the outlines. Together the gain is real and modest:
0.43 to 0.46. *What I kept:* `experiments/evaluate_chain.py` and `sam_plat/evaluation.py`, so any change to any stage is scored on the number
users meet, and the roughly-4-in-10 miss rate is printed in the README instead of the classifier's 0.80.

## 5. The damage classifier mostly reads floodwater

After I noticed the damage grades looked like "is there water here", I graded each building three ways: the crop as trained, only the
building (the surroundings greyed out), only the surroundings.

| AUROC, damaged vs none | full crop | building only | surroundings only |
|---|---|---|---|
| flood and rain (2,087 buildings) | 0.95 | **0.57** | 0.93 |
| wind (1,332) | 0.82 | 0.76 | **0.57** |
| fire (1,209) | 0.96 | 0.87 | 0.81 |
| tsunami (603) | 0.98 | 0.88 | 0.96 |

In floods, the building alone is close to chance: the classifier reads the water. That is what xBD's labels reward, since its scale counts a structure
surrounded by water as damaged. It is a fair label and not roof damage. The greyed-out crops are inputs the model never saw in training,
so the comparison across disasters is the finding, not the absolute numbers.

*What I built:* a second classifier that sees only the building, trained on wind, fire and earthquake pairs (flood excluded). On wind pairs
it improves accuracy 0.48 → 0.57 on validation (+0.095, 95% +0.041 to +0.139) and 0.61 → 0.66 on test (+0.051, 95% -0.102 to +0.155, nine pairs: inside the
noise). It is better, not good: about 6 in 10 wind buildings are right. It collapses on floods, as it should. The app now shows both, as "Overall grade" and "Roofs
and walls", and says which answers which question.

## 6. The feedback loop ran end to end, and its gates said no

I could not be a real reviewer, so I wrote a **simulated** one (`experiments/simulate_review.py`) that drives the app's real HTTP endpoints
with xBD's labels, on a shard of 156 pairs from 10 disasters whose names overlap none of the train, validation or test splits. It is labelled
"simulated" everywhere it appears, and it is an upper bound on a human: it never misreads a label.

- **Damage classifier:** 100 pairs reviewed, 2,875 buildings shown, 2,087 matched to labels; the classifier was right on 78.6% of the matched; 439 were corrected.
  The retrain on 2,167 train and 564 validation buildings was **not promoted**: test macro-F1 fell 0.761 → 0.739 (more than the 0.01 tolerance), and on the reviewed
  validation buildings macro-F1 was 0.727 against production's 0.782, with minor-damage recall down from 0.62 to 0.42.
- **Finder:** 100 images; at confidence 0.60 precision 93.9% and recall 77.1% by region; 194 false alarms removed and 895 missed buildings drawn in. The retrain
  (304 train, 96 validation tiles) was **not promoted**: test F1 0.652 against 0.646 (74 tiles), and 0.768 against 0.793 on the reviewed images.

So the loop works mechanically, from correction to export to retrain to gated comparison, and in neither case did retraining beat production. That is the right
outcome for a gate, and an honest limit for the loop: it has not been shown to improve a model. A pass with real human corrections has not been done.
*What I kept:* the gates, `retrain-check` (which says whether a retrain is worth starting), and the label "simulated".

## 7. Smaller lessons

- **Memory is a deliverable.** The in-cluster app was OOM-killed at 3 and 4 GiB limits on an 8 GB VM. Measured peak for a 1024 px analysis is 3.7 GiB; the
  limit is 6 GiB on a 12 GB VM, and two concurrent analyses peaked at 2.9 GiB. A ResNet-50 run stalled twice with the memory swapped out before a smaller batch
  finished, so training now prints a progress line every 50 steps and I ran it under a guard that kills a stalled run by process id.
- **Say what a metric does not mean.** The Bonn labels are partial (only roofs OpenStreetMap tags with a material), so its Dice scores outlines, never recall. The
  drift monitor says "the inputs shifted", never "the model got worse", because nothing there knows the answer.

## What I would not trust yet

- 40 held-out pairs is few: the ranges are wide (the end-to-end 0.46 spans 0.38 to 0.56), and the second digit of most per-disaster numbers is noise.
- Everything is xBD's ten disasters (and WHU, HOT, Bonn for outlines). Nothing is shown on other sensors, resolutions or regions.
- The structural classifier's test gain is inside the noise, wind comes from two hurricanes, and it has had no tuning.
- No real human review has been run through the feedback loop.
- The cluster deployment runs the older models and no real `train-k8s` run was done (it would train on CPU under emulation).

## Reproduce

Data downloads need your explicit say-so and disk space; the manual lists each. Then, in order:

```bash
uv run python run.py damage --stack sam-local --config configs/damage-xbd-context-e4.yaml
uv run python experiments/damage_cues.py                  # section 5
uv run python run.py damage --stack sam-local --config configs/damage-structural.yaml
uv run python experiments/score_structural.py
uv run python experiments/evaluate_chain.py --detector building-detector-xbd-more --decoder sam-buildings-xbd   # section 4
```

The tests (`make test`) run on tiny random models and need no data or network.
