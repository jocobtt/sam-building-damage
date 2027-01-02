# What measuring this honestly taught me

`sam_plat` fine-tunes Segment Anything (SAM) to outline buildings, grades each building's damage from before and after satellite
images, and serves the chain in a browser app that keeps people's corrections and decides, with gates, whether to retrain. The
engineering is in the [README](../README.md). This page is about the part that changed what I built: evaluating each piece, and
then the whole chain, on data the models had never seen, with error bars.

The headline is plain. Every stage looked fine on its own. The chain, run the way a user runs it, got the right damage grade on **under half of the
buildings**. Finding out why took most of this page, and the biggest cause turned out to be the labels: a third of the buildings were merged with a neighbour
(section 8). With that fixed, the damage classifier retrained to match (section 9) and the finder looking at each image four ways (section 10), it is right on **64%** in new images of
familiar disasters and **63%** in disasters the grading model never trained on. Sections 1 to 7 are the measurements that led there, scored with the merged labels; section 8 has both.

## How the numbers are made

- **Held out by pair, never by tile.** xBD's before/after pairs are split before anything is cut into tiles, so no pair has crops in both
  train and test. 40 pairs (1,428 labelled buildings, 8 disasters) were never trained on. They *were* looked at repeatedly to compare
  configurations (the 4-epoch damage default was picked after seeing it tie the 8-epoch run on them), so they are held out from training but not
  pristine: treat the scores as slightly optimistic. The structural classifier and the simulated reviews were never tuned on them.
  `experiments/simulate_review.py` refuses any path containing `test-`.
- **Held out by pair is not held out by disaster.** Every disaster in those 40 pairs is also in the training data, so sections 3 to 6 describe new
  images of familiar events. Section 7 scores nine disasters no model trained on, and a larger fresh set.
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

## 7. New disasters: the headline held, the classifier did not

(Scored with the merged labels, and the finder from section 4. Section 8 replaces both.)

The 40 test pairs had two problems: they were looked at repeatedly, and all eight of their disasters are in the training data. So I scored the
production chain, unchanged, on four xBD shards that nothing had been trained, tuned or gated on (`experiments/score_unseen.py`): 257 pairs with labelled
buildings from the ten *familiar* disasters, and 297 pairs from nine *unseen* ones (three tornadoes, three fires, a flood, a tsunami, a volcano).

| | familiar (12,326 buildings) | unseen (9,296 buildings) |
|---|---|---|
| **grade right, of all labelled buildings** | **0.456** (0.406 to 0.506) | **0.458** (0.406 to 0.506) |
| labelled buildings found | 0.618 (0.563 to 0.670) | 0.605 (0.548 to 0.658) |
| returned buildings that are real | 0.737 (0.710 to 0.760) | 0.785 (0.757 to 0.809) |
| grade right, of the found ones | 0.738 (0.672 to 0.798) | 0.757 (0.718 to 0.794) |
| major or destroyed: found and flagged | 0.589 (0.518 to 0.649) | 0.523 (0.415 to 0.614) |
| classifier alone, macro-F1 | 0.649 (0.590 to 0.689) | **0.528** (0.485 to 0.564) |
| classifier alone, accuracy | 0.760 (0.701 to 0.810) | 0.725 (0.685 to 0.761) |
| *always "no damage", accuracy* | *0.789* | *0.816* |

- **The equal headline hides a real drop.** Finding and outlining buildings carries over. Grading does not, fully: macro-F1 is 0.121 lower on unseen disasters
  (95% -0.181 to -0.053). Recall of "minor" falls 0.66 to 0.47 and of "major" 0.74 to 0.38, while "destroyed" holds (0.82, 0.81). Accuracy barely shows it
  because about 8 buildings in 10 are undamaged.
- **Accuracy was the wrong headline.** With the same finder, answering "no damage" every time does as well as the classifier (chain minus that: -0.021,
  -0.082 to +0.036 familiar; -0.028, -0.067 to +0.015 unseen). What the grades add is the damaged buildings they catch, so macro-F1 and severe recall are the
  numbers to improve.
- **The average is over very different places.** On unseen disasters the right grade reaches 0.71 of buildings at Moore and 0.11 at the Sunda tsunami; the finder
  returns 0.14 of the buildings there, 0.29 in Nepal, and 0.23 even in Mexico City, which is familiar. Counting each disaster once, the unseen figure is 0.466
  with a range of 0.335 to 0.585: that is the honest uncertainty about the *next* disaster.
- **The roofs-and-walls classifier earned its place.** Section 5 left its wind gain inside the noise on nine pairs. On 61 pairs from three unseen tornadoes it beats
  the overall classifier by +0.151 accuracy (+0.103 to +0.203) and +0.075 macro-F1 (+0.038 to +0.114). On 51 fresh familiar wind pairs, +0.052 (+0.010 to +0.089)
  and +0.028 (-0.009 to +0.061).

407 unseen buildings that xBD marks "un-classified" have no right answer and are left out, as are returned buildings that sit on them. The two groups also differ in
imagery and in how much damage they hold, so the comparison is between events as they come, not a controlled experiment. The three classes of damage are rare in places.

*What I kept:* the split of roles. The old 40 pairs stay for comparing settings and for the promotion gates; the fresh shards are for reporting only, live in a folder the
training scripts do not read, and the scorer refuses any pair found in the training data.

## 8. A third of the labels were wrong, and that was the finder's problem

Section 4 ended with a finder that missed 4 buildings in 10 and that more data did not help. Its labels were the connected regions of xBD's footprint raster, where two
buildings that touch are one region. The release's original outlines (`experiments/fetch_xbd_outlines.py`, 57 MB) say how often that happens: **35% of the outlined buildings in the
validation pairs share a region with a neighbour**, 48% in the 40 test pairs, 81% in Palu. The finder was taught to draw one box around a row of houses, and scored on whether it did.

Two changes, chosen on the 128 validation pairs (F1 of the finder's boxes, 5,984 separate buildings):

| finder | windows | F1 (95%) | recall under 400 px | 400 to 800 px |
|---|---|---|---|---|
| merged labels | side by side, as before | 0.642 (0.573 to 0.712) | 0.34 | 0.45 |
| merged labels | overlapping | 0.666 (0.597 to 0.734) | 0.35 | 0.47 |
| separate outlines | side by side | 0.721 (0.691 to 0.756) | 0.46 | 0.63 |
| **separate outlines** | **overlapping** | **0.746** (0.713 to 0.782) | 0.41 | 0.59 |
| separate outlines, 256 px windows seen at 2.5x | overlapping | 0.728 (0.696 to 0.765) | 0.42 | 0.57 |

- **Overlapping windows** (`sam_plat/segment.py`): a building on a window's edge used to be seen as two halves. A cut box is now dropped when another window sees the building whole. The
  finder looks at 9 windows of a 1024 px image, not 4, which costs 0.2 s; SAM's encoder, nearly all of the time, runs only on the windows that hold a building (4.08 per image on
  the 40 old pairs, against 4).
- **Zooming in did not help.** The same training cost on enlarged 256 px windows scored no better and looks nearly three times slower. Nor did pooling both finders' boxes (0.743). It is kept as
  `configs/detector-xbd-zoom.yaml` and not served.

Then once on the fresh pairs of section 7, old chain against new, everything else the same (`building-detector-xbd-more` with side-by-side windows, then
`building-detector-xbd-outlines` with overlapping ones):

| separate buildings | familiar (256 pairs, 18,687 buildings) | difference (95%) | unseen (297 pairs, 11,534) | difference (95%) |
|---|---|---|---|---|
| **grade right, of all labelled buildings** | 0.313 → **0.563** | **+0.250** (+0.184 to +0.305) | 0.382 → **0.499** | **+0.118** (+0.101 to +0.135) |
| labelled buildings found | 0.424 → 0.709 | +0.285 (+0.220 to +0.340) | 0.507 → 0.685 | +0.178 (+0.155 to +0.202) |
| returned buildings that are real | 0.768 → 0.711 | -0.057 (-0.085 to -0.029) | 0.815 → 0.751 | -0.064 (-0.078 to -0.050) |
| major or destroyed: found and flagged | 0.542 → 0.667 | +0.125 (+0.086 to +0.172) | 0.465 → 0.543 | +0.078 (+0.058 to +0.099) |
| flagged major or destroyed that are | 0.564 → 0.473 | **-0.091** (-0.124 to -0.056) | 0.572 → 0.434 | **-0.138** (-0.175 to -0.093) |

- **It is not only the yardstick.** Scored the old way, with touching buildings merged, which favours the old finder, the grade is still right more often: 0.456 → 0.549 familiar and
  0.458 → 0.547 unseen. (Fewer returned buildings match a merged region, 0.74 → 0.49 and 0.79 → 0.65, as they should not.)
- **The cost is false alarms.** More than half of the buildings flagged major or destroyed are not. Someone who wants fewer can raise the confidence slider.
- **Dense places moved most:** Palu 0.09 → 0.64, Mexico City 0.12 → 0.47. Nepal (0.23) and the Sunda tsunami (0.23) are still poor.
- **Familiar and unseen now differ** (0.56 and 0.50), where the merged labels made them look equal, and always answering "no damage" beats the grades on accuracy in unseen disasters
  (chain minus that: -0.061, -0.103 to -0.019). The classifier was the next thing to fix: section 9.

The two changes were scored together on the fresh pairs; the split between them is from validation. This was the fresh set's second use, with nothing chosen on it.
*What I kept:* look at what the labels say before buying more of them.

## 9. Too quick to say "damaged"

Section 8 left a chain whose "major or destroyed" flags were wrong more often than right. On the validation pairs, of 576 wrong flags 40% sat on something that is no building, 22% on a badly
boxed one, and most of the rest on buildings with no damage or minor damage. One cause is arithmetic: training shows the rare levels far more often than they occur, so the classifier expects damage.
Four changes, in `configs/damage-xbd-events.yaml`:

1. **"No damage" is favoured when predicting** (its log-odds raised by 2, saved with the weights). Needs no training; 2 gave the best macro-F1 on the validation pairs.
2. **Crops like the app's**: one per building, touching ones apart, cut from the finder's own box (`experiments/prepare_xbd_buildings.py`). The finder's false alarms are a fifth class in training only.
3. **The two dates vary** in light, colour, contrast and position while training.
4. **Nineteen disasters, not ten**: four more xBD shards (1.9 GB) of nine other events, with no one event giving more than a quarter of a level.

I first tried 2 and 3 alone, on ten disasters with four left out at a time: **they barely moved grading in the ones left out**. That is why I added disasters.

Adding them uses up the unseen ones, so two more classifiers were trained the same way, each without about half of the nine (`-events-a`, `-events-b`), and each unseen disaster is graded by the one that never
saw it (`experiments/score_events.py`). Same finder, same outlines, fresh pairs of section 7. "Bias only" is the old classifier with change 1:

| | familiar: before | bias only | after | after - before (95%) | unseen: before | bias only | after | after - before (95%) |
|---|---|---|---|---|---|---|---|---|
| **grade right, of all labelled** | 0.563 | 0.619 | **0.628** | **+0.065** (+0.043 to +0.088) | 0.499 | 0.581 | **0.601** | **+0.102** (+0.077 to +0.128) |
| **flagged major or destroyed that are** | 0.473 | 0.579 | **0.584** | **+0.111** (+0.065 to +0.152) | 0.434 | 0.554 | **0.653** | **+0.219** (+0.165 to +0.271) |
| major or destroyed: found and flagged | 0.667 | 0.640 | 0.621 | -0.047 (-0.077 to -0.012) | 0.543 | 0.494 | 0.516 | -0.028 (-0.064 to +0.005) |
| mean over the four levels | 0.569 | 0.541 | 0.503 | -0.066 (-0.082 to -0.045) | 0.438 | 0.405 | 0.411 | -0.027 (-0.057 to +0.000) |
| *always "no damage"* | *0.588* | | | *after is +0.040 above (+0.010 to +0.077)* | *0.561* | | | *after is +0.040 above (+0.013 to +0.074)* |

- **The grades now beat always answering "no damage"**, on both sides, which no earlier version did.
- **Most of it was the arithmetic.** On familiar disasters the retraining adds nothing I can measure to change 1 (+0.009, -0.002 to +0.023). On unseen ones it does: +0.099 (+0.049 to +0.153) of the flags' precision and
  +0.020 (+0.008 to +0.033) of the right grades. Changes 2 to 4 were scored together there, so I cannot say which did it.
- **The price is "minor".** Found and graded right: 0.50 to 0.21 familiar, 0.37 to 0.16 unseen. Minor damage is now mostly called none. Someone looking for it should use the earlier
  classifier: `make app-damage DAMAGE=building-damage-xbd-context-e4`.
- **Still poor:** Nepal (0.35 right), the Sunda tsunami (0.25; most buildings there are not found), Michael (a quarter of its severe flags are right).

This was the fresh set's third use, with nothing chosen on it. The served classifier has now seen every xBD disaster, so there is no xBD event left that is new to it: the unseen column is an estimate from its two
sisters, which saw 14 and 15 events and not 19.
*What I kept:* try the free correction before the retraining, and report it as its own column.

## 10. Looking four ways beat training on more

Section 9 left a chain that grades nearly 9 in 10 of the buildings it finds correctly, and misses 3 in 10. On the development pairs (the validation pairs, and pairs of the nine disasters this finder never trained on) hardly any
missed building was invisible to it: in new places it had seen 21% of all buildings and was not confident enough to say so, and had seen no trace of 5%.

**What did not work.**
- **More places.** If doubt is the problem, more varied training should help, as it had for grading. A finder trained on twice the tiles from 15 disasters, not 10, scored the same on four disasters
  neither had seen: F1 0.668 against 0.665 (difference -0.005 to +0.012), and the same on familiar ones (`experiments/compare_finders.py`). I stopped there and did not train the version on all 19.
- **A second opinion.** The damage classifier learned to recognise the finder's false alarms. Mixing that into the finder's confidence gained nothing reliable, and a larger share made it worse.

**What did.** The finder now looks at each image four ways (as it is, mirrored, upside down, turned a quarter), and the looks vote: matching boxes and their scores are averaged. No training, one second more per 1024 px image on
the Mac. On the development pairs F1 went 0.747 to 0.763 (+0.010 to +0.024) in familiar places and 0.690 to 0.715 (+0.018 to +0.033) in new ones. Eight looks were no better than four, nor was adding the finder above as a second voter.
Averaged scores run lower, so the app shows buildings from 0.04 less confidence than a finder's training recommends (`segment.VOTED_DOWN`), which keeps the share of false buildings where it was. On aerial photos (WHU) four looks
change nothing either way.

Then once on the fresh pairs, with nothing else changed (`experiments/score_finder.py`):

| | familiar: one look | four | difference (95%) | unseen: one look | four | difference (95%) |
|---|---|---|---|---|---|---|
| **labelled buildings found** | 0.709 | **0.728** | +0.019 (+0.014 to +0.025) | 0.685 | **0.721** | +0.036 (+0.029 to +0.043) |
| **grade right, of all labelled** | 0.628 | **0.644** | +0.016 (+0.011 to +0.022) | 0.601 | **0.632** | +0.031 (+0.025 to +0.037) |
| returned buildings that are real | 0.711 | 0.719 | +0.008 (+0.000 to +0.015) | 0.751 | 0.752 | +0.001 (-0.005 to +0.007) |
| major or destroyed: found and flagged | 0.621 | 0.633 | +0.012 (+0.002 to +0.023) | 0.516 | 0.526 | +0.011 (+0.000 to +0.023) |
| flagged major or destroyed that are | 0.584 | 0.573 | -0.010 (-0.020 to +0.000) | 0.653 | 0.644 | -0.010 (-0.027 to +0.010) |
| *always "no damage"* | *0.588* | *0.603* | | *0.561* | *0.593* | |

**It helps the count more than the triage.** Most buildings gained are undamaged, so the lead over always answering "no damage" stays at 4 points, and severe damage moves by about one.

**Minor damage: a mark, not a grade.** Favouring "minor" outright takes buildings away from "major". So the grades stay, and a building graded "no damage" with at least a 25% chance of some damage by the model's own reckoning is marked *worth checking*
(`damage.WORTH_CHECKING`, chosen on the development pairs). On the fresh pairs:

| | familiar | unseen |
|---|---|---|
| buildings marked, of those returned | 11% | 14% |
| marked ones that are damaged | 0.20 | 0.21 |
| minor damage: graded as some damage, then with the mark | 0.40 → **0.63** | 0.25 → **0.51** |
| major damage: the same | 0.59 → **0.74** | 0.43 → **0.62** |

Four in five marked buildings are false leads, so it suits someone who would sooner look twice than miss one. The 25% is not a true probability: it came out nearer 20%.

This was the fresh set's fourth use, with nothing chosen on it.
*What I kept:* test the cheap explanation of a gap before the expensive one, and stop when the first model says no.

## 11. Outside xBD, it finds buildings and misses the damage

*Expected:* somewhat lower scores than on xBD's unseen disasters. The served damage classifier had seen all 19 of xBD's, so until now only sister models had met a new one.

**The test.** Ida-BD: 87 before/after pairs of Hurricane Ida (2021) near New Orleans, 15,451 buildings outlined and graded by people under xBD's four levels. The served chain, unchanged (`experiments/score_new_disasters.py`).
Its labels are rasters, so the fresh xBD pairs are scored here against xBD's rasters too, and differ from section 10's figures.

| | Hurricane Ida | xBD familiar | xBD unseen |
|---|---|---|---|
| **labelled buildings found** | **0.85** (0.84 to 0.87) | 0.76 | 0.76 |
| returned buildings that are real | 0.70 (0.68 to 0.71) | 0.50 | 0.64 |
| grade right, of all labelled | 0.600 (0.56 to 0.64) | 0.648 | 0.678 |
| *always "no damage"* | *0.594* | *0.596* | *0.622* |
| damaged buildings graded as damaged, at any level | **0.21** | 0.57 | 0.48 |
| the same, or marked worth checking | 0.61 | 0.71 | 0.65 |
| major or destroyed: found and flagged | **0.03** (0.02 to 0.04) | 0.63 | 0.57 |

**The finder travels; the grades do not.** On Ida the grades add 0.6 points to answering "no damage" every time (95% -0.1 to +1.3), against 5 to 6 on xBD.

**Part of the 0.03 is a difference in what "major" means.** In a sample I looked at, Ida-BD's "major" is mostly a roof largely under a blue tarp or stripped, with the walls standing. xBD's is a partial collapse of wall or roof. The
0.21 does not depend on that line, and it is bad too: tarps are the plainest sign of a damaged roof there is, and the classifier mostly calls them "no damage". The structural classifier flags 0.64 of the major and destroyed, but calls
damage on 6 in 10 intact buildings. The mark earns its place here: 0.30 of marked buildings are damaged, against about 0.2 on xBD.

**The first run said 0.28, and that was the test's fault.** In one of the two areas the before images lie 7 px off the after images, and the labels follow the after images, so good outlines counted as misses. Each area's before images are now
moved by one offset, measured from the images alone (not the labels, not the predictions). I made that correction after seeing the first score. The other area needed no correction and says the same about damage (0.24 graded as damaged). The app
did not line images up when this was scored; it does now (section 12).

**Two more disasters, as a rough check.** EBD's Turkey earthquake and Texas tornadoes were labelled by a model trained on xBD and corrected by people, so they may share these models' mistakes. I meant to score the chain there, but the outlines are whole
blocks of houses, or shifted by metres, so only the grades are scored, on EBD's own outlines. Major or destroyed flagged: 0.58 of 114 for the tornadoes, 0.19 of 159 for the earthquake. The training data has several tornadoes and one earthquake.

*What I kept:* this set is for reporting only, like the fresh pairs. This was its first use. 87 pairs of one storm in one region say what can happen, not what is typical.

## 12. Lining the two images up helps the footprints, not the grades

*Expected:* that a shifted pair is graded from the wrong patch, so lining it up would raise the grades, on Ida as well.

**The grades hardly mind.** 2,464 labelled buildings from xBD validation pairs, graded as delivered and with the after image pushed further off:

| after image pushed by | grade right, left as it is | lined up first |
|---|---|---|
| nothing | 0.836 | 0.830 |
| 6 px | 0.827 | 0.832 |
| 12 px | 0.824 | 0.831 |
| 25 px | 0.822 | 0.832 |

Every difference is within about a point. The likely reason: xBD's own pairs are often a few pixels apart (more than 3 px in 71 of 128), so the classifier trained on shifted pairs. **So the shift does not explain Ida's missed damage.**

**The footprint comparison does mind.** On the 106 intact buildings of the best-aligned pairs, the share called "unchanged" goes 0.75, 0.73, 0.66, 0.48, 0.11 as the after image is pushed by 0, 3, 4, 6 and 12 px. The rest turn up as
"altered" or "gone", which is a false report of change.

**So the app now measures the shift and moves the after image when it is 4 px or more** (`sam_plat/align.py`). It recovered every shift I added, to within 1.5 px, in the 97% of pairs it trusts. The match has to be at least 0.06 at 1024 px; pairs of
different places never got past 0.031, and the page now warns about those. One shift per pair: it does not fix rotation, scale or the lean of tall buildings.

**Hurricane Laura cannot teach the classifier about tarps.** EBD has 2,514 labelled buildings for it, and I had hoped to train on them. Of 48 I looked at, all 12 "destroyed" and nearly all 12 "major" looked right; "no damage" and "minor" were worse,
with clouds or a missing building in several. But no building has a newly blue roof, against 28% of Ida's "major" ones: the images were probably taken before the tarps went up. It does show roofs stripped to the wood.

**Hurricane Delta can.** Of its 8,498 labelled buildings, 280 have a newly blue roof, in 181 images, and hardly any were blue before. All 16 I looked at were real tarps. EBD calls 261 of them "minor" and only 8 "major", where Ida-BD calls most of its
blue roofs "major", so Delta can teach that a tarp means damage, not how much. Its own "major" is mostly standing houses in flood water.

*What I kept:* measure what a flaw costs before fixing it. I was sure this one cost grades.

## 13. Two more hurricanes teach it those hurricanes, not the next one

*Expected:* Delta's tarps and Laura's stripped roofs would fix the weakness Ida showed, at little cost elsewhere.

The served classifier's recipe with 7,486 more buildings (`configs/damage-xbd-ebd.yaml`). EBD's labels are rough, so only buildings our finder also outlined were used. Whole areas of Delta were held out (1,936 buildings, 72 with a new tarp); there
the served model repeats its Ida failure, which makes them a fair stand-in. The rules were written before training (`experiments/compare_damage.py`):

| | served | new | new, quicker to say "no damage" * | rule |
|---|---|---|---|---|
| Delta: damaged buildings graded as damaged | 0.25 | **0.59** | 0.58 (served 0.26) | clearly more |
| Delta: the same, tarped roofs | 0.60 | **0.96** | 0.97 of 29 (served 0.55) | |
| Delta: intact buildings called damaged | 0.014 | 0.047, **fails** | 0.018 (served 0.015) | at most +0.02 |
| xBD validation: accuracy | 0.838 | 0.834 | 0.838 | at most -0.01 |
| xBD validation: macro-F1 | 0.622 | 0.617 | 0.605, **fails** | at most -0.01 |

\* The log-odds of "no damage" raised by another 0.5, the smallest step that kept false alarms within 1.5 points on half of the held-out areas. Its Delta figures are from the other half.

**Was the xBD loss luck? No.** Each recipe was trained twice more with other seeds, and the averages of three were judged by the same limits, fixed before the repeats ran. The new recipe keeps the extra 0.5:

| average of three trainings | served recipe | new recipe | difference |
|---|---|---|---|
| Delta: damaged buildings graded as damaged | 0.33 (0.26 to 0.40) | **0.56** (0.53 to 0.58) | +0.22 (95% +0.17 to +0.28) |
| Delta: intact buildings called damaged | 0.023 | 0.026 | +0.003 |
| xBD validation: accuracy | 0.836 | 0.839 | +0.003 |
| xBD validation: macro-F1 | 0.619 | 0.599 | **-0.020, fails** |

(In brackets, the lowest and highest of the three.) Trainings of one recipe differ by under 0.01 in macro-F1, so a loss of 0.02 is real. It is mostly minor damage: 0.16 caught before, 0.08 after. The repeats also show that the served
model is the weakest of its three on Delta, so the first table overstates what the new data adds: about 22 points, not 35.

**So the served model stays the default.** Laura and Delta hit the same region, so some Laura images may show places in Delta's held-out areas.

**As an option for hurricanes, then? One look at Ida says no.** The bar, set beforehand: clearly more damaged buildings graded as damaged, and at most 2 points more intact ones called damaged (`experiments/score_hurricane_option.py`; the first of the
three trainings, not the best):

| Hurricane Ida | served | new | difference (95%) |
|---|---|---|---|
| damaged buildings graded as damaged | 0.214 | 0.232 | +0.018 (-0.002 to +0.036), **fails** |
| the same, or marked worth checking | 0.608 | 0.506 | |
| major or destroyed: found and flagged | 0.027 | 0.075 | |
| intact buildings called damaged | 0.039 | 0.041 | +0.002 (-0.004 to +0.009) |
| grade right, of all labelled | 0.600 | 0.598 | |

A gain of 22 points on held-out areas of Delta became 2 on another storm. Held-out areas share the storm, the satellite passes, the labellers and possibly the places of the training images; I cannot say which of these mattered. This was Ida's second
use, and Ida is what pointed to tarps in the first place.

*What I kept:* write the rules down first, or I would have called this a success twice. And hold out a whole event: held-out areas of the same storm said 22 points.

## 14. Two hundred labels fixed it, until I trained the model twice more

*Expected:* that if a classifier does not carry over to a new storm, grading a small part of that storm by hand would fix the rest, and that with so few labels a small model on frozen features would beat
fine-tuning. The second was wrong. The first did not hold.

**The test** (`experiments/adapt_to_event.py`). The served classifier, which has seen neither Delta nor Laura, gets 50, 200 or 500 graded buildings from some areas of Delta and is scored on section 13's held-out ones. Two ways to adapt: a
correction learned on its frozen features (10 draws of labels), or fine-tuning all of it (3 draws). Three ways to pick what is graded. The way was chosen at 200 labels on half of the held-out areas (1,068 buildings) and judged on the other half
(868, of which 215 damaged). The rule, written first: AUROC up by at least 0.05 at 200 labels, with the 95% range above zero. Only then would Ida be looked at.

**Frozen features hardly moved:** 0.77 to 0.79 on the choosing half, even with 500 labels, where fine-tuning reached 0.89 to 0.90. What to grade mattered little: at 200 labels, random buildings, whole tiles and an even spread over the model's
ranking gave 0.85, 0.87 and 0.86, too close to separate with three draws. Fine-tuning on whole tiles was chosen. On the judging half:

| labels | AUROC | gain (95%) | damaged caught at 5% false alarms | buildings to check, worst first, to see 80% of the damaged |
|---|---|---|---|---|
| 0 | 0.806 | | 0.37 | 47% |
| 50 | 0.780 | -0.026 (-0.084 to +0.036) | 0.39 | 51% |
| **200** | **0.871** | **+0.065** (+0.041 to +0.094), passes | 0.52 | 37% |
| 500 | 0.897 | +0.091 (+0.064 to +0.119) | 0.63 | 33% |

**Then the check that undid it.** Section 13 had shown that the served model is the weakest of its recipe's three trainings on Delta, so it might simply have had the most to gain. The other two were adapted the same way, with the same labels. The
rule, again written first: the average gain of the three must still be 0.05.

| training of the served recipe | 0 labels | 200 labels | gain (95%) |
|---|---|---|---|
| served | 0.806 | 0.871 | +0.065 (+0.041 to +0.094) |
| second | 0.841 | 0.864 | +0.023 (-0.005 to +0.055) |
| third | 0.844 | 0.866 | +0.022 (-0.010 to +0.053) |
| average | 0.830 | 0.867 | **+0.037, fails** |

All three end in the same place; the served one started lower. Training again with another seed, and no labels at all, gained more than half of what 200 labels did. The range in the first table could not show this: it resamples tiles and draws of
labels, and holds the trained model fixed.

**So Ida was not looked at.** The test for it is written (`experiments/adapt_to_ida.py`: labels from one of its areas, scores on the other, both ways) and refuses to run while this check fails.

**What this does not say.** Not that labels are useless: all three rose, and 0.037 may be real. Not that 500 would fail: it was tried on the served model only, and would need its own rule. And it is one storm, whose held-out areas had been looked at before.

*What I kept:* a range describes only the luck it resamples. Repeat the training before believing a gain, and before spending a test set on it.

## 15. One aerial backbone helps a little, a bigger one not at all

The grades travel badly, and the network behind them started from ordinary photos. Would one that started from aerial images do better on a new disaster? A cheap first pass: freeze three
networks, train only a small head on each one's features of the before crop, the after crop and their difference, and score the disasters that head never saw. 12,176 buildings of the nine disasters left
out by the two sister classifiers, three seeds. Lower Puna was dropped by the rule that needs 30 damaged and 30 intact buildings, leaving eight.

The rules, set first: a backbone is worth training whole if it beats frozen ResNet-18 by 0.03 AUROC, with the range over disasters above zero, in three quarters of the disasters. DINOv3's satellite version
is worth asking for if Satlas beats DINOv2 by 0.01 in three quarters.

| frozen backbone | pretrained on | mean AUROC | against ResNet-18 (95%) | better in |
|---|---|---|---|---|
| ResNet-18 | ImageNet photos | 0.838 | | |
| DINOv2 ViT-B | web photos | 0.833 | -0.004 (-0.023 to +0.011) | 4 of 8 |
| **Satlas Swin-v2-B** | aerial images | **0.856** | **+0.018 (+0.001 to +0.034)** | 7 of 8 |
| DINOv3 ViT-L | satellite images | 0.836 | -0.002 (-0.024 to +0.024) | 3 of 8 |

- **Satlas is better, and not by enough.** It missed the 0.03, so it was not trained whole. The served recipe, ResNet-18 trained whole on far more crops, scores 0.876 on the same buildings.
- **DINOv3's satellite version did not help.** Satlas beat DINOv2 by 0.023 (+0.009 to +0.035), in 6 of 8, which passed the second rule, so I asked for DINOv3 and set its rules before scoring it: the same 0.03
  over ResNet-18 to be trained whole, and 0.01 over Satlas to be worth its size and licence. It failed both: level with ResNet-18, and 0.020 below Satlas (-0.038 to -0.001), better in 1 of 8.
- **Neither size nor satellite images alone is enough.** The two largest networks gained nothing. Satlas was trained on labelled objects, buildings among them, and DINOv3 without labels; that may be the
  difference, but this test cannot tell. Each network was also read one way only (its own pooled output), and DINOv3 might do better read otherwise or trained whole.
- **Water is still the weak spot.** Every network scored 0.61 to 0.75 on the Nepal flood and the Sunda tsunami. No hurricane was among the disasters left out, so this says little about Ida.

## 16. Averaging three trainings ranks better, and flags less

*Expected:* that averaging would take the luck out of which training is served (section 14), for no labels and no retraining.

**The test** (`experiments/average_trainings.py`). The served recipe's three trainings, which differ only in their seed, and the average of their probabilities. Scored on 5,229 buildings of Hurricane Delta and 2,257 of Laura, which none of
the three saw. Delta's held-out areas had been looked at too often to decide anything. The average is compared with the mean of the three, because the served one alone was already known to be the weakest on Delta.

The rule, written first, had three parts: rank better on both storms, by 0.01 AUROC on average; in each storm, lose at most 1 point of the damaged buildings called damaged and add at most 1 point of false alarms; lose at most 1 point on xBD.

| | Delta: mean of three | average | Laura: mean of three | average | rule |
|---|---|---|---|---|---|
| ranking (AUROC) | 0.852 | **0.865**, +0.013 (+0.011 to +0.014) | 0.799 | **0.810**, +0.011 (+0.010 to +0.013) | passes |
| damaged buildings called damaged | 0.318 | 0.306, -0.012 | 0.448 | 0.428, -0.020 | **fails** |
| intact buildings called damaged | 0.015 | 0.010 | 0.096 | 0.080 | passes |

On xBD's validation buildings accuracy and macro-F1 each rose by 0.006, which passes.

- **So it is not served.** One part failed, in both storms.
- **It is more cautious, not worse at telling them apart.** It flags fewer buildings of both kinds. That points to a shifted cut-off, which could be moved; but moving it after seeing these scores would be fitting the rule to the result.
- **Against the served model alone, little changes where luck was not involved.** On Delta the average ranks 0.025 better. On Laura, where the served training happened to be the best of the three, 0.002.
- **Two storms, one coast.** They struck weeks apart, and a model drew part of their labels. The ranges resample tiles and hold the three trainings fixed.

**The list the page now shows uses the served model alone.** It puts one image's buildings in order, which is harder than ordering a whole storm's: images differ in how much damage they have, and pooling them lets that help. One image at a time,
over the images with both damaged and intact buildings, seeing 80% of the damage takes:

| | the list | no particular order | ranking (AUROC) |
|---|---|---|---|
| Delta, 333 images | **54%** of the buildings | 75% | 0.769 |
| Laura, 242 images | **62%** | 80% | 0.801 |

These images have 6 or 7 labelled buildings in the middle case, so a list of hundreds may do better or worse.

*What I kept:* ranking and flagging are two products. An average can be right for a list that says where to look first, and still fail as a grader.

## 17. One outline in twelve is a second copy

Zooming in on the list showed a building outlined as a whole and again in two pieces. Copies are dropped only when their boxes are alike, and a piece is not like the whole. How common is it?
(`experiments/count_duplicates.py`, the 104 validation images with labels, 6,459 outlines. An outline is *inside* another if at least half of it lies in a larger one.)

- **Two images in three have at least one, and 8.1% of all outlines are extras**: part of an overlap, and matched to no labelled building. In crowded Mexico City it is 15.1%, in Hurricane Florence's images 4.3%.
- **Neither size is the safe one to drop.** Of 573 overlaps the larger outline alone is right in 45%, the smaller alone in 33%, neither in 18%, and both in 5%.
- **Clicks mostly survive.** A click in the middle of a building picks another outline for 1.9% of them.

**So they are grouped, not dropped.** Keeping only the surer of two overlapping outlines removed 453, and 122 right ones with them; raising the confidence until as many are left did about as well (F1 0.751 against 0.748, difference -0.001 to +0.007).
On the page, overlapping outlines now share one line of the list (`change.groups`): 5,893 lines for 6,459 outlines. The price: 1.3% of the lines hold more than one real building, so the page says how many outlines a line has and that they can be neighbours.
The damage counts and the GeoJSON still have every outline.

*What I kept:* look at the output as its user would. The scores had counted these as ordinary false alarms all along, and only the picture showed what they were.

## 18. Smaller lessons

- **Memory is a deliverable.** The in-cluster app was OOM-killed at 3 and 4 GiB limits on an 8 GB VM. Measured peak for a 1024 px analysis is 3.7 GiB; the
  limit is 6 GiB on a 12 GB VM, and two concurrent analyses peaked at 2.9 GiB. A ResNet-50 run stalled twice with the memory swapped out before a smaller batch
  finished, so training now prints a progress line every 50 steps and I ran it under a guard that kills a stalled run by process id.
- **Say what a metric does not mean.** The Bonn labels are partial (only roofs OpenStreetMap tags with a material), so its Dice scores outlines, never recall. The
  drift monitor says "the inputs shifted", never "the model got worse", because nothing there knows the answer.

## What I would not trust yet

- The comparisons in sections 3 to 5 rest on 40 pairs: their ranges are wide. Per-disaster numbers in section 7 come from 1 to 89 pairs each.
- **Damage grades on any new event.** On the one event outside xBD with labels drawn by people, they were worth nothing (section 11).
- Other sensors or resolutions: everything is satellite images of about 0.5 m a pixel (and WHU, HOT, Bonn for outlines).
- Grades on a new flood, tsunami or volcano: sections 7 to 9 have one unseen event of each. "Minor" damage anywhere (section 9).
- The structural classifier trained on two hurricanes, and has had no tuning.
- No real human review has been run through the feedback loop.
- The cluster deployment runs the older models and no real `train-k8s` run was done (it would train on CPU under emulation).

## Reproduce

Data downloads need your explicit say-so and disk space; the manual lists each. Then, in order:

```bash
uv run python run.py damage --stack sam-local --config configs/damage-xbd-context-e4.yaml
uv run python experiments/damage_cues.py                  # section 5
uv run python run.py damage --stack sam-local --config configs/damage-structural.yaml
uv run python experiments/score_structural.py
uv run python experiments/fetch_xbd_outlines.py           # section 8, then prepare and train as configs/detector-xbd-outlines.yaml says
uv run python experiments/evaluate_chain.py --detector building-detector-xbd-outlines --decoder sam-buildings-xbd --truth outlines   # the 40 old pairs
uv run python experiments/score_unseen.py                 # section 8; about 30 minutes, needs four more shards (see the manual)
uv run python experiments/prepare_xbd_buildings.py        # section 9; needs four other shards in .local/xbd/more
for c in events-a events-b events; do uv run python run.py damage --stack sam-local --config configs/damage-xbd-$c.yaml; done   # about 20 minutes each
uv run python -m experiments.score_events                 # about 45 minutes the first time, 5 after
uv run python -m experiments.score_finder                 # section 10; about 45 minutes the first time, 3 after
uv run python experiments/fetch_new_disasters.py          # section 11; 1.7 GB
uv run python -m experiments.score_new_disasters          # about 30 minutes the first time
uv run python -m experiments.adapt_to_event --finetune    # section 14; about 25 minutes, needs section 13's crops (prepare_ebd_buildings.py)
uv run python -m experiments.adapt_to_event --repeats     # about 6 minutes; first train configs/damage-xbd-events-repeat1.yaml and -repeat2.yaml
uv run --with "torch==2.15.0" --with torchvision python -m experiments.compare_backbones   # section 15; needs Satlas, DINOv2 and DINOv3 (access on request) in the Hugging Face cache
uv run python -m experiments.average_trainings           # section 16; about 2 minutes, needs section 14's tiles and trainings
uv run python -m experiments.count_duplicates            # section 17; about 11 minutes the first time, seconds after
```

Sections 3 to 7 were measured before the windows overlapped, and sections 3 to 9 with one look, so rerunning them now gives slightly better figures than those printed.

The tests (`make test`) run on tiny random models and need no data or network.
