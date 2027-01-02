# sam_plat manual

The full reference: every pipeline, config, result and caveat. The short version is the [README](../README.md); the
measurements and what they taught are in [evaluation.md](evaluation.md), the models in [model-cards.md](model-cards.md) and the
data and licences in [data-and-licenses.md](data-and-licenses.md).

ZenML platform for fine-tuning and serving Segment Anything (SAM) models, built
from earlier SAM experiments. It runs entirely on one Mac, and the same pipelines run on
Rancher Desktop's k3s cluster. `infra/ci/kind-cluster.yaml` is kept for CI (GitHub Actions + kind).

## Quick start

Everything runs on your Mac. No cluster or Docker needed.

```bash
make stack         # register the local stack (asks for a HF token; Enter skips it)
make smoke-local   # check it works
make train-local   # fine-tune the SAM decoder on aerial buildings (about 30 minutes, 6 GB download)
make app           # browser app: drop in an image, see the buildings (after training)
make dashboard     # ZenML UI in the background; `make dashboard-stop` when done
make mlflow-ui     # training metrics at http://127.0.0.1:5050
make test          # offline tests
make help          # everything else
```

No Hugging Face token is needed for the default dataset.

Runs and artifacts are kept in ZenML's own directory on this Mac, MLflow metrics in `.local/`.

## Cluster (optional)

For practising how the same pipelines run on Kubernetes. It does not use the Mac's GPU,
so training is slower than locally. Run on Rancher Desktop: the smoke pipeline (pods built from
this project, artifacts and metrics through the cluster's S3 and MLflow) and the app below. A real
`train-k8s` run has **not** been done: it would train on CPU, under emulation, on a downloaded dataset.

Prereqs: Rancher Desktop with Kubernetes on, the dockerd (moby) engine, at least 8 GB of
memory, and x86 emulation for the amd64-only ZenML server image (VZ + Rosetta is the fast
option on Apple Silicon). helm ships with Rancher Desktop.

```bash
make up            # cluster services; prints a one-time /etc/hosts line on first run
make stack-k8s     # connect to the cluster's ZenML server (it runs without a login); secrets, bucket, stacks
make smoke-k8s
make train-k8s
uv run zenml logout   # back to the local setup
```

The cluster's ZenML server is a separate store: its runs and models are not the local ones.

### Serving the app from the cluster

```bash
make promote-models   # copy the production models the app serves from the local registry into the cluster's
make deploy-app       # build the image, run the app and a weekly drift job; http://localhost:8765
make undeploy-app     # take them down; the volume (corrections, monitoring log, model cache) stays
```

- `promote-models` reads which models to copy from `infra/app/app.yaml`, so it can't disagree with what the app loads. Each arrives
  as a new production version of the same name with its original metadata plus `promoted_from`; running it again changes nothing.
  The detector also carries its monitoring reference (measured here, where the dataset is), because the cluster has no dataset.
  It copies models, it doesn't judge them: what is production locally becomes production in the cluster.
- The app runs on CPU in one pod with its corrections and monitoring log on a volume, and loads its models from the cluster's registry. There are
  no sample images (no datasets in the cluster): upload your own. It has no login, and the port is forwarded to this machine only.
- The weekly `sam-monitor` job (Mondays 06:00 UTC; `kubectl -n sam-app create job --from=cronjob/sam-monitor now` to run it now)
  runs the `monitor` pipeline against that log on the `sam-k8s-jobs` stack and writes the report to the cluster's ZenML server.
- **Memory:** the app holds about 1.3 GB idle and peaks at about 3.7 GB analysing a 1024 px image on CPU (measured in the pod from
  `/sys/fs/cgroup/memory.peak`; one analysis takes about 19 s). It was OOM-killed at 3 and 4 GiB limits on the default 8 GB Rancher Desktop VM,
  so the VM here is set to 12 GB (Preferences, Virtual Machine, or `rdctl set --virtual-machine.memory-in-gb 12`) and the limit is 6 GiB.
  On a smaller VM it will not stay up while analysing.

## Layout

```
Makefile                 entry points
run.py                   uv run python run.py <pipeline> [--stack S] [--config F] [--no-cache]
configs/<pipeline>.yaml  pipeline parameters only
sam_plat/
  cli.py                 picks runtime settings from the active stack, runs the pipeline
  platform.py            reads infra/platform.env; image/k8s settings, secrets
  pipelines/             @pipeline definitions: smoke, train, detector, damage
  steps/                 @step implementations
  data/                  box prompts per region, pre-encoded images (no ZenML imports)
  modeling.py            decoder training, evaluation, ONNX export (no ZenML imports)
  detection.py           building detector (RT-DETR): training, evaluation, weights (no ZenML imports)
  segment.py             detector + SAM on one image of any size (no ZenML imports)
  damage.py              damage classifier (ResNet-18 on before/after crops): data, training, scoring (no ZenML imports)
  change.py              pair buildings between two dates: unchanged / altered / removed / added (no ZenML imports)
  vector.py              masks to simplified GeoJSON polygons, GeoTIFF coordinates (no ZenML imports)
  assess.py              compare two dates and grade each building (no ZenML imports)
  feedback.py            building corrections made in the app: edit state, the log, precision/recall from reviews, export (no ZenML imports)
  monitoring.py          per-image numbers the app logs, and the drift comparison against a reference (no ZenML imports)
  damage_feedback.py     damage grades corrected in the app: label masks, confusion and intervals from reviews, export (no ZenML imports)
  web.py                 the browser app's server (see Browser app); its page is built from frontend/ (React, TypeScript) into sam_plat/static
infra/
  platform.env           single source of truth: versions, hosts, ports, namespaces, names
  lib.sh                 shared bash helpers (preflight, version check)
  up.sh / down.sh        converge / purge the cluster services
  docker/Dockerfile      pipeline image, installed straight from uv.lock
  docker/Dockerfile.app  the browser app and monitor job: the same locked dependencies plus the code
  app.sh                 build, push and deploy the app (make deploy-app)
  promote_models.py      copy the production models the app serves into the cluster's registry
  app/                   kustomize bundle for the app: namespace, volume, Deployment, Service, weekly monitor CronJob
  register_stack.py      idempotent ZenML stacks: local by default, --cluster for sam-k8s
  k8s/                   kustomize bundle: namespaces, SeaweedFS, MLflow, CoreDNS rewrites, image pins
  helm/zenml-values.yaml ZenML server chart values
  ci/kind-cluster.yaml   kind config for CI
experiments/              sweeps, cross-validation, test scoring (see Experiments)
tests/                   run on a throwaway ZenML store, never your real one
```

## How the cluster fits together

| Service | URL (same on the Mac and in pods) | Runs as |
|---|---|---|
| ZenML server + dashboard | http://zenml.sam.test:8080 | helm release `zenml`, ns `zenml` |
| S3 artifact store | http://s3.sam.test:8333 | SeaweedFS, ns `sam-infra` |
| MLflow | http://mlflow.sam.test:5050 | ns `sam-infra` |
| Container registry | localhost:5001 | docker container `sam-registry` |
| Pipeline pods | n/a | ns `zenml-runs` |

- **One URL per service.** ZenML gives every pipeline pod the server URL the client
  used. So `/etc/hosts` maps `*.sam.test` to 127.0.0.1 on the Mac, and CoreDNS rewrite
  rules map the same names to Service DNS names inside the cluster. The rules use names,
  not ClusterIPs, so recreating a Service doesn't break DNS.
- **One place for settings.** `infra/platform.env` feeds bash, Python and the Makefile.
  `tests/test_infra.py` fails if the k8s manifests drift from it, and `up.sh` refuses to
  run if uv.lock's zenml doesn't match the server chart version.
- **Runtime settings come from the stack.** `run.py` looks at the active stack's
  orchestrator. On Kubernetes it adds the image settings and pod resources, so the wrong
  config can't be used. `configs/` only holds pipeline parameters.
- **Images come from the lockfile.** `infra/docker/Dockerfile` runs `uv sync --frozen`, so
  pods get the versions you tested, with CPU-only torch and no dev deps. Project code is
  fetched at run time, so code edits don't rebuild the image; dependency changes do.
  ZenML's own requirement installation is off, so a new integration's packages must be
  added to `pyproject.toml` (a test checks the current ones).
- **Credentials.** S3 keys and the ZenML secrets-store encryption key are generated by
  `up.sh` into cluster secrets. Steps get `HF_TOKEN` from the ZenML secret `hf`. Nothing
  credential-like lives in the repo. To rotate the HF token: `HF_TOKEN=... make stack-k8s`
  (or `make stack` for the local one).
- **Lifecycle.** `make up` converges (safe to re-run). Quit Rancher Desktop to stop and
  keep data. `make purge` deletes everything after a typed confirmation.

## Training

```
encode_dataset -> train_decoder -> evaluate_decoder -> export_onnx -> promote_if_better
```

Only SAM's mask decoder is fine-tuned, for one class of a semantic segmentation dataset,
with one box prompt per connected region of that class.

- **Encode once.** The vision encoder is frozen, so each image goes through it a single
  time and training runs on the cached embeddings. Epochs take seconds, and changing
  `epochs` or `learning_rate` reuses the encoding step.
- **Splits are stretches, not random.** Train is the first `n_train` matching images, then
  a gap, then `n_val`, so neighbouring video frames don't end up on both sides. If a
  dataset has its own split, set `val_split`; then `shuffle_buffer`, or `streaming: false`
  to download everything and sample evenly.
- **Promotion gate.** A version becomes `production` only if its Dice beats base SAM by
  `min_dice_gain` and also beats the current production decoder on the same images.
  Dice and IoU are per region on SAM's 256x256 grid, with tight boxes.
- **Export.** `decoder_onnx` is the prompt encoder + mask decoder
  (`image_embeddings`, `input_boxes` -> mask logits). It is checked against PyTorch on the
  validation images. The vision encoder is the unchanged base model.

Configs (pick one with `run.py train --stack sam-local --config <file>`):
- `configs/train.yaml` (default): aerial building footprints,
  `hotosm/vhr-building-segmentation`. Open, no token. Imagery CC-BY 4.0 (OpenAerialMap),
  labels ODbL 1.0 (OpenStreetMap): credit both.
  About 30 minutes on a Mac, after a one-off 6 GB download (it samples from every mapping
  project). Dice 0.863 on 150 validation tiles (base SAM 0.822). On 300 held-out test tiles
  from unseen projects: **0.862**, against 0.799 for untrained SAM.
- `configs/train-large.yaml`: the default with the larger SAM encoder (`sam-vit-large`), under
  its own registry name. It looked better on validation (0.869 against 0.863) but on the test
  tiles it scored 0.863 against 0.862: no real gain for a 2x slower encode and a 3x bigger
  encoder to serve, so the default stays. A decoder only works with the encoder it was
  trained on.
- `configs/train-roofs.yaml`: 50 photos of single roofs (`Sai150/roof-top-dataset`, MIT; the
  card doesn't say where the imagery comes from). Untrained SAM already scores Dice 0.969
  with a box, and fine-tuning adds about +0.01 (0.979, 5-fold cross-validation, 95% range
  +0.004 to +0.016). With 50 images the pipeline's own validation is only 15 images and
  noisy: for a trustworthy number run `experiments/crossval.py`.
- `configs/train-whu.yaml`: WHU Building, 0.3 m aerial photos of Christchurch, NZ, much
  sharper than the default's. First run `uv run python experiments/prepare_whu.py` (downloads
  a 2,200-tile sample, 1.4 GB). On 317 held-out test tiles: **0.943 Dice, against 0.909 for
  untrained SAM** (+0.034, 95% range +0.032 to +0.035). Same city and imagery source as its
  training tiles, so this does not show how it does elsewhere. The HOT-trained decoder
  scores 0.900 on the same tiles, *below* untrained SAM.
- `configs/train-bonn.yaml`: Bonn Roof Material, 384 px Maxar aerial tiles of Bonn, Germany, with roof
  outlines from OpenStreetMap (figshare, 189 MB, no license listed: check the upstream terms). Download and
  extract it into `.local/datasets/bonn-raw/`, then `uv run python experiments/prepare_bonn.py`. The download's own
  split leaks (96 of its 113 test tiles share pixels with a training tile), so the script re-splits by map area and
  drops overlapping tiles: 421 train, 94 validation, 127 test tiles after filtering. On the test tiles, scored with
  boxes of the labelled roofs: **0.869 Dice, against 0.685 for untrained SAM** (+0.184, 95% range +0.173 to +0.194)
  and 0.819 for the WHU decoder (+0.049 over it, +0.044 to +0.055). The labels are partial (only roofs OpenStreetMap
  tags with a material), so this scores how well a given roof is outlined, never how many roofs are found. The
  intervals resample tiles, and neighbouring test tiles still overlap each other, so they are somewhat narrow.
- `configs/train-sidewalk.yaml`: `segments/sidewalk-semantic`, flat-sidewalk. **Gated**:
  accept its terms on its Hugging Face page with the account whose token you give
  `make stack`.
- `configs/train-foodseg.yaml`: a small open dataset, for a quick check that a stack works.

**Train on imagery that looks like what you will run on.** Decoders did not transfer between
these datasets: the HOT decoder is worse than untrained SAM on WHU (-0.009) and on the close-up
roofs (-0.013), and the WHU decoder is worse than untrained SAM on the roofs (-0.022). The WHU decoder does carry
over to Bonn's aerial roofs, at a similar scale (+0.135 Dice over untrained SAM), and a decoder trained on Bonn adds +0.049 more.

### Detector: SAM's boxes without ground truth

SAM needs a box per object, and a trained decoder is only as useful as the boxes it is given.
`make train-detector-local` (or `uv run python run.py detector --config configs/detector-whu.yaml`)
fine-tunes a small RT-DETR (Apache-2.0, 20M parameters) to supply them:

```
sample_tiles -> train_detector -> evaluate_detector -> promote_detector_if_better
```

It is promoted if its F1 (boxes matched at IoU 0.5, at its best confidence) reaches `min_f1` and
beats the production detector. The run metadata keeps that confidence as `confidence_threshold`:
use it when serving. Like decoders, a detector does not transfer between imagery, so use one
registry name per dataset (`building-detector`, `building-detector-whu`). It is not exported to
ONNX. Training takes about 15 minutes on the Mac.

On 100 held-out WHU test tiles (union Dice of all buildings on a tile, the same tiles for every row):

| Boxes from | with the WHU-tuned decoder |
|---|---|
| Gemma 4 (8B vision LLM, via Ollama) | 0.228 |
| OWLv2, zero-shot ("house roof", confidence 0.1) | 0.830 |
| **The trained detector** (confidence 0.6) | **0.854** (95% range 0.818 to 0.881) |
| True boxes (an upper bound: it is told where everything is) | 0.918 |

The detector finds 91% of the buildings and 91% of its boxes are right. Same caveat as the decoder:
the test tiles come from the imagery it was trained on. `experiments/llm_compare.py` produced the
table; `experiments/predict_detector.py` runs a registered detector for it.

Use a separate `model.name` per base model and class. Don't set `enable_cache` in a run
config: it overrides the steps that must never be cached.

Locally, training uses the Mac's GPU. On the cluster it runs on CPU, and a step peaks around
3 GB with a few dozen images, about 5 GB with the default's 750. GPU training would be a ZenML step operator with its own
CUDA image (`[tool.uv.sources]` pins Linux torch to CPU).

## Browser app

```bash
make app          # http://localhost:8000 (one image; make app-damage adds before/after)
make app DETECTOR=building-detector DECODER=sam-buildings   # other registry names
```

Drop in an aerial image (or click one of the sample tiles) and it outlines the buildings. It loads
the `production` version of the detector and the decoder from the registry of the active stack, so
promote a new model and restart. The confidence slider starts at the threshold that scored best on
the detector's validation tiles; moving it re-runs only SAM's decoder, so it answers in under a
second. Boxes can be overlaid, the mask downloaded as a PNG, the outlines as GeoJSON, and holding Space
shows the original. The GeoJSON polygons are simplified to a few vertices per roof; for a GeoTIFF with
a simple north-up transform they carry its coordinates (and `crs`), otherwise image pixels.

### Feedback: fix mistakes and keep the corrections

In the one-image mode, a "Fix mistakes" panel lets you correct what the finder got wrong:

- **Add**: drag a box around a building it missed; SAM draws the outline inside your box. (A box, not a click: the decoder was fine-tuned on box prompts.)
- **Remove**: click a building that isn't one.
- **Undo** steps back through both. The mask, the count and the GeoJSON download follow your edits.
- **Mark this image as reviewed**: says the buildings now on screen are right. This is the button that makes the corrections measurable.

Corrections are written to `.local/feedback` (`--feedback DIR` to change it, `--no-feedback` to write nothing), on this computer only. The image is copied there the first time you correct or review it:

```
events.jsonl           one line per add / remove / undo / review, with the model versions and confidence
images/ added/ reviews/   the picture, each drawn-in mask, and the final building mask of each reviewed image
```

The loop, and where each part stops:

1. **Capture**: the app, as above.
2. **Measure**: `make feedback-report` turns the reviewed images into precision and recall (intervals from resampling whole images, shown from five images), a table by confidence threshold, and plain-language suggestions: are the false alarms as confident as real buildings (a threshold can't fix those), are the misses small ones, do the reviews mix detector versions.
3. **Retrain**: `make retrain-detector-local` exports the reviewed images and runs the `detector-feedback` pipeline (`configs/detector-feedback.yaml`). It trains on the original tiles plus the reviewed ones (each reviewed training tile counted twice, `feedback_repeat`), and picks the best epoch on the original validation split.
4. **Gate**: the candidate is scored next to the production detector on two held-out sets, and replaces it (same registry name, so the app serves it on its next start) only if all three hold:
   - it reaches `min_f1` on the fixed `test` split of the original data, which training never touches;
   - it loses no more than `tolerance` (0.01 F1) there, so it hasn't traded the original task for the new one;
   - it beats production on the validation tiles of the *reviewed* images, and there are at least `min_feedback_tiles` (20) of them. Below that the run still trains and reports, but never promotes: a handful of tiles can't tell better from lucky.

   The run records why it did or didn't promote (`promotion_reason` in the model version's metadata). The ZenML cache keys on a fingerprint of the exported files, so new reviews retrain and unchanged ones are reused.

What it can and can't tell you:

- Only **reviewed** images count. An image you merely clicked on says nothing about the buildings you left alone, because people fix what they notice.
- Reviewed images are the ones you chose, so the numbers describe those images. They point at what to fix; the held-out test set stays the measure, and feedback never goes into it.
- Recall here is among what the detector offers at the review confidence. A building under that line was never shown, so a miss the model didn't even propose at all is counted only if you drew it in.
- The reviewed tiles are small in number and hand-picked, which is why they are added to the original data, not trained on alone, and why the gate needs the original test split to hold.
- Most of a reviewed image is the model's own output, kept: training on it mostly reinforces what the detector already does. The new information is in what you removed (now background) and drew in (now buildings).
- A building the detector offered below the confidence you reviewed at, and you didn't draw in, becomes background in the export, so it teaches the detector to miss it. Review at the detector's own best confidence (the slider's starting point) or lower, so that little is hidden.
- The fixed `test` split is reused at every gated run. Each use makes it a slightly weaker yardstick (a candidate that happens to suit it gets through); after many retrains, cut a fresh test split.
- Run once on simulated reviews, not yet on real ones. `experiments/simulate_review.py --kind buildings` stood in for a person on 100
  `hold` images no model had seen (xBD's footprints; `configs/detector-feedback-xbd-sim.yaml`): at the app's confidence of 0.60 the
  report found precision 94% and recall 77% by region, the reviewer removed 194 false alarms and drew in 895 missed buildings,
  and the export gave 304 train and 96 validation tiles (44 validation tiles with a building, over the gate's 20). The retrain
  **was not promoted**: on the 74 fixed test tiles it scored F1 0.652 against production's 0.646 (inside the tolerance), but on the
  reviewed validation tiles 0.768 against production's 0.793, so the gate refused it ("no gain on the reviewed images"). Training
  from the base model again on 1,500 tiles plus 304 reviewed ones gained nothing measurable (+0.006 on the test tiles, -0.025 on the reviewed ones). Why was not
  investigated (a different random start can differ from production by itself, so one run says little). The loop works end to end; it
  did not find a better model here.

### Feedback on damage grades

The same loop, for the damage classifier, in the "Before / after" tab. A "Fix grades" panel lets you pick a
grade (no damage, minor, major, destroyed) and click each building that deserves it; the overlay, legend and
GeoJSON follow, and corrections survive moving the confidence slider. "Mark these grades as reviewed" says the grades
now shown are right (the buildings you left alone count as agreed with, and only then). It writes both images, one
label image (damage level + 1 on each building) and a record of every building with the classifier's grade, its
confidence and the final grade to the same `.local/feedback` folder.

1. **Measure**: `make feedback-report` adds a damage section: how often the grade was changed, accuracy and macro-F1 with intervals
   (resampling whole comparisons, shown from five), the confusion matrix of reviewer against classifier, and findings (the commonest
   confusions, whether it grades too harshly or too gently, whether its wrong grades are less confident than its right ones).
2. **Retrain**: `make retrain-damage-local` exports the reviewed comparisons as xBD-format pairs (`experiments/export_feedback.py --kind damage`)
   and runs the `damage-feedback` pipeline (`configs/damage-feedback.yaml`): the original training buildings plus the reviewed ones
   (twice over), best epoch on the original validation pairs.
3. **Gate**: the candidate replaces the production classifier (same registry name) only if all of these hold:
   - it reaches `min_macro_f1` on the 40 held-out xBD `test` pairs, which training never touches;
   - it loses no more than `tolerance` (0.01 macro-F1) there;
   - on the reviewed comparisons' held-out buildings, there are at least `min_feedback_buildings` (200) of them, production disagrees
     with the reviewers on at least `min_feedback_errors` (10) of them (otherwise there is nothing for a gain to show on), and it beats production's macro-F1.

   It must read the same crops as production (`crop_size`, `context`): the gate scores both on the same pre-cut crops, so a mismatch
   would understate production and the run stops with a message instead. The damage pipeline's own evaluation got the same check.

**Run once, with a simulated reviewer.** Only a handful of real corrections exist, so the loop was exercised with
`experiments/simulate_review.py`: xBD's true labels standing in for a person, on 100 pairs of the `hold` split (never
used by any model), entered through the running app's own endpoints (`configs/damage-feedback-sim.yaml`). It is a test of the
loop, not evidence about real users. Of 2,875 buildings shown, 2,087 had a labelled partner, and the classifier's grade was
right on 79% of those (the report's 84.7% counts the unmatched ones as agreed with); 439 grades were corrected. The export gave
2,167 training and 564 validation buildings. The retrain then **was not promoted**: its macro-F1 on the 40 held-out
pairs fell from 0.761 to 0.739 (the gate allows 0.01), and on the reviewed validation buildings it scored 0.727 against
production's 0.782. Minor-damage recall fell from 0.62 to 0.42. So correct feedback from 77 pairs, trained in twice, did not make
the classifier better, and the gate said so. A run that trains from the ImageNet start again can differ from production by
seed alone; fine-tuning the production weights at a low rate, or averaging several seeds, would be the next thing to try. The
rejected run stays in the registry as a non-production version for inspection.

Caveats beyond the building ones: the label for an untouched building is the classifier's own grade, so a mistake nobody noticed is
learned as right (the corrections are where the new information is); touching buildings are kept apart in the label image by
shrinking each mask a pixel, so a very small building can still merge with its neighbour; and the 40 `test` pairs, which already chose
the current settings, now also gate every retrain, so they are a weaker yardstick with each use.

### Monitoring: is the app seeing images unlike the training data?

The app writes one line per image you upload to `.local/monitor/predictions.jsonl`: nine numbers (brightness, contrast, colour
saturation, sharpness, image size, buildings found per megapixel, their average confidence, their typical width, and the share of
candidates below the operating confidence), the detector version and the time. Never the image, its name, or where it came from.
The app's built-in sample images are logged as `sample` and ignored. `--no-monitor` turns it off; a failure to write never
affects an analysis.

`make monitor` (the `monitor` pipeline, `configs/monitor.yaml`) profiles up to 150 held-out images with the **production** detector, the
same way the app does (cached per detector version), and compares each number's distribution with the uploads that detector handled in
the last 30 days. It writes a report page and the numbers to the ZenML run and prints the verdict. It never retrains or promotes.

- A number is flagged only if the shift is statistically real (a two-sample Kolmogorov-Smirnov test, with the bar raised for checking nine
  numbers at once) **and** big enough to matter: `watch` from a KS statistic of 0.2, `drift` from 0.4. KS is the largest gap between the two
  distributions (0 the same, 1 no overlap). Nothing is judged below 30 uploads.
- It was checked on the held-out xBD test images against the 128-image reference. The same kind of images: `ok`. Darkened and shrunk: `drift`,
  naming size, brightness, contrast, sharpness and the drop in confidence. The post-disaster images (a real difference): `watch`, on a lower
  average confidence. With nine numbers checked, an unchanged input still has a few percent chance of a false `watch`.
- A shift means the inputs or the detector's behaviour changed, **not** that it got worse: nothing here knows the right answer. The reviews in
  the app measure that (Feedback, above). Read a shift as "these uploads"; twenty similar uploads from one person are twenty rows.
- Only the detector is monitored. The damage classifier is not (it sees the same images, so input drift shows up here, but its own
  predictions are not profiled yet). The log lives where the app runs: on another machine, point `monitor_dir` at its copy.

### Retraining: when is it worth it, and on a schedule

`make retrain-check` answers "should I run a retrain?" for the building detector and the damage classifier, and changes nothing. It
re-exports the reviews and reports, per model, one of two things:

- **RETRAIN**: enough reviewed data lands on the validation side for the promotion gate to judge a gain (20 tiles; for the classifier 200
  buildings of which reviewers changed at least 10), and the reviews differ from the last attempt.
- **WAIT**, with the reason: nothing reviewed, too little for the gate (with a rough "about N more reviews at this rate"), reviewers
  changed too few grades for a gain to show, or no new reviews since the last attempt (the same data gives the same model). Attempts and
  their outcomes are kept in `.local/retrain-state.json`.

Drift from `make monitor` is shown beside the verdict but never starts a retrain: it has no labels, so retraining on it would be
retraining on nothing. Its use is to tell you the reviews you have may predate a change, so review some recent uploads.

`make retrain-check-run` also runs the recommended retrains. That is safe to schedule: a run that finds no gain leaves production alone
(the gate), and the state file stops it repeating itself. A failed run is recorded, doesn't stop the other model, and makes the command exit 1.
For example, weekly on Mondays at 06:00 with cron:

    0 6 * * 1  cd /path/to/sam_plat && make retrain-check-run >> .local/retrain-check.log 2>&1

### Before / after mode

```bash
make app-damage   # http://localhost:8000, with a "Before / after" tab
```

Starts the app with the xBD detector, the SAM decoder and the damage classifier (`DETECTOR_XBD=`, `DECODER=`
and `DAMAGE=` pick other registry names). In the "Before / after" tab, choose two images of the same
place and size (or click one of eight sample pairs from the held-out test set), and every building in
the before image is outlined in a colour for its predicted damage: green no damage, yellow minor, orange
major, red destroyed; buildings that appear only in the after image are blue. The legend gives counts
and shares, plus how many footprints are unchanged, altered or gone. A wipe slider under the image
slides between the two dates, the confidence slider re-grades live, and the GeoJSON download carries each
building's damage level and footprint change. Grading is only as good as the models behind it: see the
scores above, and the classifier was trained on xBD imagery, so it is not meant for other sources. The
images must be the same size. If the after image is 4 to 40 px out of line it is moved to match, the page says so, and the GeoJSON stays in the before image's
coordinates. If no shift makes the two match (two different places, a rotation, another scale), the page warns that the results can't be trusted.

Images larger than 512 px are cut into overlapping 512 px windows (the size the models were trained
on); each is detected and encoded once, duplicate boxes in the overlaps are merged, and the masks
are stitched. Limits: 4096 px on the longest side, 40 MB per upload, the last four images held in
memory. It listens on localhost only and has no login, so don't expose the port. The models only
know the imagery they were trained on (WHU: 0.3 m/pixel), so results on a very different scale
will be poor. Sample tiles come from `.local/datasets/whu`; without it the app just has no samples.

## Change and damage (xBD)

`sam_plat/change.py` compares two co-registered images of one place: both go through the building
finder, and buildings are paired across dates by mask overlap (unchanged, altered, removed, added).
It needs no labels. `experiments/change_xbd.py` asks how much of a building's damage that shows,
on [xBD](https://xview2.org/) (Gupta et al. 2019; license CC BY-NC-SA 4.0, so non-commercial). Data:
one 465 MB shard of the Hugging Face mirror `kshitijrajsharma/xview2-xbd` (156 pairs, 10 disasters),
in `.local/xbd`; `experiments/prepare_xbd.py` cuts it into before-event tiles and splits by pair
(100 train / 16 validation / 40 held out), and `configs/detector-xbd.yaml` trains a detector on them.

The WHU detector doesn't carry over: on xBD's satellite imagery it reaches F1 0.50 (0.91 on WHU), and
a detector trained on 214 xBD tiles reaches 0.63 on validation. Scoring the 40 held-out pairs
(1,428 buildings in 8 disasters; the finder located 68% of them in the before image), AUROC of
"changed" at telling damaged buildings from undamaged ones:

| damage | footprint changed | detected pair changed | pixels changed |
|---|---|---|---|
| destroyed vs no damage | 0.80 | 0.81 | 0.70 |
| major or destroyed vs no damage or minor | 0.67 | 0.71 | 0.60 |
| any damage vs none | 0.68 | 0.71 | 0.58 |

(0.5 is chance.) The footprint score is 1 minus the overlap of the true footprint with the nearest
building found in the after image; "detected pair" uses the finder's own before/after pairing; "pixels"
is the colour difference inside the footprint, no model. Footprints see destruction, not the middle: a
roof torn off in place, or rubble the finder still calls a building, looks unchanged, and an
imperfect detector makes some undamaged buildings look changed (their mean score is 0.62, not 0).
Per disaster the destroyed-vs-undamaged AUROC runs from 0.61 (Harvey, 5 destroyed) to 0.93 (Michael,
5 destroyed); only Palu has many of both (149 and 202). These are 40 pairs with no confidence
intervals, so treat the second digit as noise. Grading damage properly needs a classifier on each
building's before and after crops, which is what the next section builds.

### Damage classifier

`make train-damage-local` trains the served classifier, `building-damage-xbd-events` (`configs/damage-xbd-events.yaml`), on crops that `experiments/prepare_xbd_buildings.py` cuts first
(about 6 minutes; needs the outlines, and `tier3-00002` to `tier3-00005-of-00021` of the xBD mirror, 1.9 GB, in `.local/xbd/more/`). Results: [evaluation.md](evaluation.md), section 9. Its extra settings are
`precut` (read those crops), `exclude` (leave disasters out), `varied` (each date its own light and position) and `undamaged_bias` (favour "no damage" when predicting; saved with the weights).
The rest of this section is about the classifiers before it, which train straight from the pairs.

`uv run python run.py damage --config configs/damage-xbd-context-e4.yaml` runs
`sample_buildings -> train_classifier -> evaluate_classifier -> promote_classifier_if_better`. Each
building is cut out of both images (a window `context` times its size, at least 40 px, resized to `crop_size` px; the default is 1.6x at 64 px, the best config uses 2.5x at 96 px) and one
shared ResNet-18 reads both crops; a small head sees the two feature vectors and their difference and
outputs xBD's four levels. The loss is weighted by the inverse square root of each level's frequency, and
training keeps at most `max_per_class` buildings of each level (most are undamaged). Promotion needs a
validation macro-F1 above `min_macro_f1` and above the production version's. Optional `jitter` gives
each crop its own brightness and contrast change.

Data: `experiments/prepare_xbd_pairs.py` pools every shard in `.local/xbd` into pair datasets: the 40
held-out test pairs the detector never saw, and everything else split into train and validation. With
the test shard and 9 of xBD's 17 train shards (4.9 GB downloaded, 1,471 train / 128 validation pairs,
5 GB prepared) an 8-epoch run takes 15 to 37 minutes on the Mac, depending on crop size. `configs/damage-xbd.yaml` is the first, smaller
run (561 train pairs, 3 shards), kept for comparison. The crop settings
are saved with the weights, so serving cuts buildings out the way training did.

`experiments/score_damage.py` on the 40 held-out pairs (1,428 buildings, 8 disasters), true footprints
unless noted:

| | accuracy | macro-F1 | destroyed vs no damage (AUROC) | major or destroyed vs rest (AUROC) |
|---|---|---|---|---|
| footprint change only (above) | | | 0.80 | |
| 561 train pairs (`building-damage-xbd`) | 0.73 | 0.70 | 0.98 | 0.92 |
| 1,471 train pairs (`-more`) | 0.78 | 0.73 | 0.98 | 0.94 |
| 1,471 pairs + colour jitter (`-more-jitter`) | 0.78 | 0.73 | 0.99 | 0.93 |
| 2.5x window at 96 px, 8 epochs (`-context`) | 0.80 | 0.76 | 0.99 | 0.95 |
| same, 4 epochs (`-context-e4`) | 0.80 | 0.76 | 0.98 | 0.95 |
| `-context-e4`, buildings the finder found (68% of them) | 0.80 | 0.75 | 0.98 | 0.96 |

Nearly tripling the data helped; jitter made no measurable difference (it scored higher on validation
and the same on test, so the gap is noise). Showing more of the surroundings (a 2.5x window at 96 px)
helped again: macro-F1 0.73 to 0.76 and minor-damage recall 0.45 to 0.56-0.62, with no bigger model.
Validation macro-F1 peaked by epoch 2 in the 8-epoch run, and 4 epochs scores the same on test in half
the time (18 against 37 minutes), hence the default. Recall by level for `-context-e4`: no damage 0.78,
minor 0.62, major 0.81, destroyed 0.93. The result is uneven across disasters: Palu tsunami (356
buildings, 149 destroyed) reaches 0.89 to 0.94 accuracy, Florence 0.86 to 0.90 and the fires 0.90 to
0.94, but Michael is at 0.59 to 0.62 and Harvey at 0.72; without Palu the set scores 0.77 accuracy
and 0.74 macro-F1. Harvey has 5 destroyed buildings and none are found. Validation macro-F1 (0.64) is lower than test
because the 128 validation pairs hold few buildings of the middle levels, so don't compare the two.
A ResNet-50 backbone (`configs/damage-xbd-context-e4-r50.yaml`, batch 16) scores no better on the 40 held-out
pairs: accuracy 0.795 against 0.796, macro-F1 0.747 against 0.761, minor-damage recall 0.48 against 0.62, destroyed
against no damage AUROC 0.975 against 0.984 (validation macro-F1 0.62 against 0.64). The two are inside each other's
noise, so the bigger model buys nothing here, and it takes 49 minutes instead of 18. It was still improving slowly at
epoch 4, so a longer run or a different learning rate might close the gap; it was not tried. Two earlier attempts at
batches 64 and 32 stalled with the memory swapped out, most likely because Rancher Desktop's VM held most of this 18 GB Mac's RAM
and the run needs about 9 to 11 GB. Training now prints a progress line every 50 steps, so a stall shows. The
classifier knows only xBD's imagery and disasters.

### What the classifier looks at: the building or its surroundings

`experiments/damage_cues.py` grades each labelled building of the validation and test pairs (5,897, none from `train`) three
ways: the crop as trained, only the building (everything outside its true footprint greyed), and only the surroundings
(the footprint greyed). The greyed crops are inputs it never saw in training, so compare the kinds of disaster with each other
rather than reading the absolute numbers. AUROC of its probability of any damage against none:

| | full crop | building only | surroundings only | accuracy / macro-F1, full |
|---|---|---|---|---|
| flood and rain (2,087 buildings) | 0.95 | **0.57** | 0.93 | 0.74 / 0.49 |
| tsunami (603) | 0.98 | 0.88 | 0.96 | 0.91 / 0.64 |
| wind: Michael, Matthew (1,332) | 0.82 | 0.76 | **0.57** | **0.49** / 0.46 |
| fire (1,209) | 0.96 | 0.87 | 0.81 | 0.91 / 0.46 |

So in floods the classifier reads the surroundings (water), not the building: the building alone is close to chance. That is what
xBD's labels reward there, since its scale counts a structure surrounded by water as damaged. For wind damage, the roof and walls
(the building-only column), the signal is thinner and the grades are poor: accuracy 0.49, and recall of "major" at Michael only 0.23.
Fire and tsunami are easy (a burnt or swept-away building is plain). Wind has 304 training pairs (Michael and Matthew), flood and
rain 475. Satellite pixels at about 0.5 m also limit what a roof can show.

### A classifier that sees only the building

`configs/damage-structural.yaml` trains `building-damage-structural`: crops with everything outside the building's footprint greyed
out (`Crop.focus = "building"`, window 1.3x the building), on wind, fire and earthquake pairs only (flood pairs left out, since their
labels mostly mean water). Serving needs each building's footprint, which the app's found buildings carry; a crop without one is
refused. `experiments/score_structural.py` scores it against the all-purpose classifier on the same true footprints, by kind of
disaster, with ranges that resample whole pairs. Wind, the case that motivated it:

| wind pairs | buildings (pairs) | accuracy, all-purpose | accuracy, structural | difference | AUROC damaged vs none, all-purpose | structural |
|---|---|---|---|---|---|---|
| test | 158 (9) | 0.61 | 0.66 | +0.051 (-0.102 to +0.155) | 0.87 | 0.89 |
| validation | 1,174 (19) | 0.48 | 0.57 | +0.095 (+0.041 to +0.139) | 0.81 | 0.85 |

On validation it is better and the range excludes zero; on the nine test pairs it points the same way but the range includes zero.
The validation pairs also chose its best epoch (the four epochs differ by under 0.02 macro-F1, so the effect is small). It is
still weak on wind: about 6 in 10 buildings graded right, and "minor" is the hard level (recall 0.50-0.59). It catches more of the
"major" buildings (0.46 against 0.27 on validation, 0.82 against 0.29 on 28 test buildings). Fire and earthquake are as good as the
all-purpose one. On flood it collapses (AUROC 0.42-0.65, near chance), which confirms the first result: in floods the
all-purpose classifier's skill is the water around the building, so the two classifiers answer different questions. It is
in the app as a second view (below).

In the before/after mode, `--structural building-damage-structural` (`make app-damage` passes it) adds a switch under Display:
"Overall grade" (what the colours showed before, and the one you fix by hand) or "Roofs and walls" (the building-only classifier, with
its own counts and legend), and an "Only damaged or worth checking" box that hides the rest, in either view. The roofs
view has no hand fixes of its own: the fixes and the review feed the overall grade, which is what xBD's labels mean. The GeoJSON
carries both (`damage` and `structural_damage`), and `overlay.png?view=structural&minimum=1` draws the same pictures. A flooded
street is the quickest way to see the two disagree: on a Hurricane Harvey sample the overall grade calls most of 117 buildings major
or minor, and the roofs view calls 109 of them undamaged. Neither is wrong, they answer different questions, and the page says the
roofs view does not see floodwater.

### End to end: the whole chain on held-out pairs

The pieces above each have their own score, but the app runs them in a row: find the buildings, outline
them, grade each one from its before and after crops. `experiments/evaluate_chain.py` scores that row on the 40
held-out pairs (1,428 labelled buildings) the way a user would meet it. A labelled building is *found* when a
returned building overlaps it with IoU of at least 0.5 (one to one), and a building the finder missed counts as a
wrong grade. Ranges are 95%, from resampling whole pairs.

| | finder v2 + WHU decoder + `-context-e4` |
|---|---|
| labelled buildings found | 0.53 (0.47 to 0.62) |
| returned buildings that are real | 0.50 (0.44 to 0.55) |
| outline IoU of the found ones | 0.71 (0.70 to 0.72) |
| grade right, of the found ones | 0.80 (0.71 to 0.88) |
| **grade right, of all labelled buildings** | **0.43 (0.34 to 0.53)** |
| major or destroyed: found and flagged | 0.45 (0.34 to 0.58) |
| buildings flagged major or destroyed that are | 0.40 (0.29 to 0.47) |

The grade is the strong link and the finder is the weak one: given a found building the classifier is right four times
in five, but the finder returns only about half of the labelled buildings and about half of what it returns matches
one, so fewer than half of all buildings end up with the right grade. (The 68% found elsewhere in this manual uses a
looser overlap of 0.3 and counts only the finder's before-image boxes; 0.5 is the usual line for "found".) The
ranges are wide because 40 pairs is few. A bigger classifier is not the lever (see ResNet-50 above).

**More finder data.** `configs/detector-xbd-more.yaml` trains the finder on 1,500 tiles from 662 pairs it had never seen
(the first finder saw 214 tiles from 100 pairs; `experiments/prepare_xbd_detector.py` cuts them; no download). Validation
F1 rises from 0.63 to 0.71, on a different and larger validation set. On the same 40 held-out pairs, compared pair by pair
(`building-detector-xbd-more`): it returns fewer false buildings (precision 0.50 to 0.59, +0.096, range +0.072 to +0.129),
but finds no more of the labelled ones (0.53 to 0.55, +0.020, range -0.001 to +0.044), and the grade right of all
buildings goes from 0.43 to 0.44, inside the noise. So the finder was not short of data. Where it misses matters more:
recall at IoU 0.5 is 0.33 for buildings under 400 px, 0.5 for 400 to 800 px and 0.6 for larger ones, yet 84% of the larger
buildings overlap a returned one at least a little. The finder returns about as many buildings per pair as exist (33
against 36), so many are found but outlined badly, which points at the decoder (trained on WHU, not on this imagery),
and at the labels: xBD's footprint mask is a raster, so touching buildings merge into one labelled region here.

**A decoder trained on xBD.** `configs/train-xbd.yaml` trains SAM's decoder on the same 600 xBD tiles (the 40 held-out
pairs are in neither split; `sam-buildings-xbd`; validation Dice 0.886 against 0.851 for untrained SAM). Each change
against the baseline above, pair by pair on the same 40 held-out pairs (difference, 95% range):

| | found | real of returned | outline IoU | grade right, of all | major/destroyed flagged that are |
|---|---|---|---|---|---|
| more-data finder, WHU decoder | +0.020 (-0.001 to +0.044) | **+0.096** (+0.072 to +0.129) | +0.003 (-0.005 to +0.011) | +0.013 (-0.008 to +0.035) | **+0.083** (+0.059 to +0.118) |
| finder v2, xBD decoder | **+0.025** (+0.016 to +0.034) | **+0.023** (+0.015 to +0.031) | **+0.040** (+0.030 to +0.053) | **+0.015** (+0.004 to +0.026) | +0.013 (-0.001 to +0.023) |
| **both** | **+0.047** (+0.012 to +0.086) | **+0.125** (+0.091 to +0.163) | **+0.045** (+0.029 to +0.065) | **+0.031** (+0.004 to +0.059) | **+0.095** (+0.076 to +0.124) |

Each fixes a different thing: the finder returns fewer false buildings, the decoder outlines the real ones better. Together
the chain finds 0.58 of the labelled buildings (0.51 to 0.67), 0.62 of what it returns is real, outlines overlap the truth at
0.76, and the right grade reaches 0.46 of all labelled buildings (0.38 to 0.56), up from 0.43. That is a real but modest
gain: the gains add up, and the chain still misses four labelled buildings in ten. The decoder is trained on satellite
imagery and should be used for before/after work only; the WHU decoder stays the better choice for 0.3 m aerial photos.
`make app-damage` served these until the next change (finder `building-detector-xbd-more`, decoder `sam-buildings-xbd`, classifier `-context-e4`); `make app` keeps the WHU decoder for aerial photos. The cluster copy still runs the originals.

**Separate outlines and overlapping windows.** The footprint raster merges buildings that touch, about a third of them. `experiments/fetch_xbd_outlines.py` fetches xBD's original outlines
(57 MB, from `isp-uv-es/xview2-taco`, same licence) into `.local/xbd/outlines/`, `prepare_xbd_detector.py --outlines` labels tiles with one box per building, and
`configs/detector-xbd-outlines.yaml` trains on them (about 32 minutes). A finder now looks through windows that overlap by at least a quarter, the size of its training tiles (saved with its
weights). `make app-damage` serves `building-detector-xbd-outlines`. Results: [evaluation.md](evaluation.md), section 8. Three things follow:

- The windows changed for **every** finder, so detections differ slightly from before. The local drift reference is measured again by itself; for the cluster, run `make promote-models` before deploying
  a new app image. Uploads logged before the change were seen through the old windows, so a shift right after it may be that.
- Reviewed images are exported with one box per building (`boxes`), so retraining the finder on them keeps touching buildings apart. The mask is used only for a review that lists no buildings.
- `evaluate_chain.py` scores against merged regions unless given `--truth outlines`; `score_unseen.py` uses outlines unless given `--truth regions`.

**Four looks and "worth checking".** The finder looks at every image as it is, mirrored, upside down and turned a quarter, and averages what it sees (`segment.VIEWS`), about a second more per 1024 px image on the Mac. Averaging
lowers scores, so the app starts from 0.04 less than the confidence stored with a finder (`segment.confidence`). In the before/after mode, a building graded "no damage" with at least a 25% chance of some
(`damage.WORTH_CHECKING`) is drawn yellow-green, counted as "Worth checking" and carries `worth_checking` in the GeoJSON; its grade does not change, and grading it by hand settles it. Results:
[evaluation.md](evaluation.md), section 10.

**Where to look first.** The before/after mode lists every building, the ones the classifier thinks most likely to be damaged first (by the chance of any damage, so a sure "minor" comes before an unsure "destroyed"). Click one to zoom in on it; click it again
or press Escape to zoom out. Grading by hand works while zoomed and does not reorder the list. Outlines that overlap by at least half of the smaller one share a line, because they are usually one building drawn more than once
(section 17); regrading still changes only the outline under the click, and the counts include them all. In the GeoJSON, `group` is the line's number and `rank` the place of each outline by itself. The list follows the overall grade, so the roofs-and-walls view has none, and in floods it ranks by the water nearby. On two
unseen hurricanes, seeing 80% of an image's damage took 54% and 62% of its list, against 75% and 80% in no order ([evaluation.md](evaluation.md), section 16): it saves work, and stopping early misses damage.

As with the windows above, detections differ slightly for every finder: run `make promote-models` before deploying a new app image, and expect a one-off shift in the drift report.

A finder on many tiles needs memory: `parts: 2` in a detector config works through each batch in halves (`configs/detector-xbd-events-a.yaml`).

### Fresh pairs and unseen disasters

`experiments/score_unseen.py` scores the production chain on xBD pairs nothing here was trained, tuned or gated on: new pairs from the ten training disasters, and
pairs from nine others (xBD's "tier 3"). Results and what they mean: [evaluation.md](evaluation.md), sections 7 and 8. It needs four shards of the same mirror
(1.9 GB): `test-00001-of-00006`, `test-00002-of-00006`, `tier3-00000-of-00021` and `tier3-00001-of-00021`, in **`.local/xbd/fresh/`**. Do not put them directly in
`.local/xbd`: `prepare_xbd_pairs.py` pools every parquet there into the training set. It also needs the outlines (above). Scoring takes about 30 minutes on the Mac, resumes if stopped, and is cached per
model version. It refuses the served `building-damage-xbd-events`, which has trained on other pairs of those nine disasters: `score_events.py` measures that one.
Use the validation pairs or the old 40 to choose settings, and this only to report: each look at it makes it a weaker yardstick.

### Disasters outside xBD

`experiments/fetch_new_disasters.py` downloads Ida-BD and two events of EBD (1.7 GB, into `.local/new`), and `python -m experiments.score_new_disasters` scores the served models on them, next to the fresh xBD pairs.
Results: [evaluation.md](evaluation.md), section 11. For reporting only: do not train on them or choose a setting with them.

To train on Hurricanes Laura and Delta of EBD (1.4 GB, kept apart in `.local/ebd-candidates`): `fetch_new_disasters.py --train`, then `python -m experiments.prepare_ebd_buildings`, then the `damage` pipeline with
`configs/damage-xbd-ebd.yaml`. `python -m experiments.compare_damage` applies the pass rules. It did not pass, nor did it help on Hurricane Ida (`python -m experiments.score_hurricane_option`; [evaluation.md](evaluation.md), section 13), so the app does not serve it.

The app lines up pairs that are a few pixels apart (`sam_plat/align.py`; [evaluation.md](evaluation.md), section 12). The scores above were made without it.

## Experiments

Scripts in `experiments/` for questions the pipeline does not answer. They read the encoded
images of the last `train` run or the registry, and log to the local MLflow (`make mlflow-ui`).

- `sweep.py`: try learning rates, jitter, and so on on the last run's encoded images, with a
  95% interval on each gain.
- `crossval.py`: k-fold over a dataset too small for a validation split.
- `score_test.py`: score `production` decoders on a held-out test split, next to untrained SAM.
  Run it once per model, after settings are chosen.
- `prepare_whu.py`: build the local WHU dataset for `configs/train-whu.yaml`.
- `prepare_bonn.py`: build the local Bonn dataset for `configs/train-bonn.yaml` from the figshare download, re-split by map area.
- `llm_compare.py`: compare SAM with a vision LLM served by Ollama, or a zero-shot detector (OWLv2), at finding and outlining buildings (`ask` / `detect` cache the answers, `score` compares everything on the same tiles).
- `prepare_xbd.py`, `change_xbd.py`: the xBD detector split and the change-versus-damage scoring above.
- `prepare_xbd_pairs.py`, `score_damage.py`: pool the xBD shards into before/after pairs for the damage pipeline, and score its classifier on the held-out ones.
- `simulate_review.py`: a simulated reviewer for the damage-feedback loop (xBD's labels through the app's own endpoints, on pairs no model has seen); refuses the held-out test shard.
- `score_structural.py`: the building-only classifier against the all-purpose one, by kind of disaster, on held-out pairs.
- `damage_cues.py`: does the damage classifier read the building or its surroundings, by kind of disaster (grey-out ablation on validation and test pairs).
- `evaluate_chain.py`: the whole chain (finder, decoder, classifier) scored end to end on the held-out xBD pairs, with ranges that resample pairs; `sam_plat/evaluation.py` holds the scoring.
- `fetch_xbd_outlines.py`: xBD's original building outlines, one per building (see above).
- `score_unseen.py`: the chain and both classifiers on fresh pairs and on nine disasters never trained on (see above).
- `prepare_xbd_buildings.py`: the damage classifier's training crops, cut from the finder's own boxes (see Damage classifier).
- `score_events.py`: the old and new damage classifiers in the chain on the fresh pairs, each unseen disaster graded by a version trained without it.
- `compare_finders.py`: two finders on pairs neither trained on, for choosing between them; `score_finder.py`: one look against four in the chain, on the fresh pairs.
- `fetch_new_disasters.py`, `score_new_disasters.py`: the served models on Hurricane Ida, and their grades on two more events outside xBD (see above).
- `prepare_xbd_detector.py`: a larger before-event training set for the finder from the pair dataset's unseen train pairs (`configs/detector-xbd-more.yaml`).
- `retrain_check.py`: is a retrain worth starting (reviews against the gates, the last attempt, drift); `--run` starts the ones that are.
- `feedback_report.py`, `export_feedback.py`: what the corrections made in the app say about the finder and the damage classifier, and the reviewed data as training sets (see Feedback; `run.py detector-feedback` and `run.py damage-feedback` retrain on them).
- `predict_detector.py`: run a registered detector on tiles and write answers `llm_compare.py score` can read, to compare it with the LLM, OWLv2 and true boxes.

## Resources
- https://docs.zenml.io/user-guides/starter-guide
- https://docs.zenml.io/stacks/stack-components/orchestrators/kubernetes
- https://coredns.io/plugins/rewrite/
- https://github.com/zenml-io/zenml-projects/tree/main
- https://neptune.ai/blog/kedro-vs-zenml-vs-metaflow
