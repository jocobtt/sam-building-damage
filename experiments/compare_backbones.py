"""Does a network pretrained on aerial images carry damage grading to new disasters better than one pretrained on photos? A cheap first pass.

    uv run --with "torch==2.15.0" --with torchvision python -m experiments.compare_backbones    # torchvision is for Satlas only

Each backbone is frozen and only a small head is trained on its features of the before crop, the after crop and their difference, so this costs
minutes and not hours. The backbones, all already downloaded (nothing here fetches one):

- `resnet-18`: ImageNet photos, the served classifier's starting point. The one to beat.
- `dinov2`: ViT-B on ordinary web photos (Apache-2.0). The control: bigger and newer, but no satellite images.
- `satlas`: SatlasPretrain's Swin-v2-B on 0.5 to 2 m aerial images (weights ODC-BY by its README; the repository's tag says Apache-2.0).
- `dinov3-sat`: DINOv3's ViT-L on 493 million satellite images (Meta's DINOv3 licence, access on request). Added after the other three were scored.

Scored on the nine disasters that `building-damage-xbd-events-a` and `-b` left out, each by heads that never saw it, with three seeds of the head.
Those two classifiers, trained whole, are scored on the same buildings for scale: a frozen backbone need not beat them here.

The rules, set before any head was trained. AUROC of damaged against intact is averaged over the disasters, each counting once, and only those with
at least 30 of both kinds count. A backbone is worth training whole if it beats frozen resnet-18 by at least 0.03, with the 95% range (resampling
disasters) above zero, and in at least three quarters of the disasters. DINOv3's satellite version (access on request, and a licence that
follows the weights) is worth asking for if satlas beats dinov2 by at least 0.01, in at least three quarters of the disasters.
It did, so `dinov3-sat` joined, under rules set before it was scored: it is worth training whole by the same test against resnet-18, and worth its
size (about 300 million weights against satlas's 87 million) and its licence only if it also beats satlas by at least 0.01, in at least three quarters.

The crops are of training pairs, so the fresh pairs and Hurricane Ida stay unread.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from experiments.adapt_to_event import auroc
from sam_plat import damage, modeling
from sam_plat.platform import LOCAL_DIR

FOLDS = {  # as configs/damage-xbd-events-a.yaml and -b.yaml
    "a": ("tuscaloosa-tornado", "nepal-flooding", "woolsey-fire", "lower-puna-volcano"),
    "b": ("joplin-tornado", "moore-tornado", "sunda-tsunami", "pinery-bushfire", "portugal-wildfire"),
}
PLAIN, WEB, AERIAL, SPACE = "resnet-18", "dinov2", "satlas", "dinov3-sat"
SEEDS = 3
ENOUGH = 30  # buildings of each kind for a disaster to count


# ---- backbones: 0-1 pixels (N, 3, S, S) -> features (N, D) ---------------------------------


def hugging_face(name: str, side: int, mean: Sequence[float] = damage.MEAN, std: Sequence[float] = damage.STD, revision: str = "main") -> Tuple[Callable[[Any], Any], int]:
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(name, revision=revision, local_files_only=True).to(modeling.pick_device()).eval()
    middle, spread = (torch.tensor(v, device=model.device).view(1, 3, 1, 1) for v in (mean, std))
    return lambda x: model(pixel_values=(x - middle) / spread).pooler_output.flatten(1), side


def satlas(side: int) -> Tuple[Callable[[Any], Any], int]:
    import torch
    from huggingface_hub import hf_hub_download

    try:
        from torchvision.models import swin_v2_b
    except ImportError:
        raise SystemExit("satlas needs torchvision, which this project does not install: see the command at the top of this file")
    state = torch.load(hf_hub_download("allenai/satlas-pretrain", "aerial_swinb_si.pth", local_files_only=True), map_location="cpu", weights_only=True)
    prefix = "backbone.backbone."
    model = swin_v2_b()
    model.load_state_dict({k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)})
    model.head = torch.nn.Identity()
    model = model.to(modeling.pick_device()).eval()
    return model, side  # takes 0-1 pixels as they are


BACKBONES: Dict[str, Callable[[], Tuple[Callable[[Any], Any], int]]] = {
    PLAIN: lambda: hugging_face(damage.BASE, 224),
    WEB: lambda: hugging_face("facebook/dinov2-base", 224),
    AERIAL: lambda: satlas(256),  # its windows divide 256
    # The satellite version has its own normalisation, from its preprocessor_config.json; the web-photo DINOv3s use ImageNet's.
    SPACE: lambda: hugging_face("facebook/dinov3-vitl16-pretrain-sat493m", 224, (0.430, 0.411, 0.296), (0.213, 0.156, 0.143), "f692fa42da72c6797b67cd73494a168d1120d3ee"),
}


def features(network: Callable[[Any], Any], side: int, crops: np.ndarray, batch: int = 32) -> np.ndarray:
    """(N, 3 D) half floats: before, after, and how far apart they are."""
    import torch

    out, start = [], time.time()
    with torch.no_grad():
        for at in range(0, len(crops), batch):
            both = damage.to_tensor(crops[at : at + batch]).to(modeling.pick_device())
            x = torch.nn.functional.interpolate(both.flatten(0, 1), size=(side, side), mode="bilinear", align_corners=False)
            x = network(x).unflatten(0, (len(both), 2))
            out.append(torch.cat([x[:, 0], x[:, 1], (x[:, 1] - x[:, 0]).abs()], 1).cpu().numpy().astype(np.float16))
            if at // batch % 50 == 49:
                print(f"  {at + batch} of {len(crops)} buildings, {time.time() - start:.0f} s", flush=True)
    return np.concatenate(out)


# ---- data and heads -----------------------------------------------------------------------


def choose(levels: np.ndarray, disasters: np.ndarray, each: int, seed: int = 0) -> np.ndarray:
    """At most `each` buildings of a level from a disaster, so none crowds out the rest; the finder's false alarms are left out."""
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero((levels == k) & (disasters == d)) for d in np.unique(disasters) for k in range(len(damage.LEVELS))]
    return np.sort(np.concatenate([rng.permutation(p)[:each] for p in pools]))


def train_head(x: np.ndarray, levels: np.ndarray, seed: int, epochs: int = 30, batch: int = 256, rate: float = 1e-3) -> Callable[[np.ndarray], np.ndarray]:
    """The served classifier's head, on fixed features. A sixth of the training buildings pick the epoch; the left-out disasters have no say."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    held, used = order[: len(x) // 6], order[len(x) // 6 :]
    middle, spread = x[used].astype(np.float32).mean(0), x[used].astype(np.float32).std(0) + 1e-3
    device = modeling.pick_device()
    ready = lambda rows: torch.from_numpy((rows.astype(np.float32) - middle) / spread).to(device)
    inputs, checks, truth = ready(x[used]), ready(x[held]), torch.from_numpy(levels[used].astype(np.int64)).to(device)
    head = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(256, len(damage.LEVELS))).to(device)
    weight = 1 / np.sqrt(np.maximum(np.bincount(levels[used], minlength=len(damage.LEVELS)), 1))
    weight = torch.tensor(weight / weight.mean(), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=rate, weight_decay=1e-2)

    def score(rows: Any) -> np.ndarray:
        head.eval()
        with torch.no_grad():
            return 1 - torch.softmax(head(rows), 1)[:, 0].cpu().numpy()

    best, state = -1.0, {}
    for _ in range(epochs):
        head.train()
        shuffled = torch.from_numpy(rng.permutation(len(used))).to(device)
        for at in range(0, len(used), batch):
            rows = shuffled[at : at + batch]
            loss = torch.nn.functional.cross_entropy(head(inputs[rows]), truth[rows], weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        now = auroc(score(checks), levels[held] > 0)
        if now > best:
            best, state = now, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    return lambda rows: score(ready(rows))


def left_out_scores(x: np.ndarray, levels: np.ndarray, disasters: np.ndarray, seed: int) -> np.ndarray:
    """A score for every building of a left-out disaster, from a head that never saw that disaster; NaN for the rest."""
    out = np.full(len(levels), np.nan)
    for gone in FOLDS.values():
        away = np.isin(disasters, gone)
        out[away] = train_head(x[~away], levels[~away], seed)(x[away])
    return out


# ---- the rules ----------------------------------------------------------------------------


def by_disaster(scores: Sequence[np.ndarray], levels: np.ndarray, disasters: np.ndarray) -> Dict[str, float]:
    """AUROC in each left-out disaster with enough buildings of both kinds, averaged over the seeds."""
    out = {}
    for name in sum(FOLDS.values(), ()):
        rows = disasters == name
        damaged = levels[rows] > 0
        if min(damaged.sum(), (~damaged).sum()) >= ENOUGH:
            out[name] = float(np.mean([auroc(s[rows], damaged) for s in scores]))
    return out


def compare(one: Dict[str, float], other: Dict[str, float], rounds: int = 5000) -> Dict[str, Any]:
    """one - other: the mean over disasters with a 95% range that resamples them, and in how many it is higher."""
    difference = np.array([one[d] - other[d] for d in sorted(one)])
    draws = difference[np.random.default_rng(0).integers(0, len(difference), (rounds, len(difference)))].mean(1)
    return {"gain": float(difference.mean()), "range": [float(v) for v in np.percentile(draws, [2.5, 97.5])], "higher_in": int((difference > 0).sum()), "of": len(difference)}


def worth_training(c: Dict[str, Any]) -> bool:
    return c["gain"] >= 0.03 and c["range"][0] > 0 and c["higher_in"] >= 0.75 * c["of"]


def worth_asking(c: Dict[str, Any]) -> bool:
    return c["gain"] >= 0.01 and c["higher_in"] >= 0.75 * c["of"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=LOCAL_DIR / "datasets" / "xbd-buildings")
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "backbones")
    parser.add_argument("--each", type=int, default=300, help="most buildings of one level from one disaster")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stored = np.load(args.data / "train.npz")
    rows = choose(stored["levels"], stored["disasters"], args.each)
    levels, disasters = stored["levels"][rows].astype(int), stored["disasters"][rows]
    crops = np.load(args.data / "train.npy", mmap_mode="r")[rows]
    print(f"{len(rows)} buildings of {len(np.unique(disasters))} disasters", flush=True)

    table: Dict[str, Dict[str, float]] = {}
    spread: Dict[str, List[float]] = {}
    for name, load in BACKBONES.items():
        file = args.out / f"{name}-{args.each}.npz"
        if not file.exists():
            print(f"{name}: features", flush=True)
            network, side = load()
            np.savez(file, rows=rows, x=features(network, side, crops))
        kept = np.load(file)
        if not np.array_equal(kept["rows"], rows):
            raise SystemExit(f"{file} is of other buildings: delete it")
        scores = [left_out_scores(kept["x"], levels, disasters, seed) for seed in range(SEEDS)]
        table[name] = by_disaster(scores, levels, disasters)
        spread[name] = [float(np.mean(list(by_disaster([s], levels, disasters).values()))) for s in scores]
        print(f"{name}: {np.mean(list(table[name].values())):.3f}, by seed {np.round(spread[name], 3).tolist()}", flush=True)

    from sam_plat.web import registered

    whole = np.full(len(rows), np.nan)
    for fold, gone in FOLDS.items():
        away = np.isin(disasters, gone)
        model = damage.load_classifier(registered(f"building-damage-xbd-events-{fold}", "classifier_weights")[0]).to(modeling.pick_device())
        whole[away] = 1 - damage.predict_proba(model, crops[away])[:, 0]
    table["resnet-18, trained whole"] = by_disaster([whole], levels, disasters)

    print("\nAUROC, damaged against intact, in disasters left out of training\n" + " " * 24 + "".join(f"{n:>26}" for n in table))
    for d in table[PLAIN]:
        print(f"{d:24}" + "".join(f"{t[d]:>26.3f}" for t in table.values()))
    print(f"{'mean':24}" + "".join(f"{np.mean(list(t.values())):>26.3f}" for t in table.values()))
    out: Dict[str, Any] = {"buildings": len(rows), "auroc": table, "mean_by_seed": spread, "comparisons": {}}
    for one, other, rule, title in ((WEB, PLAIN, worth_training, "worth training whole"), (AERIAL, PLAIN, worth_training, "worth training whole"), (AERIAL, WEB, worth_asking, "DINOv3 satellite worth asking for"),
                                    (SPACE, PLAIN, worth_training, "worth training whole"), (SPACE, AERIAL, worth_asking, "worth its size and licence")):
        c = compare(table[one], table[other])
        c["passes"] = rule(c)
        out["comparisons"][f"{one} - {other}"] = c
        print(f"{one} - {other}: {c['gain']:+.3f} ({c['range'][0]:+.3f} to {c['range'][1]:+.3f}), higher in {c['higher_in']} of {c['of']}; {title}: {'yes' if c['passes'] else 'no'}")
    (args.out / "scores.json").write_text(json.dumps(out, indent=2))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
