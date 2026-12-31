"""Grade a building's damage from its before and after crops (no ZenML imports).

Each building is cut out of both images (a square window around its box, with some context,
resized to `Crop.size` px) and a two-branch network compares them: one shared ResNet-18 reads both crops, and
a small head looks at the two feature vectors and their difference. Output is xBD's four levels.
Training and serving use the same `crop_pair`, so what the network sees doesn't change between them.

`Crop.focus` picks what the network may look at. "all" shows the whole window, surroundings included (floodwater,
debris, a burnt street). "building" greys out everything outside the building's own footprint, so only the roof
and walls can carry the grade; `crop_pair` then needs the footprint, and refuses to guess without it.
"""

import dataclasses
import io
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sam_plat.segment import Instance

LEVELS = ("no damage", "minor", "major", "destroyed")
NOT_A_BUILDING = len(LEVELS)  # an extra label a training set may carry: something the finder boxed that is no building
WORTH_CHECKING = 0.25  # a building graded "no damage" with at least this chance of some damage is marked for a person to look at (docs/evaluation.md)
BASE = "microsoft/resnet-18"  # Apache-2.0, ImageNet-pretrained
UNCLASSIFIED = 255  # xBD's label for a building nobody could grade (cloud, a bad image)
MIN_AREA = 150  # pixels; smaller regions of a label mask are slivers, not buildings
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
GREY = 124  # what is hidden is painted this (mid-grey, close to the ImageNet mean)
FOCUS = ("all", "building")

# What kind of event each xBD disaster was. Flood labels mostly mean "surrounded by water", wind labels mean roofs and walls.
KIND = {
    "hurricane-florence": "flood and rain",
    "hurricane-harvey": "flood and rain",
    "midwest-flooding": "flood and rain",
    "palu-tsunami": "tsunami",
    "hurricane-michael": "wind",
    "hurricane-matthew": "wind",
    "santa-rosa-wildfire": "fire",
    "socal-fire": "fire",
    "mexico-earthquake": "earthquake",
    "guatemala-volcano": "volcano",
    # xBD's "tier 3" disasters. No model here trained on them: experiments/score_unseen.py uses them as unseen events.
    "nepal-flooding": "flood and rain",
    "sunda-tsunami": "tsunami",
    "joplin-tornado": "wind",
    "moore-tornado": "wind",
    "tuscaloosa-tornado": "wind",
    "pinery-bushfire": "fire",
    "portugal-wildfire": "fire",
    "woolsey-fire": "fire",
    "lower-puna-volcano": "volcano",
}


def disaster_of(image_name: str) -> str:
    """'test/images/hurricane-florence_00000019' -> 'hurricane-florence'."""
    return image_name.split("/")[-1].rsplit("_", 1)[0]


def kind_of(image_name: str) -> str:
    return KIND.get(disaster_of(image_name), "other")


@dataclass(frozen=True)
class Crop:
    """How a building is cut out. Saved with the model: serving must cut it the way training did."""

    size: int = 64  # side of a stored crop
    context: float = 1.6  # window side as a multiple of the building's longer side...
    min_side: int = 40  # ...but never less than this many source pixels
    focus: str = "all"  # "building": everything outside the footprint is greyed out (see the module docstring)

    def __post_init__(self) -> None:
        if self.focus not in FOCUS:
            raise ValueError(f"focus is one of {FOCUS}, not {self.focus!r}")

    @property
    def input(self) -> int:
        """Crops are enlarged to this before the network (ResNet shrinks 32x)."""
        return 2 * self.size


# ---- data --------------------------------------------------------------------------------


def labelled_buildings(footprint: np.ndarray, damage: np.ndarray, min_area: int = MIN_AREA) -> List[Tuple[Instance, int]]:
    """Each connected region of an xBD footprint mask with its damage level 0-3 (the commonest label inside it).

    Buildings the annotators could not grade (`UNCLASSIFIED`, only in xBD's tier 3) have no right answer and are left out.
    """
    from scipy import ndimage

    regions, _ = ndimage.label(footprint > 0)
    found = []
    for index, where in enumerate(ndimage.find_objects(regions), 1):
        mask = regions[where] == index
        if mask.sum() < min_area:
            continue
        labels = damage[where][mask]
        labels = labels[labels > 0]  # xBD: 1 no damage, 2 minor, 3 major, 4 destroyed
        level = int(np.bincount(labels).argmax()) if len(labels) else UNCLASSIFIED
        if level != UNCLASSIFIED:
            found.append((Instance(where[1].start, where[0].start, mask, 1.0), level - 1))
    return found


def window_of(box: Tuple[float, float, float, float], crop: Crop) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    side = max(crop.context * max(x1 - x0, y1 - y0), crop.min_side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)


def inside_footprint(size: Tuple[int, int], footprint: Instance, box: Tuple[float, float, float, float], crop: Crop) -> np.ndarray:
    """(crop.size, crop.size) bool: which pixels of the crop of `box` lie inside `footprint`, cut and resized like the photos.

    `size` is the (width, height) of the source image.
    """
    from PIL import Image

    canvas = np.zeros((size[1], size[0]), dtype=np.uint8)
    h, w = footprint.mask.shape
    canvas[footprint.y0 : footprint.y0 + h, footprint.x0 : footprint.x0 + w][footprint.mask] = 255
    cut = Image.fromarray(canvas).crop(window_of(box, crop)).resize((crop.size, crop.size), 2)
    return np.asarray(cut) > 127


def crop_pair(
    before: Any, after: Any, box: Tuple[float, float, float, float], crop: Crop = Crop(), footprint: Optional[Instance] = None
) -> np.ndarray:
    """(2, size, size, 3) uint8: the same window of both PIL images around `box` (x0, y0, x1, y1).

    With `crop.focus == "building"` the pixels outside `footprint` (the building's mask in image coordinates) are greyed out.
    """
    window = window_of(box, crop)
    out = np.stack([np.asarray(img.convert("RGB").crop(window).resize((crop.size, crop.size), 2)) for img in (before, after)])  # 2 = bilinear
    if crop.focus == "building":
        if footprint is None:
            raise ValueError("this classifier reads only the building (focus='building'), so crop_pair needs its footprint")
        out[:, ~inside_footprint(before.size, footprint, box, crop)] = GREY
    return out


def sample_buildings(
    dataset: str,
    split: str,
    max_per_class: Optional[int],
    seed: int,
    max_pairs: Optional[int] = None,
    crop: Crop = Crop(),
    kinds: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crops (N, 2, size, size, 3) and levels (N,) of buildings in a pair dataset (columns t1_image, t2_image, t1_mask, t2_mask).

    Pairs are visited in a shuffled order and a building is kept while its level has fewer than
    `max_per_class` (None: keep all), so rare levels aren't crowded out by "no damage". `kinds` keeps only pairs
    of those kinds of disaster (`KIND`: "wind", "fire", ...); None keeps all.
    """
    from datasets import load_dataset

    rows = load_dataset(dataset, split=split)
    order = np.random.default_rng(seed).permutation(len(rows))
    if kinds is not None:
        names = rows.select_columns(["image_name"])["image_name"]
        wanted = {i for i, n in enumerate(names) if kind_of(n) in kinds}
        order = np.array([i for i in order if i in wanted], dtype=int)
    order = order[:max_pairs]
    crops, levels = [], []
    counts = np.zeros(len(LEVELS), dtype=int)
    for i in order:
        row = rows[int(i)]
        before, after = row["t1_image"], row["t2_image"]
        for building, level in labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"])):
            if max_per_class is not None and counts[level] >= max_per_class:
                continue
            crops.append(crop_pair(before, after, building.box, crop, footprint=building))
            levels.append(level)
            counts[level] += 1
    if not crops:
        raise ValueError(f"no labelled buildings in the {split} split of {dataset}" + (f" for the kinds of disaster {list(kinds)}" if kinds is not None else ""))
    return np.stack(crops), np.array(levels)


def precut_buildings(
    folder: Any, split: str, max_per_class: Optional[int], seed: int, crop: Crop, exclude: Sequence[str] = ()
) -> Tuple[np.ndarray, np.ndarray]:
    """Crops and levels from a folder `experiments/prepare_xbd_buildings.py` wrote, without the disasters in `exclude`.

    At most `max_per_class` of each level, and no disaster gives more than a quarter of that, so a level is learned
    from many events and not mostly from the one that has the most of it.
    """
    labels = np.load(f"{folder}/{split}.npz")
    if (int(labels["size"]), float(labels["context"])) != (crop.size, crop.context) or crop.focus != "all":
        raise ValueError(f"{folder} holds crops of {labels['size']} px at context {labels['context']}, not {crop}: prepare it again or change the config")
    levels, disasters = labels["levels"], labels["disasters"]
    rng = np.random.default_rng(seed)
    chosen = []
    for level in np.unique(levels):
        pools = [rng.permutation(np.flatnonzero((levels == level) & (disasters == d))) for d in np.unique(disasters) if d not in exclude]
        if max_per_class is not None:
            pools = [p[: max(1, max_per_class // 4)] for p in pools]
        chosen.append(rng.permutation(np.concatenate(pools))[:max_per_class])
    index = np.sort(np.concatenate(chosen))
    return np.array(np.load(f"{folder}/{split}.npy", mmap_mode="r")[index]), levels[index].astype(int)


def data_to_bytes(crops: np.ndarray, levels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    torch.save({"crops": torch.from_numpy(crops), "levels": torch.from_numpy(levels)}, buffer)
    return buffer.getvalue()


def data_from_bytes(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    stored = torch.load(io.BytesIO(data), weights_only=True)
    return stored["crops"].numpy(), stored["levels"].numpy()


# ---- model -------------------------------------------------------------------------------


class DamageNet(torch.nn.Module):
    def __init__(self, backbone: Any, classes: int = len(LEVELS), dropout: float = 0.3, crop: Crop = Crop(), undamaged_bias: float = 0.0):
        """`classes` may be one more than LEVELS (NOT_A_BUILDING). `undamaged_bias` is added to the log-odds of "no damage" when predicting."""
        super().__init__()
        self.classes, self.undamaged_bias = classes, undamaged_bias
        self.backbone = backbone
        self.crop = crop
        width = backbone.config.hidden_sizes[-1]
        self.head = torch.nn.Sequential(
            torch.nn.Linear(3 * width, 256), torch.nn.ReLU(), torch.nn.Dropout(dropout), torch.nn.Linear(256, classes)
        )
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        pixels = torch.nn.functional.interpolate(pixels, size=(self.crop.input, self.crop.input), mode="bilinear", align_corners=False)
        return self.backbone(pixel_values=(pixels - self.mean) / self.std).pooler_output.flatten(1)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """crops: (B, 2, 3, S, S) floats in 0-1 (before, after) -> (B, classes) logits."""
        both = self.features(crops.flatten(0, 1)).unflatten(0, (len(crops), 2))
        before, after = both[:, 0], both[:, 1]
        return self.head(torch.cat([before, after, (after - before).abs()], dim=1))


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    """(B, 2, S, S, 3) uint8 -> (B, 2, 3, S, S) floats in 0-1."""
    return torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 1, 4, 2, 3).float() / 255


def jitter_colors(crops: torch.Tensor, amount: float, rng: np.random.Generator) -> torch.Tensor:
    """Scale each crop's brightness and contrast by its own random factor in 1 +/- `amount`.

    Before and after crops get different factors: imagery from two dates differs in light anyway,
    so only differences larger than that can mean damage.
    """
    if amount <= 0:
        return crops
    shape = (*crops.shape[:2], 1, 1, 1)
    brightness = torch.from_numpy(rng.uniform(1 - amount, 1 + amount, shape)).float()
    contrast = torch.from_numpy(rng.uniform(1 - amount, 1 + amount, shape)).float()
    mean = crops.mean(dim=(2, 3, 4), keepdim=True)
    return ((crops - mean) * contrast + mean * brightness).clamp(0, 1)


def vary(crops: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Give each date its own light, colour cast, contrast and haze, shift one against the other by a few pixels, and grey some.

    Two satellite passes differ in all of these without any damage, and each disaster in its own way; a classifier that
    has seen them vary leans less on how one event happened to look.
    """
    n = len(crops)

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
        return torch.from_numpy(rng.uniform(low, high, (n, *shape))).float()

    x = crops * uniform(0.7, 1.3, 2, 1, 1, 1) * uniform(0.88, 1.12, 2, 3, 1, 1)
    mean = x.mean(dim=(3, 4), keepdim=True)
    x = (x - mean) * uniform(0.65, 1.35, 2, 1, 1, 1) + mean + uniform(-0.08, 0.08, 2, 1, 1, 1)
    dy, dx = (int(v) for v in rng.integers(-3, 4, 2))
    x = torch.stack([x[:, 0], torch.roll(x[:, 1], (dy, dx), (2, 3))], dim=1)
    grey = torch.from_numpy(rng.random((n, 1, 1, 1, 1)) < 0.15)
    return torch.where(grey, x.mean(dim=2, keepdim=True).expand_as(x), x).clamp(0, 1)


def load_base(model_name: str = BASE, crop: Crop = Crop(), classes: int = len(LEVELS), undamaged_bias: float = 0.0) -> DamageNet:
    from transformers import ResNetModel

    return DamageNet(ResNetModel.from_pretrained(model_name), classes=classes, crop=crop, undamaged_bias=undamaged_bias)


def weights_to_bytes(model: DamageNet, state: Optional[Dict[str, torch.Tensor]] = None) -> bytes:
    """Backbone config, crop settings and weights together, so loading needs nothing from the Hub."""
    buffer = io.BytesIO()
    state = model.state_dict() if state is None else state
    torch.save({"config": model.backbone.config.to_json_string(), "crop": dataclasses.asdict(model.crop), "classes": model.classes, "undamaged_bias": model.undamaged_bias, "state": {k: v.cpu() for k, v in state.items()}}, buffer)
    return buffer.getvalue()


def load_classifier(weights: bytes) -> DamageNet:
    from transformers import ResNetConfig, ResNetModel

    stored = torch.load(io.BytesIO(weights), weights_only=True)
    model = DamageNet(ResNetModel(ResNetConfig.from_dict(json.loads(stored["config"]))), crop=Crop(**stored.get("crop", {})),
                      classes=stored.get("classes", len(LEVELS)), undamaged_bias=stored.get("undamaged_bias", 0.0))  # fmt: skip
    model.load_state_dict(stored["state"])
    return model.eval()


@torch.no_grad()
def predict_proba(model: DamageNet, crops: np.ndarray, batch: int = 128) -> np.ndarray:
    """(N, 4) probabilities of the damage levels for crops (N, 2, S, S, 3), given that each is a building.

    Training shows the rare levels more often than they occur, so the raw network overcalls damage; `undamaged_bias` puts that back.
    """
    model.eval()
    device = next(model.parameters()).device
    out = [torch.softmax(model(to_tensor(crops[i : i + batch]).to(device)), dim=1).cpu().numpy() for i in range(0, len(crops), batch)]
    if not out:
        return np.zeros((0, len(LEVELS)))
    proba = np.concatenate(out).astype(np.float64)[:, : len(LEVELS)]
    proba[:, 0] *= np.exp(model.undamaged_bias)
    return proba / np.maximum(proba.sum(1, keepdims=True), 1e-12)


def confusion(proba: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """(4, 4): rows are the true level, columns the predicted one."""
    matrix = np.zeros((len(LEVELS), len(LEVELS)), dtype=int)
    np.add.at(matrix, (levels, proba.argmax(1)), 1)
    return matrix


def scores(proba: np.ndarray, levels: np.ndarray) -> Dict[str, float]:
    """Accuracy, macro-F1 (every level counts equally, however rare) and each level's recall. Crops of no building are left out."""
    proba, levels = proba[levels < len(LEVELS)], levels[levels < len(LEVELS)]
    matrix = confusion(proba, levels)
    hits, truth, guessed = np.diag(matrix), matrix.sum(1), matrix.sum(0)
    recall = hits / np.maximum(truth, 1)
    precision = hits / np.maximum(guessed, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    present = truth > 0
    out = {"accuracy": float(hits.sum() / max(matrix.sum(), 1)), "macro_f1": float(f1[present].mean()) if present.any() else 0.0}
    out.update({f"recall_{name.replace(' ', '_')}": float(r) for name, r in zip(LEVELS, recall)})
    return out


def train_classifier(
    model: DamageNet,
    train: Tuple[np.ndarray, np.ndarray],
    val: Tuple[np.ndarray, np.ndarray],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    jitter: float = 0.0,
    varied: bool = False,
    on_epoch: Optional[Callable[[int, float, Dict[str, float]], None]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Fine-tune with random flips and quarter turns (applied to both crops alike), colour jitter if `jitter` > 0 and `vary` if `varied`; keep the best validation epoch by macro-F1.

    Loss is weighted by the inverse square root of each level's frequency, a middle road between
    ignoring the rare levels and treating them as equally common. The best epoch is chosen on `val`,
    so its score is slightly optimistic: score a held-out split for the honest number.
    """
    crops, levels = train
    if epochs < 1 or len(crops) < batch_size or batch_size < 1:
        raise ValueError("need at least one epoch and one full batch of training buildings")
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    frequency = np.bincount(levels, minlength=model.classes).astype(float)
    weight = torch.tensor(1 / np.sqrt(np.maximum(frequency, 1)), dtype=torch.float32)
    weight = (weight / weight.mean()).to(device)
    backbone = list(model.backbone.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": learning_rate / 3}, {"params": model.head.parameters(), "lr": learning_rate}], weight_decay=1e-2
    )
    steps = epochs * (len(crops) // batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.05, 1 - s / steps))

    best_state: Dict[str, torch.Tensor] = {}
    best: Dict[str, float] = {"macro_f1": -1.0}
    for epoch in range(epochs):
        model.train()
        losses = []
        order = rng.permutation(len(crops))
        for start in range(0, len(order) - batch_size + 1, batch_size):
            batch = order[start : start + batch_size]
            x = crops[batch]
            if rng.integers(2):
                x = x[:, :, :, ::-1]
            x = np.rot90(x, int(rng.integers(4)), axes=(2, 3))
            pixels = jitter_colors(to_tensor(x), jitter, rng)
            logits = model((vary(pixels, rng) if varied else pixels).to(device))
            loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(levels[batch]).to(device), weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
            if len(losses) % 50 == 0:  # a heartbeat: an epoch can take ten minutes, and a stalled run looks the same as a busy one
                print(f"  epoch {epoch + 1}/{epochs} step {len(losses)}/{len(order) // batch_size} loss {np.mean(losses[-50:]):.3f}", flush=True)
        result = scores(predict_proba(model, val[0]), val[1])
        if result["macro_f1"] > best["macro_f1"]:
            best = result
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if on_epoch:
            on_epoch(epoch, float(np.mean(losses)), result)
    return best_state, best
