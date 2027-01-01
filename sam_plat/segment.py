"""Find buildings in an image: the detector proposes boxes, SAM turns each box into a mask.

No ZenML or web imports; sam_plat/web.py loads the registered weights and serves this.

Both models learned from tiles, so a larger image is looked at through windows the size of those tiles. The windows overlap,
because a building on the edge of one is seen cut in half: a cut box is dropped when another window sees that building
whole (`merge`), and SAM outlines each building in a window that holds all of it (`home_windows`).
Finding boxes is quick. SAM's image encoder is nearly all of the compute, so it runs only on the windows a confidence
threshold needs, once each; moving the threshold afterwards mostly reruns SAM's light decoder.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from sam_plat import telemetry

WINDOWING = "overlap1-views4"  # change it when the same weights would return different buildings: saved scores are keyed on it
TILE = 512  # the side of the tiles the models were trained on
MAX_SIDE = 4096  # longest side accepted
MAX_TILES = 64
FLOOR = 0.05  # lowest confidence kept; thresholds below it have nothing to show
DUPLICATE_IOU = 0.5  # boxes this alike from overlapping windows are one building
COVERED = 0.5  # a box cut by a window's edge is dropped if this share of it lies in a building seen whole
EDGE = 3  # pixels: a box this close to a window's edge is taken to be cut by it
VIEWS = ((False, False, False), (False, True, False), (False, False, True), (True, False, True))  # how the finder looks at an image: as (transposed, mirrored, upside down)
VOTED_DOWN = 0.04  # looks never agree fully, so an averaged score is lower: at this much less confidence, four looks are as often right as one
UNSEEN = 0.1  # a view scoring a building under this did not see it
MARGIN = 16  # pixels of surroundings SAM should have around a building, where a window allows it


def window_starts(length: int, tile: int = TILE) -> List[int]:
    """Left edges of the windows covering `length` pixels; the last one is shifted back to fit."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, tile))
    return starts + [length - tile]


def windows(width: int, height: int, tile: int = TILE) -> List[Tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) of every window."""
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in window_starts(height, tile)
        for x in window_starts(width, tile)
    ]


def overlapping_windows(width: int, height: int, tile: int = TILE) -> List[Tuple[int, int, int, int]]:
    """Evenly spaced windows that overlap their neighbours by at least a quarter of their side."""

    def starts(length: int) -> List[int]:
        if length <= tile:
            return [0]
        overlap = tile // 4
        count = -(-(length - overlap) // (tile - overlap))
        return [round(k * (length - tile) / (count - 1)) for k in range(count)]

    return [(x, y, min(x + tile, width), min(y + tile, height)) for y in starts(height) for x in starts(width)]


def neighbours(boxes: np.ndarray, iou: float = DUPLICATE_IOU) -> Callable[[int], Tuple[np.ndarray, np.ndarray]]:
    """A function giving, for box i, the indices (ascending, i among them) of the boxes overlapping it by at least `iou`, and by how much.

    A large image has tens of thousands of boxes, too many to compare each with every other. Boxes this alike start within
    (1 - iou) / iou of a side of each other, so only the ones that do are compared.
    """
    from sam_plat.detection import box_iou

    by_top = np.argsort(boxes[:, 1], kind="stable")
    tops = boxes[by_top, 1]

    def of(i: int) -> Tuple[np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = boxes[i]
        dx, dy = (1 - iou) / iou * (x1 - x0) + 1e-3, (1 - iou) / iou * (y1 - y0) + 1e-3
        near = by_top[np.searchsorted(tops, y0 - dy) : np.searchsorted(tops, y0 + dy, side="right")]
        near = np.sort(near[np.abs(boxes[near, 0] - x0) <= dx])
        overlap = box_iou(boxes[i : i + 1], boxes[near])[0]
        return near[overlap >= iou], overlap[overlap >= iou]

    return of


def drop_duplicates(boxes: np.ndarray, scores: np.ndarray, iou: float = DUPLICATE_IOU) -> np.ndarray:
    """Indices to keep: the most confident of any group of boxes overlapping above `iou`."""
    alike, kept = neighbours(boxes, iou), np.zeros(len(boxes), dtype=bool)
    for i in np.argsort(-scores, kind="stable"):
        kept[i] = not kept[alike(i)[0]].any()
    return np.flatnonzero(kept)


def cut_by_edge(boxes: np.ndarray, frame: Tuple[int, int, int, int], width: int, height: int) -> np.ndarray:
    """Which boxes (in image pixels) reach an edge of their window that is not also an edge of the image."""
    x0, y0, x1, y1 = frame
    return (
        ((boxes[:, 0] < x0 + EDGE) & (x0 > 0)) | ((boxes[:, 1] < y0 + EDGE) & (y0 > 0))
        | ((boxes[:, 2] > x1 - EDGE) & (x1 < width)) | ((boxes[:, 3] > y1 - EDGE) & (y1 < height))
    )  # fmt: skip


def merge(boxes: np.ndarray, scores: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """Indices to keep of the boxes from overlapping windows: one per building, seen whole if any window did.

    A cut box survives only where no whole one covers it, which is how a building wider than the overlap is still reported.
    """
    whole, part = np.flatnonzero(~cut), np.flatnonzero(cut)
    kept = whole[drop_duplicates(boxes[whole], scores[whole])] if len(whole) else whole
    if len(part) and len(kept):
        b = boxes[kept]

        def covered(box: np.ndarray) -> float:
            inside = np.prod(np.clip(np.minimum(box[2:], b[:, 2:]) - np.maximum(box[:2], b[:, :2]), 0, None), axis=-1)
            return inside.max() / max(np.prod(box[2:] - box[:2]), 1e-9)

        part = part[[covered(boxes[i]) < COVERED for i in part]]
    if len(part):
        part = part[drop_duplicates(boxes[part], scores[part])]
    return np.sort(np.concatenate([kept, part])).astype(int)


def confidence(metadata: Dict[str, Any], default: float) -> float:
    """The confidence to show buildings from: the one the finder's training recommends, which was measured with a single look at each tile."""
    recommended = float(metadata.get("confidence_threshold") or default)
    return round(recommended - VOTED_DOWN, 3) if len(VIEWS) > 1 else recommended


def turned(image: Any, view: Tuple[bool, bool, bool]) -> Any:
    from PIL import Image

    for wanted, how in zip(view, (Image.Transpose.TRANSPOSE, Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM)):
        image = image.transpose(how) if wanted else image
    return image


def turned_back(boxes: np.ndarray, view: Tuple[bool, bool, bool], width: int, height: int) -> np.ndarray:
    """Boxes found in `turned(image, view)` in the pixels of the image itself, which is `width` x `height`."""
    transposed, mirrored, flipped = view
    if transposed:
        width, height = height, width
    if flipped:
        boxes = np.stack([boxes[:, 0], height - boxes[:, 3], boxes[:, 2], height - boxes[:, 1]], axis=1)
    if mirrored:
        boxes = np.stack([width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], axis=1)
    return boxes[:, [1, 0, 3, 2]] if transposed else boxes


def vote(views: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """One (boxes, scores) from several looks at the same image: matching boxes are averaged, and so are their scores.

    A look that did not see a building counts as a score of 0, so what only one look saw drops down and what they agree on stays.
    """
    boxes, scores = np.concatenate([b for b, _ in views]), np.concatenate([s for _, s in views])
    view = np.concatenate([np.full(len(s), k) for k, (_, s) in enumerate(views)])
    order = np.argsort(-scores, kind="stable")
    order = order[scores[order] >= UNSEEN]
    boxes, scores, view = boxes[order], scores[order], view[order]
    alike, free = neighbours(boxes), np.ones(len(boxes), dtype=bool)
    out: List[Tuple[np.ndarray, float]] = []
    for i in range(len(boxes)):
        if not free[i]:
            continue
        group = [i]
        near, overlap = alike(i)
        for other in set(range(len(views))) - {int(view[i])}:
            its = free[near] & (view[near] == other)
            if its.any():
                group.append(int(near[its][overlap[its].argmax()]))
        free[group] = False
        out.append((np.average(boxes[group], axis=0, weights=scores[group]), float(scores[group].sum() / len(views))))
    out = sorted((o for o in out if o[1] >= FLOOR), key=lambda o: -o[1])
    return np.array([b for b, _ in out]).reshape(-1, 4), np.array([s for _, s in out])


def home_windows(boxes: np.ndarray, width: int, height: int) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    """SAM's windows, and for each box the one to outline it in: a window that holds it with room to spare.

    The plain grid comes first and wins whenever it will do, so only buildings on its seams cost an extra encoding.
    """
    grid = windows(width, height)
    frames = grid + [f for f in overlapping_windows(width, height) if f not in grid]
    if not len(boxes):
        return frames, np.zeros(0, dtype=int)
    f = np.array(frames, dtype=float)
    want = np.concatenate([boxes[:, :2] - MARGIN, boxes[:, 2:] + MARGIN], axis=1).clip(0, [width, height, width, height])
    seen = np.prod(np.clip(np.minimum(want[:, None, 2:], f[None, :, 2:]) - np.maximum(want[:, None, :2], f[None, :, :2]), 0, None), axis=-1)
    return frames, seen.argmax(1)  # the first of equals: the grid


def sam_masks(model: Any, processor: Any, image: Any, embedding: Any, boxes: np.ndarray, device: str, chunk: int = 16) -> Iterator[np.ndarray]:
    """SAM's masks for the given boxes as (k, height, width) bool arrays, `chunk` boxes at a time.

    Chunked because an image can have hundreds of boxes, and holding every full-size mask at once
    ran a Mac out of memory.
    """
    import torch

    if not len(boxes):
        return
    inputs = processor(image.convert("RGB"), input_boxes=[boxes.tolist()], return_tensors="pt")
    for start in range(0, len(boxes), chunk):
        with torch.no_grad():
            out = model(
                image_embeddings=embedding.to(device),
                input_boxes=inputs["input_boxes"][:, start : start + chunk].float().to(device),
                multimask_output=False,
            )
        masks = processor.image_processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"], inputs["reshaped_input_sizes"])[0]
        yield masks[:, 0].numpy()


def sam_union(model: Any, processor: Any, image: Any, embedding: Any, boxes: np.ndarray, device: str, chunk: int = 16) -> np.ndarray:
    """Union of SAM's masks for the given boxes, at the image's full size."""
    union = np.zeros((image.size[1], image.size[0]), dtype=bool)
    for masks in sam_masks(model, processor, image, embedding, boxes, device, chunk):
        union |= masks.any(0)
    return union


@dataclass
class Instance:
    """One building: its mask cropped to the mask's own bounding box, placed at (x0, y0) in the image."""

    x0: int
    y0: int
    mask: np.ndarray  # (h, w) bool, True somewhere
    score: float

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return self.x0, self.y0, self.x0 + self.mask.shape[1], self.y0 + self.mask.shape[0]

    @property
    def area(self) -> int:
        return int(self.mask.sum())


def crop_to_content(mask: np.ndarray) -> Optional[Tuple[int, int, np.ndarray]]:
    """(x0, y0, the mask cut to its bounding box), or None if it's empty."""
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return None
    return int(cols[0]), int(rows[0]), mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].copy()


@dataclass
class Analysis:
    """One image after detection: its boxes in the image's pixels, and the SAM embedding of each window (None until needed)."""

    image: Any  # PIL RGB
    boxes: np.ndarray  # (N, 4) x0, y0, x1, y1
    scores: np.ndarray  # (N,)
    window: np.ndarray  # (N,) index into `windows`
    windows: List[Tuple[int, int, int, int]]
    embeddings: List[Any] = field(repr=False)  # one per window, None until it is needed
    georef: Any = None  # sam_plat.vector.Georef of a GeoTIFF, set by the caller
    encode: Optional[Callable[[int], Any]] = field(default=None, repr=False)  # window index -> its embedding; set by Segmenter.analyze

    def count(self, threshold: float) -> int:
        return int((self.scores >= threshold).sum())


def look(detector: Any, image: Any) -> Tuple[np.ndarray, np.ndarray]:
    """The detector's (boxes, scores) from one look at a whole RGB image, with the copies the overlapping windows make of one building merged."""
    from sam_plat import detection

    width, height = image.size
    frames = overlapping_windows(width, height, detection.window_side(detector))
    pixels = np.asarray(image)
    found = detection.predict_boxes(detector, [pixels[y0:y1, x0:x1] for x0, y0, x1, y1 in frames])
    boxes, scores, cut = [], [], []
    for frame, (b, s) in zip(frames, found):
        b, s = b[s >= FLOOR] + [frame[0], frame[1], frame[0], frame[1]], s[s >= FLOOR]
        boxes.append(b)
        scores.append(s)
        cut.append(cut_by_edge(b, frame, width, height))
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    if len(frames) > 1:
        keep = merge(boxes, scores, np.concatenate(cut))
        boxes, scores = boxes[keep], scores[keep]
    return boxes, scores


def detect(detector: Any, image: Any) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray, np.ndarray, np.ndarray]:
    """The detector's boxes over a whole image: (windows, boxes, scores, window of each box).

    The detector looks at the image in each of VIEWS and the looks vote, because which way a building faces should not matter and
    a single look is less sure of what it sees than it could be. Boxes are in the image's pixels, every one scoring at least FLOOR.
    The windows returned are SAM's (`home_windows`), not the detector's. This is the one place detection happens, so the app and
    anything that measures it (see monitoring.py) see the same thing.
    """
    image = image.convert("RGB")
    width, height = image.size
    if max(width, height) > MAX_SIDE:
        raise ValueError(f"image is {width}x{height}; the longest side is limited to {MAX_SIDE}px")
    if len(windows(width, height)) > MAX_TILES:
        raise ValueError(f"image needs {len(windows(width, height))} windows of {TILE}px; the limit is {MAX_TILES}")

    looks = []
    for view in VIEWS:
        boxes, scores = look(detector, turned(image, view))
        looks.append((turned_back(boxes, view, width, height), scores))
    boxes, scores = vote(looks) if len(looks) > 1 else looks[0]
    frames, home = home_windows(boxes, width, height)
    return frames, boxes, scores, home


class Segmenter:
    def __init__(self, detector: Any, sam: Any, processor: Any, device: str, encoder_precision: str = "fp32"):
        if encoder_precision not in ("fp32", "fp16"):
            raise ValueError(f"encoder precision is fp32 or fp16, not {encoder_precision!r}")
        if encoder_precision == "fp16" and device == "cpu":
            raise ValueError("an fp16 encoder needs an accelerator (mps or cuda); on the CPU it is slower, not faster")
        self.detector, self.sam, self.processor, self.device = detector.to(device), sam.to(device), processor, device
        self.encoder_precision = encoder_precision
        if encoder_precision == "fp16":
            self.sam.vision_encoder.half()  # only the encoder: the mask decoder, the prompt path and the weights we trained stay fp32

    @classmethod
    def from_weights(
        cls, detector_weights: bytes, sam_name: str, decoder_weights: Optional[bytes] = None, device: str = "auto", encoder_precision: str = "fp32"
    ) -> "Segmenter":
        from transformers import SamProcessor

        from sam_plat import detection, modeling

        device = modeling.pick_device(device)
        return cls(
            detection.load_detector(detector_weights),
            modeling.load_sam(sam_name, decoder_weights),
            modeling.pretrained(SamProcessor, sam_name),
            device,
            encoder_precision,
        )

    def analyze(self, image: Any) -> Analysis:
        """Detect buildings (every box above FLOOR). SAM's encoder runs later, on the windows a threshold needs (see `ensure`)."""
        image = image.convert("RGB")
        with telemetry.stage("detect"):
            frames, boxes, scores, owner = detect(self.detector, image)
        return Analysis(image, boxes, scores, owner, frames, [None] * len(frames), encode=lambda n: self._encode(image.crop(frames[n])))

    def _encode(self, crop: Any) -> Any:
        """SAM's embedding of one window, as fp32 on the CPU."""
        import torch

        dtype = torch.float16 if self.encoder_precision == "fp16" else torch.float32
        pixels = self.processor(crop, return_tensors="pt")["pixel_values"].to(device=self.device, dtype=dtype)
        with torch.no_grad():
            return self.sam.get_image_embeddings(pixels).float().cpu()

    def ensure(self, analysis: Analysis, windows: Iterable[int]) -> None:
        """Encode the given windows if they have not been yet. Time goes to the `encode` stage, not to whatever called this."""
        missing = [n for n in dict.fromkeys(int(w) for w in windows) if analysis.embeddings[n] is None]
        if not missing:
            return
        with telemetry.stage("encode"):
            for n in missing:
                analysis.embeddings[n] = analysis.encode(n)

    def ensure_for(self, analysis: Analysis, threshold: float) -> None:
        """Encode the windows that hold a box scoring at least `threshold`."""
        self.ensure(analysis, analysis.window[analysis.scores >= threshold])

    def mask(self, analysis: Analysis, threshold: float) -> np.ndarray:
        """(height, width) bool: SAM's mask for every box with confidence >= threshold."""
        self.ensure_for(analysis, threshold)
        with telemetry.stage("decode"):
            return self._mask(analysis, threshold)

    def _mask(self, analysis: Analysis, threshold: float) -> np.ndarray:
        width, height = analysis.image.size
        union = np.zeros((height, width), dtype=bool)
        passing = analysis.scores >= threshold
        for n, (x0, y0, x1, y1) in enumerate(analysis.windows):
            mine = passing & (analysis.window == n)
            if not mine.any():
                continue
            local = (analysis.boxes[mine] - [x0, y0, x0, y0]).astype(np.float32)
            union[y0:y1, x0:x1] |= sam_union(
                self.sam, self.processor, analysis.image.crop((x0, y0, x1, y1)), analysis.embeddings[n], local, self.device
            )
        return union

    def instances(self, analysis: Analysis, threshold: float) -> List[Instance]:
        """One mask per box with confidence >= threshold, most confident first."""
        self.ensure_for(analysis, threshold)
        with telemetry.stage("decode"):
            return self._instances(analysis, threshold)

    def _instances(self, analysis: Analysis, threshold: float) -> List[Instance]:
        found: List[Instance] = []
        passing = analysis.scores >= threshold
        for n, (x0, y0, x1, y1) in enumerate(analysis.windows):
            chosen = np.flatnonzero(passing & (analysis.window == n))
            if not len(chosen):
                continue
            local = (analysis.boxes[chosen] - [x0, y0, x0, y0]).astype(np.float32)
            crop = analysis.image.crop((x0, y0, x1, y1))
            masks = np.concatenate(list(sam_masks(self.sam, self.processor, crop, analysis.embeddings[n], local, self.device)))
            for index, mask in zip(chosen, masks):
                cut = crop_to_content(mask)
                if cut is not None:
                    found.append(Instance(cut[0] + x0, cut[1] + y0, cut[2], float(analysis.scores[index])))
        return sorted(found, key=lambda i: -i.score)

    def instance_from_box(self, analysis: Analysis, box: Tuple[float, float, float, float]) -> Optional[Instance]:
        """The building SAM draws inside a box a person drew, with confidence 1.0; None if the box has nothing in it.

        The window holding most of the box is used, and the box is clipped to it, so a box across a
        seam gives the part of the building in the better-covered window.
        """
        width, height = analysis.image.size
        x0, y0 = max(0.0, min(box[0], box[2])), max(0.0, min(box[1], box[3]))
        x1, y1 = min(float(width), max(box[0], box[2])), min(float(height), max(box[1], box[3]))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None

        def overlap(frame: Tuple[int, int, int, int]) -> float:
            return max(0.0, min(x1, frame[2]) - max(x0, frame[0])) * max(0.0, min(y1, frame[3]) - max(y0, frame[1]))

        n = max(range(len(analysis.windows)), key=lambda k: overlap(analysis.windows[k]))
        self.ensure(analysis, [n])
        wx0, wy0, wx1, wy1 = analysis.windows[n]
        local = np.array([[max(x0, wx0) - wx0, max(y0, wy0) - wy0, min(x1, wx1) - wx0, min(y1, wy1) - wy0]], dtype=np.float32)
        crop = analysis.image.crop(analysis.windows[n])
        self.ensure(analysis, [n])
        mask = next(sam_masks(self.sam, self.processor, crop, analysis.embeddings[n], local, self.device))[0]
        cut = crop_to_content(mask)
        if cut is None:
            return None
        return Instance(cut[0] + wx0, cut[1] + wy0, cut[2], 1.0)

