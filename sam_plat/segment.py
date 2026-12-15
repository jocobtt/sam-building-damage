"""Find buildings in an image: the detector proposes boxes, SAM turns each box into a mask.

No ZenML or web imports; sam_plat/web.py loads the registered weights and serves this.
Training tiles were 512 px squares, so a larger image is cut into 512 px windows (the last
window in each direction is shifted back to stay full size, which makes neighbours overlap).
Each window is detected once. SAM's image encoder, which is nearly all of the compute, runs on a
window only when a confidence threshold needs a box inside it, and once: an empty window is never
encoded, and moving the threshold afterwards reuses what is cached and reruns only the light decoder.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Iterable, List, Optional, Tuple

import numpy as np

from sam_plat import telemetry

TILE = 512  # the side of the tiles the models were trained on
MAX_SIDE = 4096  # longest side accepted
MAX_TILES = 64
FLOOR = 0.05  # lowest confidence kept; thresholds below it have nothing to show
DUPLICATE_IOU = 0.5  # boxes this alike from overlapping windows are one building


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


def drop_duplicates(boxes: np.ndarray, scores: np.ndarray, iou: float = DUPLICATE_IOU) -> np.ndarray:
    """Indices to keep: the most confident of any group of boxes overlapping above `iou`."""
    from sam_plat.detection import box_iou

    order = np.argsort(-scores, kind="stable")
    keep: List[int] = []
    for i in order:
        if not keep or box_iou(boxes[i : i + 1], boxes[keep]).max() < iou:
            keep.append(int(i))
    return np.array(sorted(keep), dtype=int)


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
    embeddings: List[Any] = field(repr=False)
    georef: Any = None  # sam_plat.vector.Georef of a GeoTIFF, set by the caller
    encode: Optional[Callable[[int], Any]] = field(default=None, repr=False)  # window index -> its embedding; set by Segmenter.analyze

    def count(self, threshold: float) -> int:
        return int((self.scores >= threshold).sum())


def detect(detector: Any, image: Any) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray, np.ndarray, np.ndarray]:
    """The detector's boxes over a whole image: (windows, boxes, scores, window of each box).

    Boxes are in the image's pixels, every one scoring at least FLOOR, with the copies the overlapping
    windows make of one building dropped. This is the one place detection happens, so the app and
    anything that measures it (see monitoring.py) see the same thing.
    """
    from sam_plat import detection

    image = image.convert("RGB")
    width, height = image.size
    if max(width, height) > MAX_SIDE:
        raise ValueError(f"image is {width}x{height}; the longest side is limited to {MAX_SIDE}px")
    frames = windows(width, height)
    if len(frames) > MAX_TILES:
        raise ValueError(f"image needs {len(frames)} windows of {TILE}px; the limit is {MAX_TILES}")

    found = detection.predict_boxes(detector, [np.asarray(image.crop(frame)) for frame in frames])
    boxes, scores, owner = [], [], []
    for n, (frame, (b, s)) in enumerate(zip(frames, found)):
        keep = s >= FLOOR
        boxes.append(b[keep] + [frame[0], frame[1], frame[0], frame[1]])
        scores.append(s[keep])
        owner.append(np.full(int(keep.sum()), n))
    boxes, scores, owner = np.concatenate(boxes), np.concatenate(scores), np.concatenate(owner)
    keep = drop_duplicates(boxes, scores) if len(frames) > 1 and len(boxes) else np.arange(len(boxes))
    return frames, boxes[keep], scores[keep], owner[keep]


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
        mask = next(sam_masks(self.sam, self.processor, crop, analysis.embeddings[n], local, self.device))[0]
        cut = crop_to_content(mask)
        if cut is None:
            return None
        return Instance(cut[0] + wx0, cut[1] + wy0, cut[2], 1.0)

