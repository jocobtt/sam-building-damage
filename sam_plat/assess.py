"""Compare two dates of one place and grade each building's damage (no ZenML or web imports).

The building finder runs on both images, buildings are paired across the dates (sam_plat/change.py),
and the damage classifier (sam_plat/damage.py) reads each building's before and after crops. Buildings
are the ones present in the before image: that is what can be damaged. Buildings that appear only in the
after image are reported as added.
"""

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from sam_plat import align, change, damage, telemetry, vector
from sam_plat.feedback import contains
from sam_plat.segment import Analysis, Instance

Box = Tuple[int, int, int, int]

# green -> red; the legend always carries the names and counts, so colour is never the only cue
LEVEL_COLORS = ((47, 191, 113), (242, 212, 61), (242, 140, 40), (224, 49, 49))
ADDED_COLOR = (0, 160, 255)
CHECK_COLOR = (174, 222, 90)  # graded "no damage", but worth checking: between green and yellow
VIEWS = ("overall", "structural")


@dataclass
class Corrections:
    """Grades a person set by hand, by the building's box in the before image.

    One of these is shared by every confidence threshold of the same before/after pair, so moving
    the slider (which rebuilds the assessment) keeps them. `history` lets undo step back.
    """

    levels: Dict[Box, int] = field(default_factory=dict)
    history: List[Tuple[Box, Optional[int]]] = field(default_factory=list)  # (box, the grade it had before, None if none)

    def set(self, box: Box, level: int) -> None:
        if level not in range(len(damage.LEVELS)):
            raise ValueError(f"damage level is 0-{len(damage.LEVELS) - 1}")
        self.history.append((box, self.levels.get(box)))
        self.levels[box] = level

    def undo(self) -> Optional[Box]:
        """Step back the last grade; returns that building's box, or None if there is nothing to undo."""
        if not self.history:
            return None
        box, previous = self.history.pop()
        if previous is None:
            self.levels.pop(box, None)
        else:
            self.levels[box] = previous
        return box


@dataclass
class Assessment:
    shape: tuple  # (height, width)
    before: List[Instance] = field(repr=False)
    after: List[Instance] = field(repr=False)
    comparison: change.Comparison = field(repr=False)
    proba: np.ndarray = field(repr=False)  # (len(before), 4)
    georef: Any = None
    corrections: Corrections = field(default_factory=Corrections, repr=False)
    threshold: Optional[float] = None  # the finder's confidence this was built at
    structural: Optional[np.ndarray] = field(default=None, repr=False)  # (len(before), 4) from the building-only classifier, if any
    after_image: Any = field(default=None, repr=False)  # the after image as graded: moved onto the before image if they were apart
    alignment: Optional[align.Fit] = None  # None: nobody measured it
    off_edge: int = 0  # before-buildings left out because the moved after image doesn't reach them

    @property
    def predicted(self) -> np.ndarray:
        """What the classifier said."""
        return self.proba.argmax(1) if len(self.proba) else np.zeros(0, dtype=int)

    @property
    def levels(self) -> np.ndarray:
        """What is shown: the classifier's grade, or the one a person set."""
        return np.array([self.corrections.levels.get(item.box, int(p)) for item, p in zip(self.before, self.predicted)], dtype=int)

    @property
    def worth_checking(self) -> np.ndarray:
        """Which buildings the classifier graded "no damage" without being sure. A grade set by hand settles it."""
        unsure = [bool(p[0] == p.max() and 1 - p[0] >= damage.WORTH_CHECKING) for p in self.proba]
        return np.array([u and item.box not in self.corrections.levels for item, u in zip(self.before, unsure)], dtype=bool)

    @property
    def ranks(self) -> np.ndarray:
        """Where each building comes in a list to check, 1 first: the more chance of any damage the classifier gives it, the sooner.

        Grades set by hand do not move it, so a list someone is working through stays in order.
        """
        out = np.zeros(len(self.proba), dtype=int)
        if len(out):
            out[np.argsort(self.proba[:, 0], kind="stable")] = np.arange(1, len(out) + 1)
        return out

    @cached_property
    def groups(self) -> np.ndarray:
        """The list entry each building belongs to, 1 first. Overlapping outlines, probably of one building, share an entry, which comes
        where the one most likely to be damaged puts it."""
        out, ranks = np.zeros(len(self.before), dtype=int), self.ranks
        for number, members in enumerate(sorted(change.groups(self.before), key=lambda g: ranks[g].min()), 1):
            out[members] = number
        return out

    @property
    def structural_levels(self) -> np.ndarray:
        """What the building-only classifier said about roofs and walls (never corrected by hand: the fixes are for the overall grade)."""
        if self.structural is None:
            raise ValueError("this comparison was made without a structural classifier")
        return self.structural.argmax(1) if len(self.structural) else np.zeros(0, dtype=int)

    def hit(self, x: int, y: int) -> Optional[int]:
        """Index of the before-building under pixel (x, y): the smallest if several overlap, None if none."""
        candidates = [i for i, item in enumerate(self.before) if contains(item, x, y)]
        return min(candidates, key=lambda i: self.before[i].area, default=None)

    @property
    def corrected(self) -> int:
        """How many shown buildings have a grade a person set that differs from the classifier's."""
        return int((self.levels != self.predicted).sum())

    @property
    def status(self) -> List[str]:
        """Per before-building: unchanged, altered (footprint partly changed) or removed (nothing there after)."""
        out = ["removed"] * len(self.before)
        for i, _, iou in self.comparison.pairs:
            if iou >= self.comparison.same:
                out[i] = "unchanged"
            elif iou >= self.comparison.partial:
                out[i] = "altered"
        return out

    def counts(self) -> Dict[str, Any]:
        levels = self.levels
        out = {
            "levels": {name: int((levels == k).sum()) for k, name in enumerate(damage.LEVELS)},
            "worth_checking": int(self.worth_checking.sum()),  # these are also counted as "no damage" above
            "change": self.comparison.counts(),
        }
        if self.alignment is not None:
            fit = self.alignment
            out["alignment"] = {"dx": fit.dx, "dy": fit.dy, "match": round(fit.match, 3), "trusted": fit.trusted, "moved": fit.moves, "off_edge": self.off_edge}
        if self.structural is not None:
            out["structural"] = {name: int((self.structural_levels == k).sum()) for k, name in enumerate(damage.LEVELS)}
        return out

    def buildings(self) -> List[Dict[str, Any]]:
        out = [
            {
                "box": [int(v) for v in item.box], "level": int(level), "name": damage.LEVELS[level],
                "predicted": int(guess), "probabilities": [round(float(p), 3) for p in probs], "worth_checking": bool(check), "change": status,
                "rank": int(rank), "group": int(group), "by_hand": item.box in self.corrections.levels,
            }
            for item, level, guess, probs, check, status, rank, group in zip(
                self.before, self.levels, self.predicted, self.proba, self.worth_checking, self.status, self.ranks, self.groups
            )
        ]  # fmt: skip
        if self.structural is not None:
            for entry, level, probs in zip(out, self.structural_levels, self.structural):
                entry.update(structural=int(level), structural_name=damage.LEVELS[level], structural_probabilities=[round(float(p), 3) for p in probs])
        return out

    def overlay(self, view: str = "overall", minimum: int = 0) -> np.ndarray:
        """(height, width, 4) uint8: each before-building in its damage colour, added buildings in blue.

        `view` is "overall" (the grade shown, hand fixes included) or "structural" (the building-only classifier).
        `minimum` hides buildings graded below it, and the added ones, so `minimum=1` shows only damaged buildings
        and, in the overall view, those worth checking (in their own colour at any `minimum` up to 1).
        """
        if view not in VIEWS:
            raise ValueError(f"view is one of {VIEWS}")
        shown = self.structural_levels if view == "structural" else self.levels
        rgba = np.zeros((*self.shape, 4), dtype=np.uint8)

        def paint(item: Instance, color: tuple) -> None:
            x0, y0, x1, y1 = item.box
            rgba[y0:y1, x0:x1][item.mask] = (*color, 255)

        if minimum <= 0:
            for j in self.comparison.added:
                paint(self.after[j], ADDED_COLOR)
        check = self.worth_checking if view == "overall" else np.zeros(len(self.before), dtype=bool)
        for item, level, unsure in zip(self.before, shown, check):
            if unsure and minimum <= 1:
                paint(item, CHECK_COLOR)
            elif level >= minimum:
                paint(item, LEVEL_COLORS[level])
        return rgba

    def geojson(self) -> Dict[str, Any]:
        items = self.before + [self.after[j] for j in self.comparison.added]
        extra = [
            {"damage": damage.LEVELS[level], "damage_level": int(level), "change": status, "corrected": bool(level != guess), "worth_checking": bool(check), "rank": int(rank), "group": int(group)}
            for level, guess, check, status, rank, group in zip(self.levels, self.predicted, self.worth_checking, self.status, self.ranks, self.groups)
        ] + [{"damage": None, "damage_level": None, "change": "added", "worth_checking": False, "rank": None, "group": None} for _ in self.comparison.added]  # fmt: skip
        if self.structural is not None:
            for entry, level in zip(extra, self.structural_levels):
                entry.update(structural_damage=damage.LEVELS[level], structural_level=int(level))
            for entry in extra[len(self.before) :]:
                entry.update(structural_damage=None, structural_level=None)
        return vector.to_geojson(items, self.georef, extra=extra)


def assess(
    before: Analysis,
    after: Analysis,
    threshold: float,
    classifier: Any,
    instances: Callable[[Analysis, float], List[Instance]],
    corrections: Optional[Corrections] = None,
    structural: Any = None,
    alignment: Optional[align.Fit] = None,
) -> Assessment:
    """`instances(analysis, threshold)` is the building finder's masks (the caller may cache them).

    `corrections` are grades set by hand for this pair; pass the same object for every threshold.
    `structural` is a second classifier that reads only the building (Crop.focus "building"): it grades roofs and walls
    without the water, debris or burnt ground around them.
    `alignment` is the shift between the images (align.fit). If it calls for a move, the after image and its buildings are moved onto
    the before image, so every box, grade and map coordinate stays in the before image's pixels.
    """
    if before.image.size != after.image.size:
        raise ValueError(
            f"the images are {before.image.size[0]}x{before.image.size[1]} and {after.image.size[0]}x{after.image.size[1]}: "
            "a comparison needs two images of the same size covering the same place"
        )
    found_before, found_after = instances(before, threshold), instances(after, threshold)
    after_image, off_edge = after.image, 0
    if alignment is not None and alignment.moves:
        after_image, found_after = align.onto_before(after.image, alignment), align.moved(found_after, alignment, before.image.size)
        kept = [item for item, seen in zip(found_before, align.covered(found_before, alignment, before.image.size)) if seen]
        found_before, off_edge = kept, len(found_before) - len(kept)
    if found_before:
        with telemetry.stage("classify"):
            crops = np.stack([damage.crop_pair(before.image, after_image, item.box, classifier.crop, footprint=item) for item in found_before])
            proba = damage.predict_proba(classifier, crops)
    else:
        proba = np.zeros((0, len(damage.LEVELS)))
    roofs = None
    if structural is not None:
        if found_before:
            with telemetry.stage("classify_structural"):
                crops = np.stack([damage.crop_pair(before.image, after_image, item.box, structural.crop, footprint=item) for item in found_before])
                roofs = damage.predict_proba(structural, crops)
        else:
            roofs = np.zeros((0, len(damage.LEVELS)))
    width, height = before.image.size
    return Assessment(
        (height, width), found_before, found_after, change.compare(found_before, found_after), proba, before.georef,
        corrections if corrections is not None else Corrections(), threshold, roofs, after_image, alignment, off_edge,
    )  # fmt: skip
