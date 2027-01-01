"""Score the whole chain (find buildings, outline them, grade their damage) against xBD's labels.

No ZenML, web or model imports: it takes buildings already found and grades already predicted. A
labelled building counts as *found* when one found building overlaps it with IoU of at least
`MATCH` (each found building is used at most once). The end-to-end grade of a labelled building is
the classifier's grade for the building that matched it, or "missed" when none did, and a missed
building counts as a wrong answer.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sam_plat import change
from sam_plat.segment import Instance

MATCH = 0.5
LEVELS = 4  # no damage, minor, major, destroyed
MISSED = LEVELS  # the extra column of the confusion matrix
SEVERE = (2, 3)  # major and destroyed: the buildings a responder most needs flagged


@dataclass
class PairResult:
    """One before/after pair, as counts, so any set of pairs can be added up or resampled."""

    confusion: np.ndarray  # (4, 5): true level x (predicted level or missed)
    found: int  # buildings the finder returned
    spurious_severe: int  # returned buildings that matched no labelled one, graded major or destroyed
    iou_sum: float  # over the matched ones
    matched: int


def match(truth: Sequence[Instance], found: Sequence[Instance], threshold: float = MATCH) -> Tuple[List[int], np.ndarray]:
    """For each labelled building the index of the found one it is paired with, or -1; and the IoU matrix.

    One-to-one: the pairing maximises total overlap, and a pair below `threshold` does not count.
    """
    from scipy.optimize import linear_sum_assignment

    if not truth or not found:
        return [-1] * len(truth), np.zeros((len(truth), len(found)))
    iou = change.overlap_matrix(list(truth), list(found))
    rows, cols = linear_sum_assignment(-iou)
    partner = [-1] * len(truth)
    for r, c in zip(rows, cols):
        if iou[r, c] >= threshold:
            partner[r] = int(c)
    return partner, iou


def score_pair(truth: Sequence[Instance], levels: Sequence[int], found: Sequence[Instance], grades: Sequence[int], threshold: float = MATCH) -> PairResult:
    """`levels` are the true damage levels of `truth`; `grades` the classifier's level for each of `found`."""
    partner, iou = match(truth, found, threshold)
    confusion = np.zeros((LEVELS, LEVELS + 1), dtype=int)
    used, iou_sum = set(), 0.0
    for k, level in enumerate(levels):
        if partner[k] < 0:
            confusion[level, MISSED] += 1
        else:
            used.add(partner[k])
            confusion[level, int(grades[partner[k]])] += 1
            iou_sum += float(iou[k, partner[k]])
    spurious = sum(1 for j in range(len(found)) if j not in used and int(grades[j]) in SEVERE)
    return PairResult(confusion, len(found), spurious, iou_sum, len(used))


def metrics(results: Sequence[PairResult]) -> Dict[str, float]:
    """Totals over the pairs given. Ratios whose denominator is zero come out as nan."""
    c = sum(r.confusion for r in results)
    total, found = c.sum(), c[:, :LEVELS].sum()
    returned = sum(r.found for r in results)
    matched = sum(r.matched for r in results)
    severe_hit = c[SEVERE[0] :, SEVERE[0] : LEVELS].sum()
    severe_called = c[:, SEVERE[0] : LEVELS].sum() + sum(r.spurious_severe for r in results)

    def ratio(a: float, b: float) -> float:
        return float(a / b) if b else float("nan")

    recalls = [ratio(c[k, k], c[k].sum()) for k in range(LEVELS)]
    return {
        "buildings": float(total),
        "found_recall": ratio(found, total),
        "found_precision": ratio(matched, returned),
        "outline_iou": ratio(sum(r.iou_sum for r in results), matched),
        "grade_accuracy_on_found": ratio(np.trace(c[:, :LEVELS]), found),
        "end_to_end_accuracy": ratio(np.trace(c[:, :LEVELS]), total),
        "end_to_end_macro_recall": float(np.nanmean(recalls)),
        "severe_recall": ratio(severe_hit, c[SEVERE[0] :].sum()),
        "severe_precision": ratio(severe_hit, severe_called),
    }


def bootstrap(results: Sequence[PairResult], rounds: int = 2000, seed: int = 0) -> Dict[str, Tuple[float, float, float]]:
    """Each metric as (value, low, high): 95% range from resampling whole pairs (buildings in a pair are not independent)."""
    rng = np.random.default_rng(seed)
    base = metrics(results)
    draws = [metrics([results[i] for i in rng.integers(0, len(results), len(results))]) for _ in range(rounds)]
    out = {}
    for key, value in base.items():
        values = np.array([d[key] for d in draws], dtype=float)
        values = values[~np.isnan(values)]
        low, high = (np.percentile(values, [2.5, 97.5]) if len(values) else (float("nan"), float("nan")))
        out[key] = (value, float(low), float(high))
    return out


def group_mean(groups: Dict[str, Sequence[PairResult]], key: str, rounds: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """The metric averaged over groups (disasters), each counting once however many buildings it has, with a 95% range.

    The range resamples the groups and then the pairs inside each, so it says how much the figure could move with a
    different set of disasters, not just different images of these ones. With a handful of groups it is wide, and rightly so.
    """
    rng = np.random.default_rng(seed)
    names = sorted(groups)

    def resampled(name: str) -> float:
        pairs = groups[name]
        return metrics([pairs[i] for i in rng.integers(0, len(pairs), len(pairs))])[key]

    draws = np.array([np.nanmean([resampled(names[g]) for g in rng.integers(0, len(names), len(names))]) for _ in range(rounds)])
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(np.nanmean([metrics(groups[n])[key] for n in names])), float(low), float(high)


def paired_difference(a: Sequence[PairResult], b: Sequence[PairResult], key: str, rounds: int = 2000, seed: int = 0) -> Optional[Tuple[float, float, float]]:
    """metric(b) - metric(a) on the same pairs, with a 95% range from resampling pairs (the same draw for both)."""
    if len(a) != len(b) or not a:
        return None
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(rounds):
        pick = rng.integers(0, len(a), len(a))
        diffs.append(metrics([b[i] for i in pick])[key] - metrics([a[i] for i in pick])[key])
    diffs = np.array(diffs, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    return float(metrics(b)[key] - metrics(a)[key]), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
