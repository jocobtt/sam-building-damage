"""A simulated reviewer for the app's feedback loops: xBD's true labels stand in for a person.

    uv run python -m sam_plat.web --port 8771 --feedback .local/feedback-sim --no-monitor ... &
    uv run python experiments/simulate_review.py --url http://127.0.0.1:8771 --data .local/xbd/hold-00000-of-00006.parquet

This is a SIMULATION, for testing the loop and for sizing what a given amount of correct feedback buys. It
says nothing about how people really use the app. Point it at pairs no model has seen (the xBD `hold` split) and
never at the 40 `test` pairs, which gate every retrain.

For each pair it uploads both images to the running app, runs the comparison, and for every building the
classifier graded it finds the labelled building whose box overlaps it (IoU of 0.5 or more). When the grades differ it
clicks the building in the app and sets xBD's grade, through the same endpoints the browser uses; a click that lands
on a different building than intended is undone at once. Then it marks the comparison reviewed. A building with no
labelled partner (a false alarm, or several touching buildings merged) is left alone and counts as agreed with, which
is what a person who only checks grades would do, and flatters the classifier slightly.

`--kind buildings` does the same for the one-image mode and the building finder: it uploads each before image, reads
back the buildings the app shows at its confidence, removes every shown building that overlaps no labelled one (a click
on it), draws in (a box around it, which SAM outlines) every labelled building the finder did not cover, and marks the
image reviewed. Run it with `--feedback` pointing at a folder of its own, never the one you review in.
"""

import argparse
import io
import json
import random
import sys
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MATCH = 0.5
TRIES = 6  # points to try inside one building before giving up on it


def box_iou(a: List[float], b: List[float]) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def partner(box: List[float], truth: List[Tuple[Any, int]]) -> Optional[int]:
    """Index of the labelled building whose box overlaps `box` most, if that overlap is at least MATCH."""
    scores = [box_iou(box, list(t.box)) for t, _ in truth]
    best = int(np.argmax(scores)) if scores else -1
    return best if best >= 0 and scores[best] >= MATCH else None


def click_points(box: List[float], region: Any, tries: int = TRIES) -> List[Tuple[int, int]]:
    """Pixels of the labelled building, inside the found building's box, nearest its centre first."""
    ys, xs = np.nonzero(region.mask)
    xs, ys = xs + region.x0, ys + region.y0
    inside = (xs >= box[0]) & (xs < box[2]) & (ys >= box[1]) & (ys < box[3])
    xs, ys = xs[inside], ys[inside]
    if not len(xs):
        return []
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    order = np.argsort((xs - cx) ** 2 + (ys - cy) ** 2)[:tries]
    return [(int(xs[i]), int(ys[i])) for i in order]


def call(url: str, path: str, body: Optional[bytes] = None, as_json: bool = False) -> Dict[str, Any]:
    data = json.dumps(body).encode() if as_json else body
    request = urllib.request.Request(url + path, data=data, method="POST", headers={"Content-Type": "application/json"} if as_json else {})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def png(image: Any) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "PNG")
    return buffer.getvalue()


def review_pair(url: str, row: Dict[str, Any], threshold: float, stats: Counter) -> None:
    from sam_plat import damage

    truth = damage.labelled_buildings(np.asarray(row["t1_mask"]), np.asarray(row["t2_mask"]))
    before, after = (call(url, "/api/analyze", png(row[k]))["id"] for k in ("t1_image", "t2_image"))
    shown = call(url, "/api/compare", {"before": before, "after": after, "threshold": threshold}, as_json=True)
    for building in shown["buildings"]:
        stats["shown"] += 1
        k = partner(building["box"], truth)
        if k is None:
            stats["no_partner"] += 1
            continue
        stats["matched"] += 1
        region, level = truth[k][0], truth[k][1]
        stats["classifier_right"] += int(building["predicted"] == level)
        if building["predicted"] == level:
            continue
        done = False
        for x, y in click_points(building["box"], region):
            reply = call(url, f"/api/compare/{shown['id']}/relabel", {"x": x, "y": y, "level": level}, as_json=True)
            if reply["hit"] and reply["box"] == building["box"]:
                stats["corrected"] += 1
                done = True
                break
            if reply["hit"]:  # landed on a neighbour: take it back
                call(url, f"/api/compare/{shown['id']}/undo", b"{}", as_json=False)
                stats["wrong_hit_undone"] += 1
        stats["could_not_click"] += int(not done)
    call(url, f"/api/compare/{shown['id']}/review", b"{}")
    stats["pairs"] += 1


COVER = 0.3  # a shown building is a false alarm below this overlap with the labels; a labelled one is missed below it


def components(mask: np.ndarray, min_area: int) -> List[np.ndarray]:
    """Boolean masks (full image) of the connected regions of `mask` that are at least `min_area` pixels."""
    from scipy import ndimage

    regions, count = ndimage.label(mask)
    found = [regions == k for k in range(1, count + 1)]
    return [m for m in found if m.sum() >= min_area]


def false_alarms(shown: np.ndarray, truth: np.ndarray, min_area: int) -> List[np.ndarray]:
    """Regions of what the app shows that the labels barely cover."""
    return [m for m in components(shown, min_area) if (m & truth).sum() / m.sum() < COVER]


def misses(shown: np.ndarray, truth: np.ndarray, min_area: int) -> List[np.ndarray]:
    """Labelled regions that what the app shows barely covers."""
    return [m for m in components(truth, min_area) if (m & shown).sum() / m.sum() < COVER]


def inside_point(mask: np.ndarray) -> Tuple[int, int]:
    """A pixel of the region nearest its centre of mass (a centroid itself can fall outside a bent shape)."""
    ys, xs = np.nonzero(mask)
    k = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
    return int(xs[k]), int(ys[k])


def padded_box(mask: np.ndarray, pad: int = 3) -> List[float]:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return [float(max(xs.min() - pad, 0)), float(max(ys.min() - pad, 0)), float(min(xs.max() + 1 + pad, w)), float(min(ys.max() + 1 + pad, h))]


def review_image(url: str, row: Dict[str, Any], threshold: float, stats: Counter) -> None:
    from PIL import Image

    from sam_plat import damage

    truth = np.asarray(row["t1_mask"]) > 0
    key = call(url, "/api/analyze", png(row["t1_image"]))["id"]
    with urllib.request.urlopen(f"{url}/api/analyze/{key}/mask.png?threshold={threshold}&style=binary", timeout=600) as response:
        shown = np.asarray(Image.open(io.BytesIO(response.read())).convert("L")) > 127
    stats["shown"] += len(components(shown, damage.MIN_AREA))
    for region in false_alarms(shown, truth, damage.MIN_AREA):
        x, y = inside_point(region)
        reply = call(url, f"/api/analyze/{key}/reject", {"x": x, "y": y, "threshold": threshold}, as_json=True)
        stats["rejected" if reply["hit"] else "reject_missed"] += 1
    stats["labelled"] += len(components(truth, damage.MIN_AREA))
    for region in misses(shown, truth, damage.MIN_AREA):
        try:
            call(url, f"/api/analyze/{key}/add", {"box": padded_box(region), "threshold": threshold}, as_json=True)
            stats["added"] += 1
        except urllib.error.HTTPError:
            stats["add_failed"] += 1
    call(url, f"/api/analyze/{key}/review", {"threshold": threshold}, as_json=True)
    stats["images"] += 1


def main() -> None:
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["damage", "buildings"], default="damage")
    parser.add_argument("--url", default="http://127.0.0.1:8771")
    parser.add_argument("--data", default=".local/xbd/hold-00000-of-00006.parquet")
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip", type=int, default=0, help="skip this many of the shuffled pairs (to continue an earlier run)")
    args = parser.parse_args()
    if "test-" in args.data:
        sys.exit("refusing to review the held-out test pairs: they gate every retrain")

    rows = load_dataset("parquet", data_files=args.data, split="train")
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    info = json.load(urllib.request.urlopen(args.url + "/api/info"))
    threshold = float(info["threshold"])
    print(f"reviewing {args.pairs} pairs from {args.data} at confidence {threshold}; models: {info['detector']}, {info['decoder']}, {info['damage']}", flush=True)
    stats: Counter = Counter()
    review = review_pair if args.kind == "damage" else review_image
    for n, i in enumerate(order[args.skip : args.skip + args.pairs], 1):
        review(args.url, rows[i], threshold, stats)
        if n % 10 == 0 or n == args.pairs:
            print(f"  {n}/{args.pairs} pairs: {dict(stats)}", flush=True)
    if args.kind == "damage":
        matched = max(stats["matched"], 1)
        print(f"\nclassifier right on {stats['classifier_right'] / matched:.3f} of {stats['matched']} matched buildings; {stats['corrected']} grades corrected")
    else:
        print(f"\n{stats['shown']} regions shown, {stats['rejected']} removed as false alarms; {stats['labelled']} labelled, {stats['added']} drawn in as missed")


if __name__ == "__main__":
    main()
