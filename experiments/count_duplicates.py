"""How often does the finder outline one building more than once: as a whole, and again in pieces?

    uv run python -m experiments.count_duplicates --find-only    # once: the finder on the validation pairs, about 15 minutes, cached
    uv run python -m experiments.count_duplicates

Copies are only dropped when their boxes are alike (segment.DUPLICATE_IOU). A piece of a building is not like the whole, so both stay: the building
is counted and listed twice, and a click may grade the other outline. Here an outline is *inside* another if at least half of it lies in a larger one.

Houses that touch can also overlap, and both be right. xBD's separate outlines tell: an outline is right if it is matched to a labelled building, one to
one, at IoU 0.5 (evaluation.match, buildings nobody could grade included). Of the outlines in an overlap, those matched to nothing are the extras.

On the validation pairs, which the finder's confidence was already chosen on, so that a cure may be chosen on them too. The fresh pairs stay unread.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Sequence


from sam_plat import damage, evaluation
from sam_plat.assess import contains
from sam_plat.change import INSIDE, groups, nested
from sam_plat.platform import LOCAL_DIR
from sam_plat.segment import Instance

KINDS = ("both right", "only the larger right", "only the smaller right", "neither right")


def count(found: Sequence[Instance], truth: Sequence[Instance], least: float = INSIDE) -> Counter:
    """What is wrong in one image, as counts that can be added up over images."""
    pairs = nested(found, least)
    right = {j for j in evaluation.match(truth, found)[0] if j >= 0}
    involved = {i for pair in pairs for i in pair}
    pieces = Counter(large for _, large in pairs)
    together = groups(found, least)
    clicked = [min((j for j, b in enumerate(found) if contains(b, (a.box[0] + a.box[2]) // 2, (a.box[1] + a.box[3]) // 2)), key=lambda j: found[j].area, default=i) for i, a in enumerate(found)]
    out: Counter = Counter(
        {
            "images": 1, "images with any": int(bool(pairs)), "outlines": len(found), "labelled": len(truth), "right": len(right),
            "inside another": len({small for small, _ in pairs}), "in an overlap": len(involved), "extras": len(involved - right),
            "holding one": sum(n == 1 for n in pieces.values()), "holding several": sum(n > 1 for n in pieces.values()),
            "entries": len(together), "entries with several right": sum(len(right & set(g)) > 1 for g in together),
            "right, sharing an entry": sum(len(right & set(g)) - 1 for g in together if len(right & set(g)) > 1),
            "a click in the middle picks another": sum(j != i for i, j in enumerate(clicked)),
        }
    )  # fmt: skip
    for small, large in pairs:
        out[KINDS[0] if {small, large} <= right else KINDS[1] if large in right else KINDS[2] if small in right else KINDS[3]] += 1
    return out


def report(title: str, c: Counter) -> None:
    share = lambda n, of: f"{n} ({100 * n / max(of, 1):.1f}%)"
    print(f"\n{title}: {c['images']} images, {c['outlines']} outlines, {c['labelled']} labelled buildings; {share(c['right'], c['outlines'])} of the outlines are right")
    print(f"  images with an overlap {share(c['images with any'], c['images'])}")
    for key in ("inside another", "in an overlap", "extras", "a click in the middle picks another"):
        print(f"  {key:38}{share(c[key], c['outlines'])}")
    print(f"  {'larger ones holding one / several':38}{c['holding one']} / {c['holding several']}")
    print(f"  in the app's list: {c['entries']} entries, {share(c['entries with several right'], c['entries'])} of them with more than one real building, hiding {c['right, sharing an entry']}")
    for kind in KINDS:
        print(f"  overlaps, {kind:28}{share(c[kind], sum(c[k] for k in KINDS))}")


def main() -> None:
    from datasets import load_dataset

    from experiments.score_events import find_buildings
    from sam_plat.outlines import Outlines

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, default=LOCAL_DIR / "datasets" / "xbd-pairs" / "validation.parquet")
    parser.add_argument("--out", type=Path, default=LOCAL_DIR / "duplicates")
    parser.add_argument("--detector", default="building-detector-xbd-outlines")
    parser.add_argument("--decoder", default="sam-buildings-xbd")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--find-only", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    found = find_buildings(args.pairs, args.out, args)
    if not args.find_only:
        rows = load_dataset("parquet", data_files=str(args.pairs), split="train").select_columns(["image_name"])
        outlines = Outlines(rows["image_name"])
        by_least: Dict[float, Counter] = {}
        by_disaster: Dict[str, Counter] = {}
        for name in rows["image_name"]:
            truth = [b for b, _ in outlines.buildings(name)]
            if not truth:
                continue  # nothing to be right about
            for least in (0.3, INSIDE, 0.8):
                c = count(found[name], truth, least)
                by_least.setdefault(least, Counter()).update(c)
                if least == INSIDE:
                    by_disaster.setdefault(damage.disaster_of(name), Counter()).update(c)
        for least, c in by_least.items():
            report(f"at least {least:.0%} inside a larger one", c)
        print("\nextras, by disaster, at least half inside")
        for name, c in sorted(by_disaster.items(), key=lambda item: -item[1]["extras"] / max(item[1]["outlines"], 1)):
            print(f"  {name:24}{c['images']:>4} images {c['outlines']:>6} outlines {c['extras']:>5} extras ({100 * c['extras'] / max(c['outlines'], 1):.1f}%)")
        out: Dict[str, Any] = {"by_least": {str(k): dict(c) for k, c in by_least.items()}, "by_disaster": {k: dict(c) for k, c in by_disaster.items()}}
        (args.out / "counts.json").write_text(json.dumps(out, indent=2))
    sys.stdout.flush()
    os._exit(0)  # MPS can crash at interpreter shutdown


if __name__ == "__main__":
    main()
