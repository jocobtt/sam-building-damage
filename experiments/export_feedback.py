"""Turn what was reviewed in the app into a dataset a pipeline can train on.

    uv run python experiments/export_feedback.py                       # building images: .local/feedback -> .local/datasets/feedback
    uv run python experiments/export_feedback.py --kind damage         # reviewed comparisons -> .local/datasets/feedback-damage
    uv run python experiments/export_feedback.py --val-fraction 0.3

Buildings (the default): writes `train.parquet` and `validation.parquet` of 512 px `image` + `mask`
tiles (mask 255 on buildings: the finder's buildings that were kept, plus the ones drawn in). Images
are split whole, by a hash of the image, so re-exporting puts each image on the same side as before.
Train on it with `run.py detector-feedback` (configs/detector-feedback.yaml).

Damage (`--kind damage`): writes `train.parquet` and `validation.parquet` of before/after pairs in
xBD's columns (`t1_image`, `t2_image`, a 0/1 footprint `t1_mask`, and `t2_mask` holding damage level + 1
on each building), the format the damage pipeline reads. Pairs are split whole, by a hash of the two
images. Train on it with `run.py damage-feedback` (configs/damage-feedback.yaml).

Read the caveats in the README first. These sets are small and hand-picked, so the pipelines add them
to the original training data rather than training on them alone, and a new model replaces the
production one only if it holds its score on the fixed held-out test and improves on the reviewed data.
"""

import argparse

from sam_plat import damage_feedback, feedback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["buildings", "damage"], default="buildings")
    parser.add_argument("--feedback", default=".local/feedback")
    parser.add_argument("--out", help="default: .local/datasets/feedback (buildings) or .local/datasets/feedback-damage (damage)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    args = parser.parse_args()

    store = feedback.Store(args.feedback)
    if args.kind == "damage":
        if not store.damage_reviews():
            raise SystemExit('No reviewed comparisons yet. In the before/after mode, fix grades and press "Mark these grades as reviewed".')
        out = args.out or ".local/datasets/feedback-damage"
        counts = damage_feedback.export_pairs(store, out, args.val_fraction)
        print(f"wrote {out}: {counts['train']} train pair(s), {counts['validation']} validation pair(s)", end="")
        print(f" ({counts['skipped_reviews']} review(s) skipped: image or label file missing)" if counts["skipped_reviews"] else "")
        print(f"buildings: {counts['train_buildings']} train, {counts['validation_buildings']} validation")
        print("the damage-feedback pipeline needs min_feedback_buildings validation buildings (default 200) before it will promote anything")
        if not counts["validation_buildings"]:
            print("no validation buildings yet (too few pairs): review more comparisons first")
        return

    if not store.reviews():
        raise SystemExit('No reviewed images yet. In the app, fix mistakes and press "Mark this image as reviewed".')
    out = args.out or ".local/datasets/feedback"
    counts = feedback.export_tiles(store, out, args.val_fraction)
    print(f"wrote {out}: {counts['train']} train tiles, {counts['validation']} validation tiles", end="")
    print(f" ({counts['skipped_reviews']} review(s) skipped: image or mask file missing)" if counts["skipped_reviews"] else "")
    print(f"tiles with a building in them: {counts['train_with_buildings']} train, {counts['validation_with_buildings']} validation")
    print("the detector-feedback pipeline uses all of them; it needs at least min_feedback_tiles validation tiles (default 20) before it will promote anything")
    if not counts["validation_with_buildings"]:
        print("no validation tiles with a building yet (too few images): review more images first")


if __name__ == "__main__":
    main()
