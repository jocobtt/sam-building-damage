"""What people's corrections say about the building finder and the damage classifier.

    uv run python experiments/feedback_report.py                 # reads .local/feedback
    uv run python experiments/feedback_report.py --threshold 0.6

Both parts read the same folder. Only images (or before/after comparisons) marked "reviewed" in the app count. Precision is the share of the buildings shown that
were kept; recall is the share of the real buildings (kept plus drawn in) that were shown. Intervals
resample whole images. Both are measured on buildings at or above the confidence the image was
reviewed at: anything lower was never shown, so nobody judged it, and recall is therefore the
recall *among what the detector offers*, not of every building in the world.

A note on selection: images get reviewed because someone chose them, not at random, so these
numbers describe the images people looked at. They are a signal for what to fix, and are not a
substitute for the held-out test set, which stays untouched by feedback.
"""

import argparse

from sam_plat import damage, damage_feedback, feedback


def percent(entry) -> str:
    if entry is None:
        return "n/a"
    if entry["low"] is None:
        return f"{100 * entry['value']:.1f}%  (too few images for an interval: need {feedback.MIN_FOR_INTERVAL})"
    return f"{100 * entry['value']:.1f}%  (95%: {100 * entry['low']:.0f}-{100 * entry['high']:.0f}%)"


def buildings_section(store: feedback.Store, threshold) -> None:
    reviews = store.reviews()
    summary = store.summary()
    print(f"BUILDING FINDER: {summary['events']} events on {summary['images_touched']} image(s); {summary['images_reviewed']} reviewed")
    if not reviews:
        print("  Nothing reviewed yet. In the one-image mode, fix mistakes and press \"Mark this image as reviewed\".")
        return
    threshold = threshold if threshold is not None else max(r["threshold"] for r in reviews)
    result = feedback.bootstrap(reviews, threshold)
    print(f"\nAt confidence {threshold:.2f} ({result['images']} image(s)):")
    print(f"  precision {percent(result['precision'])}")
    print(f"  recall    {percent(result['recall'])}")

    print("\nBy confidence threshold (pooled over images reviewed at or below it):")
    print(f"  {'threshold':>9} {'kept':>6} {'removed':>8} {'missed':>7} {'precision':>10} {'recall':>8} {'F1':>6}")
    for row in summary["curve"]:
        f1 = "n/a" if row["f1"] is None else f"{row['f1']:.2f}"
        recall = "n/a" if row["recall"] is None else f"{row['recall']:.2f}"
        print(f"  {row['threshold']:>9.2f} {row['kept']:>6} {row['removed']:>8} {row['added']:>7} {row['precision']:>10.2f} {recall:>8} {f1:>6}")

    if summary["models"]:
        print("\nBy detector version (at each image's own review threshold):")
        for name, row in sorted(summary["models"].items()):
            print(f"  {name}: {row['images']} image(s), kept {row['kept']}, removed {row['removed']}, missed {row['added']}")

    print("\nWhat it suggests:")
    for line in feedback.findings(reviews, threshold):
        print(f"  - {line}")


def damage_section(store: feedback.Store) -> None:
    reviews = store.damage_reviews()
    summary = damage_feedback.summarize(reviews, store.events())
    print(f"\nDAMAGE CLASSIFIER: {summary['regrades']} grade(s) set by hand; {summary['pairs_reviewed']} comparison(s) reviewed, {summary['buildings']} buildings")
    if not reviews:
        print("  Nothing reviewed yet. In the before/after mode, fix grades and press \"Mark these grades as reviewed\".")
        return
    print(f"  the classifier's grade was changed on {summary['corrected']} of {summary['buildings']} buildings")
    print(f"  accuracy  {percent(summary['accuracy'])}")
    print(f"  macro-F1  {percent(summary['macro_f1'])}")
    names = damage.LEVELS
    print("\n  reviewer's grade (rows) against the classifier's (columns):")
    print(f"  {'':12}" + "".join(f"{n:>11}" for n in names) + "     recall")
    for k, name in enumerate(names):
        recall = summary["recall"][name]
        print(f"  {name:12}" + "".join(f"{v:>11}" for v in summary["matrix"][k]) + f"{'n/a' if recall is None else f'{recall:.2f}':>11}")
    print(f"  {'precision':12}" + "".join(f"{'n/a' if summary['precision'][n] is None else format(summary['precision'][n], '.2f'):>11}" for n in names))
    print("\n  What it suggests:")
    for line in damage_feedback.findings(reviews):
        print(f"  - {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feedback", default=".local/feedback")
    parser.add_argument("--threshold", type=float, help="building finder: confidence to report at (default: the highest one any image was reviewed at)")
    parser.add_argument("--only", choices=["buildings", "damage"], help="report just one part")
    args = parser.parse_args()

    store = feedback.Store(args.feedback)
    if args.only != "damage":
        buildings_section(store, args.threshold)
    if args.only != "buildings":
        damage_section(store)


if __name__ == "__main__":
    main()
