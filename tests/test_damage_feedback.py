"""Grade corrections kept as feedback: the label masks, what they say about the classifier, and the export."""

import numpy as np
import pytest
from PIL import Image

from sam_plat import damage, damage_feedback
from sam_plat.feedback import Store
from sam_plat.segment import Instance


def square(x, y, size=40):
    return Instance(x, y, np.ones((size, size), dtype=bool), 0.9)


def building(predicted, final, confidence=0.8, box=(0, 0, 40, 40)):
    return {"box": list(box), "area": 1600, "predicted": predicted, "final": final, "confidence": confidence, "probabilities": [0.25] * 4}


def review(buildings, before="a", after="b", model="dmg v1"):
    return {"id": before + after, "kind": "damage_review", "before": before, "after": after, "threshold": 0.5, "model": {"damage": model}, "buildings": buildings}


# ---- label masks ------------------------------------------------------------------------


def test_label_mask_reads_back_as_separate_buildings_with_their_levels():
    touching = [(square(10, 10), 0), (square(50, 10), 3)]  # edge to edge: they would merge as one region without the gap
    labels = damage_feedback.label_mask((100, 120), touching)
    assert labels.dtype == np.uint8 and set(np.unique(labels)) == {0, 1, 4}  # level + 1
    found = damage.labelled_buildings(labels > 0, labels)
    assert sorted(level for _, level in found) == [0, 3] and len(found) == 2


def test_a_tiny_building_is_not_eroded_away():
    labels = damage_feedback.label_mask((20, 20), [(square(5, 5, 3), 2)])
    assert (labels == 3).sum() == 9


# ---- the numbers ------------------------------------------------------------------------


def test_scores_of_a_matrix_match_damage_scores():
    final = np.array([0, 0, 0, 1, 2, 3, 3, 1])
    guess = np.array([0, 1, 0, 1, 1, 3, 2, 1])
    ours = damage_feedback.scores_of(damage.confusion(np.eye(4)[guess], final))
    reference = damage.scores(np.eye(4)[guess], final)
    assert ours["accuracy"] == pytest.approx(reference["accuracy"]) and ours["macro_f1"] == pytest.approx(reference["macro_f1"])
    reviews = [review([building(int(g), int(f)) for g, f in zip(guess, final)])]
    assert damage_feedback.matrix(reviews).tolist() == damage.confusion(np.eye(4)[guess], final).tolist()


def test_bootstrap_widens_with_fewer_pairs_and_withholds_intervals_below_five():
    rng = np.random.default_rng(0)
    pairs = [review([building(int(g), int(f)) for g, f in zip(rng.integers(0, 4, 12), rng.integers(0, 4, 12))], before=f"p{k}") for k in range(30)]
    narrow, wide = damage_feedback.bootstrap(pairs), damage_feedback.bootstrap(pairs[:6])
    for result in (narrow, wide):
        assert result["accuracy"]["low"] <= result["accuracy"]["value"] <= result["accuracy"]["high"]
    assert wide["accuracy"]["high"] - wide["accuracy"]["low"] > narrow["accuracy"]["high"] - narrow["accuracy"]["low"]
    assert damage_feedback.bootstrap(pairs[:4])["accuracy"]["low"] is None
    assert damage_feedback.bootstrap(pairs) == narrow  # seeded
    assert damage_feedback.bootstrap([])["accuracy"] is None


def test_summary_counts_corrections_and_per_level_recall():
    pairs = [review([building(0, 0), building(3, 1), building(3, 3), building(2, 2)])]
    out = damage_feedback.summarize(pairs, [{"kind": "relabel"}, {"kind": "relabel"}, {"kind": "undo"}])
    assert out["pairs_reviewed"] == 1 and out["buildings"] == 4 and out["corrected"] == 1 and out["regrades"] == 2
    assert out["recall"]["destroyed"] == 1.0 and out["recall"]["minor"] == 0.0 and out["precision"]["destroyed"] == 0.5
    assert out["models"] == ["dmg v1"]


# ---- findings ---------------------------------------------------------------------------


def test_findings_name_the_commonest_confusion_the_bias_and_whether_confidence_helps():
    wrong = [building(2, 1, confidence=0.82)] * 6 + [building(3, 1, confidence=0.8)] * 2
    right = [building(0, 0, confidence=0.85)] * 10
    text = " ".join(damage_feedback.findings([review(wrong + right)]))
    assert "Only 1 reviewed" in text
    assert "6 building(s) the classifier called 'major' were set to 'minor'" in text
    assert "more severe" in text and "can't flag" in text
    assert "too few to judge" in text  # no 'destroyed' or 'major' ended up reviewed

    easy = [building(2, 1, confidence=0.4)] * 5 + [building(0, 0, confidence=0.9)] * 20
    assert "low confidence is where to look" in " ".join(damage_feedback.findings([review(easy)]))


def test_findings_when_nothing_was_changed_or_nothing_was_shown():
    assert "left as the classifier gave it" in " ".join(damage_feedback.findings([review([building(1, 1)])]))
    assert "nothing to say" in damage_feedback.findings([review([])])[0]


# ---- export -----------------------------------------------------------------------------


def reviewed_pair(store, seed, levels=(0, 1, 2, 3), size=(200, 200)):
    rng = np.random.default_rng(seed)
    before = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    after = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    b, a = store.save_image(before), store.save_image(after)
    items = [(square(10 + 50 * k, 10 + 5 * k), level) for k, level in enumerate(levels)]
    event = f"r{b[:6]}{a[:6]}"
    store.save_labels("damage-labels", event, damage_feedback.label_mask((size[1], size[0]), items))
    store.append("damage_review", event_id=event, before=b, after=a, threshold=0.5, model={"damage": "dmg v1"}, size=list(size), buildings=[])
    return b, a


def test_export_writes_pairs_the_damage_pipeline_reads(tmp_path):
    store = Store(tmp_path / "fb")
    for seed in range(3):
        reviewed_pair(store, seed)
    counts = damage_feedback.export_pairs(store, tmp_path / "out", val_fraction=0.0)  # everything to train
    assert counts == {"skipped_reviews": 0, "train_buildings": 12, "validation_buildings": 0, "validation_corrected": 0, "train": 3, "validation": 0}
    crops, levels = damage.sample_buildings(str(tmp_path / "out"), "train", None, 0, crop=damage.Crop(size=16, context=1.6, min_side=20))
    assert crops.shape == (12, 2, 16, 16, 3) and np.bincount(levels).tolist() == [3, 3, 3, 3]


def test_export_splits_whole_pairs_by_hash_and_skips_broken_reviews(tmp_path):
    store = Store(tmp_path / "fb")
    for seed in range(8):
        reviewed_pair(store, seed, levels=(0, 3))
    store.append("damage_review", before="x", after="y", threshold=0.5, model={}, buildings=[])  # no files
    counts = damage_feedback.export_pairs(store, tmp_path / "out", val_fraction=0.5)
    assert counts["skipped_reviews"] == 1 and counts["train"] + counts["validation"] == 8 and counts["train"] and counts["validation"]
    assert damage_feedback.export_pairs(store, tmp_path / "out2", val_fraction=0.5) == counts


def test_latest_review_of_a_pair_wins(tmp_path):
    store = Store(tmp_path)
    store.append("damage_review", before="a", after="b", threshold=0.5, model={}, buildings=[])
    second = store.append("damage_review", before="a", after="b", threshold=0.6, model={}, buildings=[])
    store.append("damage_review", before="a", after="c", threshold=0.6, model={}, buildings=[])
    assert len(store.damage_reviews()) == 2 and second in {r["id"] for r in store.damage_reviews()}


def test_label_images_round_trip(tmp_path):
    store = Store(tmp_path)
    labels = np.array([[0, 1, 4], [2, 3, 0]], dtype=np.uint8)
    store.save_labels("damage-labels", "e", labels)
    assert np.array_equal(store.load_labels("damage-labels", "e"), labels) and store.load_labels("damage-labels", "missing") is None
