"""Corrections kept as feedback: the edit state, the log, what it says about the model, and the export."""

import json

import numpy as np
import pytest
from PIL import Image

from sam_plat import feedback, segment
from sam_plat.feedback import Edits, Store, summarize
from sam_plat.segment import Instance


def building(x, y, w=10, h=10, score=0.9):
    return Instance(x, y, np.ones((h, w), dtype=bool), score)


# ---- edits ------------------------------------------------------------------------------


def test_edits_drop_removed_buildings_and_add_drawn_ones():
    a, b = building(0, 0), building(30, 30)
    edits = Edits()
    drawn = building(60, 60, score=1.0)
    edits.reject(a)
    edits.add("e1", drawn)
    assert edits.apply([a, b]) == [b, drawn]
    assert a.box in edits.rejected and edits.rejected[a.box] == 0.9


def test_a_removal_holds_when_the_same_building_comes_back():
    edits = Edits()
    edits.reject(building(0, 0))
    again = building(0, 0)  # a new object with the same box, as when the threshold moves
    assert edits.apply([again]) == []


def test_hit_finds_the_smallest_building_under_the_click_and_drawn_ones_first():
    big, small = building(0, 0, 50, 50), building(10, 10, 5, 5)
    edits = Edits()
    assert edits.hit([big, small], 12, 12) is small
    assert edits.hit([big, small], 40, 40) is big
    assert edits.hit([big, small], 90, 90) is None
    drawn = building(0, 0, 50, 50, score=1.0)
    edits.add("e1", drawn)
    assert edits.hit([big, small], 12, 12) is drawn


def test_hit_follows_the_mask_not_the_box():
    mask = np.zeros((10, 10), dtype=bool)
    mask[:5] = True  # top half only
    item = Instance(0, 0, mask, 0.8)
    assert feedback.contains(item, 3, 2) and not feedback.contains(item, 3, 8) and not feedback.contains(item, -1, 2)


def test_undo_steps_back_through_removals_and_additions():
    a = building(0, 0)
    drawn = building(40, 40, score=1.0)
    edits = Edits()
    assert edits.undo() is None
    edits.reject(a)
    edits.add("e1", drawn)
    assert edits.reject(drawn) == "e1"  # removing a drawn-in building just takes it back
    assert not edits.added
    assert edits.undo()[0] == "unadd" and "e1" in edits.added
    assert edits.undo()[0] == "add" and not edits.added
    assert edits.undo()[0] == "reject" and edits.empty and edits.undo() is None


# ---- the log ----------------------------------------------------------------------------


def test_image_id_follows_the_pixels():
    one = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
    same = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
    other = Image.fromarray(np.ones((8, 8, 3), dtype=np.uint8))
    assert feedback.image_id(one) == feedback.image_id(same) != feedback.image_id(other)


def test_store_appends_survives_a_cut_line_and_saves_each_image_once(tmp_path):
    store = Store(tmp_path / "fb")
    first = store.append("reject", image="a", box=[0, 0, 1, 1])
    store.append("add", event_id="chosen", image="a")
    with store.log.open("a") as out:
        out.write('{"id": "cut short')  # a crash mid-write
    events = store.events()
    assert [e["id"] for e in events] == [first, "chosen"] and events[0]["kind"] == "reject" and "time" in events[0]

    picture = Image.fromarray(np.full((8, 8, 3), 7, dtype=np.uint8))
    key = store.save_image(picture)
    path = tmp_path / "fb" / "images" / f"{key}.png"
    stamp = path.stat().st_mtime_ns
    assert store.save_image(picture) == key and path.stat().st_mtime_ns == stamp


def test_masks_round_trip(tmp_path):
    store = Store(tmp_path)
    mask = np.zeros((6, 9), dtype=bool)
    mask[1:4, 2:7] = True
    store.save_mask("added", "e1", mask)
    assert np.array_equal(store.load_mask("added", "e1"), mask) and store.load_mask("added", "missing") is None


# ---- what the log says about the model --------------------------------------------------


def review(image, threshold, verdicts, added=(), detector="det v1"):
    """A review event: `verdicts` is [(score, 'kept'|'removed')], `added` a list of areas."""
    return {
        "id": image, "kind": "review", "image": image, "threshold": threshold, "model": {"detector": detector},
        "buildings": [{"box": [i, 0, i + 1, 1], "score": s, "area": 100, "verdict": v} for i, (s, v) in enumerate(verdicts)],
        "added": [{"box": [0, 0, 1, 1], "area": a} for a in added],
    }  # fmt: skip


def test_summary_gives_precision_and_recall_from_reviewed_images_only():
    reviews = [review("a", 0.5, [(0.9, "kept"), (0.8, "kept"), (0.6, "removed")], added=[50]), review("b", 0.5, [(0.7, "kept")])]
    events = reviews + [{"id": "x", "kind": "reject", "image": "c"}]  # touched, never reviewed: ignored
    out = summarize(reviews, events, thresholds=[0.5])
    row = out["curve"][0]
    assert (row["kept"], row["removed"], row["added"]) == (3, 1, 1)
    assert row["precision"] == pytest.approx(3 / 4) and row["recall"] == pytest.approx(3 / 4)
    assert out["images_reviewed"] == 2 and out["images_touched"] == 3
    assert out["removed_scores"] == [0.6] and out["added_areas"] == [50]


def test_a_higher_threshold_drops_the_weak_buildings_and_a_lower_one_is_not_judged():
    reviews = [review("a", 0.5, [(0.9, "kept"), (0.6, "removed"), (0.55, "removed")], added=[40])]
    curve = {row["threshold"]: row for row in summarize(reviews, [], thresholds=[0.4, 0.5, 0.7])["curve"]}
    assert 0.4 not in curve  # buildings under 0.5 were never shown, so nobody judged them
    assert curve[0.5]["precision"] == pytest.approx(1 / 3)
    assert curve[0.7]["precision"] == 1.0 and curve[0.7]["removed"] == 0  # cutting the false alarms costs no kept building here
    assert curve[0.7]["recall"] == pytest.approx(1 / 2)


def test_summary_is_empty_without_reviews():
    assert summarize([], [])["curve"] == [] and summarize([], [])["images_reviewed"] == 0


def test_reviewing_again_replaces_the_earlier_review(tmp_path):
    store = Store(tmp_path)
    store.append("review", image="a", threshold=0.5, model={}, buildings=[], added=[])
    store.append("reject", image="a")
    second = store.append("review", image="a", threshold=0.6, model={}, buildings=[], added=[])
    assert [r["id"] for r in store.reviews()] == [second]


def test_models_are_reported_separately():
    out = summarize([review("a", 0.5, [(0.9, "kept")], detector="det v1"), review("b", 0.5, [(0.9, "removed")], detector="det v2")], [], thresholds=[0.5])
    assert out["models"]["det v1"]["kept"] == 1 and out["models"]["det v2"]["removed"] == 1


# ---- export -----------------------------------------------------------------------------


def reviewed_image(store, seed, size=(600, 700)):
    """Save an image and a review of it with a building mask; returns the image id."""
    rng = np.random.default_rng(seed)
    picture = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    key = store.save_image(picture)
    mask = np.zeros((size[1], size[0]), dtype=bool)
    mask[100:160, 100:180] = True
    event = "r" + key
    store.save_mask("reviews", event, mask)
    store.append("review", event_id=event, image=key, threshold=0.5, model={}, buildings=[], added=[], size=list(size))
    return key


def test_export_writes_a_dataset_the_detector_pipeline_can_read(tmp_path):
    from datasets import load_dataset

    store = Store(tmp_path / "fb")
    keys = [reviewed_image(store, seed) for seed in range(6)]
    counts = feedback.export_tiles(store, tmp_path / "out", val_fraction=0.5)
    assert counts["skipped_reviews"] == 0 and counts["train"] + counts["validation"] == 6 * 4  # 600x700 is four windows

    total = 0
    for split in ("train", "validation"):
        data = load_dataset(str(tmp_path / "out"), split=split)
        assert set(data.column_names) == {"image", "mask", "boxes", "source"}
        for row in data.select(range(min(3, len(data)))):
            assert row["image"].size == row["mask"].size and max(row["image"].size) <= segment.TILE
            assert set(np.unique(np.asarray(row["mask"]))) <= {0, 255}
        total += len(data)
    assert total == 6 * 4

    sources = {s for split in ("train", "validation") for s in load_dataset(str(tmp_path / "out"), split=split)["source"]}
    assert {s.split(":")[0] for s in sources} == set(keys)  # every reviewed image made it in

    again = feedback.export_tiles(store, tmp_path / "out2", val_fraction=0.5)
    assert again == counts  # the same images land on the same side every time


def test_export_keeps_an_image_whole_on_one_side_and_skips_broken_reviews(tmp_path):
    from datasets import load_dataset

    store = Store(tmp_path / "fb")
    reviewed_image(store, 1)
    store.append("review", image="not-saved", threshold=0.5, model={}, buildings=[], added=[])  # no image, no mask
    counts = feedback.export_tiles(store, tmp_path / "out", val_fraction=0.5)
    assert counts["skipped_reviews"] == 1
    sides = [split for split in ("train", "validation") if (tmp_path / "out" / f"{split}.parquet").exists()]
    assert len(sides) == 1 and len(load_dataset(str(tmp_path / "out"), split=sides[0])) == 4


def test_the_exported_mask_matches_the_reviewed_one(tmp_path):
    from datasets import load_dataset

    store = Store(tmp_path / "fb")
    reviewed_image(store, 3, size=(300, 200))  # one window
    feedback.export_tiles(store, tmp_path / "out", val_fraction=0.0)  # everything to train
    data = load_dataset(str(tmp_path / "out"), split="train")
    mask = np.asarray(data[0]["mask"])
    assert mask.shape == (200, 300) and (mask[100:160, 100:180] == 255).all() and mask.sum() == 255 * 60 * 80


def test_log_lines_are_plain_json(tmp_path):
    store = Store(tmp_path)
    store.append("add", image="a", box=[1.5, 2, 3, 4])
    assert json.loads(store.log.read_text().splitlines()[0])["box"] == [1.5, 2, 3, 4]


def test_bootstrap_intervals_cover_the_point_estimate_and_widen_with_fewer_images():
    many = [review(f"i{k}", 0.5, [(0.9, "kept")] * 8 + [(0.8, "removed")] * (k % 3), added=[10] * (k % 2)) for k in range(40)]
    wide = feedback.bootstrap(many[:6], 0.5)
    narrow = feedback.bootstrap(many, 0.5)
    for result in (wide, narrow):
        assert result["precision"]["low"] <= result["precision"]["value"] <= result["precision"]["high"]
        assert result["recall"]["low"] <= result["recall"]["value"] <= result["recall"]["high"]
    assert wide["precision"]["high"] - wide["precision"]["low"] > narrow["precision"]["high"] - narrow["precision"]["low"]
    assert narrow["images"] == 40 and feedback.bootstrap(many, 0.5) == narrow  # seeded: same answer every time


def test_bootstrap_skips_images_reviewed_above_the_threshold_and_handles_nothing():
    reviews = [review("a", 0.7, [(0.9, "kept")])]
    assert feedback.bootstrap(reviews, 0.5) == {"images": 0, "precision": None, "recall": None}
    assert feedback.bootstrap([], 0.5)["images"] == 0


def test_the_export_loads_through_the_detector_pipelines_own_loader(tmp_path):
    from sam_plat import detection

    store = Store(tmp_path / "fb")
    for seed in range(6):
        reviewed_image(store, seed, size=(300, 200))  # one window each, one building each
    counts = feedback.export_tiles(store, tmp_path / "out", val_fraction=0.5)
    assert counts["train_with_buildings"] + counts["validation_with_buildings"] == 6
    kwargs = dict(class_id=255, image_column="image", label_column="mask", min_region_fraction=0.0005, seed=0)
    train = detection.load_tiles(str(tmp_path / "out"), "train", counts["train_with_buildings"], **kwargs)
    validation = detection.load_tiles(str(tmp_path / "out"), "validation", counts["validation_with_buildings"], **kwargs)
    assert len(train) == counts["train_with_buildings"] and len(validation) == counts["validation_with_buildings"]
    image, boxes = train[0]
    assert image.shape == (200, 300, 3) and boxes.shape == (1, 4) and boxes.tolist() == [[100, 100, 180, 160]]


def test_findings_say_when_false_alarms_cannot_be_thresholded_away():
    confident = [review(f"i{k}", 0.5, [(0.9, "kept"), (0.85, "removed"), (0.88, "kept")]) for k in range(3)]
    text = " ".join(feedback.findings(confident, 0.5))
    assert "Only 3 reviewed" in text and "can't separate" in text and "train on them" in text
    separable = [review(f"i{k}", 0.5, [(0.9, "kept"), (0.55, "removed"), (0.88, "kept")]) for k in range(40)]
    text = " ".join(feedback.findings(separable, 0.5))
    assert "Only" not in text and "higher threshold removes them" in text


def test_findings_notice_small_misses_and_mixed_detectors():
    misses = [review(f"i{k}", 0.5, [(0.9, "kept")], added=[20]) for k in range(2)]  # kept area is 100
    assert "small" in " ".join(feedback.findings(misses, 0.5))
    mixed = [review("a", 0.5, [(0.9, "kept")], detector="v1"), review("b", 0.5, [(0.9, "kept")], detector="v2")]
    assert "different detector versions" in " ".join(feedback.findings(mixed, 0.5))
    assert "nothing to say" in feedback.findings([review("a", 0.7, [])], 0.5)[0]
    assert "matched" in feedback.findings([review("a", 0.5, [(0.9, "kept")])] * 1, 0.5)[-1]


def test_no_interval_is_claimed_from_a_handful_of_images():
    few = [review(f"i{k}", 0.5, [(0.9, "kept")] * 5, added=[10]) for k in range(feedback.MIN_FOR_INTERVAL - 1)]
    result = feedback.bootstrap(few, 0.5)
    assert result["precision"]["low"] is None and result["recall"]["high"] is None and result["recall"]["value"] == pytest.approx(5 / 6)


def test_touching_buildings_stay_two_boxes_in_the_export(tmp_path):
    from sam_plat import detection

    store = Store(tmp_path / "fb")
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8))
    mask = np.zeros((200, 300), dtype=bool)
    mask[50:90, 100:180] = True  # two houses sharing a wall, one of them drawn in by hand
    store.save_mask("reviews", "r", mask)
    kept = {"box": [100, 50, 140, 90], "score": 0.9, "area": 1600, "verdict": "kept"}
    removed = {"box": [10, 10, 40, 40], "score": 0.6, "area": 900, "verdict": "removed"}
    store.append("review", "r", image=store.save_image(image), threshold=0.5, model={}, buildings=[kept, removed], added=[{"box": [140, 50, 180, 90], "area": 1600}], size=[300, 200])
    feedback.export_tiles(store, tmp_path / "out", val_fraction=0.0)
    (_, boxes), = detection.load_tiles(str(tmp_path / "out"), "train", 1, class_id=255)
    assert sorted(boxes.tolist()) == [[100, 50, 140, 90], [140, 50, 180, 90]]
