"""Grading a before/after pair: the pieces around the models, on synthetic buildings."""

import numpy as np
import pytest
from PIL import Image

from sam_plat import assess
from sam_plat.segment import Analysis, Instance


def square(x, y, size=20):
    return Instance(x, y, np.ones((size, size), dtype=bool), 0.9)


class FakeClassifier:
    """Calls a building destroyed if its after crop is dark: stands in for the network."""

    from sam_plat.damage import Crop

    crop = Crop(size=16)


def analysis(width=120, height=80):
    return Analysis(Image.new("RGB", (width, height)), np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int), [], [])


def test_assessment_statuses_counts_overlay_and_geojson(monkeypatch):
    before = [square(0, 0), square(40, 0), square(80, 0)]
    after = [square(1, 1), square(95, 55)]  # building 0 stays, 1 and 2 are gone, one is new
    proba = np.eye(4)[[0, 3, 2]]
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: proba)
    monkeypatch.setattr("sam_plat.damage.crop_pair", lambda b, a, box, crop, **kw: np.zeros((2, 16, 16, 3), dtype=np.uint8))

    first, second = analysis(), analysis()
    result = assess.assess(first, second, 0.5, FakeClassifier(), lambda a, t: before if a is first else after)

    assert result.status == ["unchanged", "removed", "removed"]
    assert result.counts()["levels"] == {"no damage": 1, "minor": 0, "major": 1, "destroyed": 1}
    assert result.counts()["change"]["added"] == 1
    assert [b["name"] for b in result.buildings()] == ["no damage", "destroyed", "major"]

    overlay = result.overlay()
    assert overlay.shape == (80, 120, 4)
    assert tuple(overlay[5, 5, :3]) == assess.LEVEL_COLORS[0] and tuple(overlay[5, 45, :3]) == assess.LEVEL_COLORS[3]
    assert overlay[40, 60, 3] == 0  # empty ground is transparent

    collection = result.geojson()
    properties = [f["properties"] for f in collection["features"]]
    assert [p["change"] for p in properties] == ["unchanged", "removed", "removed", "added"]
    assert properties[1]["damage"] == "destroyed" and properties[3]["damage"] is None


def test_different_sizes_are_refused():
    with pytest.raises(ValueError, match="same size"):
        assess.assess(analysis(100, 80), analysis(120, 80), 0.5, FakeClassifier(), lambda a, t: [])


def test_no_buildings_is_an_empty_assessment():
    result = assess.assess(analysis(), analysis(), 0.5, FakeClassifier(), lambda a, t: [])
    assert result.counts()["levels"] == {"no damage": 0, "minor": 0, "major": 0, "destroyed": 0}
    assert result.buildings() == [] and not result.overlay().any() and result.geojson()["features"] == []


def graded(monkeypatch, proba=(0, 3, 2), corrections=None):
    before = [square(0, 0), square(40, 0), square(80, 0)]
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: np.eye(4)[list(proba)])
    monkeypatch.setattr("sam_plat.damage.crop_pair", lambda b, a, box, crop, **kw: np.zeros((2, 16, 16, 3), dtype=np.uint8))
    first, second = analysis(), analysis()
    return assess.assess(first, second, 0.5, FakeClassifier(), lambda a, t: before if a is first else [], corrections)


def test_a_corrected_grade_shows_everywhere_and_keeps_what_the_classifier_said(monkeypatch):
    result = graded(monkeypatch)
    assert result.corrected == 0
    result.corrections.set((40, 0, 60, 20), 1)  # destroyed -> minor
    assert result.levels.tolist() == [0, 1, 2] and result.predicted.tolist() == [0, 3, 2] and result.corrected == 1
    assert result.counts()["levels"] == {"no damage": 1, "minor": 1, "major": 1, "destroyed": 0}
    assert tuple(result.overlay()[5, 45, :3]) == assess.LEVEL_COLORS[1]
    corrected = [b for b in result.buildings() if b["predicted"] != b["level"]]
    assert [(b["predicted"], b["level"]) for b in corrected] == [(3, 1)]
    properties = [f["properties"] for f in result.geojson()["features"]]
    assert [p["corrected"] for p in properties] == [False, True, False] and properties[1]["damage"] == "minor"


def test_corrections_survive_a_new_assessment_when_the_object_is_shared(monkeypatch):
    shared = assess.Corrections()
    shared.set((40, 0, 60, 20), 0)
    again = graded(monkeypatch, corrections=shared)  # what happens when the confidence slider moves
    assert again.levels.tolist() == [0, 0, 2]


def test_hit_finds_the_building_under_a_click(monkeypatch):
    result = graded(monkeypatch)
    assert result.hit(45, 5) == 1 and result.hit(5, 5) == 0 and result.hit(70, 70) is None


def test_undo_steps_back_through_regrades_of_the_same_building():
    corrections = assess.Corrections()
    box = (0, 0, 10, 10)
    assert corrections.undo() is None
    corrections.set(box, 1)
    corrections.set(box, 2)
    assert corrections.levels[box] == 2
    assert corrections.undo() == box and corrections.levels[box] == 1
    assert corrections.undo() == box and box not in corrections.levels and corrections.undo() is None
    with pytest.raises(ValueError):
        corrections.set(box, 4)


def test_a_structural_classifier_adds_a_second_view_with_its_own_counts_overlay_and_geojson(monkeypatch):
    before = [square(0, 0), square(40, 0), square(80, 0)]
    after = [square(1, 1), square(95, 55)]  # building 0 stays, 1 and 2 are gone, one is new
    overall, roofs = np.eye(4)[[0, 3, 2]], np.eye(4)[[1, 0, 3]]  # the second classifier disagrees on every building

    class Second(FakeClassifier):
        pass

    second = Second()
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: roofs if model is second else overall)
    monkeypatch.setattr("sam_plat.damage.crop_pair", lambda b, a, box, crop, **kw: np.zeros((2, 16, 16, 3), dtype=np.uint8))
    first, later = analysis(), analysis()
    result = assess.assess(first, later, 0.5, FakeClassifier(), lambda a, t: before if a is first else after, structural=second)

    assert result.levels.tolist() == [0, 3, 2] and result.structural_levels.tolist() == [1, 0, 3]
    assert result.counts()["levels"] == {"no damage": 1, "minor": 0, "major": 1, "destroyed": 1}
    assert result.counts()["structural"] == {"no damage": 1, "minor": 1, "major": 0, "destroyed": 1}
    first_building = result.buildings()[0]
    assert first_building["name"] == "no damage" and first_building["structural_name"] == "minor"
    assert abs(sum(first_building["structural_probabilities"]) - 1) < 0.01

    everything, roof_view = result.overlay(), result.overlay("structural")
    assert tuple(everything[5, 5, :3]) == assess.LEVEL_COLORS[0] and tuple(roof_view[5, 5, :3]) == assess.LEVEL_COLORS[1]
    assert tuple(roof_view[5, 45, :3]) == assess.LEVEL_COLORS[0]  # building 1: "destroyed" overall, "no damage" for its roof
    assert tuple(roof_view[55 + 5, 95 + 5, :3]) == assess.ADDED_COLOR  # the new building still shows
    damaged_roofs = result.overlay("structural", minimum=1)
    assert damaged_roofs[5, 5, 3] == 255 and damaged_roofs[5, 45, 3] == 0 and damaged_roofs[5, 85, 3] == 255
    assert damaged_roofs[55 + 5, 95 + 5, 3] == 0  # a filter on damage hides what was not graded
    overall_damaged = result.overlay("overall", minimum=1)
    assert overall_damaged[5, 5, 3] == 0 and overall_damaged[5, 45, 3] == 255  # no damage overall: hidden by the same filter

    properties = [f["properties"] for f in result.geojson()["features"]]
    assert properties[0]["structural_damage"] == "minor" and properties[0]["damage"] == "no damage"
    assert properties[3]["change"] == "added" and properties[3]["structural_damage"] is None
    with pytest.raises(ValueError, match="view"):
        result.overlay("sideways")


def test_without_a_structural_classifier_nothing_about_roofs_is_reported(monkeypatch):
    result = graded(monkeypatch)
    assert result.structural is None and "structural" not in result.counts()
    assert "structural" not in result.buildings()[0] and "structural_damage" not in result.geojson()["features"][0]["properties"]
    with pytest.raises(ValueError, match="structural"):
        result.structural_levels
    assert result.overlay("overall", minimum=1).shape == result.overlay().shape


def test_an_unsure_no_damage_is_marked_until_a_person_settles_it_and_no_grade_changes(monkeypatch):
    before = [square(0, 0), square(40, 0), square(80, 0)]
    proba = np.array([[0.7, 0.2, 0.1, 0.0], [0.9, 0.1, 0.0, 0.0], [0.3, 0.6, 0.1, 0.0]])  # unsure, sure, and graded minor
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: proba)
    monkeypatch.setattr("sam_plat.damage.crop_pair", lambda b, a, box, crop, **kw: np.zeros((2, 16, 16, 3), dtype=np.uint8))
    first, second = analysis(), analysis()
    result = assess.assess(first, second, 0.5, FakeClassifier(), lambda a, t: before if a is first else [])

    assert result.worth_checking.tolist() == [True, False, False] and result.levels.tolist() == [0, 0, 1]
    assert result.counts()["worth_checking"] == 1 and result.counts()["levels"]["no damage"] == 2
    assert [b["worth_checking"] for b in result.buildings()] == [True, False, False]
    assert [f["properties"]["worth_checking"] for f in result.geojson()["features"]] == [True, False, False]
    everything, filtered = result.overlay(), result.overlay(minimum=1)
    assert tuple(everything[5, 5, :3]) == assess.CHECK_COLOR and tuple(everything[5, 45, :3]) == assess.LEVEL_COLORS[0]
    assert filtered[5, 5, 3] == 255 and filtered[5, 45, 3] == 0  # someone looking for damage still sees it
    assert result.overlay(minimum=2)[5, 5, 3] == 0

    result.corrections.set((0, 0, 20, 20), 0)  # "I looked: no damage"
    assert not result.worth_checking.any() and result.counts()["worth_checking"] == 0
    assert tuple(result.overlay()[5, 5, :3]) == assess.LEVEL_COLORS[0]


def test_buildings_are_ranked_by_their_chance_of_any_damage_and_a_regrade_keeps_the_order(monkeypatch):
    before = [square(0, 0), square(40, 0), square(80, 0)]
    proba = np.array([[0.7, 0.1, 0.1, 0.1], [0.4, 0.0, 0.0, 0.6], [0.1, 0.8, 0.1, 0.0]])  # the surest damage is the minor one
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: proba)
    monkeypatch.setattr("sam_plat.damage.crop_pair", lambda b, a, box, crop, **kw: np.zeros((2, 16, 16, 3), dtype=np.uint8))
    first, second = analysis(), analysis()
    result = assess.assess(first, second, 0.5, FakeClassifier(), lambda a, t: before if a is first else [square(95, 55)])

    assert result.ranks.tolist() == [3, 2, 1]
    result.corrections.set(before[2].box, 0)
    assert [b["rank"] for b in result.buildings()] == [3, 2, 1]
    assert [b["by_hand"] for b in result.buildings()] == [False, False, True]
    assert [f["properties"]["rank"] for f in result.geojson()["features"]] == [3, 2, 1, None]  # the last is new in the after image


def test_nothing_to_rank_is_no_error():
    assert assess.assess(analysis(), analysis(), 0.5, FakeClassifier(), lambda a, t: []).ranks.tolist() == []


def test_overlapping_outlines_share_a_place_in_the_list_that_a_regrade_does_not_move(monkeypatch):
    before = [square(0, 0), square(40, 0, 30), square(42, 2, 12)]  # the last lies inside the one before it
    proba = np.array([[0.5, 0.5, 0, 0], [0.9, 0.1, 0, 0], [0.2, 0.8, 0, 0]])
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: proba)
    monkeypatch.setattr("sam_plat.damage.crop_pair", lambda b, a, box, crop, **kw: np.zeros((2, 16, 16, 3), dtype=np.uint8))
    first, second = analysis(), analysis()
    result = assess.assess(first, second, 0.5, FakeClassifier(), lambda a, t: before if a is first else [square(95, 55)])
    assert result.groups.tolist() == [2, 1, 1] and result.ranks.tolist() == [2, 3, 1]
    result.corrections.set(before[2].box, 0)
    assert [b["group"] for b in result.buildings()] == [2, 1, 1]
    assert [f["properties"]["group"] for f in result.geojson()["features"]] == [2, 1, 1, None]
    assert sum(result.counts()["levels"].values()) == 3  # every outline is still counted
