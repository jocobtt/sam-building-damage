"""Adding, removing and reviewing buildings through the web API, with SAM's answers fixed."""

import io

import numpy as np
import pytest
from PIL import Image

from sam_plat import segment
from sam_plat.feedback import Store
from sam_plat.segment import Instance
from tests.test_web import photo, png, segmenter  # noqa: F401  (the fixture)

OFFERED = [Instance(10, 10, np.ones((20, 20), dtype=bool), 0.9), Instance(60, 40, np.ones((15, 25), dtype=bool), 0.7)]


@pytest.fixture()
def app(segmenter, monkeypatch, tmp_path):  # noqa: F811
    from fastapi.testclient import TestClient

    from sam_plat.web import create_app

    monkeypatch.setattr(segmenter, "instances", lambda analysis, threshold: [i for i in OFFERED if i.score >= threshold])

    def union(analysis, threshold):  # what the untouched path draws, from the same fixed buildings
        from sam_plat.web import building_union

        return building_union(analysis.image.size, [i for i in OFFERED if i.score >= threshold])

    monkeypatch.setattr(segmenter, "mask", union)

    def draw(analysis, box):
        x0, y0, x1, y1 = (int(v) for v in box)
        return Instance(x0, y0, np.ones((y1 - y0, x1 - x0), dtype=bool), 1.0) if x1 - x0 >= 4 and y1 - y0 >= 4 else None

    monkeypatch.setattr(segmenter, "instance_from_box", draw)
    store = Store(tmp_path / "fb")
    info = {"detector": "det v1", "decoder": "dec v2", "sam": "tiny", "threshold": 0.5}
    return TestClient(create_app(segmenter, info, feedback=store)), store


def upload(client):
    return client.post("/api/analyze", content=png(photo(200, 100))).json()["id"]


def covered(client, key, threshold=0.5):
    binary = client.get(f"/api/analyze/{key}/mask.png", params={"threshold": threshold, "style": "binary"})
    return np.asarray(Image.open(io.BytesIO(binary.content))) > 0


def test_adding_a_building_draws_it_in_and_logs_it(app):
    client, store = app
    key = upload(client)
    assert client.get("/api/info").json()["feedback"].endswith("fb")
    answer = client.post(f"/api/analyze/{key}/add", json={"box": [100, 50, 130, 80], "threshold": 0.5}).json()
    assert answer["count"] == 3 and answer["added"] == 1 and answer["can_undo"] and answer["box"] == [100, 50, 130, 80]
    assert covered(client, key)[60, 110]  # the new building shows in the mask
    assert not covered(client, key)[5, 190]

    [event] = [e for e in store.events() if e["kind"] == "add"]
    assert event["box"] == [100, 50, 130, 80] and event["model"]["detector"] == "det v1" and event["area"] == 30 * 30
    assert store.load_mask("added", event["id"]).shape == (30, 30)
    assert (store.root / "images" / f"{event['image']}.png").exists()


def test_a_box_with_nothing_in_it_is_refused_and_nothing_is_logged(app):
    client, store = app
    key = upload(client)
    response = client.post(f"/api/analyze/{key}/add", json={"box": [5, 5, 7, 7]})
    assert response.status_code == 400 and "larger" in response.json()["detail"]
    assert client.post(f"/api/analyze/{key}/add", json={"box": [1, 2, 3]}).status_code == 400
    assert store.events() == []


def test_clicking_a_building_removes_it_and_a_click_elsewhere_does_nothing(app):
    client, store = app
    key = upload(client)
    gone = client.post(f"/api/analyze/{key}/reject", json={"x": 15, "y": 15, "threshold": 0.5}).json()
    assert gone["hit"] and gone["box"] == [10, 10, 30, 30] and gone["count"] == 1 and gone["removed"] == 1
    assert not covered(client, key)[15, 15] and covered(client, key)[50, 70]

    nothing = client.post(f"/api/analyze/{key}/reject", json={"x": 150, "y": 90, "threshold": 0.5}).json()
    assert nothing["hit"] is False and nothing["count"] == 1

    [event] = [e for e in store.events() if e["kind"] == "reject"]
    assert event["box"] == [10, 10, 30, 30] and event["score"] == 0.9 and event["threshold"] == 0.5


def test_a_removal_survives_moving_the_threshold(app):
    client, _ = app
    key = upload(client)
    client.post(f"/api/analyze/{key}/reject", json={"x": 15, "y": 15, "threshold": 0.5})
    assert not covered(client, key, threshold=0.3)[15, 15]  # same building, offered again at a lower threshold


def test_taking_back_a_drawn_building_is_not_logged_as_a_model_mistake(app):
    client, store = app
    key = upload(client)
    client.post(f"/api/analyze/{key}/add", json={"box": [100, 50, 130, 80]})
    answer = client.post(f"/api/analyze/{key}/reject", json={"x": 110, "y": 60}).json()
    assert answer["hit"] and answer["added"] == 0 and answer["count"] == 2
    assert [e["kind"] for e in store.events()] == ["add", "undo"]


def test_undo_restores_each_change_in_turn(app):
    client, store = app
    key = upload(client)
    client.post(f"/api/analyze/{key}/reject", json={"x": 15, "y": 15})
    client.post(f"/api/analyze/{key}/add", json={"box": [100, 50, 130, 80]})
    first = client.post(f"/api/analyze/{key}/undo", json={"threshold": 0.5}).json()
    assert first["undone"] and first["added"] == 0 and first["removed"] == 1
    second = client.post(f"/api/analyze/{key}/undo", json={"threshold": 0.5}).json()
    assert second["undone"] and second["removed"] == 0 and second["count"] == 2 and not second["can_undo"]
    assert client.post(f"/api/analyze/{key}/undo", json={}).json()["undone"] is False
    assert covered(client, key)[15, 15]


def test_the_geojson_download_includes_the_edits(app):
    client, _ = app
    key = upload(client)
    client.post(f"/api/analyze/{key}/reject", json={"x": 15, "y": 15})
    client.post(f"/api/analyze/{key}/add", json={"box": [100, 50, 130, 80]})
    features = client.get(f"/api/analyze/{key}/buildings.geojson", params={"threshold": 0.5}).json()["features"]
    assert sorted(f["properties"]["area_pixels"] for f in features) == [15 * 25, 30 * 30]


def test_reviewing_records_what_was_shown_what_was_changed_and_the_final_mask(app):
    client, store = app
    key = upload(client)
    client.post(f"/api/analyze/{key}/reject", json={"x": 70, "y": 50})  # the 0.7 building
    client.post(f"/api/analyze/{key}/add", json={"box": [100, 50, 130, 80]})
    answer = client.post(f"/api/analyze/{key}/review", json={"threshold": 0.5}).json()
    assert answer["reviewed"] and answer["images_reviewed"] == 1

    [review] = store.reviews()
    assert review["threshold"] == 0.5 and review["size"] == [200, 100]
    assert [(b["score"], b["verdict"]) for b in review["buildings"]] == [(0.9, "kept"), (0.7, "removed")]
    assert [a["area"] for a in review["added"]] == [900]
    final = store.load_mask("reviews", review["id"])
    assert final.shape == (100, 200) and final[15, 15] and final[60, 110] and not final[50, 70]

    summary = client.get("/api/feedback/summary").json()
    row = next(r for r in summary["curve"] if r["threshold"] == 0.5)
    assert (row["kept"], row["removed"], row["added"]) == (1, 1, 1) and row["precision"] == 0.5


def test_a_review_with_no_changes_counts_every_building_as_correct(app):
    client, store = app
    key = upload(client)
    client.post(f"/api/analyze/{key}/review", json={"threshold": 0.5})
    [review] = store.reviews()
    assert all(b["verdict"] == "kept" for b in review["buildings"]) and review["added"] == []


def test_unknown_images_are_404_and_the_feedback_off_switch_works(app, segmenter):  # noqa: F811
    client, _ = app
    for path, body in [("add", {"box": [0, 0, 20, 20]}), ("reject", {"x": 1, "y": 1}), ("undo", {}), ("review", {})]:
        assert client.post(f"/api/analyze/nope/{path}", json=body).status_code == 404

    from fastapi.testclient import TestClient

    from sam_plat.web import create_app

    plain = TestClient(create_app(segmenter, {"detector": "d"}))
    assert plain.get("/api/info").json()["feedback"] is None
    key = plain.post("/api/analyze", content=png(photo(100, 100))).json()["id"]
    assert plain.post(f"/api/analyze/{key}/review", json={}).status_code == 404
    assert plain.get("/api/feedback/summary").status_code == 404
    assert plain.post(f"/api/analyze/{key}/add", json={"box": [10, 10, 40, 40]}).status_code in (200, 400)  # editing works, nothing is written


def test_floor_is_the_lowest_threshold_used(app):
    client, _ = app
    key = upload(client)
    answer = client.post(f"/api/analyze/{key}/undo", json={"threshold": 0.0}).json()
    assert answer["count"] == len(OFFERED) and segment.FLOOR > 0


# ---- grading corrections in the before/after mode ----------------------------------------

GRADED = [Instance(10, 10, np.ones((20, 20), dtype=bool), 0.9), Instance(50, 10, np.ones((20, 20), dtype=bool), 0.8), Instance(10, 50, np.ones((20, 20), dtype=bool), 0.7)]
GUESS = [0, 3, 2]  # what the stub classifier says for each


@pytest.fixture()
def grading(segmenter, tiny_resnet, monkeypatch, tmp_path):  # noqa: F811
    from fastapi.testclient import TestClient

    from sam_plat import damage
    from sam_plat.web import create_app

    monkeypatch.setattr(segmenter, "instances", lambda analysis, threshold: [i for i in GRADED if i.score >= threshold] if analysis.image.size == (100, 100) else [])
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: np.eye(4)[GUESS[: len(crops)]] * 0.8 + 0.05)
    classifier = damage.load_base(tiny_resnet).eval()
    store = Store(tmp_path / "fb")
    info = {"detector": "d v1", "decoder": "dec", "sam": "tiny", "damage": "dmg v1"}
    app = create_app(segmenter, info, classifier=classifier, feedback=store)
    return TestClient(app), store


def compared(client, threshold=0.5):
    ids = [client.post("/api/analyze", content=png(photo(100, 100, seed))).json()["id"] for seed in (1, 2)]
    result = client.post("/api/compare", json={"before": ids[0], "after": ids[1], "threshold": threshold}).json()
    return ids, result


def test_a_regrade_updates_the_counts_and_overlay_and_is_logged(grading):
    client, store = grading
    ids, result = compared(client)
    assert result["levels"]["destroyed"] == 1 and result["corrected"] == 0 and not result["can_undo"]
    answer = client.post(f"/api/compare/{result['id']}/relabel", json={"x": 55, "y": 15, "level": 1}).json()
    assert answer["hit"] and answer["predicted"] == 3 and answer["level"] == 1 and answer["box"] == [50, 10, 70, 30]
    assert answer["levels"]["destroyed"] == 0 and answer["levels"]["minor"] == 1 and answer["corrected"] == 1 and answer["can_undo"]
    overlay = Image.open(io.BytesIO(client.get(f"/api/compare/{result['id']}/overlay.png").content))
    assert tuple(np.asarray(overlay)[15, 55, :3]) == (242, 212, 61)  # minor's yellow

    [event] = [e for e in store.events() if e["kind"] == "relabel"]
    assert event["predicted"] == 3 and event["level"] == 1 and event["box"] == [50, 10, 70, 30] and event["model"]["damage"] == "dmg v1"
    assert len(event["probabilities"]) == 4 and (store.root / "images" / f"{event['before']}.png").exists()


def test_a_click_on_no_building_changes_nothing_and_bad_levels_are_refused(grading):
    client, store = grading
    _, result = compared(client)
    nothing = client.post(f"/api/compare/{result['id']}/relabel", json={"x": 90, "y": 90, "level": 2}).json()
    assert nothing["hit"] is False and nothing["corrected"] == 0
    assert client.post(f"/api/compare/{result['id']}/relabel", json={"x": 15, "y": 15, "level": 4}).status_code == 400
    assert client.post("/api/compare/nope/relabel", json={"x": 1, "y": 1, "level": 1}).status_code == 404
    assert [e for e in store.events() if e["kind"] == "relabel"] == []


def test_grades_survive_moving_the_confidence_slider_and_undo_takes_them_back(grading):
    client, _ = grading
    ids, first = compared(client, threshold=0.5)
    client.post(f"/api/compare/{first['id']}/relabel", json={"x": 55, "y": 15, "level": 0})
    again = client.post("/api/compare", json={"before": ids[0], "after": ids[1], "threshold": 0.75}).json()  # a new assessment
    assert again["id"] != first["id"] and again["corrected"] == 1 and again["levels"]["destroyed"] == 0  # (0.8 > 0.75: still shown)
    undone = client.post(f"/api/compare/{again['id']}/undo").json()
    assert undone["undone"] and undone["corrected"] == 0 and undone["levels"]["destroyed"] == 1 and not undone["can_undo"]
    assert client.post(f"/api/compare/{again['id']}/undo").json()["undone"] is False


def test_reviewing_saves_every_building_with_both_grades_and_the_label_image(grading):
    client, store = grading
    _, result = compared(client)
    client.post(f"/api/compare/{result['id']}/relabel", json={"x": 55, "y": 15, "level": 1})  # 3 -> 1
    answer = client.post(f"/api/compare/{result['id']}/review").json()
    assert answer["reviewed"] and answer["pairs_reviewed"] == 1

    [review] = store.damage_reviews()
    assert review["threshold"] == 0.5 and review["model"]["damage"] == "dmg v1" and review["size"] == [100, 100]
    assert [(b["predicted"], b["final"]) for b in review["buildings"]] == [(0, 0), (3, 1), (2, 2)]
    assert all(len(b["probabilities"]) == 4 and 0 < b["confidence"] <= 1 for b in review["buildings"])
    labels = store.load_labels("damage-labels", review["id"])
    assert labels.shape == (100, 100) and labels[20, 20] == 1 and labels[20, 60] == 2 and labels[60, 20] == 3 and labels[90, 90] == 0

    from sam_plat import damage_feedback

    assert damage_feedback.summarize([review])["corrected"] == 1


def test_grading_feedback_is_off_without_a_store(segmenter, tiny_resnet, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient

    from sam_plat import damage
    from sam_plat.web import create_app

    monkeypatch.setattr(segmenter, "instances", lambda analysis, threshold: GRADED if analysis.image.size == (100, 100) else [])
    monkeypatch.setattr("sam_plat.damage.predict_proba", lambda model, crops: np.eye(4)[GUESS[: len(crops)]])
    plain = TestClient(create_app(segmenter, {"detector": "d"}, classifier=damage.load_base(tiny_resnet).eval()))
    _, result = compared(plain, threshold=0.05)
    assert plain.post(f"/api/compare/{result['id']}/relabel", json={"x": 55, "y": 15, "level": 1}).json()["hit"]  # editing still works
    assert plain.post(f"/api/compare/{result['id']}/review").status_code == 404
