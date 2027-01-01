"""The building finder: tiling, detector + SAM on one image, and the web API (tiny random models)."""

import io

import numpy as np
import pytest
from PIL import Image

from sam_plat import detection, segment
from sam_plat.segment import Segmenter


@pytest.fixture(scope="module")
def segmenter(tiny_sam, tiny_detector):
    from transformers import RTDetrForObjectDetection

    weights = detection.weights_to_bytes(RTDetrForObjectDetection.from_pretrained(tiny_detector))
    return Segmenter.from_weights(weights, tiny_sam, None, "cpu")


def photo(width, height, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("length", [100, 512, 513, 1000, 1024, 1500])
def test_windows_cover_the_image_in_full_size_tiles(length):
    starts = segment.window_starts(length)
    assert starts[0] == 0
    assert all(b > a for a, b in zip(starts, starts[1:]))
    ends = [min(s + segment.TILE, length) for s in starts]
    assert ends[-1] == length
    assert all(s2 <= e1 for e1, s2 in zip(ends, starts[1:]))  # no gaps
    if length >= segment.TILE:
        assert all(e - s == segment.TILE for s, e in zip(starts, ends))


def test_windows_are_row_major():
    frames = segment.windows(600, 700)
    assert len(frames) == 4
    assert frames[0] == (0, 0, 512, 512) and frames[-1] == (88, 188, 600, 700)


def test_duplicates_keep_the_most_confident_box():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    keep = segment.drop_duplicates(boxes, np.array([0.6, 0.9, 0.5]))
    assert keep.tolist() == [1, 2]


def test_analyze_and_mask_a_large_image(segmenter):
    image = photo(600, 300)
    analysis = segmenter.analyze(image)
    assert len(analysis.windows) == 2 and len(analysis.embeddings) == 2
    assert len(analysis.boxes) == len(analysis.scores) == len(analysis.window) > 0
    assert (analysis.boxes[:, [0, 2]] <= 600).all() and (analysis.boxes[:, [1, 3]] <= 300).all()

    everything = segmenter.mask(analysis, segment.FLOOR)
    assert everything.shape == (300, 600) and everything.dtype == bool
    nothing = segmenter.mask(analysis, 1.01)
    assert not nothing.any()
    assert analysis.count(1.01) == 0 and analysis.count(segment.FLOOR) == len(analysis.boxes)


def test_analyze_refuses_oversized_images(segmenter):
    with pytest.raises(ValueError, match="longest side"):
        segmenter.analyze(Image.new("RGB", (segment.MAX_SIDE + 1, 10)))


@pytest.fixture()
def client(segmenter):
    from fastapi.testclient import TestClient

    from sam_plat.web import create_app

    tiles = [photo(64, 64, seed) for seed in range(3)]
    info = {"detector": "d v1", "decoder": "SAM as released", "sam": "tiny", "threshold": 0.6}
    return TestClient(create_app(segmenter, info, lambda i: tiles[i], len(tiles)))


@pytest.fixture()
def built_page(tmp_path, monkeypatch):
    """A stand-in for the output of `make ui`: an index that names one hashed asset."""
    from sam_plat import web

    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log('ui')")
    (tmp_path / "index.html").write_text('<!DOCTYPE html><title>Building finder</title><script src="/assets/index-abc123.js"></script>')
    monkeypatch.setattr(web, "STATIC", tmp_path)
    return tmp_path


def test_the_built_page_and_its_assets_are_served(segmenter, built_page):
    from fastapi.testclient import TestClient

    from sam_plat.web import create_app

    client = TestClient(create_app(segmenter, {"detector": "d v1"}))
    page = client.get("/")
    assert page.status_code == 200 and "Building finder" in page.text and "/assets/index-abc123.js" in page.text
    assert page.headers["cache-control"] == "no-cache"  # the index names the current assets, so it must not go stale
    script = client.get("/assets/index-abc123.js")
    assert script.status_code == 200 and "console.log" in script.text
    assert client.get("/assets/missing.js").status_code == 404


def test_without_a_build_the_page_says_how_to_make_one(segmenter, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from sam_plat import web

    monkeypatch.setattr(web, "STATIC", tmp_path / "nothing-here")
    client = TestClient(web.create_app(segmenter, {"detector": "d v1"}))
    page = client.get("/")
    assert page.status_code == 503 and "make ui" in page.text
    assert client.get("/healthz").status_code == 200 and client.get("/api/info").status_code == 200  # the API does not wait for the page


def test_info(client):
    info = client.get("/api/info").json()
    assert info["detector"] == "d v1" and info["samples"] == 3 and info["device"] == "cpu"


def test_analyze_then_fetch_masks(client):
    response = client.post("/api/analyze", content=png(photo(200, 100)))
    assert response.status_code == 200, response.text
    found = response.json()
    assert (found["width"], found["height"], found["windows"]) == (200, 100, 1)
    assert found["detections"] and set(found["detections"][0]) == {"box", "score"}

    overlay = client.get(f"/api/analyze/{found['id']}/mask.png", params={"threshold": segment.FLOOR})
    assert overlay.status_code == 200 and overlay.headers["content-type"] == "image/png"
    assert 0 <= float(overlay.headers["x-coverage"]) <= 1
    image = Image.open(io.BytesIO(overlay.content))
    assert image.mode == "RGBA" and image.size == (200, 100)

    empty = client.get(f"/api/analyze/{found['id']}/mask.png", params={"threshold": 1.0, "style": "binary"})
    binary = Image.open(io.BytesIO(empty.content))
    assert binary.mode == "L" and binary.size == (200, 100)
    assert float(empty.headers["x-coverage"]) == 0 and not np.asarray(binary).any()


def test_geojson_download(client):
    key = client.post("/api/analyze", content=png(photo(200, 100))).json()["id"]
    response = client.get(f"/api/analyze/{key}/buildings.geojson", params={"threshold": segment.FLOOR})
    assert response.status_code == 200 and "attachment" in response.headers["content-disposition"]
    collection = response.json()
    assert collection["type"] == "FeatureCollection" and "not georeferenced" in collection["properties"]["coordinates"]
    for feature in collection["features"]:
        ring = feature["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1] and all(0 <= x <= 200 and 0 <= y <= 100 for x, y in ring)
    assert client.get("/api/analyze/nope/buildings.geojson").status_code == 404


def test_bad_requests(client):
    assert client.post("/api/analyze", content=b"not an image").status_code == 400
    too_wide = client.post("/api/analyze", content=png(Image.new("RGB", (segment.MAX_SIDE + 1, 4))))
    assert too_wide.status_code == 413
    assert client.get("/api/analyze/nope/mask.png").status_code == 404
    key = client.post("/api/analyze", content=png(photo(64, 64))).json()["id"]
    assert client.get(f"/api/analyze/{key}/mask.png", params={"style": "weird"}).status_code == 400


def test_samples(client):
    assert Image.open(io.BytesIO(client.get("/api/samples/1.png").content)).size == (64, 64)
    assert client.post("/api/samples/2/analyze").json()["width"] == 64
    assert client.get("/api/samples/3.png").status_code == 404
    assert client.post("/api/samples/-1/analyze").status_code == 404


def test_oldest_image_is_forgotten(client):
    from sam_plat.web import KEEP_IMAGES

    keys = [client.post("/api/analyze", content=png(photo(64, 64, n))).json()["id"] for n in range(KEEP_IMAGES + 1)]
    assert client.get(f"/api/analyze/{keys[0]}/mask.png").status_code == 404
    assert client.get(f"/api/analyze/{keys[-1]}/mask.png").status_code == 200


@pytest.fixture()
def compare_client(segmenter, tiny_resnet):
    from fastapi.testclient import TestClient

    from sam_plat import damage
    from sam_plat.web import create_app

    classifier = damage.load_base(tiny_resnet).eval()
    sides = {"before": [photo(96, 96, n) for n in range(2)], "after": [photo(96, 96, n + 5) for n in range(2)]}
    app = create_app(segmenter, {"detector": "d v1"}, classifier=classifier, pairs=lambda i, side: sides[side][i], pair_count=2)
    return TestClient(app)


def test_compare_mode_is_only_on_with_a_classifier(client, compare_client):
    assert client.get("/api/info").json()["compare"] is False
    assert client.post("/api/compare", json={"before": "a", "after": "b"}).status_code == 404
    info = compare_client.get("/api/info").json()
    assert info["compare"] is True and info["pairs"] == 2


def test_compare_grades_buildings_and_draws_the_overlay(compare_client):
    ids = [compare_client.post(f"/api/pairs/0/{side}/analyze").json()["id"] for side in ("before", "after")]
    response = compare_client.post("/api/compare", json={"before": ids[0], "after": ids[1], "threshold": segment.FLOOR})
    assert response.status_code == 200, response.text
    result = response.json()
    assert set(result["levels"]) == {"no damage", "minor", "major", "destroyed"}
    assert sum(result["levels"].values()) == len(result["buildings"]) == result["change"]["before"] > 0
    building = result["buildings"][0]
    assert len(building["box"]) == 4 and abs(sum(building["probabilities"]) - 1) < 0.01
    assert building["change"] in ("unchanged", "altered", "removed") and building["name"] in result["levels"]
    assert len(result["added"]) == result["change"]["added"]

    overlay = Image.open(io.BytesIO(compare_client.get(f"/api/compare/{result['id']}/overlay.png").content))
    assert overlay.mode == "RGBA" and overlay.size == (96, 96)
    assert np.asarray(overlay)[..., 3].any()  # something is painted

    collection = compare_client.get(f"/api/compare/{result['id']}/buildings.geojson").json()
    kinds = {f["properties"]["change"] for f in collection["features"]}
    assert kinds <= {"unchanged", "altered", "removed", "added"} and len(collection["features"]) <= len(result["buildings"]) + len(result["added"])
    graded = [f for f in collection["features"] if f["properties"]["change"] != "added"]
    assert all(f["properties"]["damage"] in result["levels"] for f in graded)


def test_compare_rejects_mismatched_and_missing_images(compare_client):
    small = compare_client.post("/api/analyze", content=png(photo(64, 64))).json()["id"]
    big = compare_client.post("/api/analyze", content=png(photo(96, 96))).json()["id"]
    mismatch = compare_client.post("/api/compare", json={"before": small, "after": big})
    assert mismatch.status_code == 400 and "same size" in mismatch.json()["detail"]
    assert compare_client.post("/api/compare", json={"before": "nope", "after": big}).status_code == 404
    assert compare_client.get("/api/compare/nope/overlay.png").status_code == 404
    assert compare_client.get("/api/pairs/0/sideways.png").status_code == 404
    assert compare_client.get("/api/pairs/5/before.png").status_code == 404


@pytest.fixture()
def roofs_client(segmenter, tiny_resnet):
    from fastapi.testclient import TestClient

    from sam_plat import damage
    from sam_plat.web import create_app

    classifier = damage.load_base(tiny_resnet).eval()
    structural = damage.load_base(tiny_resnet, damage.Crop(focus="building")).eval()
    sides = {"before": [photo(96, 96, 0)], "after": [photo(96, 96, 5)]}
    app = create_app(segmenter, {"detector": "d v1", "structural": "s v1"}, classifier=classifier, pairs=lambda i, side: sides[side][i], pair_count=1, structural=structural)
    return TestClient(app)


def compared(client):
    ids = [client.post(f"/api/pairs/0/{side}/analyze").json()["id"] for side in ("before", "after")]
    response = client.post("/api/compare", json={"before": ids[0], "after": ids[1], "threshold": segment.FLOOR})
    assert response.status_code == 200, response.text
    return response.json()


def test_a_structural_classifier_adds_a_roofs_and_walls_view_to_the_comparison(roofs_client, compare_client):
    info = roofs_client.get("/api/info").json()
    assert info["structural_view"] is True and info["structural"] == "s v1"
    assert compare_client.get("/api/info").json()["structural_view"] is False

    result = compared(roofs_client)
    assert set(result["structural"]) == {"no damage", "minor", "major", "destroyed"}
    assert sum(result["structural"].values()) == len(result["buildings"]) > 0
    assert all(b["structural_name"] in result["structural"] and len(b["structural_probabilities"]) == 4 for b in result["buildings"])

    def overlay(key, query=""):
        return roofs_client.get(f"/api/compare/{key}/overlay.png{query}")

    assert overlay(result["id"], "?view=structural").status_code == 200
    assert overlay(result["id"], "?view=structural&minimum=1").status_code == 200
    assert overlay(result["id"], "?view=sideways").status_code == 400
    assert overlay(result["id"], "?minimum=9").status_code == 400
    features = roofs_client.get(f"/api/compare/{result['id']}/buildings.geojson").json()["features"]
    assert all("structural_damage" in f["properties"] for f in features)


def test_without_a_structural_classifier_there_is_no_roofs_view(compare_client):
    result = compared(compare_client)
    assert "structural" not in result and "structural_name" not in result["buildings"][0]
    assert compare_client.get(f"/api/compare/{result['id']}/overlay.png?view=structural").status_code == 404
    assert compare_client.get(f"/api/compare/{result['id']}/overlay.png?minimum=1").status_code == 200  # the filter works on the overall grade


def test_a_shifted_after_image_is_lined_up_shown_and_saved_that_way(segmenter, tiny_resnet, tmp_path):
    from fastapi.testclient import TestClient

    from sam_plat import damage, feedback
    from sam_plat.web import create_app

    noise = np.random.default_rng(0).integers(1, 255, (24, 24, 3), dtype=np.uint8)
    before = Image.fromarray(noise).resize((192, 192), 3)
    after = Image.new("RGB", before.size)
    after.paste(before, (8, 6))
    other = Image.fromarray(noise[::-1, ::-1].copy()).resize((192, 192), 3)
    store = feedback.Store(tmp_path)
    client = TestClient(create_app(segmenter, {"detector": "d v1"}, classifier=damage.load_base(tiny_resnet).eval(), feedback=store))
    keys = [client.post("/api/analyze", content=png(image)).json()["id"] for image in (before, after, other)]

    result = client.post("/api/compare", json={"before": keys[0], "after": keys[1], "threshold": segment.FLOOR}).json()
    assert result["alignment"]["moved"] and (result["alignment"]["dx"], result["alignment"]["dy"]) == (8, 6)
    shown = np.asarray(Image.open(io.BytesIO(client.get(f"/api/compare/{result['id']}/after.png").content)))
    assert np.array_equal(shown[:180, :180], np.asarray(before)[:180, :180])
    assert client.post(f"/api/compare/{result['id']}/review").json()["reviewed"]
    saved = Image.open(store.root / "images" / f"{store.damage_reviews()[0]['after']}.png")
    assert np.array_equal(np.asarray(saved.convert("RGB")), shown)  # what people reviewed is what a retrain will read

    unrelated = client.post("/api/compare", json={"before": keys[0], "after": keys[2], "threshold": segment.FLOOR}).json()
    assert not unrelated["alignment"]["trusted"] and not unrelated["alignment"]["moved"]
