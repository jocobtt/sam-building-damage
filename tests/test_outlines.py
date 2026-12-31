import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sam_plat import outlines
from sam_plat.detection import boxes_in


@pytest.fixture()
def path(tmp_path):
    squares = [[(0, 0), (20, 0), (20, 20), (0, 20)], [(20, 0), (40, 0), (40, 20), (20, 20)], [(60, 60), (62, 60), (62, 62), (60, 62)]]
    rings = [[float(v) for point in ring for v in point] for ring in squares]
    table = pa.table({
        "source_file": ["joplin-tornado_00000001", "empty_00000001"],
        "damage": pa.array([[0, 4, 3], []], pa.list_(pa.uint8())),
        "polygon_xy": pa.array([sum(rings, []), []], pa.list_(pa.float64())),
        "polygon_len": pa.array([[4, 4, 4], []], pa.list_(pa.int32())),
    })
    pq.write_table(table, tmp_path / "outlines.parquet")
    return tmp_path / "outlines.parquet"


def test_touching_buildings_stay_apart_and_slivers_are_dropped(path):
    found = outlines.Outlines(path=path).buildings("tier3/images/joplin-tornado_00000001", (100, 100))
    assert [level for _, level in found] == [0, outlines.UNGRADED]
    assert all(b.area == pytest.approx(400, rel=0.15) for b, _ in found)
    assert found[0][0].box[0] == 0 and found[1][0].box[0] in (20, 21)


def test_only_buildings_with_a_right_answer_are_graded(path):
    known = outlines.Outlines(["test/images/joplin-tornado_00000001", "x/empty_00000001"], path)
    assert [level for _, level in known.graded("joplin-tornado_00000001", (100, 100))] == [0]
    assert known.graded("empty_00000001") == [] and "nowhere_00000001" not in known


def test_tile_boxes_are_cut_at_the_edge_and_slivers_left_out():
    boxes = np.array([[10, 10, 30, 30], [90, 10, 130, 30], [99, 40, 139, 60]], dtype=float)
    assert boxes_in(boxes, (0, 0, 120, 100)).tolist() == [[10, 10, 30, 30], [90, 10, 120, 30], [99, 40, 120, 60]]
    assert boxes_in(boxes, (0, 0, 100, 100)).tolist() == [[10, 10, 30, 30]]
