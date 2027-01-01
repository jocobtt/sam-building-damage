"""Fetch xBD's original building outlines, one per building (about 60 MB, no images).

    uv run python experiments/fetch_xbd_outlines.py

The mirror the images come from (kshitijrajsharma/xview2-xbd) holds footprints as a raster, where buildings that touch are one
region. `isp-uv-es/xview2-taco` repackages the same release with every building's outline kept. This reads only the label
columns out of its 32 GB archive, by range requests, and writes `.local/xbd/outlines/outlines.parquet`: `scene`
('joplin-tornado_00000012'), `damage` and `polygon_len` per building, and `polygon_xy`, all rings end to end.
sam_plat/outlines.py reads it. It has its own folder because prepare_xbd_pairs.py reads every parquet directly under .local/xbd.

xBD (Gupta et al. 2019). License CC BY-NC-SA 4.0: non-commercial, share-alike.
"""

import zipfile

from sam_plat.outlines import OUTLINES

SOURCE = "datasets/isp-uv-es/xview2-taco/xview2.zip"
COLUMNS = {"ml:source_file": "source_file", "ml:disaster": "disaster", "ml:damage": "damage", "ml:polygon_xy": "polygon_xy", "ml:polygon_len": "polygon_len", "ml:pre_gsd_m": "gsd"}


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(SOURCE, "rb", block_size=2**22) as remote:
        with zipfile.ZipFile(remote).open("METADATA/sample.parquet") as member:
            table = pq.ParquetFile(member).read(columns=list(COLUMNS))
    table = table.rename_columns([COLUMNS[c] for c in table.column_names])
    OUTLINES.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUTLINES)
    print(f"{table.num_rows} scenes written to {OUTLINES}")


if __name__ == "__main__":
    main()
