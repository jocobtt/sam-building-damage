"""Download the test set of disasters outside xBD that experiments/score_new_disasters.py scores: about 1.7 GB into .local/new.

    uv run python experiments/fetch_new_disasters.py

- Ida-BD (Lee, Kaur, Mahdavi-Amiri, Mostafavi 2022; Open Data Commons Attribution; doi 10.17603/ds2-pd9h-6k05), from DesignSafe
- the Turkey earthquake and Texas tornadoes of EBD (Wang, Zhang, Wu 2024; imagery CC BY-NC 4.0; doi 10.6084/m9.figshare.25285009), from Figshare

Files already here at the right size are kept, so an interrupted run can be repeated. For testing only: never train on these.

With --train it fetches Hurricanes Laura and Delta of EBD instead (1.4 GB, into .local/ebd-candidates), which prepare_ebd_buildings.py trains on.
"""

import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Sequence, Tuple

FOLDER = Path(".local/new")
DESIGNSAFE = "https://www.designsafe-ci.org/api/datafiles/tapis/public"
IDA = "designsafe.storage.published/PRJ-3563"
FIGSHARE = "https://api.figshare.com/v2/articles/25285009"
EVENTS = ("EARTHQUAKE-TURKEY", "TEXAS-TORNADOES")
TRAIN = Path(".local/ebd-candidates")  # apart from the test set
TRAIN_EVENTS = ("HURRICANE-LAURA", "HURRICANE-DELTA")


def get(url: str, tries: int = 5) -> bytes:
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as answer:
                return answer.read()
        except OSError:
            if attempt == tries:
                raise
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")


def fetch_ida(folder: Path) -> None:
    files: List[Tuple[str, int]] = []
    for part in ("images", "masks"):
        listing = json.loads(get(f"{DESIGNSAFE}/listing/{IDA}/{part}/?limit=1000"))["listing"]
        files += [(f"{part}/{Path(f['name']).name}", f["length"]) for f in listing]

    def fetch(item: Tuple[str, int]) -> None:
        name, size = item
        path = folder / name
        if path.exists() and path.stat().st_size == size:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        data = get(json.loads(get(f"{DESIGNSAFE}/preview/{IDA}/{urllib.parse.quote(name)}/"))["href"])
        if len(data) != size:
            raise SystemExit(f"{name} came as {len(data)} bytes, not {size}")
        path.write_bytes(data)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, files))
    print(f"Ida-BD: {len(files)} files")


def fetch_ebd(folder: Path, events: Sequence[str] = EVENTS) -> None:
    listed = {f["name"]: f for f in json.loads(get(FIGSHARE))["files"]}
    for event in events:
        if (folder / event).exists():
            print(f"{event}: already here")
            continue
        file = listed[f"{event}.zip"]
        archive = folder / file["name"]
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(get(file["download_url"]))
        if hashlib.md5(archive.read_bytes()).hexdigest() != file["supplied_md5"]:
            raise SystemExit(f"{archive} does not match its published checksum")
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder / event)
        archive.unlink()
        print(f"{event}: unpacked")


if __name__ == "__main__":
    if "--train" in sys.argv[1:]:
        fetch_ebd(TRAIN, TRAIN_EVENTS)
    else:
        fetch_ida(FOLDER / "ida")
        fetch_ebd(FOLDER / "ebd")
