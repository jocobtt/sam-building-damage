"""How does the app behave under load? Latency percentiles, throughput and where the time goes, at several concurrencies.

    uv run python experiments/load_test.py --url http://127.0.0.1:8765 [--image tile.png] [--concurrency 1 2 4] [--requests 8]

Posts the same image to /api/analyze with N clients at once. The app serves one request at a time (one model, one
accelerator), so extra clients queue: the point of the test is to show how much. Each answer carries a `Server-Timing` header
that splits its time into stages, so "slow because busy" (`queue`) is separate from "slow because heavy" (everything else).
Only the standard library is used. Whatever the app is running on is what is measured: a laptop's GPU, a CPU pod.

Read the numbers with their size in mind: percentiles of eight requests are not stable, and p95 of eight is nearly the maximum.
Raise --requests for a number you would quote. With no --image it fetches the app's first sample pair, else makes a noise image
(which has few buildings, so it understates the work).
"""

import argparse
import io
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional


def percentile(values: List[float], q: float) -> float:
    """Nearest-rank percentile (q in 0-100) of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def parse_server_timing(header: Optional[str]) -> Dict[str, float]:
    """'queue;dur=1.5, detect;dur=20.0' -> {'queue': 0.0015, 'detect': 0.02} (seconds)."""
    out: Dict[str, float] = {}
    for part in (header or "").split(","):
        name, _, rest = part.strip().partition(";dur=")
        if name and rest:
            out[name] = float(rest) / 1000
    return out


def fetch(url: str, timeout: float = 30) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def metrics_value(text: str, name: str) -> Optional[float]:
    for line in text.splitlines():
        if line.startswith(name + " "):
            return float(line.rsplit(" ", 1)[1])
    return None


def one_request(url: str, body: bytes, request_id: str, timeout: float) -> Dict[str, Any]:
    request = urllib.request.Request(
        url + "/api/analyze", data=body, method="POST", headers={"Content-Type": "image/png", "X-Request-ID": request_id}
    )  # fmt: skip
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
            return {"seconds": time.perf_counter() - start, "status": response.status, "stages": parse_server_timing(response.headers.get("Server-Timing")), "detections": len(payload.get("detections", []))}
    except urllib.error.HTTPError as error:
        return {"seconds": time.perf_counter() - start, "status": error.code, "stages": {}, "detections": 0}
    except (urllib.error.URLError, TimeoutError, OSError):
        return {"seconds": time.perf_counter() - start, "status": 0, "stages": {}, "detections": 0}


def run_level(url: str, body: bytes, clients: int, total: int, timeout: float) -> Dict[str, Any]:
    """`total` requests, `clients` at a time, all clients hammering until the requests run out."""
    counter = iter(range(total))
    guard = threading.Lock()
    results: List[Dict[str, Any]] = []

    def worker() -> None:
        while True:
            with guard:
                n = next(counter, None)
            if n is None:
                return
            results.append(one_request(url, body, f"load-{clients}-{n}", timeout))

    start = time.perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        for future in [pool.submit(worker) for _ in range(clients)]:
            future.result()
    wall = time.perf_counter() - start
    good = [r for r in results if r["status"] == 200]
    summary: Dict[str, Any] = {"clients": clients, "requests": len(results), "errors": len(results) - len(good), "wall_seconds": round(wall, 2), "throughput_per_second": round(len(good) / wall, 3)}
    if good:
        seconds = [r["seconds"] for r in good]
        queue = [r["stages"].get("queue", 0.0) for r in good]
        work = [sum(v for k, v in r["stages"].items() if k != "queue") for r in good]
        summary.update(
            p50=round(percentile(seconds, 50), 2), p95=round(percentile(seconds, 95), 2), p99=round(percentile(seconds, 99), 2),
            max=round(max(seconds), 2), mean_queue=round(sum(queue) / len(queue), 2), mean_work=round(sum(work) / len(work), 2),
            detections=good[0]["detections"],
        )  # fmt: skip
    return summary


def noise_png(side: int = 1024) -> bytes:
    import numpy as np
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (side, side, 3), dtype=np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


def table(rows: List[Dict[str, Any]]) -> str:
    head = ("clients", "requests", "errors", "req/s", "p50 s", "p95 s", "p99 s", "max s", "queue s", "work s")
    lines = [head]
    for r in rows:
        lines.append((str(r["clients"]), str(r["requests"]), str(r["errors"]), str(r["throughput_per_second"])) + tuple(str(r.get(k, "-")) for k in ("p50", "p95", "p99", "max", "mean_queue", "mean_work")))
    widths = [max(len(line[i]) for line in lines) for i in range(len(head))]
    return "\n".join("  ".join(cell.rjust(width) for cell, width in zip(line, widths)) for line in lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", help="a PNG or JPEG to post (default: the app's first sample pair, else noise)")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=8, help="requests per concurrency level")
    parser.add_argument("--warmup", type=int, default=1, help="requests not counted (the first one warms caches)")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--out", help="write the results as JSON")
    args = parser.parse_args(argv)
    url = args.url.rstrip("/")

    try:
        info = json.loads(fetch(url + "/api/info"))
    except OSError as error:
        print(f"cannot reach {url}: {error}", file=sys.stderr)
        return 1
    if args.image:
        body, source = open(args.image, "rb").read(), args.image
    elif info.get("pairs"):
        body, source = fetch(url + "/api/pairs/0/before.png"), "the app's first sample pair"
    else:
        body, source = noise_png(), "1024x1024 noise"
    print(f"app: {info.get('detector')} + {info.get('decoder')} on {info.get('device')}; image: {source} ({len(body) // 1024} KB)")

    for _ in range(args.warmup):
        one_request(url, body, "load-warmup", args.timeout)
    rows = []
    for clients in args.concurrency:
        rows.append(run_level(url, body, clients, args.requests, args.timeout))
        print(f"  done: {clients} client(s)")
    after = fetch(url + "/metrics").decode()
    print("\n" + table(rows))
    peak = metrics_value(after, "sam_process_peak_memory_bytes")
    print(f"\npeak memory of the app so far: {peak / 2**30:.2f} GiB" if peak else "")
    print("queue = time waiting for the model; work = the rest (detect, encode, decode...). p95/p99 of a few requests are close to the maximum.")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump({"app": {k: info.get(k) for k in ("detector", "decoder", "damage", "device")}, "image": source, "levels": rows, "peak_memory_bytes": peak}, handle, indent=2)
    return 0 if all(r["errors"] == 0 for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
