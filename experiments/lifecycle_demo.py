"""One model lifecycle, start to finish, offline, in about a minute: train, gate, serve, observe, correct, retrain, roll back.

    uv run python experiments/lifecycle_demo.py [--verbose] [--keep]

Everything runs in a throwaway ZenML store and a temp folder (your registry and data are not touched), on synthetic data and
tiny random-weight models, so the numbers mean nothing. What it checks is the plumbing that holds the real platform together:

  1. train a damage classifier through the `damage` pipeline; its gate promotes the first version to `production`
  2. serve production in the app, over a real socket
  3. a scripted reviewer corrects and reviews comparisons through the app's own HTTP endpoints (the feedback loop's input)
  4. read what an operator sees: Prometheus metrics, per-request stage timings, structured access-log lines
  5. export the reviews and run the `damage-feedback` pipeline: a candidate trained on the originals plus the reviews goes
     through the gate, which promotes it or refuses it, with its reason recorded
  6. restart the app: it serves whatever production now is
  7. roll production back (`sam_plat.registry`) to the last version that passed a gate, restart, and confirm the app serves it

Every claim is asserted: the script exits non-zero at the first thing that is not as stated. The cluster version of steps 2 and 6
is `make deploy-app` and `kubectl rollout restart`; the registry steps are identical.
"""

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(tempfile.mkdtemp(prefix="sam-lifecycle-"))
# Before zenml is imported anywhere: a throwaway store, never the real one.
os.environ.update(
    ZENML_CONFIG_PATH=str(ROOT / "zenml-config"), ZENML_REPOSITORY_PATH=str(ROOT / "repo"), ZENML_ANALYTICS_OPT_IN="false",
    ZENML_LOGGING_VERBOSITY="ERROR", MLFLOW_ALLOW_FILE_STORE="true", MLFLOW_DISABLE_AGENT_HINT="1", HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false", HF_DATASETS_DISABLE_PROGRESS_BARS="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error", TQDM_DISABLE="1",
)  # fmt: skip
(ROOT / "repo").mkdir()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

from sam_plat import damage, damage_feedback, registry, synthetic, telemetry, web  # noqa: E402
from sam_plat.cli import main as run_pipeline  # noqa: E402
from sam_plat.feedback import Store  # noqa: E402

MODEL = "demo-damage"
STACK = "demo-local"
CROP = {"crop_size": 32, "context": 1.6}  # the same for every version: the gate refuses a candidate that reads another crop
VERBOSE = False


def step(number: int, title: str) -> None:
    print(f"\n== {number}. {title}", flush=True)


def say(text: str) -> None:
    print(f"   {text}", flush=True)


def check(condition: bool, text: str) -> None:
    if not condition:
        print(f"   FAILED: {text}", flush=True)
        raise SystemExit(1)
    print(f"   ok: {text}", flush=True)


def quietly(call, *args):  # type: ignore[no-untyped-def]
    """Run a pipeline without ZenML's progress output (shown only if it fails, or with --verbose)."""
    if VERBOSE:
        return call(*args)
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            return call(*args)
    except BaseException:
        print(sink.getvalue()[-3000:], file=sys.stderr)
        raise


def http(url: str, path: str, body=None, kind: str = "json"):  # type: ignore[no-untyped-def]
    """GET, or POST a JSON object / raw image bytes; returns (decoded body, headers)."""
    data = headers = None
    if body is not None:
        data = body if kind == "image" else json.dumps(body).encode()
        headers = {"Content-Type": "image/png" if kind == "image" else "application/json"}
    with urllib.request.urlopen(urllib.request.Request(url + path, data=data, headers=headers or {}), timeout=120) as response:
        raw = response.read()
        return (raw.decode() if path == "/metrics" else json.loads(raw)), {k.lower(): v for k, v in response.headers.items()}


def register_stack(client) -> None:  # type: ignore[no-untyped-def]
    from zenml.enums import StackComponentType as T

    client.create_stack_component("demo-mlflow", "mlflow", T.EXPERIMENT_TRACKER, {"tracking_uri": f"file://{ROOT / 'mlruns'}"})
    client.create_stack(STACK, components={T.ORCHESTRATOR: "default", T.ARTIFACT_STORE: "default", T.EXPERIMENT_TRACKER: "demo-mlflow"})
    client.create_secret("hf", values={"HF_TOKEN": "not-a-real-token"})


def serve(finder, spec: str, feedback_dir: Path):  # type: ignore[no-untyped-def]
    """Start the app the way `python -m sam_plat.web` does: load the registry's version, label it, listen. Returns (url, stop, version)."""
    weights, _, number = web.registered(spec, "classifier_weights")
    classifier = damage.load_classifier(weights)
    info = {"detector": "scripted finder", "decoder": "none", "sam": "tiny", "damage": web.served_label(spec, number), "threshold": 0.5}
    url, stop = web.serve_in_background(web.create_app(finder, info, classifier=classifier, feedback=Store(feedback_dir)))
    return url, stop, number


def review_scene(url: str, seed: int) -> int:
    """A scripted reviewer: compare a before/after scene through the app, correct each building to its true level, mark it reviewed."""
    made = synthetic.scene(seed, synthetic.rotated(seed))
    ids = [http(url, "/api/analyze", synthetic.png_bytes(made[side]), "image")[0]["id"] for side in ("before", "after")]
    result, _ = http(url, "/api/compare", {"before": ids[0], "after": ids[1], "threshold": 0.5})
    fixed = 0
    for building, truth in zip(result["buildings"], made["levels"]):
        if building["level"] != truth:
            x0, y0, x1, y1 = building["box"]
            http(url, f"/api/compare/{result['id']}/relabel", {"x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "level": truth})
            fixed += 1
    http(url, f"/api/compare/{result['id']}/review", {})
    return fixed


def main() -> int:
    global VERBOSE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true", help="show the pipelines' own output")
    parser.add_argument("--keep", action="store_true", help="keep the temp folder (store, data, feedback) to look around in")
    args = parser.parse_args()
    VERBOSE = args.verbose
    telemetry.configure_logging("json", "INFO", io.StringIO())  # the app's access log, captured below rather than mixed into the story
    started = time.perf_counter()

    from transformers import RTDetrForObjectDetection
    from zenml.client import Client

    from sam_plat import detection
    from sam_plat.segment import Segmenter

    print(f"throwaway workspace: {ROOT}")
    client = Client()
    register_stack(client)
    base = synthetic.write_pairs(ROOT / "pairs", {"train": 8, "validation": 3, "test": 4})
    resnet = synthetic.tiny_resnet(str(ROOT / "resnet"))
    detector_weights = detection.weights_to_bytes(RTDetrForObjectDetection.from_pretrained(synthetic.tiny_detector(str(ROOT / "detector"))))
    finder = synthetic.ScriptedSegmenter(Segmenter.from_weights(detector_weights, synthetic.tiny_sam(str(ROOT / "sam")), None, "cpu"))
    gates = {"min_macro_f1": 0.0, "tolerance": 0.25, "min_feedback_buildings": 4, "min_feedback_errors": 0}

    # ---- 1 -------------------------------------------------------------------------------------
    step(1, "Train a classifier; the gate promotes the first version")
    config = ROOT / "damage.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": MODEL},
        "parameters": {"dataset_name": base, "model_name": resnet, "val_split": "validation", "max_per_class": 4, "epochs": 2, "batch_size": 4, "device": "cpu", **CROP, "min_macro_f1": 0.0},
    }))  # fmt: skip
    quietly(run_pipeline, ["damage", "--stack", STACK, "--config", str(config)])
    first = client.get_model_version(MODEL, "production")
    say(f"registry: {MODEL} v{first.number} is production (macro-F1 {first.run_metadata['candidate_macro_f1']:.3f} on the validation pairs; gate: passed)")
    check(first.number == 1 and first.run_metadata["promoted"] is True, "v1 passed its gate and became production")

    # ---- 2 -------------------------------------------------------------------------------------
    step(2, "Serve production in the app, over a real socket")
    feedback_dir = ROOT / "feedback"
    url, stop, serving = serve(finder, MODEL, feedback_dir)
    health, _ = http(url, "/healthz")
    ready, _ = http(url, "/readyz")
    say(f"{url}  /healthz -> {health}   /readyz -> {ready['models']['damage']}")
    check(health == {"status": "ok"} and ready["models"]["damage"] == f"{MODEL} v1" and serving == 1, "the app reports the version it loaded")

    # ---- 3 -------------------------------------------------------------------------------------
    step(3, "A scripted reviewer corrects and reviews comparisons through the app's endpoints")
    export = ROOT / "reviewed"
    fixed = pairs = 0
    counts = {"train": 0, "validation": 0}
    while (counts["train"] < 2 or counts["validation"] < 2) and pairs < 24:
        fixed += review_scene(url, 100 + pairs)
        pairs += 1
        counts = damage_feedback.export_pairs(Store(feedback_dir), export, val_fraction=0.5)
    say(f"reviewed {pairs} comparisons, corrected {fixed} of the {pairs * 4} grades the classifier gave (it is random, so most were wrong)")
    check(fixed > 0 and counts["train"] >= 2 and counts["validation"] >= 2, f"the reviews export as {counts['train']} training and {counts['validation']} validation pairs")

    # ---- 4 -------------------------------------------------------------------------------------
    step(4, "What an operator sees")
    metrics, _ = http(url, "/metrics")
    wanted = ("sam_http_requests_total{method=\"POST\",route=\"/api/compare\"", "sam_http_requests_total{method=\"POST\",route=\"/api/compare/{key}/relabel\"", "sam_corrections_total", "sam_stage_seconds_count", "sam_model_info", "sam_model_busy")
    for line in metrics.splitlines():
        if line.startswith(wanted):
            say(line[:150])
    _, headers = http(url, "/api/analyze", synthetic.png_bytes(synthetic.scene(7)["before"]), "image")
    say(f"one request: X-Request-ID {headers['x-request-id']}   Server-Timing {headers['server-timing']}")
    check(f'sam_corrections_total{{kind="damage_review"}} {pairs}' in metrics, "the metrics count the reviews and the corrections the reviewer made")
    check(f'damage="{MODEL} v1"' in metrics and "queue" in headers["server-timing"], "the served model version is in the metrics and the stage breakdown is on every answer")
    stop()

    # ---- 5 -------------------------------------------------------------------------------------
    step(5, "Retrain on the originals plus the reviews; the gate decides")
    retrain = ROOT / "retrain.yaml"
    retrain.write_text(yaml.safe_dump({
        "model": {"name": MODEL},
        "parameters": {
            "dataset_name": base, "model_name": resnet, "val_split": "validation", "test_split": "test", "feedback_dir": str(export),
            "max_per_class": 8, "feedback_repeat": 3, "epochs": 4, "batch_size": 4, "device": "cpu", **CROP, **gates,
        },
    }))  # fmt: skip
    quietly(run_pipeline, ["damage-feedback", "--stack", STACK, "--config", str(retrain)])
    found = registry.versions(MODEL)
    candidate = found[0]
    say(f"v{candidate.number}: {'PROMOTED' if candidate.gate else 'REFUSED'} by the gate. {candidate.reason}")
    check(candidate.number == 2 and candidate.gate is not None and candidate.reason != "", "the retrained candidate is v2 and the gate recorded its verdict and reason")
    production = client.get_model_version(MODEL, "production").number
    check(production == (2 if candidate.gate else 1), f"production is v{production}, as the verdict says")
    print()
    registry.main(["list", MODEL])

    # ---- 6 -------------------------------------------------------------------------------------
    step(6, "Restart the app: it serves whatever production now is")
    url, stop, serving = serve(finder, MODEL, feedback_dir)
    check(serving == production and http(url, "/readyz")[0]["models"]["damage"] == f"{MODEL} v{production}", f"the app serves v{production}")
    stop()

    # ---- 7 -------------------------------------------------------------------------------------
    step(7, "Roll back")
    if production == 1:
        say("The gate refused v2, so production never moved. For the rollback step, v2 is forced in by hand (an override a person would own):")
        code = registry.main(["promote", MODEL, "--to", "2", "--force", "--reason", "demo: trying the refused candidate"])
        check(code == 0 and client.get_model_version(MODEL, "production").number == 2, "v2 is production by hand")
    say("Now v2 misbehaves. Roll back to the last version that passed a gate:")
    code = registry.main(["rollback", MODEL, "--reason", "demo: v2 misbehaved"])
    meta = client.get_model_version(MODEL, 1).run_metadata
    check(code == 0 and client.get_model_version(MODEL, "production").number == 1, "production is v1 again")
    check(meta["moved_from"] == 2 and meta["moved_reason"] == "demo: v2 misbehaved", "the registry records who moved it, from where, and why")
    url, stop, serving = serve(finder, MODEL, feedback_dir)
    metrics, _ = http(url, "/metrics")
    check(serving == 1 and f'damage="{MODEL} v1"' in metrics, "after a restart the app serves v1 and its metrics say so")
    stop()

    print(f"\nlifecycle complete in {time.perf_counter() - started:.0f} s: train -> gate -> serve -> observe -> review -> retrain -> gate -> restart -> roll back")
    if args.keep:
        print(f"kept {ROOT}")
    else:
        import shutil

        shutil.rmtree(ROOT, ignore_errors=True)
    logging.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
