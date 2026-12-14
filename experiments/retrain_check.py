"""Is it worth retraining yet? Reads the reviews, the gates and the last attempt, and says what to run.

    uv run python experiments/retrain_check.py            # report only
    uv run python experiments/retrain_check.py --run      # also run the retrains it recommends

A retrain only changes production if the new model clears its gate (README, "Feedback"), so `--run`
is safe to put on a schedule: at worst it trains, finds no gain, and leaves production alone. It
only starts a run when the gate could pass (enough reviewed data on the validation side) and the
reviews changed since its last attempt. Drift never starts one by itself: it has no labels.

Cron, weekly on Mondays at 06:00 (adjust the folder):
    0 6 * * 1  cd /path/to/sam_plat && make retrain-check-run >> .local/retrain-check.log 2>&1
"""

import argparse
import inspect
import sys
from typing import Any, Dict, Optional

import yaml

from sam_plat import feedback, retrain_check
from sam_plat.platform import ROOT, get_platform

CHECKS = {
    "detector": {"pipeline": "detector-feedback", "config": "configs/detector-feedback.yaml", "required": "min_feedback_tiles"},
    "damage": {"pipeline": "damage-feedback", "config": "configs/damage-feedback.yaml", "required": "min_feedback_buildings",
               "corrected": "min_feedback_errors"},
}  # fmt: skip


def setting(pipeline: str, parameters: Dict[str, Any], name: str) -> Any:
    """A pipeline parameter: the config's value, else the pipeline's own default."""
    from sam_plat.pipelines import PIPELINES

    default = inspect.signature(PIPELINES[pipeline].entrypoint).parameters[name].default
    return parameters.get(name, default)


def latest_drift() -> Optional[Dict[str, Any]]:
    """The most recent drift report of the `monitor` pipeline, or None if it has never run."""
    from zenml.client import Client

    try:
        run = Client().get_pipeline("monitor_pipeline").last_run
        step = run.steps["drift_report"]
        return {"status": step.run_metadata["drift_status"], "detector": step.run_metadata["detector"], "when": str(run.created)[:10]}
    except Exception:  # never run, or it failed before reporting
        return None


def production_number(name: str) -> Optional[int]:
    from zenml.client import Client

    try:
        return Client().get_model_version(name, "production").number
    except KeyError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feedback", default=".local/feedback")
    parser.add_argument("--state", default=".local/retrain-state.json", help="what the last attempt of each model saw")
    parser.add_argument("--only", choices=sorted(CHECKS))
    parser.add_argument("--run", action="store_true", help="run the retrains that are recommended")
    parser.add_argument("--stack", default=None, help="ZenML stack for --run (default: the local one)")
    args = parser.parse_args()

    items = []
    for kind, check in CHECKS.items():
        if args.only and args.only != kind:
            continue
        config = yaml.safe_load((ROOT / check["config"]).read_text())
        parameters = config.get("parameters", {})
        items.append({
            "name": config["model"]["name"], "kind": kind, "pipeline": check["pipeline"], "config": str(ROOT / check["config"]),
            "feedback_dir": ROOT / parameters["feedback_dir"], "required": setting(check["pipeline"], parameters, check["required"]),
            "min_corrected": setting(check["pipeline"], parameters, check["corrected"]) if "corrected" in check else 0,
        })  # fmt: skip

    drift = latest_drift()
    print(f"Drift (monitor run {drift['when']}): {drift['detector']} is '{drift['status']}'\n" if drift else "Drift: no monitor run yet (make monitor)\n")

    def execute(item: Dict[str, Any]) -> None:
        from sam_plat.cli import main as run_pipeline

        run_pipeline([item["pipeline"], "--stack", args.stack or get_platform().stack_local, "--config", item["config"]])

    ok = retrain_check.run_checks(
        items, feedback.Store(args.feedback), retrain_check.State(args.state), drift=drift,
        execute=execute if args.run else None, production=production_number,
    )  # fmt: skip
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
