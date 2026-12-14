"""Is it worth retraining yet? The decision, kept apart from fetching anything so it can be tested.

A retrain run costs minutes and can only change production if the new model clears a gate (see the
README, "Feedback"). So a run is only worth starting when:

1. promotion is possible at all: enough reviewed data lands on the validation side for the gate to
   judge a gain (and, for the damage classifier, reviewers actually corrected enough of it), and
2. something changed since the last attempt: the same data trains the same model to the same result.

Drift (monitoring.py) never starts a retrain by itself: it says the inputs changed, but it holds
no labels, so retraining on it would be retraining on nothing. It is reported beside the decision,
because reviews that predate a shift may not cover what has changed.

No ZenML imports.
"""

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from sam_plat import damage_feedback, feedback


class State:
    """What the last retrain attempt of each model saw, in a small JSON file."""

    def __init__(self, path: Any):
        self.path = Path(path)

    def _all(self) -> Dict[str, Any]:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def last(self, name: str) -> Optional[Dict[str, Any]]:
        return self._all().get(name)

    def record(self, name: str, fingerprint: str, outcome: str) -> None:
        state = self._all()
        state[name] = {"fingerprint": fingerprint, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "outcome": outcome}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(state, indent=2))


def decide(
    *,
    name: str,
    unit: str,
    reviews: int,
    eligible: int,
    required: int,
    fingerprint: str,
    last: Optional[Dict[str, Any]] = None,
    corrected: Optional[int] = None,
    min_corrected: int = 0,
    drift: Optional[str] = None,
) -> Dict[str, Any]:
    """One model's verdict: {"action": "retrain" | "wait", "reasons": [...], "notes": [...]}.

    `eligible` counts the reviewed `unit`s (tiles, buildings) that land on the validation side, where
    the gate needs `required` of them. `corrected` is how many of those the reviewer changed.
    """
    notes = []
    if drift in ("watch", "drift"):
        notes.append(
            f"Uploads have shifted ({drift}). That doesn't start a retrain, but reviews made before the shift may not cover "
            "what changed: review some recent uploads."
        )

    def wait(reason: str) -> Dict[str, Any]:
        return {"name": name, "action": "wait", "reasons": [reason], "notes": notes}

    if reviews == 0:
        return wait("Nothing has been reviewed yet.")
    if eligible < required:
        more = "" if not eligible else f" (about {max(1, round(reviews * required / eligible) - reviews)} more reviews at this rate)"
        return wait(f"{eligible} of the {required} reviewed {unit} the gate needs on the validation side{more}. It could not promote anything yet.")
    if corrected is not None and corrected < min_corrected:
        return wait(
            f"Reviewers changed only {corrected} of the {eligible} validation {unit}; the gate needs at least {min_corrected} "
            "for a gain to show. Reviewing buildings the classifier gets wrong is worth more than confirming the ones it gets right."
        )
    if last and last.get("fingerprint") == fingerprint:
        return wait(f"No new reviews since the last attempt on {last['time'][:10]} ({last['outcome']}). The same data would give the same result.")
    reasons = [f"{eligible} validation {unit} against the {required} the gate needs, and the reviews have changed since the last attempt."]
    if last:
        reasons.append(f"Last attempt: {last['time'][:10]}, {last['outcome']}.")
    return {"name": name, "action": "retrain", "reasons": reasons, "notes": notes}


def detector_data(store: feedback.Store, out_dir: Any, val_fraction: float = 0.2) -> Dict[str, Any]:
    """Export the reviewed images where the detector pipeline reads them and count what the gate will see."""
    reviews = len(store.reviews())
    counts = feedback.export_tiles(store, out_dir, val_fraction) if reviews else {}
    return {
        "unit": "tiles", "reviews": reviews, "eligible": counts.get("validation_with_buildings", 0),
        "fingerprint": feedback.fingerprint(out_dir),
    }  # fmt: skip


def damage_data(store: feedback.Store, out_dir: Any, val_fraction: float = 0.2) -> Dict[str, Any]:
    """Export the reviewed comparisons where the damage pipeline reads them and count what the gate will see."""
    reviews = len(store.damage_reviews())
    counts = damage_feedback.export_pairs(store, out_dir, val_fraction) if reviews else {}
    return {
        "unit": "buildings", "reviews": reviews, "eligible": counts.get("validation_buildings", 0),
        "corrected": counts.get("validation_corrected", 0), "fingerprint": feedback.fingerprint(out_dir),
    }  # fmt: skip


def run_checks(
    items: List[Dict[str, Any]],
    store: feedback.Store,
    state: State,
    *,
    drift: Optional[Dict[str, Any]] = None,
    execute: Optional[Callable[[Dict[str, Any]], None]] = None,
    production: Callable[[str], Optional[int]] = lambda name: None,
    out: Callable[[str], None] = print,
) -> bool:
    """Check each model and, if `execute` is given, run the retrains that are recommended. False if a run failed.

    Each item: name, kind ("detector" | "damage"), pipeline, feedback_dir, required, min_corrected.
    `execute(item)` runs the pipeline; `production(name)` is the production version number now (to tell
    whether a run promoted). A failed run is recorded and does not stop the other models' checks.
    """
    gather = {"detector": detector_data, "damage": damage_data}
    ok = True
    for item in items:
        data = gather[item["kind"]](store, item["feedback_dir"])
        watching = drift["status"] if drift and item["kind"] == "detector" and drift["detector"].startswith(f"{item['name']} v") else None
        verdict = decide(
            name=item["name"], unit=data["unit"], reviews=data["reviews"], eligible=data["eligible"], required=item["required"],
            fingerprint=data["fingerprint"], last=state.last(item["name"]), corrected=data.get("corrected"),
            min_corrected=item.get("min_corrected", 0), drift=watching,
        )  # fmt: skip
        out(f"{item['name']}  ->  {verdict['action'].upper()}   ({data['reviews']} reviewed)")
        for line in verdict["reasons"] + verdict["notes"]:
            out(f"  - {line}")
        if verdict["action"] == "retrain" and execute is None:
            out(f"  => run: uv run python run.py {item['pipeline']} --stack <stack>   (or add --run)")
        elif verdict["action"] == "retrain":
            before = production(item["name"])
            try:
                execute(item)
                after = production(item["name"])
                outcome = f"promoted (v{before} -> v{after})" if after != before else "ran; not promoted"
            except Exception as error:  # a failed run must not stop the other model's check
                outcome, ok = f"failed: {type(error).__name__}", False
            state.record(item["name"], data["fingerprint"], outcome)
            out(f"  => {outcome}")
        out("")
    return ok
