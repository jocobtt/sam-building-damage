"""Look at a registry model's versions, and move its `production` stage: list, promote by hand, roll back.

    uv run python -m sam_plat.registry list building-damage-xbd-context-e4
    uv run python -m sam_plat.registry rollback building-damage-xbd-context-e4            # to the last version that passed its gate
    uv run python -m sam_plat.registry rollback building-damage-xbd-context-e4 --to 1 --dry-run
    uv run python -m sam_plat.registry promote building-damage-xbd-context-e4 --to 2      # a version the gate refused needs --force

The pipelines promote through a gate (`promote_*_if_better`) and record `promoted` on every version they register:
True if it passed. A rollback goes back to the latest earlier version that passed one, because "the previous version" can be a
candidate that failed its gate and was never served. Every move writes `moved_from`, `moved_reason` and `moved_at` on the
version that became production, so the registry says who was serving when.

Moving the stage does not touch a running app: it serves what was production when it started. Restart it (in the cluster,
`kubectl -n sam-app rollout restart deploy/sam-app`) or pin versions with `--detector name:3`.
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, List, Optional

WEIGHTS = ("detector_weights", "decoder_weights", "classifier_weights")  # what a servable version carries
SCORES = ("candidate_macro_f1", "candidate_dice", "candidate_f1", "candidate_accuracy")  # the first one a version has is shown


@dataclass
class Version:
    number: int
    stage: Optional[str]
    gate: Optional[bool]  # passed its promotion gate; None if it was never run through one (made by hand)
    created: str
    score: str
    reason: str
    raw: Any = None

    @property
    def is_production(self) -> bool:
        return self.stage == "production"


def stage_name(stage: Any) -> Optional[str]:
    return None if stage is None else str(getattr(stage, "value", stage))


def describe(version: Any) -> Version:
    meta = version.run_metadata or {}
    gate = meta.get("promoted")
    score = next((f"{key.replace('candidate_', '')} {meta[key]:.3f}" for key in SCORES if isinstance(meta.get(key), (int, float))), "")
    return Version(
        number=int(version.number), stage=stage_name(version.stage), gate=None if gate is None else bool(gate),
        created=str(version.created)[:16].replace("T", " "), score=score, reason=str(meta.get("promotion_reason") or ""), raw=version,
    )  # fmt: skip


def versions(name: str, client: Any = None) -> List[Version]:
    """Every version of a registry model, newest first."""
    from zenml.client import Client

    client = client or Client()
    try:
        page = client.list_model_versions(model=name, size=200, hydrate=True)
    except KeyError:
        raise LookupError(f"no model called '{name}' in the registry")
    found = sorted((describe(v) for v in page.items), key=lambda v: -v.number)
    if not found:
        raise LookupError(f"no model called '{name}' in the registry, or it has no versions")
    return found


def servable(version: Version) -> bool:
    return any(version.raw.get_artifact(artifact) is not None for artifact in WEIGHTS)


def rollback_target(found: List[Version], to: Optional[int] = None) -> Version:
    """The version a rollback goes to: `to`, or the latest version older than production that passed its gate."""
    current = next((v for v in found if v.is_production), None)
    if to is not None:
        chosen = next((v for v in found if v.number == to), None)
        if chosen is None:
            raise LookupError(f"there is no version {to} (versions: {', '.join(str(v.number) for v in found)})")
        if chosen.is_production:
            raise ValueError(f"version {to} is already production")
        return chosen
    if current is None:
        raise ValueError("nothing is production, so there is nothing to roll back from; use `promote --to N`")
    earlier = [v for v in found if v.number < current.number and v.gate is True and servable(v)]
    if not earlier:
        raise ValueError(f"no version before v{current.number} passed a gate and has weights; pick one with --to N")
    return earlier[0]


def move(name: str, target: Version, current: Optional[Version], reason: str, client: Any = None) -> None:
    """Make `target` production (ZenML retires the version that was) and record the move on it."""
    from zenml.client import Client
    from zenml.enums import ModelStages
    from zenml.utils.metadata_utils import log_metadata

    client = client or Client()
    if not servable(target):
        raise ValueError(f"version {target.number} of '{name}' has no weights artifact (a failed run?); it cannot be served")
    client.update_model_version(model_name_or_id=name, version_name_or_id=target.raw.id, stage=ModelStages.PRODUCTION, force=True)
    log_metadata(
        metadata={
            "moved_from": current.number if current else 0, "moved_reason": reason,
            "moved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        model_name=name, model_version=target.number,
    )  # fmt: skip


def table(found: List[Version]) -> str:
    gate = {True: "passed", False: "refused", None: "-"}
    rows = [("version", "stage", "gate", "created (UTC)", "score", "note")]
    rows += [(f"v{v.number}", v.stage or "-", gate[v.gate], v.created, v.score, v.reason[:70]) for v in found]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows)


RESTART = "A running app keeps serving what it loaded: restart it to pick this up (in the cluster: kubectl -n sam-app rollout restart deploy/sam-app)."


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every version with its stage and whether it passed its gate").add_argument("model")
    back = commands.add_parser("rollback", help="make the last version that passed a gate production again")
    promote = commands.add_parser("promote", help="make a version production by hand")
    for sub in (back, promote):
        sub.add_argument("model")
        sub.add_argument("--dry-run", action="store_true", help="say what would happen and change nothing")
        sub.add_argument("--reason", default="", help="written on the version (why you are moving it)")
    back.add_argument("--to", type=int, help="a specific version instead of the last one that passed a gate")
    promote.add_argument("--to", type=int, required=True)
    promote.add_argument("--force", action="store_true", help="allow a version its gate refused")
    args = parser.parse_args(argv)

    try:
        found = versions(args.model)
        print(table(found))
        if args.command == "list":
            print("\nscores are each run's own evaluation (the validation pairs, or the held-out test pairs for a retrain): compare them only between runs of the same kind.")
            return 0
        current = next((v for v in found if v.is_production), None)
        target = rollback_target(found, args.to)
        if args.command == "promote" and target.gate is False and not args.force:
            raise ValueError(f"version {target.number} was refused by its gate ({target.reason or 'no reason recorded'}); --force to promote it anyway")
        verb = "roll back" if args.command == "rollback" else "promote"
        print(f"\n{verb}: production {'v' + str(current.number) if current else 'none'} -> v{target.number}")
        if args.dry_run:
            print("(dry run: nothing changed)")
            return 0
        move(args.model, target, current, args.reason or f"{args.command} from the command line")
        print(f"v{target.number} of '{args.model}' is production.\n{RESTART}")
        return 0
    except (LookupError, ValueError) as error:
        print(f"\nnot done: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
