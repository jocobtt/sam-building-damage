"""`uv run python run.py <pipeline> [--stack sam-local|sam-k8s] [--config FILE] [--no-cache]`.

The stack decides where a run executes; sam_plat.platform derives the matching
runtime settings from it; configs/<pipeline>.yaml only holds pipeline parameters.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from sam_plat.platform import ROOT, get_platform, run_options

CONFIG_DIR = ROOT / "configs"


def main(argv: Optional[List[str]] = None) -> None:
    from sam_plat.pipelines import PIPELINES

    parser = argparse.ArgumentParser(prog="run.py", description=__doc__)
    parser.add_argument("pipeline", choices=sorted(PIPELINES))
    parser.add_argument("--stack", help="activate this ZenML stack before running (persists, like `zenml stack set`)")
    parser.add_argument("--config", type=Path, help="run config (default: configs/<pipeline>.yaml if present)")
    parser.add_argument("--no-cache", action="store_true", help="disable step caching")
    args = parser.parse_args(argv)

    from zenml.client import Client
    from zenml.enums import StackComponentType

    client = Client()
    if args.stack:
        try:
            client.activate_stack(args.stack)
        except KeyError:
            parser.error(
                f"stack '{args.stack}' not found. Run `make stack` (local) or `make stack-k8s` "
                "(cluster); `uv run zenml logout` switches back from the cluster's server."
            )
    stack = client.active_stack_model
    orchestrator = stack.components[StackComponentType.ORCHESTRATOR][0]
    print(f"stack: {stack.name} (orchestrator: {orchestrator.name}, flavor: {orchestrator.flavor_name})")

    try:
        client.get_secret(get_platform().hf_secret, allow_partial_name_match=False)
        has_token = True
    except KeyError:
        has_token = False
        print("no `hf` secret: gated datasets will only work if Hugging Face is logged in on the worker")

    options = run_options(orchestrator.flavor_name, with_hf_secret=has_token)
    config = args.config or CONFIG_DIR / f"{args.pipeline}.yaml"
    if args.config and not config.exists():
        parser.error(f"config not found: {config}")
    if config.exists():
        options["config_path"] = str(config)
    if args.no_cache:
        options["enable_cache"] = False

    PIPELINES[args.pipeline].with_options(**options)()
