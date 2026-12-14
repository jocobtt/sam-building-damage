"""Wrap rules/sam.rules.yaml in a PrometheusRule (for the Prometheus Operator, e.g. kube-prometheus-stack).

The rule file stays the one source of truth: plain Prometheus loads it as it is, `promtool` tests it, and this turns the same
groups into the manifest the operator wants. `--check` fails if the checked-in manifest is not what this would write.

    python infra/observability/operator/render_prometheusrule.py           # rewrite prometheusrule.yaml
    python infra/observability/operator/render_prometheusrule.py --check
"""

import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RULES = HERE.parent / "rules" / "sam.rules.yaml"
OUT = HERE / "prometheusrule.yaml"

HEADER = """# Generated from ../rules/sam.rules.yaml by render_prometheusrule.py; edit the rule file, not this one.
# `release: kube-prometheus-stack` is the label that chart's Prometheus selects rules by. Another install may select by
# something else: match its `ruleSelector`.
"""


class Literal(str):
    """A string written as a YAML block, so the PromQL stays readable."""


yaml.add_representer(Literal, lambda dumper, data: dumper.represent_scalar("tag:yaml.org,2002:str", str(data), style="|"), Dumper=yaml.SafeDumper)


def literal(node):
    if isinstance(node, dict):
        return {k: literal(v) if k != "expr" else Literal(v) for k, v in node.items()}
    if isinstance(node, list):
        return [literal(v) for v in node]
    return node


def render() -> str:
    groups = yaml.safe_load(RULES.read_text())["groups"]
    manifest = {
        "apiVersion": "monitoring.coreos.com/v1", "kind": "PrometheusRule",
        "metadata": {"name": "sam-app", "namespace": "sam-app", "labels": {"release": "kube-prometheus-stack", "app.kubernetes.io/part-of": "sam-plat"}},
        "spec": {"groups": literal(groups)},
    }
    return HEADER + yaml.safe_dump(manifest, sort_keys=False, width=1000, default_flow_style=False)


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            sys.exit("operator/prometheusrule.yaml is out of date: run python infra/observability/operator/render_prometheusrule.py")
        print("prometheusrule up to date")
    else:
        OUT.write_text(text)
        print(f"wrote {OUT}")
