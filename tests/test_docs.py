"""The docs point at files that exist, and the licence is declared."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
LINK = re.compile(r"\]\(([^)\s]+)\)")


def test_every_relative_link_in_the_docs_resolves():
    broken = []
    for doc in DOCS:
        for target in LINK.findall(doc.read_text()):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (doc.parent / target.split("#")[0]).exists():
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert not broken, broken


def test_the_documents_the_readme_promises_exist():
    names = {path.name for path in (ROOT / "docs").glob("*.md")}
    assert {"evaluation.md", "model-cards.md", "data-and-licenses.md", "manual.md", "operations.md"} <= names


def test_the_licence_is_declared_and_shipped():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "Apache-2.0" and "LICENSE" in project["license-files"]
    assert "Apache License" in (ROOT / "LICENSE").read_text()
    assert "Apache-2.0" in (ROOT / "README.md").read_text()


def test_every_model_the_app_serves_has_a_card():
    cards = (ROOT / "docs" / "model-cards.md").read_text()
    app = (ROOT / "infra" / "app" / "app.yaml").read_text() + (ROOT / "Makefile").read_text()
    served = set(re.findall(r"\b(?:building-detector-xbd-outlines|building-detector-xbd-more|sam-buildings-xbd|sam-buildings-whu|building-damage-xbd-context-e4|building-damage-xbd-events|building-damage-structural)\b", app))
    assert served and all(f"`{name}`" in cards for name in served)


def test_the_operations_doc_lists_every_metric_the_app_defines_and_every_make_target_it_names():
    doc = (ROOT / "docs" / "operations.md").read_text()
    sources = "".join((ROOT / "sam_plat" / name).read_text() for name in ("web.py", "jobs_api.py"))  # the model app, and the job routes it and the gateway share
    defined = set(re.findall(r'registry\.(?:counter|gauge|histogram)\(\s*"(sam_\w+)"', sources))
    assert len(defined) >= 12 and all(f"`{name}`" in doc for name in defined), sorted(n for n in defined if f"`{n}`" not in doc)
    targets = set(re.findall(r"^([a-z][a-z-]*):", (ROOT / "Makefile").read_text(), re.M))
    named = set(re.findall(r"`make ([a-z-]+)", doc + (ROOT / "README.md").read_text()))
    assert named and named <= targets, named - targets
