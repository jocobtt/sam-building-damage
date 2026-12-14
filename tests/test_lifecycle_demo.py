"""The lifecycle demo runs to the end: it is a script of assertions, so a zero exit means every step held."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_the_lifecycle_demo_runs_to_the_end_in_its_own_throwaway_store():
    done = subprocess.run([sys.executable, str(ROOT / "experiments" / "lifecycle_demo.py")], capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert done.returncode == 0, done.stdout[-2500:] + done.stderr[-2500:]
    assert "lifecycle complete" in done.stdout and "FAILED" not in done.stdout
    for claim in ("v1 passed its gate", "the registry records who moved it", "after a restart the app serves v1"):
        assert claim in done.stdout, claim
