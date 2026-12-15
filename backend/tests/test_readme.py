"""Every number in the README is generated from a measured record. If a record
changes and the README is not regenerated, this fails."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_readme_results_match_the_records():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_readme.py"), "--check"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
