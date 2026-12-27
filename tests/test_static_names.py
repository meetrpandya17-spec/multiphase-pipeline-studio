"""Static guard against undefined names (ruff F821) across core and app."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_undefined_names_in_core_and_app() -> None:
    """Assert `ruff check --select F821 core app` exits 0 with zero undefined names."""
    if importlib.util.find_spec("ruff") is None:
        pytest.skip("ruff is not installed in this environment")
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--select", "F821", "core", "app"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Undefined names detected by ruff F821:\n{proc.stdout}\n{proc.stderr}"
    )
