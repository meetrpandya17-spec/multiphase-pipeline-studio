"""Import smoke test for every `app.*` module."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
APP_MODULES = [
    ("app" if p.stem == "__init__" else f"app.{p.stem}")
    for p in sorted(APP_DIR.glob("*.py"))
]


@pytest.mark.parametrize("module_name", APP_MODULES)
def test_app_module_imports_cleanly(module_name: str) -> None:
    """Every app.* module must import without errors when Streamlit is installed."""
    if importlib.util.find_spec("streamlit") is None:
        pytest.skip("streamlit is not installed in this environment")
    mod = importlib.import_module(module_name)
    assert mod is not None
