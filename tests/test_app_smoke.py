"""Best-effort Streamlit AppTest UI construction smoke test."""

from __future__ import annotations

import importlib.util

import pytest


def _smoke_runner() -> None:
    import app.main as app_main

    app_main.main()


@pytest.mark.slow
def test_app_ui_construction_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify app.main renders UI widgets without unhandled exceptions when engine is stubbed."""
    if importlib.util.find_spec("streamlit") is None:
        pytest.skip("streamlit is not installed in this environment")

    from streamlit.testing.v1 import AppTest

    # Importing app.main on the test main thread avoids JPype JVM start-up hangs in
    # Streamlit's ScriptRunner thread, which otherwise block AppTest.from_file().
    monkeypatch.setattr(
        "app.main.init_neqsim_engine",
        lambda: ["methane", "ethane", "propane", "CO2", "water"],
    )
    at = AppTest.from_function(_smoke_runner, default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.markdown) > 0
