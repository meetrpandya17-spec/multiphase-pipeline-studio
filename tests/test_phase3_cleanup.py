"""Phase 3 model cleanup and legacy migration tests."""

from __future__ import annotations

import json
import typing

import pytest

from core.advisor import advise_models
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeModelName,
    PipeSectionConfig,
    ProjectConfig,
    load_project_json,
)


def test_removed_hb_mb_models_from_schema_and_advisor() -> None:
    """PipeHagedornBrown and PipeMukherjeeAndBrill must be absent from PipeModelName and advisor."""
    allowed = set(typing.get_args(PipeModelName))
    assert allowed == {"PipeBeggsAndBrills", "TwoFluidPipe", "PipeGray"}

    comps = [ComponentSpec(name="methane", amount=90.0), ComponentSpec(name="water", amount=10.0)]
    secs = [PipeSectionConfig(name="Riser", section_type="Vertical up", length_m=100.0, elevation_m=100.0, angle_deg=90.0, diameter_m=0.15)]
    rep = advise_models(comps, 310.0, 5_000_000.0, secs, current_eos="CPA")
    assert "PipeHagedornBrown" not in rep.recommended_pipe_models
    assert "PipeMukherjeeAndBrill" not in rep.recommended_pipe_models
    assert "Hagedorn" not in rep.pipe_model_advice
    assert not any("Mukherjee" in w or "Hagedorn" in w for w in rep.pipe_warnings)


@pytest.mark.parametrize("legacy_model", ["PipeHagedornBrown", "PipeMukherjeeAndBrill"])
def test_legacy_hb_mb_projects_migrate_to_beggs_brill_with_warning(legacy_model: str) -> None:
    """Old projects using HB or MB must load as PipeBeggsAndBrills with a visible migration warning."""
    payload = ProjectConfig(
        project_name="Legacy Pipe Model",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(),
        sections=[PipeSectionConfig(name="Line 1", length_m=100.0)],
    ).model_dump()
    payload["conditions"]["pipe_model"] = legacy_model

    loaded = load_project_json(json.dumps(payload))
    assert loaded.conditions.pipe_model == "PipeBeggsAndBrills"
    assert hasattr(loaded, "migration_warnings")
    assert any(legacy_model in w and "PipeBeggsAndBrills" in w for w in loaded.migration_warnings)


def test_ui_verification_removed() -> None:
    """Unused app/ui_verification.py must be deleted."""
    from pathlib import Path

    assert not (Path(__file__).resolve().parent.parent / "app" / "ui_verification.py").exists()
