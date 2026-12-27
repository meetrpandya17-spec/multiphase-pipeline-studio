"""Unit tests for Phase 5.1 inverse hydraulic solvers (core/inverse.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.inverse import solve_inlet_pressure_for_target_outlet, solve_max_rate_for_target_outlet
from core.pipeline import run_pipeline_simulation
from core.results import ComponentSpec, PipeSectionConfig, load_project_json

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "projects" / "sample_wet_gas_flowline.json"


def test_solve_inlet_pressure_round_trips_sample_wet_gas() -> None:
    """Feeding solved inlet pressure back into a normal run reproduces target within 0.1 bar."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    target_pa = 50.0e5
    inv = solve_inlet_pressure_for_target_outlet(proj, target_pa)
    assert inv.success, inv.error_message
    assert inv.solved_inlet_pressure_pa is not None

    verify_proj = proj.model_copy(deep=True)
    verify_proj.conditions.inlet_pressure_pa = inv.solved_inlet_pressure_pa
    fwd = run_pipeline_simulation(verify_proj)
    assert fwd.success
    assert abs(fwd.outlet_pressure_pa - target_pa) <= 0.1e5  # <= 0.1 bar


def test_solve_inlet_pressure_round_trips_dry_gas() -> None:
    """Pure methane 10 km line hits 40.0 bar arrival pressure within 0.1 bar."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    proj.fluid.components = [ComponentSpec(name="methane", amount=100.0)]
    proj.conditions.flow_value = 10.0
    proj.conditions.thermal_mode = "ISOTHERMAL"
    proj.sections = [
        PipeSectionConfig(
            name="Gas10km",
            section_type="Horizontal",
            length_m=10_000.0,
            diameter_m=0.2,
            wall_thickness_m=0.01,
            roughness_m=4.5e-5,
            n_increments=50,
        )
    ]
    target_pa = 40.0e5
    inv = solve_inlet_pressure_for_target_outlet(proj, target_pa)
    assert inv.success, inv.error_message
    assert inv.solved_inlet_pressure_pa is not None

    check = proj.model_copy(deep=True)
    check.conditions.inlet_pressure_pa = inv.solved_inlet_pressure_pa
    fwd = run_pipeline_simulation(check)
    assert fwd.success
    assert fwd.outlet_pressure_pa == pytest.approx(target_pa, abs=0.1e5)


def test_solve_inlet_pressure_rejects_impossible_target() -> None:
    """Target above maximum search inlet pressure returns clear failure message."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    inv = solve_inlet_pressure_for_target_outlet(proj, 350.0e5, p_max_pa=300.0e5)
    assert not inv.success
    assert inv.error_message is not None
    assert "impossible" in inv.error_message.lower()


def test_solve_max_rate_round_trips_sample_wet_gas() -> None:
    """Feeding solved maximum rate back reproduces target arrival pressure within 0.1 bar."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    target_pa = 45.0e5
    inv = solve_max_rate_for_target_outlet(proj, target_pa)
    assert inv.success, inv.error_message
    assert inv.solved_flow_value is not None

    check = proj.model_copy(deep=True)
    check.conditions.flow_value = inv.solved_flow_value
    fwd = run_pipeline_simulation(check)
    assert fwd.success
    assert fwd.outlet_pressure_pa >= target_pa - 0.1e5
    assert abs(fwd.outlet_pressure_pa - target_pa) <= 0.1e5


def test_solve_max_rate_rejects_impossible_target() -> None:
    """Target arrival pressure above inlet pressure on horizontal line returns clear failure message."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    proj.sections = [
        PipeSectionConfig(
            name="Flat",
            section_type="Horizontal",
            length_m=1000.0,
            diameter_m=0.2,
            wall_thickness_m=0.01,
            roughness_m=4.5e-5,
            n_increments=20,
        )
    ]
    inv = solve_max_rate_for_target_outlet(proj, 100.0e5)  # inlet is 55 bar
    assert not inv.success
    assert inv.error_message is not None
    assert "impossible" in inv.error_message.lower()
