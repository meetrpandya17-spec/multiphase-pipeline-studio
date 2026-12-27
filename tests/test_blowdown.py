"""Unit tests for Phase 5.5 approximate line-pack and blowdown screening (core/blowdown.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.blowdown import compute_line_pack_inventory, simulate_approximate_blowdown
from core.pipeline import run_pipeline_simulation
from core.results import load_project_json

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "projects" / "sample_wet_gas_flowline.json"


def test_line_pack_inventory_and_approximate_blowdown_conserve_mass() -> None:
    """0D blowdown depressurizes smoothly, conserves mass exactly, and carries non-OLGA disclaimer."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    sim = run_pipeline_simulation(proj)
    assert sim.success

    vol, mass = compute_line_pack_inventory(proj, sim)
    assert vol > 10.0
    assert mass > 500.0

    bd = simulate_approximate_blowdown(
        proj,
        sim,
        orifice_diameter_m=0.05,
        target_pressure_pa=7.0e5,
        dt_s=1.0,
        max_time_s=3600.0,
    )
    assert bd.success, bd.error_message
    assert bd.initial_inventory_kg == pytest.approx(mass, rel=1e-9)
    assert bd.final_inventory_kg < bd.initial_inventory_kg
    assert bd.blown_down_mass_kg > 0.0
    assert abs(bd.mass_balance_error_kg) <= 1e-6
    assert bd.time_to_target_s is not None and bd.time_to_target_s > 0.0
    assert "not equivalent to olga" in bd.disclaimer.lower()
    assert "approximate" in bd.disclaimer.lower()


def test_blowdown_rejects_invalid_orifice() -> None:
    """Non-positive orifice diameter returns clear error."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    sim = run_pipeline_simulation(proj)
    bd = simulate_approximate_blowdown(proj, sim, orifice_diameter_m=0.0)
    assert not bd.success
    assert bd.error_message is not None
