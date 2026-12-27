"""Unit tests for Phase 5.3 multi-point friction calibration (core/crosscheck.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.crosscheck import CalibrationPointInput, solve_multi_point_calibration
from core.pipeline import run_pipeline_simulation
from core.results import load_project_json

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "projects" / "sample_wet_gas_flowline.json"


def test_multi_point_calibration_recovers_known_multiplier() -> None:
    """Least-squares fit recovers known friction_multiplier=1.35 across 3 flow rates with low per-point error."""
    base = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    true_mult = 1.35
    pts: list[CalibrationPointInput] = []
    for idx, q_kg_s in enumerate((8.0, 10.0, 12.0), start=1):
        p_true = base.model_copy(deep=True)
        p_true.conditions.flow_value = q_kg_s
        p_true.conditions.friction_multiplier = true_mult
        res = run_pipeline_simulation(p_true)
        assert res.success
        pts.append(
            CalibrationPointInput(
                label=f"Test {idx}",
                flow_value=q_kg_s,
                inlet_pressure_pa=p_true.conditions.inlet_pressure_pa,
                inlet_temperature_k=p_true.conditions.inlet_temperature_k,
                measured_dp_pa=res.total_dp_pa,
            )
        )

    cal = solve_multi_point_calibration(base, pts)
    assert cal.success, cal.note
    assert cal.fitted_friction_multiplier is not None
    assert cal.fitted_friction_multiplier == pytest.approx(true_mult, abs=0.05)
    assert cal.mape_pct is not None and cal.mape_pct < 1.0
    assert len(cal.points) == 3
    assert all(p.success and abs(p.error_pct) < 2.0 for p in cal.points)


def test_multi_point_calibration_handles_empty_input() -> None:
    """Empty calibration list returns success=False with clear note."""
    base = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    cal = solve_multi_point_calibration(base, [])
    assert not cal.success
    assert "at least one" in cal.note.lower()


def test_multi_point_calibration_clamps_extreme_multiplier() -> None:
    """Unphysically high measured dP clamps fitted multiplier to 5.0."""
    base = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    pts = [
        CalibrationPointInput(
            label="Extreme",
            flow_value=base.conditions.flow_value,
            inlet_pressure_pa=base.conditions.inlet_pressure_pa,
            inlet_temperature_k=base.conditions.inlet_temperature_k,
            measured_dp_pa=40.0e5,
        )
    ]
    cal = solve_multi_point_calibration(base, pts)
    assert cal.success
    assert cal.fitted_friction_multiplier == pytest.approx(5.0, abs=1e-9)
    assert "clamped" in cal.note.lower()
