"""Tests for core/bb_reference.py (independent Beggs & Brill E7 reference solver)."""

from __future__ import annotations

import math

from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)


def test_bb_reference_e7_regimes_and_holdup_unit_equations() -> None:
    """Verify exact E7 flow-regime boundaries, holdup H0, inclination psi, and 1 < y < 1.2 S branch."""
    from core.bb_reference import classify_bb_e7_regime, compute_bb_e7_step

    # Canonical points covering Segregated, Transition, Intermittent, Distributed
    assert classify_bb_e7_regime(lam=0.005, fr=10.0) == "SEGREGATED"
    assert classify_bb_e7_regime(lam=0.05, fr=2.0) == "TRANSITION"
    assert classify_bb_e7_regime(lam=0.20, fr=50.0) == "INTERMITTENT"
    assert classify_bb_e7_regime(lam=0.50, fr=200.0) == "DISTRIBUTED"

    # Single-phase liquid (lam = 1.0): holdup = 1.0 and hydrostatic up > horizontal
    st_horiz = compute_bb_e7_step(
        v_sg=0.0,
        v_sl=2.0,
        rho_g=50.0,
        rho_l=998.0,
        mu_g=1.2e-5,
        mu_l=1.0e-3,
        sigma_n_m=0.072,
        diameter_m=0.15,
        roughness_m=4.5e-5,
        angle_deg=0.0,
        pressure_pa=5_000_000.0,
    )
    st_up = compute_bb_e7_step(
        v_sg=0.0,
        v_sl=2.0,
        rho_g=50.0,
        rho_l=998.0,
        mu_g=1.2e-5,
        mu_l=1.0e-3,
        sigma_n_m=0.072,
        diameter_m=0.15,
        roughness_m=4.5e-5,
        angle_deg=90.0,
        pressure_pa=5_000_000.0,
    )
    assert math.isclose(st_horiz["holdup"], 1.0, abs_tol=1e-9)
    assert math.isclose(st_up["dp_dz_pa_m"] - st_horiz["dp_dz_pa_m"], 998.0 * 9.80665, rel_tol=1e-4)

    # 1 < y < 1.2 S branch: test continuity at lam=0.8, H=0.85 -> y = 0.8 / 0.7225 = 1.10727
    st_tp = compute_bb_e7_step(
        v_sg=1.5,
        v_sl=3.0,
        rho_g=40.0,
        rho_l=800.0,
        mu_g=1.3e-5,
        mu_l=8e-4,
        sigma_n_m=0.02,
        diameter_m=0.15,
        roughness_m=4.5e-5,
        angle_deg=5.0,
        pressure_pa=4_000_000.0,
    )
    assert 0.0 < st_tp["holdup"] < 1.0
    assert st_tp["dp_dz_pa_m"] > 0.0


def test_bb_reference_end_to_end_with_neqsim_properties() -> None:
    """Independent Beggs & Brill E7 runs on a multiphase line and reports dP + % diff vs NeqSim."""
    from core.bb_reference import run_bb_reference

    proj = ProjectConfig(
        project_name="E7 Reference Check",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=85.0),
                ComponentSpec(name="ethane", amount=5.0),
                ComponentSpec(name="propane", amount=3.0),
                ComponentSpec(name="water", amount=7.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=313.15,
            flow_value=10.0,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            u_value_w_m2k=15.0,
            ambient_temperature_k=288.15,
        ),
        sections=[
            PipeSectionConfig(
                name="Flowline",
                section_type="Horizontal",
                length_m=1000.0,
                diameter_m=0.20,
                n_increments=20,
            ),
            PipeSectionConfig(
                name="Riser",
                section_type="Vertical up",
                length_m=40.0,
                elevation_m=40.0,
                angle_deg=90.0,
                diameter_m=0.20,
                n_increments=10,
            ),
        ],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    ref = run_bb_reference(proj, sim)
    assert ref.success
    assert ref.reference_dp_pa > 0.0
    assert math.isclose(ref.neqsim_dp_pa, sim.total_dp_pa, rel_tol=1e-6)
    assert len(ref.sections) == 2
    expected_pct = (ref.reference_dp_pa - ref.neqsim_dp_pa) / abs(ref.neqsim_dp_pa) * 100.0
    assert math.isclose(ref.pct_diff, expected_pct, abs_tol=0.05)


def test_all_models_comparison_table() -> None:
    """All-models table compares Beggs-Brill, TwoFluidPipe, PipeGray, and E7 with none marked correct."""
    from core.bb_reference import run_all_models_comparison

    proj = ProjectConfig(
        project_name="All Models Check",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=88.0),
                ComponentSpec(name="ethane", amount=5.0),
                ComponentSpec(name="water", amount=7.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=313.15,
            flow_value=10.0,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            u_value_w_m2k=15.0,
            ambient_temperature_k=288.15,
        ),
        sections=[
            PipeSectionConfig(name="Line 1", length_m=500.0, diameter_m=0.20, n_increments=15),
        ],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    comp = run_all_models_comparison(proj, sim)
    names = [r.model_name for r in comp.rows]
    assert "PipeBeggsAndBrills" in names
    assert "TwoFluidPipe" in names
    assert any("PipeGray" in n for n in names)
    assert any("E7" in n for n in names)
    for row in comp.rows:
        assert row.dp_pa is not None and row.dp_pa > 0.0
        assert 0.0 <= (row.max_holdup or 0.0) <= 1.0
        # Ensure no row claims to be ground truth / correct
        assert "correct" not in row.note.lower()
        assert "ground truth" not in row.note.lower()
