"""Phase 4 regression tests: cross-model >20% warnings, TwoFluidPipe surface T, and coarse thermal mesh warning."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.bb_reference import AllModelsRow, compute_model_spread_warnings
from core.checks import append_post_run_warnings
from core.pipeline import run_pipeline_simulation
from core.results import ComponentSpec, NodeProfilePoint, PipeSectionConfig, SectionResult, SimulationResult, load_project_json

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "projects" / "sample_wet_gas_flowline.json"


def test_compute_model_spread_warnings_flags_over_20_pct() -> None:
    """Warnings appear when solved NeqSim pipe models differ by >20% on dP or max holdup."""
    close_rows = [
        AllModelsRow(model_name="PipeBeggsAndBrills", status="Solved", dp_pa=3.0e5, max_holdup=0.10),
        AllModelsRow(model_name="TwoFluidPipe", status="Solved", dp_pa=2.7e5, max_holdup=0.09),
    ]
    assert compute_model_spread_warnings(close_rows, threshold_pct=20.0) == []

    wide_rows = [
        AllModelsRow(model_name="PipeBeggsAndBrills", status="Solved", dp_pa=3.153e5, max_holdup=0.2212),
        AllModelsRow(model_name="TwoFluidPipe", status="Solved", dp_pa=2.001e5, max_holdup=0.0347),
        AllModelsRow(model_name="PipeGray (ISOTHERMAL)", status="Solved", dp_pa=2.467e5, max_holdup=0.0152),
    ]
    warns = compute_model_spread_warnings(wide_rows, threshold_pct=20.0)
    assert len(warns) == 2
    assert any("pressure drop" in w.lower() for w in warns)
    assert any("holdup" in w.lower() for w in warns)


def test_two_fluid_respects_ambient_temperature_not_default_15c() -> None:
    """TwoFluidPipe must pass surface temperature == ambient temperature instead of leaving 15 C default."""
    base = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    p = base.model_copy(deep=True)
    p.fluid.components = [ComponentSpec(name="methane", amount=100.0)]
    p.conditions.pipe_model = "TwoFluidPipe"
    p.conditions.flow_value = 5.0
    p.conditions.thermal_mode = "SPECIFIED_U"
    p.conditions.u_value_w_m2k = 10.0
    p.conditions.inlet_pressure_pa = 55e5
    p.conditions.inlet_temperature_k = 323.15  # 50 C
    p.conditions.ambient_temperature_k = 278.15  # 5 C (far from NeqSim's 15 C default)
    p.sections = [
        PipeSectionConfig(
            name="Line",
            section_type="Horizontal",
            length_m=5000.0,
            diameter_m=0.2,
            wall_thickness_m=0.01,
            roughness_m=4.5e-5,
            n_increments=100,
        )
    ]
    res = run_pipeline_simulation(p)
    assert res.success
    t_out_c = res.outlet_temperature_k - 273.15
    # Analytical const-cp exponential gives 9.06 C; old bug without setSurfaceTemperature gave 18.10 C.
    assert t_out_c == pytest.approx(9.09, abs=1.0)


def test_coarse_two_fluid_thermal_mesh_emits_warning() -> None:
    """Coarse TwoFluidPipe (< 40 nodes/section) with |dT| > 2 K emits a Mesh convergence warning."""
    nodes = [
        NodeProfilePoint(
            distance_m=float(i * 1000),
            elevation_m=0.0,
            section_index=0,
            section_name="S1",
            section_type="Horizontal",
            pressure_pa=55e5,
            temperature_k=323.15 - i * 3.0,
            liquid_holdup=0.0,
            flow_regime="SINGLE_PHASE",
            v_mix_m_s=5.0,
            v_sg_m_s=5.0,
            v_sl_m_s=0.0,
            rho_mix_kg_m3=40.0,
            mu_mix_pa_s=1e-5,
        )
        for i in range(10)
    ]
    sec = SectionResult(
        index=0,
        name="S1",
        section_type="Horizontal",
        length_m=5000.0,
        elevation_m=0.0,
        diameter_m=0.2,
        dp_total_pa=1.2e5,
        dp_pct=100.0,
        dp_friction_pa=1.2e5,
        dp_gravity_pa=0.0,
        dp_accel_pa=0.0,
        dp_fitting_pa=0.0,
        p_in_pa=55e5,
        p_out_pa=53.8e5,
        t_in_k=323.15,
        t_out_k=296.15,
        avg_holdup=0.0,
        max_holdup=0.0,
        dominant_regime="SINGLE_PHASE",
        v_mix_max_m_s=5.0,
        v_sg_max_m_s=5.0,
        v_sl_max_m_s=0.0,
    )
    res = SimulationResult(
        success=True,
        pipe_model="TwoFluidPipe",
        eos="SRK",
        inlet_pressure_pa=55e5,
        outlet_pressure_pa=53.8e5,
        inlet_temperature_k=323.15,
        outlet_temperature_k=296.15,
        sections=[sec],
        nodes=nodes,
    )
    warns = append_post_run_warnings(res)
    assert any(w.category == "Mesh" for w in warns)
