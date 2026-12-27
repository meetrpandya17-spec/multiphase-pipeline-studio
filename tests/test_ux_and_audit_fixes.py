"""Regression tests for live UX, chart, sensitivity-crash, and Design Check defects."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.charts import (
    build_mechanical_design_figure,
    build_phase_envelope_figure,
    build_thermal_resistance_figure,
    build_tornado_figure,
)
from app.theme import get_theme_palette
from core.design_check import evaluate_design_check_summary
from core.hydrates import HydrateAnalysisResult, HydrateCurvePoint
from core.mechanical import calculate_mechanical_design
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PhaseEnvelopeResult,
    PipeSectionConfig,
    ProjectConfig,
    load_project_json,
)
from core.sensitivity import run_diameter_sweep, run_flow_sweep, run_tornado_sensitivity
from core.thermal import MultilayerThermalResult, ThermalResistanceItem
from core.units import UnitPreferences

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "projects" / "sample_wet_gas_flowline.json"


def test_flow_and_diameter_sweeps_expose_parameter_and_outlet_fields() -> None:
    """Sweeps must populate SweepResult.parameter and outlet_p_pa / outlet_t_k for UI tables."""
    proj = load_project_json(SAMPLE.read_text(encoding="utf-8"))
    sw_f = run_flow_sweep(proj, factors=(0.8, 1.0))
    assert sw_f.parameter == "Flow rate"
    assert len(sw_f.points) == 2
    assert all(p.outlet_p_pa is not None and p.outlet_t_k is not None for p in sw_f.points if p.success)

    sw_d = run_diameter_sweep(proj, factors=(1.0, 1.2))
    assert sw_d.parameter == "Diameter"
    assert len(sw_d.points) == 2
    assert all(p.outlet_p_pa is not None and p.outlet_t_k is not None for p in sw_d.points if p.success)


def test_design_check_dc11_dc14_dc15_correctness() -> None:
    """DC-11 reports governing section; DC-14 distinguishes water vs acid gas; DC-15 checks H2S on mass%."""
    proj = load_project_json(SAMPLE.read_text(encoding="utf-8"))
    sim = run_pipeline_simulation(proj)
    dc = evaluate_design_check_summary(proj, sim, UnitPreferences())
    by_id = {r.criterion_id: r for r in dc.rows}

    assert "Pigging" in by_id["DC-06"].criterion
    assert "no CO2/H2S" in by_id["DC-14"].value_display

    # Make Section 3 (Riser Segment) govern wall utilization via higher design pressure override
    proj_ov = proj.model_copy(deep=True)
    proj_ov.sections[2].design_pressure_override_pa = 16_000_000.0
    dc_ov = evaluate_design_check_summary(proj_ov, sim, UnitPreferences())
    by_id_ov = {r.criterion_id: r for r in dc_ov.rows}
    assert "Riser Segment" in by_id_ov["DC-11"].governing_case

    # Dry gas entered in mass% containing H2S must still trigger DC-15 sour-service check
    sour_dry = ProjectConfig(
        project_name="Dry Sour Mass%",
        fluid=FluidConfig(
            eos="PR",
            basis="mass%",
            components=[
                ComponentSpec(name="methane", amount=99.0),
                ComponentSpec(name="H2S", amount=1.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=300.0,
            flow_value=10.0,
            flow_unit="kg/s",
        ),
        sections=[PipeSectionConfig(name="Main", length_m=500.0, od_m=0.2191, wall_thickness_m=0.00818)],
    )
    sim_sour = run_pipeline_simulation(sour_dry)
    dc_sour = evaluate_design_check_summary(sour_dry, sim_sour, UnitPreferences())
    dc15 = next(r for r in dc_sour.rows if r.criterion_id == "DC-15")
    assert dc15.status == "WARN"
    assert "Sour" in dc15.value_display


def test_charts_hydrotest_cap_water_dew_dedup_and_padding() -> None:
    """Mechanical chart uses mech.hydrotest_max_pct_smys; phase envelope avoids duplicate water dew."""
    proj = load_project_json(SAMPLE.read_text(encoding="utf-8"))
    sim = run_pipeline_simulation(proj)
    units = UnitPreferences()
    pal = get_theme_palette(False)

    mech = calculate_mechanical_design(proj, sim)
    fig_m = build_mechanical_design_figure(mech, units, pal)
    y_hlines = [sh.y0 for sh in fig_m.layout.shapes if sh.type == "line" and sh.y0 == sh.y1]
    assert pytest.approx(mech.hydrotest_max_pct_smys, rel=1e-6) in y_hlines
    assert 95.0 not in y_hlines

    # Phase envelope already has a WATER DEW segment -> hydrate water_dew_point_curve must not duplicate it
    env = PhaseEnvelopeResult(
        available=True,
        segments=[
            {"label": "water dew", "temperatures_k": [300.0, 350.0], "pressures_pa": [4e6, 6e6]},
            {"label": "dew", "temperatures_k": [280.0, 330.0], "pressures_pa": [2e6, 7e6]},
        ],
    )
    hyd = HydrateAnalysisResult(
        available=True,
        hydrates_possible=True,
        curve_uninhibited=[HydrateCurvePoint(pressure_pa=5e6, temperature_k=289.0)],
        water_dew_point_curve=[HydrateCurvePoint(pressure_pa=5e6, temperature_k=410.0)],
    )
    fig_e = build_phase_envelope_figure(env, 323.15, 5.5e6, units, pal, result=sim, hydrate_analysis=hyd)
    trace_names = [t.name for t in fig_e.data]
    assert "Water Dew Point (CPA)" not in trace_names
    assert any(getattr(a, "showarrow", False) for a in fig_e.layout.annotations)

    # Tornado and thermal resistance figures pad x-axis past bar text
    tor = run_tornado_sensitivity(proj, delta_frac=0.2)
    fig_t = build_tornado_figure(tor, units, pal)
    assert fig_t.layout.xaxis.range is not None

    therm = MultilayerThermalResult(
        u_inside_w_m2k=5.0,
        u_outside_w_m2k=4.0,
        u_for_neqsim_w_m2k=5.0,
        r_total_km_w=0.3,
        outer_diameter_with_coat_m=0.3,
        resistances=[ThermalResistanceItem(layer="PU Foam Insulation", r_per_m_km_w=0.2, share_pct=66.7)],
    )
    fig_r = build_thermal_resistance_figure(therm, pal)
    assert fig_r.layout.xaxis.range[1] > 0.25


def test_layout_workflow_order_credits_and_removed_tabs() -> None:
    """Verify causal navigator order, removed extra tabs, and Meet Pandya developer credit."""
    from app.layout import INPUT_SEQUENCE, LEGACY_NAV_MAP, NAV_GROUPS

    flat_nav = [nid for _, items in NAV_GROUPS for nid, _ in items]
    seq_ids = [nid for nid, _ in INPUT_SEQUENCE]

    # P/T/Flow comes before EoS/Flash/Envelope; Pipeline Layout comes before Model & Run
    assert flat_nav.index("pipe_conditions") < flat_nav.index("prop_feed")
    assert flat_nav.index("pipe_sections") < flat_nav.index("sim_run")
    assert seq_ids.index("pipe_conditions") < seq_ids.index("prop_feed")
    assert seq_ids.index("pipe_sections") < seq_ids.index("sim_run")

    # Confusing / unneeded tabs removed from UI navigator and safely mapped in LEGACY_NAV_MAP
    for removed in ("res_design_check", "ana_cases", "ana_scenarios"):
        assert removed not in flat_nav
        assert removed in LEGACY_NAV_MAP

    layout_src = (ROOT / "app" / "layout.py").read_text(encoding="utf-8")
    assert "Developer: Meet Pandya" in layout_src
    assert "Het Shah" not in layout_src
    assert "U23CH004" not in layout_src
    assert "U23CH048" not in layout_src


def test_advisor_recommends_pipe_model_by_layout_thermal_and_pressure() -> None:
    """Advisor ranks PipeGray for isothermal wet gas, TwoFluidPipe for non-isothermal steep risers, and flags P."""
    from core.advisor import advise_models

    wet_gas = [
        ComponentSpec(name="methane", amount=90.0),
        ComponentSpec(name="ethane", amount=4.0),
        ComponentSpec(name="n-pentane", amount=3.0),
        ComponentSpec(name="water", amount=3.0),
    ]
    horiz = [PipeSectionConfig(name="Line", section_type="Horizontal", length_m=500.0, diameter_m=0.2)]
    riser = [PipeSectionConfig(name="Riser", section_type="Vertical up", length_m=100.0, elevation_m=100.0, angle_deg=90.0, diameter_m=0.2)]

    rep_iso = advise_models(wet_gas, 315.0, 7_000_000.0, horiz, thermal_mode="ISOTHERMAL")
    assert rep_iso.recommended_pipe_models[0] == "PipeGray"
    assert "High inlet pressure" in rep_iso.pipe_model_advice

    rep_riser = advise_models(wet_gas, 315.0, 400_000.0, riser, thermal_mode="SPECIFIED_U")
    assert rep_riser.recommended_pipe_models[0] == "TwoFluidPipe"
    assert "Low inlet pressure" in rep_riser.pipe_model_advice


def test_start_py_waits_for_port_before_opening_browser() -> None:
    """Launcher must poll port 8501 readiness before calling webbrowser.open."""
    src = (ROOT / "start.py").read_text(encoding="utf-8")
    assert "create_connection" in src
    assert src.index("subprocess.Popen") < src.index("create_connection") < src.index("webbrowser.open")
