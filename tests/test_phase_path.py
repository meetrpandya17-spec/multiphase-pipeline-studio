"""Unit tests for Feature 2: Phase-Envelope Operating Path analysis and overlay."""

from __future__ import annotations

from app.charts import build_phase_envelope_figure
from app.style import get_theme_palette
from core.fluids import analyze_phase_envelope_path, compute_phase_envelope
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    NodeProfilePoint,
    OperatingConditions,
    PhaseEnvelopeResult,
    PipeSectionConfig,
    ProjectConfig,
)
from core.units import UnitPreferences


def _dummy_node(
    dist: float,
    t_k: float,
    p_pa: float,
    gas: float = 0.9,
    oil: float = 0.1,
    aq: float = 0.0,
) -> NodeProfilePoint:
    return NodeProfilePoint(
        distance_m=dist,
        elevation_m=0.0,
        section_index=0,
        section_name="Pipe 1",
        section_type="Horizontal pipe",
        pressure_pa=p_pa,
        temperature_k=t_k,
        liquid_holdup=oil + aq,
        flow_regime="stratified",
        v_mix_m_s=5.0,
        v_sg_m_s=4.5,
        v_sl_m_s=0.5,
        rho_mix_kg_m3=50.0,
        mu_mix_pa_s=1.5e-5,
        n_phases=1 if (oil + aq) <= 1e-6 else 2,
        phase_frac_gas=gas,
        phase_frac_oil=oil,
        phase_frac_aq=aq,
    )


def test_phase_path_dew_margin_and_crossing_detection() -> None:
    env = PhaseEnvelopeResult(
        available=True,
        segments=[
            {
                "label": "DEW",
                "temperatures_k": [270.0, 290.0, 300.0, 295.0],
                "pressures_pa": [2_000_000.0, 4_000_000.0, 6_000_000.0, 8_000_000.0],
            },
            {
                "label": "BUBBLE",
                "temperatures_k": [220.0, 240.0, 260.0],
                "pressures_pa": [2_000_000.0, 5_000_000.0, 8_000_000.0],
            },
        ],
    )
    # Path cools across DEW line at P=40 bar (dew T=290 K): 305 K -> 285 K, liquid condenses
    nodes = [
        _dummy_node(0.0, 305.0, 4_000_000.0, gas=1.0, oil=0.0),
        _dummy_node(500.0, 292.0, 4_000_000.0, gas=1.0, oil=0.0),
        _dummy_node(1000.0, 285.0, 4_000_000.0, gas=0.95, oil=0.05),
    ]
    analysis = analyze_phase_envelope_path(env, nodes)
    assert analysis.envelope_available is True
    assert analysis.condensation_detected is True
    assert analysis.evaporation_detected is False
    assert abs((analysis.min_dew_dt_k or 0.0) - 2.0) < 1e-6
    assert any("crosses the dew-point" in w.lower() for w in analysis.warnings)


def test_phase_path_evaporation_detection() -> None:
    env = PhaseEnvelopeResult(available=False, error_message="single component")
    nodes = [
        _dummy_node(0.0, 350.0, 5_000_000.0, gas=0.2, oil=0.8),
        _dummy_node(500.0, 355.0, 2_000_000.0, gas=0.7, oil=0.3),
    ]
    analysis = analyze_phase_envelope_path(env, nodes)
    assert analysis.evaporation_detected is True
    assert analysis.condensation_detected is False
    assert any("evaporation" in e.lower() for e in analysis.events)


def test_phase_path_real_neqsim_overlay_and_chart() -> None:
    fluid = FluidConfig(
        eos="PR",
        basis="mol%",
        components=[
            ComponentSpec(name="methane", amount=85.0),
            ComponentSpec(name="ethane", amount=8.0),
            ComponentSpec(name="propane", amount=5.0),
            ComponentSpec(name="n-pentane", amount=2.0),
        ],
    )
    proj = ProjectConfig(
        project_name="Rich Gas Test",
        fluid=fluid,
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=305.0,
            flow_value=10.0,
            flow_unit="kg/s",
            ambient_temperature_k=278.0,
            u_value_w_m2k=15.0,
            thermal_mode="SPECIFIED_U",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Flowline",
                section_type="Horizontal",
                length_m=3000.0,
                diameter_m=0.2,
                n_increments=15,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success
    env = compute_phase_envelope(fluid, proj.conditions.inlet_temperature_k, proj.conditions.inlet_pressure_pa)
    assert env.available
    analysis = analyze_phase_envelope_path(env, res.nodes)
    assert analysis.envelope_available
    assert len(analysis.node_margins) == len(res.nodes)
    assert analysis.min_dew_dt_k is not None

    fig = build_phase_envelope_figure(
        env,
        res.inlet_temperature_k,
        res.inlet_pressure_pa,
        UnitPreferences(),
        get_theme_palette(False),
        result=res,
    )
    trace_names = [tr.name for tr in fig.data]
    assert "Operating Path" in trace_names
    assert "Inlet" in trace_names
    assert "Outlet" in trace_names
