"""Unit tests for evidence-based advisor warnings and accuracy-evidence badges."""

from __future__ import annotations

from pathlib import Path

from core.advisor import advise_models, compute_accuracy_evidence_badge
from core.results import NodeProfilePoint, PipeSectionConfig, SectionResult, SimulationResult, load_project_json

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "projects" / "sample_wet_gas_flowline.json"


def _node(n_phases: int, regime: str = "STRATIFIED") -> NodeProfilePoint:
    return NodeProfilePoint(
        distance_m=0.0,
        elevation_m=0.0,
        section_index=0,
        section_name="S1",
        section_type="Horizontal",
        pressure_pa=50e5,
        temperature_k=313.15,
        liquid_holdup=0.0 if n_phases == 1 else 0.15,
        flow_regime=regime,
        v_mix_m_s=5.0,
        v_sg_m_s=4.5,
        v_sl_m_s=0.5,
        rho_mix_kg_m3=50.0,
        mu_mix_pa_s=1e-5,
        n_phases=n_phases,
    )


def test_accuracy_evidence_badge_distinguishes_single_vs_3phase() -> None:
    """Single-phase gets ok ~1% Superpipe badge; horiz 3-phase gets high-uncertainty warning."""
    sp = SimulationResult(success=True, pipe_model="PipeBeggsAndBrills", eos="SRK", nodes=[_node(1, "SINGLE_PHASE")])
    lbl, tone, _ = compute_accuracy_evidence_badge(sp)
    assert tone == "ok"
    assert "McKeon 2004" in lbl

    h3 = SimulationResult(
        success=True,
        pipe_model="PipeBeggsAndBrills",
        eos="CPA",
        sections=[
            SectionResult(
                index=0, name="H", section_type="Horizontal", length_m=1000.0, elevation_m=0.0,
                diameter_m=0.2, dp_total_pa=2e5, dp_pct=100.0, dp_friction_pa=2e5, dp_gravity_pa=0.0,
                dp_accel_pa=0.0, dp_fitting_pa=0.0, p_in_pa=50e5, p_out_pa=48e5, t_in_k=313.15,
                t_out_k=310.0, avg_holdup=0.1, max_holdup=0.15, dominant_regime="STRATIFIED",
                v_mix_max_m_s=5.0, v_sg_max_m_s=4.5, v_sl_max_m_s=0.5,
            )
        ],
        nodes=[_node(3, "STRATIFIED")],
    )
    lbl3, tone3, _ = compute_accuracy_evidence_badge(h3)
    assert tone3 == "warning"
    assert "232.9%" in lbl3

    v3 = h3.model_copy(deep=True)
    v3.sections[0].section_type = "Vertical up"
    lblv, tonev, _ = compute_accuracy_evidence_badge(v3)
    assert tonev == "warning"
    assert "20.4%" in lblv


def test_advisor_warns_on_horizontal_3phase_flow() -> None:
    """3-phase horizontal wet-gas sample triggers OSTI 940760 error-band warning in advisor."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    horiz = [
        PipeSectionConfig(
            name="Flat", section_type="Horizontal", length_m=1000.0, diameter_m=0.2, wall_thickness_m=0.01
        )
    ]
    adv = advise_models(
        components=proj.fluid.components,
        fluid_basis=proj.fluid.basis,
        current_eos=proj.fluid.eos,
        temperature_k=proj.conditions.inlet_temperature_k,
        pressure_pa=proj.conditions.inlet_pressure_pa,
        sections=horiz,
        thermal_mode=proj.conditions.thermal_mode,
        check_critical=False,
    )
    assert any("232.9%" in w or "OSTI 940760" in w for w in adv.pipe_warnings)
