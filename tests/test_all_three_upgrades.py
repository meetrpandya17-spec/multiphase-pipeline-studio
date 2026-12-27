"""Unit and regression tests for UMR-PRU fix, Mach warnings, corrosion availability, and lab WAT margins."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.checks import append_post_run_warnings
from core.corrosion import compute_effective_corrosion_rate_mm_yr
from core.deposits import compute_wax_pour_point_margins
from core.fluids import EOS_CATALOG, run_tp_flash
from core.pipeline import run_pipeline_simulation
from core.results import NodeProfilePoint, SimulationResult, load_project_json

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "projects" / "sample_wet_gas_flowline.json"


def test_umr_pru_uses_hv_mixing_rule_and_avoids_liquid_root_bug() -> None:
    """UMR-PRU must use HV mixing rule (not CPA rule 10) and flash wet gas with a real vapor phase."""
    assert EOS_CATALOG["UMR-PRU"].mixing_rule == "HV"
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    fluid_umr = proj.fluid.model_copy(update={"eos": "UMR-PRU"})
    _fl, summary = run_tp_flash(
        fluid_umr, proj.conditions.inlet_temperature_k, proj.conditions.inlet_pressure_pa
    )
    assert summary.success
    assert summary.n_phases == 3
    phase_names = {p.phase_name.lower() for p in summary.phases}
    assert "gas" in phase_names
    assert "aqueous" in phase_names
    assert summary.mixture_density_kg_m3 == pytest.approx(61.80, rel=0.05)


def test_mach_number_warning_thresholds() -> None:
    """append_post_run_warnings flags compressible (Ma >= 0.3) and choking-risk (Ma >= 0.8) runs."""
    base = SimulationResult(
        success=True,
        pipe_model="PipeBeggsAndBrills",
        eos="SRK",
        outlet_pressure_pa=50e5,
        max_mach_number=0.05,
    )
    assert not any(w.category == "Compressibility" for w in append_post_run_warnings(base))

    comp = base.model_copy(update={"max_mach_number": 0.35})
    comp_warns = [w for w in append_post_run_warnings(comp) if w.category == "Compressibility"]
    assert len(comp_warns) == 1
    assert "0.35" in comp_warns[0].message

    sonic = base.model_copy(update={"max_mach_number": 0.85})
    sonic_warns = [w for w in append_post_run_warnings(sonic) if w.category == "Compressibility"]
    assert len(sonic_warns) == 1
    assert "choking" in sonic_warns[0].message.lower()


def test_sample_pipeline_populates_sound_speed_and_mach() -> None:
    """Solved pipe nodes include NeqSim mixture sound speed and derived Mach number."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    res = run_pipeline_simulation(proj)
    assert res.success
    assert res.max_mach_number is not None
    assert 0.0 < res.max_mach_number < 0.3
    pipe_nodes = [n for n in res.nodes if n.flow_regime != "FITTING"]
    assert all(n.sound_speed_m_s is not None and n.sound_speed_m_s > 100.0 for n in pipe_nodes)


def test_effective_corrosion_rate_hand_calc() -> None:
    """CR_eff = f_avail * CR_uninh * (1 - f_eff) + (1 - f_avail) * CR_uninh."""
    # Hand calculation: CR_uninh=10.0, f_eff=0.90, f_avail=0.95
    #   0.95 * 1.0 + 0.05 * 10.0 = 0.95 + 0.50 = 1.45 mm/yr
    assert compute_effective_corrosion_rate_mm_yr(10.0, 0.90, 0.95) == pytest.approx(1.45, rel=1e-9)
    # 100% uptime reduces exactly to continuous inhibited rate: 10.0 * (1 - 0.90) = 1.0 mm/yr
    assert compute_effective_corrosion_rate_mm_yr(10.0, 0.90, 1.00) == pytest.approx(1.00, rel=1e-9)
    # 0% uptime reduces to uninhibited rate: 10.0 mm/yr
    assert compute_effective_corrosion_rate_mm_yr(10.0, 0.90, 0.00) == pytest.approx(10.00, rel=1e-9)


def test_wax_and_pour_point_margin_screening() -> None:
    """Lab WAT and pour-point margins detect sub-threshold cooling without guessing."""
    nodes = [
        NodeProfilePoint(
            distance_m=0.0,
            elevation_m=0.0,
            section_index=0,
            section_name="S1",
            section_type="Horizontal",
            pressure_pa=50e5,
            temperature_k=313.15,  # 40 C
            liquid_holdup=0.1,
            flow_regime="STRATIFIED",
            v_mix_m_s=5.0,
            v_sg_m_s=4.5,
            v_sl_m_s=0.5,
            rho_mix_kg_m3=50.0,
            mu_mix_pa_s=1e-5,
        ),
        NodeProfilePoint(
            distance_m=1000.0,
            elevation_m=0.0,
            section_index=0,
            section_name="S1",
            section_type="Horizontal",
            pressure_pa=48e5,
            temperature_k=288.15,  # 15 C
            liquid_holdup=0.15,
            flow_regime="STRATIFIED",
            v_mix_m_s=5.2,
            v_sg_m_s=4.6,
            v_sl_m_s=0.6,
            rho_mix_kg_m3=49.0,
            mu_mix_pa_s=1e-5,
        ),
    ]
    res = SimulationResult(success=True, pipe_model="PipeBeggsAndBrills", eos="SRK", nodes=nodes)

    # No lab inputs -> inactive
    assert not compute_wax_pour_point_margins(res).available

    # WAT = 25 C (298.15 K) -> margin = 15 - 25 = -10.0 K (wax risk); PP = 5 C (278.15 K) -> +10.0 K (no gel risk)
    chk = compute_wax_pour_point_margins(res, lab_wat_k=298.15, lab_pour_point_k=278.15)
    assert chk.available
    assert chk.min_wat_margin_k == pytest.approx(-10.0, rel=1e-9)
    assert chk.min_pour_point_margin_k == pytest.approx(10.0, rel=1e-9)
    assert chk.wax_risk is True
    assert chk.gel_risk is False
    assert len(chk.warnings) == 1
