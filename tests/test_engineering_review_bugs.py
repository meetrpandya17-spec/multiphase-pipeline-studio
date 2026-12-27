"""Regression tests reproducing every verified bug from the Dec 22, 2026 Engineering Review PDF."""

from __future__ import annotations

import pytest

from core.corrosion import _calc_pure_co2_ph
from core.design_check import evaluate_design_check_summary
from core.erosion import compute_erosion_screening
from core.fluids import build_neqsim_fluid
from core.hydrates import compute_hydrate_analysis
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    DesignBasisConfig,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
    SimulationResult,
    SectionResult,
    NodeProfilePoint,
)
from core.sizing import SizingConstraintSpec, run_coupled_sizing_study
from core.slugging import compute_slugging_and_velocity


def _make_simple_gas_water_project(
    inlet_p_bar: float = 150.0,
    design_p_bar: float = 100.0,
    inlet_t_c: float = 10.0,
    design_t_c: float = 60.0,
) -> ProjectConfig:
    return ProjectConfig(
        project_name="Review Test",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=95.0),
                ComponentSpec(name="water", amount=5.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=inlet_p_bar * 1e5,
            inlet_temperature_k=inlet_t_c + 273.15,
            flow_value=10.0,
            flow_unit="kg/s",
            ambient_temperature_k=283.15,
            u_value_w_m2k=5.0,
            thermal_mode="SPECIFIED_U",
            pipe_model="PipeBeggsAndBrills",
        ),
        design_basis=DesignBasisConfig(
            design_pressure_pa=design_p_bar * 1e5,
            design_temperature_k=design_t_c + 273.15,
            material_grade="API 5L X52",
            design_code="ASME B31.8",
            location_class="Class 1 Div 2",
        ),
        sections=[
            PipeSectionConfig(
                name="Line 1",
                section_type="Horizontal",
                length_m=500.0,
                od_m=0.2191,
                wall_thickness_m=0.01031,
                diameter_m=0.2191 - 2 * 0.01031,
                roughness_m=4.5e-5,
                n_increments=10,
            )
        ],
    )


def test_bug1_operating_pressure_and_temp_checked_against_design() -> None:
    """Bug #1: 150 bar inlet with 100 bar design P must FAIL design check (never PASS)."""
    proj = _make_simple_gas_water_project(inlet_p_bar=150.0, design_p_bar=100.0, inlet_t_c=95.0, design_t_c=60.0)
    sim = run_pipeline_simulation(proj)
    assert sim.success
    dc = evaluate_design_check_summary(proj, sim)
    assert dc.overall_status == "FAIL"
    assert any(r.status == "FAIL" and "Operating" in r.criterion and "Pressure" in r.criterion for r in dc.rows)
    assert any(r.status == "FAIL" and "Temperature" in r.criterion for r in dc.rows)


def test_bug2_blowdown_1bar_never_reports_false_no_risk() -> None:
    """Bug #2: 100 bar, 10 C blown down to 1 bar (~-54 C) must NOT silently report SAFE/not-evaluated as at_risk=False."""
    proj = _make_simple_gas_water_project(inlet_p_bar=100.0, design_p_bar=120.0, inlet_t_c=10.0)
    sim = run_pipeline_simulation(proj)
    assert sim.success
    hyd = compute_hydrate_analysis(proj, sim, blowdown_p_pa=101_325.0)
    assert hyd.blowdown is not None
    # Either evaluated & flagged RISK (or NOT_EVALUATED explicitly, never silent SAFE)
    assert hyd.blowdown.status in ("RISK", "NOT_EVALUATED")
    assert hyd.blowdown.below_min_material_temp is True


def test_bug3_beggs_brill_uses_slip_density_for_gravity() -> None:
    """Bug #3: Vertical multiphase riser gravity dP must use slip density rho_L*H_L + rho_G*(1-H_L), not rho_mix."""
    proj = ProjectConfig(
        project_name="Riser Slip Check",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=92.0),
                ComponentSpec(name="water", amount=8.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=50e5,
            inlet_temperature_k=313.15,
            flow_value=5.0,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Riser",
                section_type="Vertical up",
                length_m=500.0,
                od_m=0.2191,
                wall_thickness_m=0.00818,
                diameter_m=0.2191 - 2 * 0.00818,
                angle_deg=90.0,
                elevation_m=500.0,
                roughness_m=4.5e-5,
                n_increments=20,
            )
        ],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    sec = sim.sections[0]
    # Manually integrate rho_slip * g * dz from solved nodes
    dp_grav_slip = 0.0
    for a, b in zip(sim.nodes[:-1], sim.nodes[1:]):
        def _rs(n: NodeProfilePoint) -> float:
            rho_l = n.rho_aq_kg_m3 or n.rho_oil_kg_m3 or n.rho_mix_kg_m3
            rho_g = n.rho_gas_kg_m3 or n.rho_mix_kg_m3
            hl = max(0.0, min(1.0, n.liquid_holdup))
            return rho_l * hl + rho_g * (1.0 - hl)
        dp_grav_slip += 0.5 * (_rs(a) + _rs(b)) * 9.80665 * (b.elevation_m - a.elevation_m)
    assert sec.dp_gravity_pa == pytest.approx(dp_grav_slip, rel=0.02)


def test_other_bug_water_settings_not_silently_ignored() -> None:
    """With explicit water row, non-none water_spec_mode must raise ValueError instead of silently ignoring."""
    cfg = FluidConfig(
        eos="CPA",
        basis="mol%",
        water_spec_mode="water_cut_pct",
        water_spec_value=50.0,
        components=[ComponentSpec(name="methane", amount=95.0), ComponentSpec(name="water", amount=5.0)],
    )
    with pytest.raises(ValueError, match="water"):
        build_neqsim_fluid(cfg, 313.15, 50e5)


def test_other_bug_hydrate_requires_solved_run() -> None:
    """Hydrate analysis without a solved simulation must refuse rather than using hardcoded 10 kg/s."""
    proj = _make_simple_gas_water_project(inlet_p_bar=60.0, design_p_bar=100.0, inlet_t_c=20.0)
    hyd = compute_hydrate_analysis(proj, sim_result=None)
    assert hyd.available is False


def test_other_bug_corrosion_reference_ph_exists_at_60c_low_pco2() -> None:
    """Pure CO2 baseline water pH must not drop out to None at 60 C and 0.5 bar pCO2."""
    ph = _calc_pure_co2_ph(60.0 + 273.15, 0.5)
    assert ph is not None and 2.5 <= ph <= 5.5


def test_other_bug_section_dp_sum_equals_total_with_diameter_step() -> None:
    """With diameter change, sum(section.dp_pa) must match total_dp_pa (transition loss gets its own row)."""
    proj = ProjectConfig(
        project_name="Dim Step",
        fluid=FluidConfig(eos="SRK", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=50e5, inlet_temperature_k=313.15, flow_value=15.0, flow_unit="kg/s",
            thermal_mode="ISOTHERMAL", pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(name="Big", section_type="Horizontal", length_m=200.0, diameter_m=0.25, od_m=0.273, wall_thickness_m=0.0115, n_increments=10),
            PipeSectionConfig(name="Small", section_type="Horizontal", length_m=200.0, diameter_m=0.12, od_m=0.1413, wall_thickness_m=0.01065, n_increments=10),
        ],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    sec_sum = sum(s.dp_total_pa for s in sim.sections)
    assert sec_sum == pytest.approx(sim.total_dp_pa, rel=1e-4)


def test_other_bug_erosion_pairs_velocity_and_density_node_by_node() -> None:
    """erosion.py must pair each node's own (v_mix, rho_mix), not min(rho) with max(v)."""
    proj = _make_simple_gas_water_project()
    # Node 0: high rho=100, high v=20 -> ve=1.22*100/sqrt(100)=12.2, ratio=1.639
    # Node 1: low rho=25, low v=2 -> ve=1.22*100/sqrt(25)=24.4, ratio=0.082
    # Wrong pairing min(rho)*max(v): ve=24.4, ratio=20/24.4=0.820 (understates true 1.639!)
    sim = SimulationResult(
        success=True,
        pipe_model="PipeBeggsAndBrills", eos="CPA",
        inlet_pressure_pa=50e5, outlet_pressure_pa=49e5, total_dp_pa=1e5,
        inlet_temperature_k=300.0, outlet_temperature_k=300.0,
        mass_flow_kg_s=10.0, max_holdup=0.1,
        sections=[
            SectionResult(
                index=0, name="S1", section_type="Horizontal", length_m=100.0, elevation_m=0.0,
                diameter_m=0.2, dp_total_pa=1e5, dp_pct=100.0, dp_friction_pa=1e5,
                dp_gravity_pa=0.0, dp_accel_pa=0.0, dp_fitting_pa=0.0,
                p_in_pa=50e5, p_out_pa=49e5, t_in_k=300.0, t_out_k=300.0,
                max_holdup=0.1, avg_holdup=0.1, dominant_regime="SEGREGATED",
                v_mix_max_m_s=20.0, v_sg_max_m_s=19.0, v_sl_max_m_s=1.0,
            )
        ],
        nodes=[
            NodeProfilePoint(section_index=0, section_name="S1", section_type="Horizontal", flow_regime="SEGREGATED", distance_m=0.0, elevation_m=0.0, pressure_pa=50e5, temperature_k=300.0, liquid_holdup=0.1, rho_mix_kg_m3=100.0, mu_mix_pa_s=1e-5, v_mix_m_s=20.0, v_sg_m_s=19.0, v_sl_m_s=1.0),
            NodeProfilePoint(section_index=0, section_name="S1", section_type="Horizontal", flow_regime="SEGREGATED", distance_m=100.0, elevation_m=0.0, pressure_pa=49e5, temperature_k=300.0, liquid_holdup=0.1, rho_mix_kg_m3=25.0, mu_mix_pa_s=1e-5, v_mix_m_s=2.0, v_sg_m_s=1.8, v_sl_m_s=0.2),
        ],
    )
    ero = compute_erosion_screening(proj, sim)
    # Exact node-0 ratio = 20 / (1.22 * 100 / sqrt(100)) = 20 / 12.2 = 1.6393
    assert ero.max_api_ratio == pytest.approx(20.0 / 12.2, rel=1e-3)


def test_other_bug_severe_slugging_merges_short_flat_section() -> None:
    """A 20 m flat section before a riser must NOT disable Boe (1981) severe-slugging screening."""
    proj = _make_simple_gas_water_project()
    sim = SimulationResult(
        success=True,
        pipe_model="PipeBeggsAndBrills", eos="CPA",
        inlet_pressure_pa=20e5, outlet_pressure_pa=18e5, total_dp_pa=2e5,
        inlet_temperature_k=300.0, outlet_temperature_k=300.0,
        mass_flow_kg_s=2.0, max_holdup=0.5,
        sections=[
            SectionResult(index=0, name="Down", section_type="Inclined", length_m=400.0, elevation_m=-20.0, diameter_m=0.2, dp_total_pa=1e5, dp_pct=50.0, dp_friction_pa=1e5, dp_gravity_pa=0.0, dp_accel_pa=0.0, dp_fitting_pa=0.0, p_in_pa=20e5, p_out_pa=19e5, t_in_k=300.0, t_out_k=300.0, max_holdup=0.5, avg_holdup=0.5, dominant_regime="INTERMITTENT", v_mix_max_m_s=1.3, v_sg_max_m_s=1.0, v_sl_max_m_s=0.3),
            SectionResult(index=1, name="ShortFlat", section_type="Horizontal", length_m=20.0, elevation_m=0.0, diameter_m=0.2, dp_total_pa=0.0, dp_pct=0.0, dp_friction_pa=0.0, dp_gravity_pa=0.0, dp_accel_pa=0.0, dp_fitting_pa=0.0, p_in_pa=19e5, p_out_pa=19e5, t_in_k=300.0, t_out_k=300.0, max_holdup=0.5, avg_holdup=0.5, dominant_regime="INTERMITTENT", v_mix_max_m_s=1.3, v_sg_max_m_s=1.0, v_sl_max_m_s=0.3),
            SectionResult(index=2, name="Riser", section_type="Vertical up", length_m=50.0, elevation_m=50.0, diameter_m=0.2, dp_total_pa=1e5, dp_pct=50.0, dp_friction_pa=1e5, dp_gravity_pa=0.0, dp_accel_pa=0.0, dp_fitting_pa=0.0, p_in_pa=19e5, p_out_pa=18e5, t_in_k=300.0, t_out_k=300.0, max_holdup=0.5, avg_holdup=0.5, dominant_regime="INTERMITTENT", v_mix_max_m_s=1.3, v_sg_max_m_s=1.0, v_sl_max_m_s=0.3),
        ],
        nodes=[
            NodeProfilePoint(section_index=0, section_name="Down", section_type="Inclined", flow_regime="INTERMITTENT", distance_m=0.0, elevation_m=0.0, pressure_pa=20e5, temperature_k=300.0, liquid_holdup=0.5, rho_mix_kg_m3=200.0, rho_aq_kg_m3=1000.0, mu_mix_pa_s=1e-4, v_sg_m_s=1.0, v_sl_m_s=0.3, v_mix_m_s=1.3),
            NodeProfilePoint(section_index=2, section_name="Riser", section_type="Vertical up", flow_regime="INTERMITTENT", distance_m=420.0, elevation_m=-20.0, pressure_pa=19e5, temperature_k=300.0, liquid_holdup=0.5, rho_mix_kg_m3=200.0, rho_aq_kg_m3=1000.0, mu_mix_pa_s=1e-4, v_sg_m_s=1.0, v_sl_m_s=0.3, v_mix_m_s=1.3),
        ],
    )
    sl = compute_slugging_and_velocity(proj, sim)
    assert len(sl.severe_slug_pairs) == 1


def test_other_bug_sizing_forces_full_sweep_with_min_velocity() -> None:
    """When min_velocity_m_s > 0, quick bisection must fall back to full sweep so valid sizes are not missed."""
    proj = ProjectConfig(
        project_name="Sizing Min Vel",
        fluid=FluidConfig(eos="SRK", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=60e5, inlet_temperature_k=313.15, flow_value=8.0, flow_unit="kg/s",
            thermal_mode="ISOTHERMAL", pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(name="Line", section_type="Horizontal", length_m=3000.0, od_m=0.2191, wall_thickness_m=0.00818, diameter_m=0.2027, n_increments=10),
        ],
    )
    c = SizingConstraintSpec(max_dp_pa=30e5, min_velocity_m_s=5.0, max_erosional_ratio=1.5)
    fast = run_coupled_sizing_study(proj, c, full_sweep=False)
    full = run_coupled_sizing_study(proj, c, full_sweep=True)
    assert fast.recommended_label == full.recommended_label
