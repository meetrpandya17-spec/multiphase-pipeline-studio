"""Tests for B31.3 derating cleanup, physical MC holdup quantiles, E5, E6, and optimizations."""

from __future__ import annotations

import math

from core.mechanical import calculate_mechanical_design
from core.results import (
    ComponentSpec,
    DesignBasisConfig,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)
from core.uncertainty import UncertaintySpec, run_monte_carlo_uncertainty


def test_b313_does_not_borrow_b318_temp_derating_and_supports_custom_st() -> None:
    """ASME B31.3 must not use B31.8 Table 841.1.8; warns if T > 38 C without custom S(T), scales hydrotest if custom S(T) is set."""
    proj = ProjectConfig(
        project_name="B31.3 Audit Check",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(),
        sections=[PipeSectionConfig(name="Line", length_m=100.0, od_m=0.21908, wall_thickness_m=0.0127)],
        design_basis=DesignBasisConfig(
            design_code="ASME B31.3",
            material_grade="ASTM A106 Grade B",
            design_pressure_pa=10_000_000.0,
            design_temperature_k=523.15,  # 250 C
        ),
    )
    mech = calculate_mechanical_design(proj, compute_line_pack=False)
    assert mech.temp_derating_t == 1.0
    assert math.isclose(mech.allowable_stress_mpa, 137.9, rel_tol=1e-6)
    assert math.isclose(mech.sections[0].hydrotest_factor, 1.50, rel_tol=1e-6)
    assert any("ASME B31.3" in w and "Table A-1" in w for w in mech.warnings)

    proj_custom = proj.model_copy(deep=True)
    proj_custom.design_basis.custom_allowable_stress_mpa = 115.0
    mech_c = calculate_mechanical_design(proj_custom, compute_line_pack=False)
    assert math.isclose(mech_c.allowable_stress_mpa, 115.0, rel_tol=1e-6)
    assert math.isclose(mech_c.sections[0].hydrotest_factor, 1.50 * (137.9 / 115.0), rel_tol=1e-5)


def test_monte_carlo_holdup_quantiles_from_real_solver_only() -> None:
    """Monte Carlo holdup P10/P50/P90 must come from real solver runs without fake post-hoc holdup multiplier."""
    proj = ProjectConfig(
        project_name="MC Real Holdup",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=85.0), ComponentSpec(name="water", amount=15.0)],
        ),
        conditions=OperatingConditions(inlet_pressure_pa=5_000_000.0, inlet_temperature_k=303.15, flow_value=5.0, flow_unit="kg/s"),
        sections=[PipeSectionConfig(name="Line", length_m=200.0, diameter_m=0.15, n_increments=8)],
    )
    res = run_monte_carlo_uncertainty(
        proj,
        UncertaintySpec(
            n_samples=4,
            roughness_rel_pct=0.0,
            flow_rel_pct=0.0,
            u_value_rel_pct=0.0,
            inlet_t_abs_k=0.0,
            holdup_mult_rel_pct=30.0,
        ),
        max_workers=2,
    )
    assert res.n_succeeded == 4
    assert math.isclose(res.holdup_p10, res.holdup_p50, abs_tol=1e-9)
    assert math.isclose(res.holdup_p50, res.holdup_p90, abs_tol=1e-9)


def test_e5_gnielinski_internal_h_and_multilayer_wiring() -> None:
    """E5: Gnielinski correlation hand-check + optional NeqSim-backed internal film wiring in SPECIFIED_U."""
    from core.thermal import compute_gnielinski_internal_h, compute_multilayer_u, estimate_fluid_internal_h_w_m2k

    # Hand calc: Re=1e5, Pr=0.8, k=0.04 W/(m*K), D=0.2 m
    re, pr, k_th, d_m = 100_000.0, 0.8, 0.04, 0.20
    f_ref = (0.79 * math.log(re) - 1.64) ** -2
    nu_ref = ((f_ref / 8.0) * (re - 1000.0) * pr) / (1.0 + 12.7 * math.sqrt(f_ref / 8.0) * (pr ** (2.0 / 3.0) - 1.0))
    h_ref = nu_ref * k_th / d_m
    h_calc = compute_gnielinski_internal_h(re, pr, k_th, d_m)
    assert math.isclose(h_calc, h_ref, rel_tol=1e-9)
    # Laminar floor check
    assert math.isclose(compute_gnielinski_internal_h(1000.0, 5.0, 0.6, 0.1), 3.66 * 0.6 / 0.1, rel_tol=1e-6)

    proj = ProjectConfig(
        project_name="E5 Methane Gas Film",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(inlet_pressure_pa=500_000.0, inlet_temperature_k=333.15, flow_value=1.0, flow_unit="kg/s"),
        sections=[PipeSectionConfig(name="Line", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=10)],
    )
    h_est, _ = estimate_fluid_internal_h_w_m2k(proj.fluid, proj.conditions, proj.sections[0])
    assert 50.0 < h_est < 2000.0
    th_fixed = compute_multilayer_u(proj.insulation, proj.sections[0])
    th_gniel = compute_multilayer_u(proj.insulation, proj.sections[0], internal_h_override_w_m2k=h_est)
    assert abs(th_gniel.u_inside_w_m2k - th_fixed.u_inside_w_m2k) > 0.01


def test_e6_chisholm_two_phase_fitting_dp_and_bb_ref_transition() -> None:
    """E6: Chisholm two-phase fitting loss hand calculation + optional pipeline wiring & bb_reference transition."""
    from core.bb_reference import run_bb_reference
    from core.crosscheck import compute_chisholm_two_phase_fitting_dp
    from core.pipeline import run_pipeline_simulation

    # Hand calc E6: K=0.75, 90 deg bend (R/D=1), G=1000 kg/(m2*s), rhoL=800, rhoG=40, x=0.25
    b_ref = 1.0 + 2.2 / (0.75 * (2.0 + 1.0))
    phi2_ref = 1.0 + (800.0 / 40.0 - 1.0) * (b_ref * 0.25 * 0.75 + 0.25 ** 2)
    dp_ref = 0.75 * (1000.0 ** 2) / (2.0 * 800.0) * phi2_ref
    area = 0.02
    dp_calc = compute_chisholm_two_phase_fitting_dp(
        k_single=0.75,
        mass_flow_kg_s=1000.0 * area,
        area_m2=area,
        rho_g=40.0,
        rho_l=800.0,
        gas_mass_frac_x=0.25,
        r_over_d=1.0,
        is_bend_90=True,
    )
    assert math.isclose(dp_calc, dp_ref, rel_tol=1e-9)

    # Pipeline with elbow + diameter change runs cleanly under Chisholm fittings & bb_reference
    proj = ProjectConfig(
        project_name="E6 Elbow + Transition",
        fluid=FluidConfig(eos="CPA", basis="mol%", components=[ComponentSpec(name="methane", amount=85.0), ComponentSpec(name="water", amount=15.0)]),
        conditions=OperatingConditions(inlet_pressure_pa=4_000_000.0, inlet_temperature_k=303.15, flow_value=12.0, flow_unit="kg/s", use_chisholm_two_phase_fittings=True),
        sections=[
            PipeSectionConfig(name="P1", length_m=100.0, diameter_m=0.15, n_increments=6),
            PipeSectionConfig(name="Elbow", section_type="Elbow 90 deg", length_m=0.0, diameter_m=0.15, k_minor=0.75, fitting_label="90 deg standard elbow (R/D = 1.0)"),
            PipeSectionConfig(name="P2", length_m=100.0, diameter_m=0.10, n_increments=6),
        ],
    )
    sim_ch = run_pipeline_simulation(proj)
    assert sim_ch.success, sim_ch.error_message
    proj_hom = proj.model_copy(deep=True)
    proj_hom.conditions.use_chisholm_two_phase_fittings = False
    sim_hom = run_pipeline_simulation(proj_hom)
    assert sim_hom.success
    # Chisholm two-phase bend loss differs from homogeneous rho_mix fitting loss
    assert abs(sim_ch.sections[1].dp_fitting_pa - sim_hom.sections[1].dp_fitting_pa) > 10.0

    ref = run_bb_reference(proj_hom, sim_hom)
    assert ref.success, ref.error_message
