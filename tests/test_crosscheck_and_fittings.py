"""Phase 4 tests: hydraulic cross-checks, TwoFluidPipe/PipeGray, 2-K/3-K fittings, Advisor & MC quantiles."""

from __future__ import annotations

import math

from core.advisor import advise_models
from core.crosscheck import (
    compute_diameter_transition_k,
    compute_fitting_k,
    run_hydraulic_crosschecks,
    solve_colebrook_friction,
    solve_single_point_calibration,
)
from core.fluids import compute_phase_envelope, compute_water_content_summary
from core.hydrates import HydrateAnalysisResult, HydrateCurvePoint
from core.mechanical import calculate_mechanical_design
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    DesignBasisConfig,
    FluidConfig,
    InlineFittingSpec,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)
from core.sizing import SizingConstraintSpec, run_coupled_sizing_study
from core.slugging import compute_liquid_surge_screening
from core.standards import select_minimum_flange_class
from core.uncertainty import UncertaintySpec, run_monte_carlo_uncertainty
from core.units import UnitPreferences
from tests.fixtures import make_test_projects


def test_colebrook_and_gas_liquid_crosschecks() -> None:
    """Verify Colebrook iterative solver and Weymouth/Panhandle/Darcy/Chisholm checks."""
    # Exact check at Re=1e5, e/D=0.0002 -> Colebrook f ~ 0.0188
    f_val = solve_colebrook_friction(100_000.0, 0.0002)
    # Substitute back into 1/sqrt(f) = -2*log10(e/D/3.7 + 2.51/(Re*sqrt(f)))
    lhs = 1.0 / math.sqrt(f_val)
    rhs = -2.0 * math.log10((0.0002 / 3.7) + (2.51 / (100_000.0 * math.sqrt(f_val))))
    assert math.isclose(lhs, rhs, rel_tol=1e-6)

    # Dry gas horizontal pipeline -> gas cross-checks match single-phase gas
    gas_proj = ProjectConfig(
        project_name="Dry Gas Cross-Check",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=300.0,
            flow_value=12.0,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
            single_phase_efficiency=1.0,
        ),
        sections=[PipeSectionConfig(name="Main", length_m=2000.0, od_m=0.27305, wall_thickness_m=0.00927, roughness_m=4.5e-5, n_increments=20)],
    )
    res_gas = run_pipeline_simulation(gas_proj)
    assert res_gas.success
    cc = run_hydraulic_crosschecks(gas_proj, res_gas)
    assert cc.fluid_regime_type == "Single-Phase Gas"
    names = {it.method for it in cc.items}
    assert {"Weymouth Equation", "Panhandle A Equation", "Panhandle B Equation", "IGT Distribution", "Darcy-Colebrook (Isothermal)"} <= names
    darcy_item = [it for it in cc.items if "Darcy" in it.method][0]
    assert darcy_item.diff_pct is not None and abs(darcy_item.diff_pct) < 12.0


def test_inline_fittings_2k_3k_and_diameter_transition_losses() -> None:
    """Verify Crane/2-K/3-K fittings, sudden contraction loss & inline section fittings."""
    fit_elb = InlineFittingSpec(fitting_label="90 deg standard elbow (R/D = 1.0)", count=2, k_method="Crane")
    assert math.isclose(compute_fitting_k(fit_elb, 100_000.0, 0.20, "Crane"), 1.5, rel_tol=1e-6)

    fit_2k = InlineFittingSpec(fitting_label="90 deg standard elbow (R/D = 1.0)", count=1, k_method="Hooper 2-K")
    k_2k = compute_fitting_k(fit_2k, 50_000.0, 0.15, "Hooper 2-K")
    assert 0.3 < k_2k < 1.5

    fit_3k = InlineFittingSpec(fitting_label="90 deg standard elbow (R/D = 1.0)", count=1, k_method="Darby 3-K")
    k_3k = compute_fitting_k(fit_3k, 50_000.0, 0.15, "Darby 3-K")
    assert 0.3 < k_3k < 1.5

    k_con, lbl_con = compute_diameter_transition_k(0.20, 0.10)
    assert math.isclose(k_con, 0.5 * (1.0 - 0.25), rel_tol=1e-6) and "contraction" in lbl_con.lower()
    k_exp, lbl_exp = compute_diameter_transition_k(0.10, 0.20)
    assert math.isclose(k_exp, (1.0 - 0.25) ** 2, rel_tol=1e-6) and "expansion" in lbl_exp.lower()

    # Simulation with inline fittings + diameter reduction step
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    proj.conditions.fitting_k_method = "Darby 3-K"
    proj.conditions.adaptive_increments = True
    proj.sections = [
        PipeSectionConfig(
            name="Large Line",
            length_m=400.0,
            diameter_m=0.20,
            wall_thickness_m=0.008,
            n_increments=8,
            inline_fittings=[InlineFittingSpec(fitting_label="90 deg standard elbow (R/D = 1.0)", count=4, distance_m=150.0, k_method="Darby 3-K")],
        ),
        PipeSectionConfig(
            name="Smaller Line",
            length_m=400.0,
            diameter_m=0.14,
            wall_thickness_m=0.007,
            n_increments=8,
        ),
    ]
    res = run_pipeline_simulation(proj)
    assert res.success
    assert res.sections[0].dp_fitting_pa > 0.0
    assert any("contraction" in n.lower() for n in res.outside_neqsim_notes)


def test_twofluidpipe_and_pipegray_models() -> None:
    """Verify TwoFluidPipe and PipeGray execute cleanly inside run_pipeline_simulation."""
    base = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    base.sections = [PipeSectionConfig(name="Line 1", length_m=500.0, diameter_m=0.18, wall_thickness_m=0.008, elevation_m=15.0, angle_deg=1.72, section_type="Inclined", n_increments=10)]

    p_tf = base.model_copy(deep=True)
    p_tf.conditions.pipe_model = "TwoFluidPipe"
    r_tf = run_pipeline_simulation(p_tf)
    assert r_tf.success
    assert r_tf.total_dp_pa > 1_000.0
    assert len(r_tf.nodes) >= 10

    p_pg = base.model_copy(deep=True)
    p_pg.conditions.pipe_model = "PipeGray"
    p_pg.conditions.thermal_mode = "ISOTHERMAL"
    r_pg = run_pipeline_simulation(p_pg)
    assert r_pg.success
    assert r_pg.total_dp_pa > 1_000.0


def test_advisor_extended_and_mc_full_quantiles() -> None:
    """Verify extended Advisor pipe/module/material output and upgraded MC quantiles."""
    comps = [
        ComponentSpec(name="methane", amount=82.0),
        ComponentSpec(name="CO2", amount=3.0),
        ComponentSpec(name="H2S", amount=0.2),
        ComponentSpec(name="water", amount=14.8),
    ]
    secs = [PipeSectionConfig(name="Riser", section_type="Vertical up", length_m=50.0, elevation_m=50.0, angle_deg=90.0, diameter_m=0.15)]
    rep = advise_models(comps, 310.0, 5_000_000.0, secs, current_eos="CPA")
    assert "PipeBeggsAndBrills" in rep.recommended_pipe_models
    assert "ISO 15156" in rep.material_advice
    assert "Active" in rep.module_guidance["hydrates"]
    assert "Active" in rep.module_guidance["corrosion"]
    assert "Disabled" in rep.module_guidance["wax"]

    # Upgraded MC with 4 samples checks outlet P/T & holdup P10/P50/P90 population
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    proj.sections = [PipeSectionConfig(name="Line 1", length_m=400.0, diameter_m=0.18, wall_thickness_m=0.008, n_increments=8)]
    unc = run_monte_carlo_uncertainty(
        proj,
        UncertaintySpec(n_samples=4, roughness_rel_pct=15.0, flow_rel_pct=10.0, u_value_rel_pct=15.0, inlet_t_abs_k=2.0, holdup_mult_rel_pct=15.0),
        max_workers=2,
    )
    assert unc.n_succeeded == 4
    assert unc.outlet_p_p10_pa <= unc.outlet_p_p50_pa <= unc.outlet_p_p90_pa
    assert unc.outlet_t_p10_k <= unc.outlet_t_p50_k <= unc.outlet_t_p90_k
    assert unc.holdup_p10 <= unc.holdup_p50 <= unc.holdup_p90


def test_b2_b3_b4_b5_b6_round2_features() -> None:
    """B2 water content/WDP chart, B3 ASME B16.5 flange, B4 calibration, B5 liquid surge & B6 sizing cost."""
    from app.charts import build_phase_envelope_figure
    from app.theme import get_theme_palette

    # B2: Water content mg/Sm3 & WDP chart trace even when curve_uninhibited is empty
    fluid_gas = FluidConfig(
        eos="CPA",
        basis="mol%",
        components=[ComponentSpec(name="methane", amount=100.0)],
        water_spec_mode="mg_per_sm3",
        water_spec_value=100.0,
    )
    wc = compute_water_content_summary(fluid_gas, 313.15, 5_000_000.0)
    assert math.isclose(float(wc["mg_per_sm3"] or 0.0), 100.0, rel_tol=1e-2)
    assert wc["water_dew_point_k"] is not None

    env = compute_phase_envelope(fluid_gas, 313.15, 5_000_000.0)
    hyd_wdp_only = HydrateAnalysisResult(
        available=True,
        hydrates_possible=False,
        curve_uninhibited=[],
        water_dew_point_curve=[HydrateCurvePoint(pressure_pa=2e6, temperature_k=280.0), HydrateCurvePoint(pressure_pa=6e6, temperature_k=290.0)],
    )
    fig_env = build_phase_envelope_figure(env, 313.15, 5_000_000.0, UnitPreferences(), get_theme_palette(False), hydrate_analysis=hyd_wdp_only)
    assert any("Water Dew Point" in (t.name or "") for t in fig_env.data)

    # B3: ASME B16.5 Group 1.1 flange class selection
    cls_600, _, _ = select_minimum_flange_class(9_500_000.0, 323.15)  # 94 barg <= Class 600 (~100.2 barg @ 50 C)
    cls_900, _, _ = select_minimum_flange_class(11_500_000.0, 323.15)  # 114 barg -> needs Class 900
    assert cls_600 == "Class 600"
    assert cls_900 == "Class 900"

    # B4: Friction / holdup calibration multipliers + single-point solver
    base = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    base.sections = [PipeSectionConfig(name="Line 1", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=8)]
    r_base = run_pipeline_simulation(base)
    assert r_base.success

    p_cal = base.model_copy(deep=True)
    p_cal.conditions.friction_multiplier = 1.5
    r_cal = run_pipeline_simulation(p_cal)
    assert r_cal.success
    assert r_cal.total_dp_pa > r_base.total_dp_pa

    cal_fit = solve_single_point_calibration(base, r_base, measured_dp_pa=r_cal.total_dp_pa)
    assert cal_fit.implied_friction_multiplier is not None
    assert math.isclose(cal_fit.implied_friction_multiplier, 1.5, rel_tol=0.02)

    mech_chk = calculate_mechanical_design(base, r_base)
    assert mech_chk.minimum_flange_class is not None

    # B5: Liquid-line Joukowsky surge screening (applicable for single-phase water, inactive for multiphase gas)
    assert not compute_liquid_surge_screening(base, r_base).applicable
    p_liq = ProjectConfig(
        project_name="Single Phase Water Surge",
        fluid=FluidConfig(eos="CPA", basis="mol%", components=[ComponentSpec(name="water", amount=100.0)]),
        conditions=OperatingConditions(inlet_pressure_pa=2_000_000.0, inlet_temperature_k=293.15, flow_value=40.0, flow_unit="kg/s"),
        sections=[PipeSectionConfig(name="Water Line", length_m=1000.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=6)],
    )
    r_liq = run_pipeline_simulation(p_liq)
    assert r_liq.success
    sg = compute_liquid_surge_screening(p_liq, r_liq, valve_closure_time_s=0.5, fluid_bulk_modulus_gpa=2.15)
    assert sg.applicable
    assert 1000.0 < sg.wave_speed_a_m_s < 1450.0
    assert sg.joukowsky_dp_pa > 500_000.0

    # B6: Sizing lowest_cost criterion
    base.design_basis = DesignBasisConfig(design_pressure_pa=8_000_000.0)
    sz = run_coupled_sizing_study(
        base,
        SizingConstraintSpec(
            max_dp_pa=1_500_000.0,
            selection_criterion="lowest_cost",
            steel_cost_usd_per_kg=4.0,
            annual_inhibitor_m3_per_yr=10.0,
            inhibitor_cost_usd_per_m3=2000.0,
            project_life_years=10.0,
        ),
        max_workers=2,
    )
    assert sz.recommended_label is not None
    assert all(c.est_cost_usd >= 200_000.0 for c in sz.candidates)
