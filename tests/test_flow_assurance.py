"""Phase 3 tests: hydrate equilibrium, inhibitor dosing, cooldown, corrosion, slugging & charts."""

from __future__ import annotations

import math

import plotly.graph_objects as go

from app.charts import (
    build_cooldown_figure,
    build_corrosion_profile_figure,
    build_hydrate_subcooling_profile_figure,
)
from app.theme import get_theme_palette
from core.cooldown import compute_all_sections_cooldown, compute_shutdown_cooldown
from core.corrosion import compute_corrosion_profile, de_waard_dugstad_1995_mm_yr
from core.hydrates import (
    compute_hammerschmidt_wt_pct,
    compute_hydrate_analysis,
    compute_hydrate_envelope,
    compute_nielsen_bucklin_wt_pct,
)
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    InsulationConfig,
    OperatingCaseSpec,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
    ThermalLayerSpec,
)
from core.slugging import (
    compute_brill_1981_slug_length_m,
    compute_gregory_scott_frequency_hz,
    compute_slugging_and_velocity,
)
from core.units import UnitPreferences
from tests.fixtures import make_test_projects


def test_methane_hydrate_reference_salinity_and_inhibitor_cross_check() -> None:
    """Verify CH4+water T_hyd vs Sloan & Koh (~279.6 K @ 50 bar), salinity depression & MeOH vs MEG."""
    proj = ProjectConfig(
        project_name="Methane Hydrate Reference",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=90.0),
                ComponentSpec(name="water", amount=10.0),
            ],
            water_spec_mode="components",
            salinity_wt_pct=0.0,
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,  # 50 bar
            inlet_temperature_k=277.15,     # 4 C -> inside hydrate zone (~6.5 C)
            flow_value=8.0,
            flow_unit="kg/s",
            ambient_temperature_k=275.15,
            u_value_w_m2k=5.0,
            thermal_mode="SPECIFIED_U",
        ),
        sections=[PipeSectionConfig(name="Subsea", length_m=500.0, od_m=0.21908, wall_thickness_m=0.010, n_increments=10)],
        hydrate_design_margin_k=3.0,
        inhibitor_type="MEG",
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success

    hyd = compute_hydrate_analysis(proj, sim, blowdown_p_pa=1_000_000.0)
    assert hyd.available is True
    assert len(hyd.curve_uninhibited) >= 5
    # Sloan & Koh CH4 + pure water hydrate dissociation T at ~50 bar is ~279.5 K (6.4 C)
    assert 277.5 <= hyd.worst_t_hyd_k <= 281.5
    assert hyd.max_subcooling_k > 1.0
    assert hyd.dosing is not None
    assert hyd.dosing.aqueous_wt_pct_neqsim is not None and hyd.dosing.aqueous_wt_pct_neqsim > 5.0
    assert hyd.dosing.aqueous_wt_pct_hammerschmidt is not None
    assert hyd.blowdown is not None
    assert hyd.blowdown.blowdown_temperature_k < proj.conditions.inlet_temperature_k

    # Verify methanol partitions higher vapour loss than MEG under identical conditions
    proj_meoh = proj.model_copy(deep=True)
    proj_meoh.inhibitor_type = "methanol"
    hyd_meoh = compute_hydrate_analysis(proj_meoh, sim)
    assert hyd_meoh.dosing is not None
    assert hyd_meoh.dosing.gas_loss_pct > hyd.dosing.gas_loss_pct

    # Verify NaCl salinity depresses T_hyd cleanly
    proj_salt = proj.model_copy(deep=True)
    proj_salt.fluid.salinity_wt_pct = 5.0
    hyd_salt = compute_hydrate_analysis(proj_salt, sim)
    assert hyd_salt.salinity_depression_k > 1.0

    # Hand-calc Hammerschmidt check: 20 wt% MeOH -> dT = 1297.2 * 20 / (32.042 * 80) = 10.12 K
    w_ham = compute_hammerschmidt_wt_pct("methanol", 10.12)
    assert w_ham is not None and math.isclose(w_ham, 20.0, abs_tol=0.2)

    # KHI/AA gating
    proj_khi = proj.model_copy(deep=True)
    proj_khi.inhibitor_type = "KHI/AA"
    hyd_khi = compute_hydrate_analysis(proj_khi, sim)
    assert hyd_khi.dosing is not None and hyd_khi.dosing.aqueous_wt_pct_neqsim is None
    assert hyd_khi.dosing.neat_inhibitor_kg_h > 0.0

    fig = build_hydrate_subcooling_profile_figure(hyd, UnitPreferences(), get_theme_palette(False))
    assert isinstance(fig, go.Figure) and len(fig.data) >= 2


def test_dry_fluid_applicability_gates_and_cooldown_analytical() -> None:
    """Dry hydrocarbon gas cleanly disables hydrates & corrosion; cooldown follows exponential ODE."""
    dry = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    sim = run_pipeline_simulation(dry)
    assert sim.success

    hyd = compute_hydrate_analysis(dry, sim)
    assert hyd.available is False and hyd.unavailable_reason

    corr = compute_corrosion_profile(dry, sim)
    assert corr.available is False and corr.unavailable_reason

    cd = compute_shutdown_cooldown(dry, sim, hydrate_analysis=None)
    assert cd.available is True
    assert cd.tau_hours > 0.0
    # Verify exact analytical exponential decay formula T(t_end)
    t_end_hr = cd.times_hours[-1]
    expected_t = cd.t_ambient_k + (cd.t_start_k - cd.t_ambient_k) * math.exp(-t_end_hr / cd.tau_hours)
    assert math.isclose(cd.temperatures_k[-1], expected_t, rel_tol=1e-6)

    fig_cd = build_cooldown_figure(cd, UnitPreferences(), get_theme_palette(False))
    assert isinstance(fig_cd, go.Figure)


def test_corrosion_sour_service_and_slugging_screen() -> None:
    """Verify de Waard-Milliams CO2 rate, ISO 15156 H2S flag, Boe severe slugging & wax gate."""
    proj = ProjectConfig(
        project_name="Wet Sour Terrain Line",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=80.0),
                ComponentSpec(name="CO2", amount=5.0),
                ComponentSpec(name="H2S", amount=0.2),   # 0.2% * 50 bar = 10 kPa >> 0.3 kPa threshold
                ComponentSpec(name="water", amount=14.8),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=323.15,
            flow_value=4.0,
            flow_unit="kg/s",
            ambient_temperature_k=278.15,
            u_value_w_m2k=15.0,
            thermal_mode="SPECIFIED_U",
        ),
        sections=[
            PipeSectionConfig(name="Downhill", section_type="Inclined", length_m=200.0, angle_deg=-5.0, elevation_m=-17.43, od_m=0.16828, wall_thickness_m=0.00711, n_increments=10),
            PipeSectionConfig(name="Riser", section_type="Vertical up", length_m=40.0, angle_deg=90.0, elevation_m=40.0, od_m=0.16828, wall_thickness_m=0.00711, n_increments=10),
        ],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success

    corr = compute_corrosion_profile(proj, sim)
    assert corr.available is True
    assert corr.max_cr_uninhibited_mm_yr > 0.5
    assert corr.sour_service_required is True
    assert any("ISO 15156" in w for w in corr.warnings)

    sl = compute_slugging_and_velocity(proj, sim)
    assert sl.available is True
    assert len(sl.velocity_rows) == 2
    assert len(sl.severe_slug_pairs) == 1
    assert sl.wax_available is False
    assert "getWaxCharacterisation()" in sl.wax_unavailable_reason

    fig_corr = build_corrosion_profile_figure(corr, UnitPreferences(), get_theme_palette(False))
    assert isinstance(fig_corr, go.Figure) and len(fig_corr.data) == 3


def test_a1_partitioning_basis_invariance_and_methanol_tp_trends() -> None:
    """A1: Mol% vs Mass% invariance AND methanol gas loss rising with T and falling with P."""
    # 90 mol% CH4 (1443.84 g) + 10 mol% H2O (180.15 g) = 88.907 wt% CH4 + 11.093 wt% H2O
    p_mol = ProjectConfig(
        project_name="A1 Mol Basis",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=90.0), ComponentSpec(name="water", amount=10.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=4_000_000.0,
            inlet_temperature_k=277.15,
            flow_value=6.0,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            u_value_w_m2k=4.0,
            ambient_temperature_k=275.15,
        ),
        sections=[PipeSectionConfig(name="Line", length_m=300.0, diameter_m=0.18, n_increments=8)],
        hydrate_design_margin_k=3.0,
        inhibitor_type="methanol",
    )
    p_mass = p_mol.model_copy(deep=True)
    p_mass.fluid.basis = "mass%"
    m_c1 = 90.0 * 16.0425
    m_w = 10.0 * 18.01528
    p_mass.fluid.components = [
        ComponentSpec(name="methane", amount=100.0 * m_c1 / (m_c1 + m_w)),
        ComponentSpec(name="water", amount=100.0 * m_w / (m_c1 + m_w)),
    ]

    r_mol = run_pipeline_simulation(p_mol)
    r_mass = run_pipeline_simulation(p_mass)
    assert r_mol.success and r_mass.success

    h_mol = compute_hydrate_analysis(p_mol, r_mol)
    h_mass = compute_hydrate_analysis(p_mass, r_mass)
    assert h_mol.dosing is not None and h_mass.dosing is not None
    assert math.isclose(h_mol.dosing.aqueous_wt_pct_neqsim or 0.0, h_mass.dosing.aqueous_wt_pct_neqsim or 0.0, rel_tol=0.02)
    assert math.isclose(h_mol.dosing.gas_loss_pct, h_mass.dosing.gas_loss_pct, rel_tol=0.03)
    assert math.isclose(h_mol.dosing.neat_inhibitor_kg_h, h_mass.dosing.neat_inhibitor_kg_h, rel_tol=0.03)

    # Verify methanol gas loss rises with T (hot inlet vs cold outlet) and falls with P
    p_cool_line = p_mol.model_copy(deep=True)
    p_cool_line.conditions.inlet_temperature_k = 315.15
    p_cool_line.conditions.ambient_temperature_k = 274.15
    p_cool_line.conditions.u_value_w_m2k = 30.0
    p_cool_line.sections = [PipeSectionConfig(name="Line", length_m=2500.0, diameter_m=0.18, n_increments=12)]
    r_hot = run_pipeline_simulation(p_cool_line)
    h_hot = compute_hydrate_analysis(p_cool_line, r_hot)
    assert h_hot.dosing is not None and (h_hot.dosing.aqueous_wt_pct_neqsim or 0.0) > 0.0
    assert h_hot.dosing.gas_loss_pct_inlet > h_hot.dosing.gas_loss_pct_worst

    # Higher pressure reduces methanol vapour loss fraction at same cold T
    p_high_p = p_mol.model_copy(deep=True)
    p_high_p.conditions.inlet_pressure_pa = 8_000_000.0
    r_hp = run_pipeline_simulation(p_high_p)
    h_hp = compute_hydrate_analysis(p_high_p, r_hp)
    assert h_hp.dosing is not None
    assert h_hp.dosing.gas_loss_pct_worst < h_mol.dosing.gas_loss_pct_worst

    # MEG gas-phase partitioning loss is far lower than methanol at identical conditions
    p_meg = p_mol.model_copy(deep=True)
    p_meg.inhibitor_type = "MEG"
    h_meg = compute_hydrate_analysis(p_meg, r_mol)
    assert h_meg.dosing is not None
    assert h_meg.dosing.gas_loss_pct_worst < 0.2 * h_mol.dosing.gas_loss_pct_worst


def test_a2_dehydrated_gas_no_free_water_vs_free_water() -> None:
    """A2: Dehydrated gas (30 mg/Sm3) above water dew point gives 'no free water'; free water triggers risk."""
    dry_sales = ProjectConfig(
        project_name="Dehydrated Sales Gas",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=95.0), ComponentSpec(name="ethane", amount=5.0)],
            water_spec_mode="mg_per_sm3",
            water_spec_value=30.0,  # ~40 ppmv -> dew point ~ -12 C at 50 bar
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=290.15,  # 17 C -> well above water dew point (~ -12 C), close to T_hyd (~15 C)
            flow_value=10.0,
            flow_unit="kg/s",
            ambient_temperature_k=285.15,
            u_value_w_m2k=5.0,
            thermal_mode="SPECIFIED_U",
        ),
        sections=[PipeSectionConfig(name="Line", length_m=500.0, diameter_m=0.25, n_increments=8)],
    )
    r_dry = run_pipeline_simulation(dry_sales)
    assert r_dry.success
    h_dry = compute_hydrate_analysis(dry_sales, r_dry)
    assert h_dry.available is True
    assert h_dry.hydrates_possible is False
    assert "no free water" in h_dry.hydrates_status_message.lower()
    assert h_dry.min_wdp_margin_k is not None and h_dry.min_wdp_margin_k > 10.0
    assert h_dry.dosing is None

    # Same cold gas WITH free water triggers active hydrate risk
    wet_same = dry_sales.model_copy(deep=True)
    wet_same.fluid.water_spec_mode = "components"
    wet_same.fluid.water_spec_value = 0.0
    wet_same.fluid.components.append(ComponentSpec(name="water", amount=5.0))
    wet_same.conditions.inlet_temperature_k = 280.15
    r_wet = run_pipeline_simulation(wet_same)
    h_wet = compute_hydrate_analysis(wet_same, r_wet)
    assert h_wet.hydrates_possible is True
    assert h_wet.dosing is not None and h_wet.dosing.aqueous_wt_pct_neqsim > 0.0


def test_a3_hydrate_envelope_across_operating_cases() -> None:
    """A3: Hydrate envelope selects governing cold/wet operating case rather than base run."""
    from core.cases import run_operating_cases

    proj = ProjectConfig(
        project_name="Case Envelope Hydrate",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=92.0), ComponentSpec(name="ethane", amount=8.0)],
            water_spec_mode="bbl_per_mmscf",
            water_spec_value=10.0,
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=310.15,  # Base warm -> zero subcooling
            flow_value=10.0,
            flow_unit="kg/s",
            ambient_temperature_k=276.15,
            u_value_w_m2k=15.0,
            thermal_mode="SPECIFIED_U",
        ),
        sections=[PipeSectionConfig(name="Line", length_m=1500.0, diameter_m=0.20, n_increments=10)],
        operating_cases=[
            OperatingCaseSpec(
                name="Normal Warm", flow_value=10.0, flow_unit="kg/s",
                inlet_pressure_pa=6_000_000.0, inlet_temperature_k=315.15,
                water_spec_mode="bbl_per_mmscf", water_cut_or_amount=10.0,
            ),
            OperatingCaseSpec(
                name="Winter Turndown Wet", flow_value=4.0, flow_unit="kg/s",
                inlet_pressure_pa=6_000_000.0, inlet_temperature_k=282.15,
                water_spec_mode="bbl_per_mmscf", water_cut_or_amount=60.0,
            ),
        ],
    )
    cases_env = run_operating_cases(proj, max_workers=2)
    h_env = compute_hydrate_envelope(proj, cases_env)
    assert h_env.governing_case_name == "Winter Turndown Wet"
    assert h_env.governing_analysis is not None
    assert len(h_env.case_rows) == 2
    assert h_env.case_rows[1].lean_inhibitor_kg_h > h_env.case_rows[0].lean_inhibitor_kg_h


def test_a4_cooldown_multisection_settle_pressure_and_insulation() -> None:
    """A4: Multi-section cooldown, settle-out pressure shift on T_hyd, and thicker insulation = longer time."""
    proj = ProjectConfig(
        project_name="Cooldown A4",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=90.0), ComponentSpec(name="water", amount=10.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=8_000_000.0,
            inlet_temperature_k=313.15,
            flow_value=10.0,
            flow_unit="kg/s",
            ambient_temperature_k=275.15,
            u_value_w_m2k=10.0,
            thermal_mode="SPECIFIED_U",
        ),
        sections=[
            PipeSectionConfig(name="Bare Riser", length_m=100.0, od_m=0.21908, wall_thickness_m=0.010, n_increments=6),
            PipeSectionConfig(name="Cool Tail", length_m=500.0, od_m=0.21908, wall_thickness_m=0.010, n_increments=6, ambient_temperature_override_k=273.15),
        ],
        insulation=InsulationConfig(
            use_multilayer_u=True,
            environment="subsea",
            layers=[
                ThermalLayerSpec(name="Concrete", thickness_m=0.025, conductivity_w_mk=1.5, density_kg_m3=2400.0, cp_j_kgk=880.0),
                ThermalLayerSpec(name="PU Foam", thickness_m=0.020, conductivity_w_mk=0.035, density_kg_m3=60.0, cp_j_kgk=1400.0),
            ],
        ),
    )
    cd_thin_low_p = compute_all_sections_cooldown(proj, shutin_settle_pressure_pa=3_000_000.0)
    cd_thin_high_p = compute_all_sections_cooldown(proj, shutin_settle_pressure_pa=9_000_000.0)
    assert len(cd_thin_low_p.sections) == 2
    assert cd_thin_high_p.t_hyd_at_settle_k is not None and cd_thin_low_p.t_hyd_at_settle_k is not None
    # Higher settle-out pressure raises hydrate temperature T_hyd -> shorter no-touch time
    assert cd_thin_high_p.t_hyd_at_settle_k > cd_thin_low_p.t_hyd_at_settle_k
    assert (cd_thin_high_p.shortest_no_touch_hours or 0.0) < (cd_thin_low_p.shortest_no_touch_hours or 1e9)

    # Increasing PU foam thickness slows cooling (higher tau & longer no-touch time)
    proj_thick = proj.model_copy(deep=True)
    proj_thick.insulation.layers[1].thickness_m = 0.060
    cd_thick = compute_all_sections_cooldown(proj_thick, shutin_settle_pressure_pa=9_000_000.0)
    assert cd_thick.sections[0].tau_hours > cd_thin_high_p.sections[0].tau_hours
    assert (cd_thick.shortest_no_touch_hours or 0.0) > (cd_thin_high_p.shortest_no_touch_hours or 0.0)


def test_a5_slugging_worked_examples_and_boe_water_density() -> None:
    """A5: Worked examples for Gregory-Scott (1969) SI & Brill et al. (1981) ft->m + Boe rho_aq."""
    # Hand-calc Gregory & Scott (1969) / Zabaras (2000 SPEJ) SI form:
    # v_sl = 0.5 m/s, v_m = 4.0 m/s, D = 0.15 m, g = 9.80665 m/s^2, 19.75 in m^2/s^2
    # term = (0.5 / (9.80665 * 0.15)) * (19.75 / 4.0 + 4.0) = 0.339905 * 8.9375 = 3.03790
    # f_s = 0.0226 * (3.03790 ** 1.2) = 0.0226 * 3.793927 = 0.085743 Hz
    f_calc = compute_gregory_scott_frequency_hz(0.5, 4.0, 0.15)
    expected_f = 0.0226 * (((0.5 / (9.80665 * 0.15)) * (19.75 / 4.0 + 4.0)) ** 1.2)
    assert math.isclose(f_calc, expected_f, rel_tol=1e-6)
    assert 0.08 < f_calc < 0.09

    # Hand-calc Brill et al. (1981): D = 6 in = 0.1524 m, V_m = 6.0 m/s = 19.68504 ft/s
    # ln(d_in) = ln(6.0) = 1.791759 -> sqrt = 1.338566
    # ln(L_ft) = -2.663 + 5.441*1.338566 + 0.059*ln(19.68504) = -2.663 + 7.283138 + 0.175803 = 4.795941
    # L_ft = exp(4.795941) = 121.018 ft -> L_m = 121.018 * 0.3048 = 36.886 m
    l_m = compute_brill_1981_slug_length_m(6.0, 0.1524)
    expected_l_m = math.exp(-2.663 + 5.441 * math.sqrt(math.log(6.0)) + 0.059 * math.log(6.0 / 0.3048)) * 0.3048
    assert math.isclose(l_m, expected_l_m, rel_tol=1e-6)
    assert 35.0 < l_m < 40.0

    # Gas + pure aqueous water downhill->riser must use aqueous density (~990 kg/m3), not mixture density (~35 kg/m3)
    proj = ProjectConfig(
        project_name="A5 Water-Gas Boe",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=85.0), ComponentSpec(name="water", amount=15.0)],
        ),
        conditions=OperatingConditions(inlet_pressure_pa=3_000_000.0, inlet_temperature_k=303.15, flow_value=3.0, flow_unit="kg/s"),
        sections=[
            PipeSectionConfig(name="Valley", section_type="Inclined", length_m=250.0, angle_deg=-5.0, elevation_m=-21.79, od_m=0.16828, wall_thickness_m=0.00711, n_increments=8),
            PipeSectionConfig(name="Riser", section_type="Vertical up", length_m=30.0, angle_deg=90.0, elevation_m=30.0, od_m=0.16828, wall_thickness_m=0.00711, n_increments=8),
        ],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    sl = compute_slugging_and_velocity(proj, sim)
    assert len(sl.severe_slug_pairs) == 1
    assert sl.severe_slug_pairs[0].liquid_density_used_kg_m3 > 900.0  # true aqueous density, not gas-liquid rho_mix


def test_a6_corrosion_1995_velocity_sensitivity_and_dry_node_gating() -> None:
    """A6: de Waard-Lotz-Dugstad (1995) responds to velocity & pH, and dry nodes yield zero corrosion."""
    v_low, vr_low, vm_low = de_waard_dugstad_1995_mm_yr(313.15, 1.0, 0.5, 0.2)
    v_high, vr_high, vm_high = de_waard_dugstad_1995_mm_yr(313.15, 1.0, 8.0, 0.2)
    assert math.isclose(vr_low, vr_high, rel_tol=1e-6)
    assert vm_high > vm_low * 5.0
    assert v_high > v_low

    # Elevated pH suppresses reaction term
    v_buffered, _, _ = de_waard_dugstad_1995_mm_yr(313.15, 1.0, 4.0, 0.2, ph_actual=5.5, ph_co2=3.7)
    v_unbuffered, _, _ = de_waard_dugstad_1995_mm_yr(313.15, 1.0, 4.0, 0.2, ph_actual=3.7, ph_co2=3.7)
    assert v_buffered < v_unbuffered

    # Gas entering hot above water dew point and cooling below water dew point -> upstream CR = 0, downstream > 0
    proj = ProjectConfig(
        project_name="A6 Condensing Water Line",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=97.5), ComponentSpec(name="CO2", amount=2.5)],
            water_spec_mode="mg_per_sm3",
            water_spec_value=350.0,  # unsaturated at 60 C @ 60 bar, condenses when cooled to 5 C
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=333.15,  # 60 C -> dry at inlet
            flow_value=8.0,
            flow_unit="kg/s",
            ambient_temperature_k=276.15,  # 3 C cold ambient
            u_value_w_m2k=60.0,
            thermal_mode="SPECIFIED_U",
        ),
        sections=[PipeSectionConfig(name="Long Cool Line", length_m=4000.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=20)],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    corr = compute_corrosion_profile(proj, sim)
    assert corr.available
    assert corr.nodes[0].free_water_present is False
    assert corr.nodes[0].cr_uninhibited_mm_yr == 0.0
    assert 0.0 < corr.wetted_length_pct < 100.0
    assert corr.max_cr_uninhibited_mm_yr > 0.0


def test_a9_hydrates_psflash_blowdown_and_hammerschmidt_warnings() -> None:
    """A9: PSflash isentropic blowdown is colder than PHflash, and Nielsen-Bucklin excludes MEG."""
    assert compute_nielsen_bucklin_wt_pct("MEG", 10.0) is None
    assert (compute_nielsen_bucklin_wt_pct("methanol", 10.0) or 0.0) > 10.0

    # Deep subcooling case pushes Hammerschmidt above 25 wt% methanol limit and runs both PH & PS blowdown
    proj = ProjectConfig(
        project_name="A9 Hydrate Checks",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=90.0),
                ComponentSpec(name="ethane", amount=5.0),
                ComponentSpec(name="water", amount=5.0),
            ],
        ),
        conditions=OperatingConditions(inlet_pressure_pa=10_000_000.0, inlet_temperature_k=273.15, flow_value=6.0, flow_unit="kg/s"),
        sections=[PipeSectionConfig(name="Line", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=10)],
        hydrate_design_margin_k=5.0,
        inhibitor_type="methanol",
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    hyd = compute_hydrate_analysis(proj, sim, blowdown_p_pa=2_000_000.0)
    assert hyd.available and hyd.hydrates_possible
    assert hyd.dosing is not None
    assert hyd.dosing.validity_warning is not None
    assert hyd.blowdown is not None
    assert hyd.blowdown.isentropic_temperature_k is not None
    assert hyd.blowdown.isentropic_temperature_k < hyd.blowdown.blowdown_temperature_k

