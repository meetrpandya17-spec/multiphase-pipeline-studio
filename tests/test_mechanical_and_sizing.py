"""Phase 2 tests: ASME mechanical wall design, multilayer U, coupled sizing, operating cases, and charts."""

from __future__ import annotations

import math

import plotly.graph_objects as go
import pytest

from core.checks import has_blocking_errors, validate_project

from app.theme import get_theme_palette
from app.charts import (
    build_mechanical_design_figure,
    build_operating_cases_overlay_figure,
    build_sizing_candidates_figure,
    build_sizing_heatmap_figure,
    build_thermal_resistance_figure,
)
from core.cases import run_operating_cases
from core.mechanical import calculate_mechanical_design, select_standard_wall_for_od
from core.pipeline import run_pipeline_simulation
from core.results import (
    DesignBasisConfig,
    InsulationConfig,
    OperatingCaseSpec,
    PipeSectionConfig,
    ThermalLayerSpec,
)
from core.sizing import SizingConstraintSpec, run_coupled_sizing_study, run_diameter_flow_heatmap
from core.thermal import compute_multilayer_u
from core.units import UnitPreferences
from tests.fixtures import make_test_projects


def test_b318_wall_thickness_and_maop_hand_calc() -> None:
    """Verify ASME B31.8 wall calculation, temperature derating, and Barlow stress against hand calculation."""
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    # 12" pipe (OD = 323.85 mm, WT = 12.7 mm), P_des = 100 bar = 10 MPa, T_des = 60 C (T=1.0), X52 (358.5 MPa)
    proj.sections = [PipeSectionConfig(name="Line 1", section_type="Horizontal", length_m=1000.0, od_m=0.32385, wall_thickness_m=0.0127)]
    proj.design_basis = DesignBasisConfig(
        design_code="ASME B31.8",
        location_class="Class 1 Div 2",
        material_grade="API 5L X52",
        design_pressure_pa=10_000_000.0,
        design_temperature_k=333.15,  # 60 C -> T = 1.0
        corrosion_allowance_m=0.003,
        mill_tolerance_frac=0.125,
        weld_joint_factor=1.0,
    )
    mech = calculate_mechanical_design(proj)
    # t_press = 10 * 0.32385 / (2 * 358.5 * 0.72 * 1.0 * 1.0) = 3.2385 / 516.24 = 0.0062732 m
    expected_t_press = (10.0 * 0.32385) / (2.0 * 358.5 * 0.72 * 1.0 * 1.0)
    expected_t_nom = (expected_t_press + 0.003) / (1.0 - 0.125)
    assert math.isclose(mech.pressure_wall_m, expected_t_press, rel_tol=1e-4)
    assert math.isclose(mech.nominal_required_wall_m, expected_t_nom, rel_tol=1e-4)
    assert mech.passes_wall_check is True
    assert mech.maop_pa > 10_000_000.0
    assert mech.hydrotest_pressure_pa == 12_500_000.0
    assert mech.total_steel_mass_kg > 50_000.0

    # Check high-temperature derating at 200 C (T < 1.0)
    proj.design_basis.design_temperature_k = 473.15
    mech_hot = calculate_mechanical_design(proj)
    assert mech_hot.temp_derating_t < 1.0
    assert mech_hot.pressure_wall_m > mech.pressure_wall_m


def test_b313_and_b314_and_standard_wall_picker() -> None:
    """Verify B31.3/B31.4 equations and catalog standard wall selector."""
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    proj.sections = [PipeSectionConfig(name="Line 1", section_type="Horizontal", length_m=500.0, od_m=0.27305, wall_thickness_m=0.00927)]
    proj.design_basis = DesignBasisConfig(
        design_code="ASME B31.3",
        material_grade="ASTM A106 Grade B",
        design_pressure_pa=8_000_000.0,
        design_temperature_k=323.15,
        corrosion_allowance_m=0.002,
        mill_tolerance_frac=0.125,
        weld_joint_factor=1.0,
    )
    m3 = calculate_mechanical_design(proj)
    # S = 137.9 MPa, Y = 0.4, P = 8 MPa
    t_b313 = (8.0 * 0.27305) / (2.0 * (137.9 * 1.0 + 8.0 * 0.4))
    assert math.isclose(m3.pressure_wall_m, t_b313, rel_tol=1e-3)

    proj.design_basis.design_code = "ASME B31.4"
    proj.design_basis.material_grade = "API 5L X60"
    m4 = calculate_mechanical_design(proj)
    t_b314 = (8.0 * 0.27305) / (2.0 * 0.72 * 413.7)
    assert math.isclose(m4.pressure_wall_m, t_b314, rel_tol=1e-3)

    picked = select_standard_wall_for_od(0.27305, 0.0095, schedule_standard="ASME")
    assert picked is not None
    assert picked.wall_m >= 0.0095


def test_multilayer_thermal_u_and_pipeline_wiring() -> None:
    """Verify subsea & buried cylindrical U calculation and SPECIFIED_U pipeline wiring."""
    sec = PipeSectionConfig(name="Insulated", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818)
    insul_subsea = InsulationConfig(
        use_multilayer_u=True,
        environment="subsea",
        internal_h_w_m2k=1500.0,
        external_h_w_m2k=500.0,
        layers=[
            ThermalLayerSpec(name="FBE", thickness_m=0.0005, conductivity_w_mk=0.30),
            ThermalLayerSpec(name="PP Foam", thickness_m=0.040, conductivity_w_mk=0.040),
        ],
    )
    th_sub = compute_multilayer_u(insul_subsea, sec, steel_conductivity_w_mk=45.0)
    assert 0.5 < th_sub.u_for_neqsim_w_m2k < 5.0
    assert math.isclose(sum(r.share_pct for r in th_sub.resistances), 100.0, abs_tol=1e-4)
    # Foam layer should dominate thermal resistance
    foam_item = [r for r in th_sub.resistances if r.layer == "PP Foam"][0]
    assert foam_item.share_pct > 90.0

    # Buried shape factor analytical check
    insul_buried = InsulationConfig(
        use_multilayer_u=True,
        environment="buried",
        burial_depth_m=1.2,
        soil_conductivity_w_mk=1.0,
        internal_h_w_m2k=2000.0,
        layers=[],
    )
    th_bur = compute_multilayer_u(insul_buried, sec, steel_conductivity_w_mk=45.0)
    r_soil_item = [r for r in th_bur.resistances if r.layer == "Surrounding soil"][0]
    expected_r_soil = math.acosh(2.0 * 1.2 / 0.21908) / (2.0 * math.pi * 1.0)
    assert math.isclose(r_soil_item.r_per_m_km_w, expected_r_soil, rel_tol=1e-5)

    # Wire into run_pipeline_simulation and verify lower heat loss than bare high-U pipe
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    proj.conditions.thermal_mode = "SPECIFIED_U"
    proj.conditions.u_value_w_m2k = 25.0
    proj.conditions.ambient_temperature_k = 278.15
    proj.insulation = insul_subsea.model_copy(deep=True)
    res_insulated = run_pipeline_simulation(proj)
    assert res_insulated.success
    proj.insulation.use_multilayer_u = False
    res_bare = run_pipeline_simulation(proj)
    assert res_bare.success
    # Insulated pipeline stays significantly warmer than bare U=25 W/(m2*K)
    assert res_insulated.outlet_temperature_k > res_bare.outlet_temperature_k + 0.5


def test_coupled_sizing_heatmap_and_operating_cases() -> None:
    """Verify coupled sizing study, 2D heatmap, operating cases envelope, and Phase 2 charts."""
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    proj.sections = [PipeSectionConfig(name="Flowline", length_m=1000.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=10)]

    study = run_coupled_sizing_study(
        proj,
        SizingConstraintSpec(
            max_dp_pa=1_000_000.0,
            max_erosional_ratio=1.0,
            max_velocity_m_s=25.0,
            selection_criterion="smallest_id",
        ),
        max_workers=2,
        full_sweep=True,
    )
    assert len(study.candidates) >= 10
    assert study.recommended_label is not None
    assert any(c.recommended for c in study.candidates)

    hm = run_diameter_flow_heatmap(proj, flow_factors=(0.75, 1.0, 1.25), n_sizes=4, max_workers=2)
    assert len(hm.nps_labels) == 4
    assert len(hm.dp_pa_grid) == 4 and len(hm.dp_pa_grid[0]) == 3

    cases = [
        OperatingCaseSpec(name="Turndown", flow_value=proj.conditions.flow_value * 0.5, flow_unit=proj.conditions.flow_unit, inlet_pressure_pa=proj.conditions.inlet_pressure_pa, inlet_temperature_k=298.15),
        OperatingCaseSpec(name="Normal", flow_value=proj.conditions.flow_value, flow_unit=proj.conditions.flow_unit, inlet_pressure_pa=proj.conditions.inlet_pressure_pa, inlet_temperature_k=313.15),
    ]
    env = run_operating_cases(proj, cases=cases, max_workers=2)
    assert len(env.rows) == 2
    assert all(r.success for r in env.rows)
    assert env.worst_min_temp_case == "Turndown"
    assert env.rows[1].dp_pa > env.rows[0].dp_pa

    units = UnitPreferences()
    pal = get_theme_palette(False)
    mech = calculate_mechanical_design(proj, env.rows[1].result)
    th = compute_multilayer_u(proj.insulation, proj.sections[0])
    for fig in (
        build_mechanical_design_figure(mech, units, pal),
        build_thermal_resistance_figure(th, pal),
        build_sizing_candidates_figure(study, units, pal),
        build_sizing_heatmap_figure(hm, units, pal, metric="dp"),
        build_operating_cases_overlay_figure(env, units, pal),
    ):
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


def test_a8_multisection_overrides_and_validation_error() -> None:
    """A8: Multi-section mechanical checks with per-section overrides + B31.3 elevated-T hydrotest + strict loc class."""
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    proj.sections = [
        PipeSectionConfig(name="Subsea Trunk", length_m=1000.0, od_m=0.32385, wall_thickness_m=0.0127),
        PipeSectionConfig(
            name="Onshore High-P Spur",
            length_m=300.0,
            od_m=0.21908,
            wall_thickness_m=0.0127,
            design_pressure_override_pa=14_000_000.0,
            location_class_override="Class 3",
            corrosion_allowance_override_m=0.005,
        ),
    ]
    proj.design_basis = DesignBasisConfig(
        design_code="ASME B31.8",
        location_class="Class 1 Div 2",
        material_grade="API 5L X52",
        design_pressure_pa=10_000_000.0,
        design_temperature_k=333.15,
        corrosion_allowance_m=0.003,
        mill_tolerance_frac=0.125,
        weld_joint_factor=1.0,
    )
    mech = calculate_mechanical_design(proj)
    assert len(mech.sections) == 2
    assert mech.sections[0].design_factor_f == 0.72
    assert mech.sections[1].design_factor_f == 0.50
    # Hand calc Class 3 spur: P=14 MPa, OD=0.21908, SMYS=358.5, F=0.5, CA=0.005, mill=0.125
    # t_press = 14*0.21908 / (2*358.5*0.5) = 0.0085554 m; t_nom = (0.0085554 + 0.005)/0.875 = 0.015492 m
    assert math.isclose(mech.sections[1].nominal_required_wall_m, ((14.0 * 0.21908) / (2.0 * 358.5 * 0.5) + 0.005) / 0.875, rel_tol=1e-4)
    assert mech.sections[1].passes_wall_check is False  # 12.7 mm < 15.49 mm

    # ASME B31.3 elevated temperature with explicit ASME B31.3 Table A-1 S(T) gives hydrotest = 1.5 * S_amb / S_design
    proj.design_basis.design_code = "ASME B31.3"
    proj.design_basis.material_grade = "ASTM A106 Grade B"
    proj.design_basis.design_temperature_k = 523.15
    proj.design_basis.custom_allowable_stress_mpa = 115.0
    mech_b313_hot = calculate_mechanical_design(proj)
    assert mech_b313_hot.sections[0].hydrotest_factor > 1.50
    proj.design_basis.custom_allowable_stress_mpa = None

    # Strict validation for invalid B31.8 location class (both validate_project and calculate_mechanical_design)
    proj.design_basis.design_code = "ASME B31.8"
    proj.design_basis.location_class = "InvalidClass"
    issues = validate_project(proj)
    assert has_blocking_errors(issues)
    with pytest.raises(ValueError, match="Unknown ASME B31.8 location class"):
        calculate_mechanical_design(proj)


def test_a7_single_phase_methane_line_pack_vs_pvznrt() -> None:
    """A7: Mass-integrated gas line pack & Sm3 (15 C, 1.01325 bar) match PV=ZnRT hand calculation."""
    from core.fluids import get_jneqsim
    from core.results import ComponentSpec, FluidConfig, OperatingConditions, ProjectConfig

    proj = ProjectConfig(
        project_name="Pure CH4 Line Pack",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(inlet_pressure_pa=7_000_000.0, inlet_temperature_k=300.0, flow_value=5.0, flow_unit="kg/s", thermal_mode="ISOTHERMAL"),
        sections=[PipeSectionConfig(name="Gas Pipe", length_m=2000.0, od_m=0.27305, wall_thickness_m=0.00927, n_increments=20)],
    )
    res = run_pipeline_simulation(proj)
    assert res.success
    mech = calculate_mechanical_design(proj, res, compute_line_pack=True)

    # Hand calc via average P, T, ID and Z_ch4 from NeqSim PR flash
    get_jneqsim()
    from neqsim.thermo import TPflash, fluid

    f_std = fluid("pr")
    f_std.addComponent("methane", 1.0)
    f_std.setTemperature(288.15, "K")
    f_std.setPressure(1.01325, "bara")
    TPflash(f_std)
    f_std.initProperties()
    rho_std_ch4 = float(f_std.getPhase("gas").getDensity("kg/m3"))
    assert abs(mech.gas_line_pack_sm3 - mech.gas_line_pack_mass_kg / rho_std_ch4) / max(1.0, mech.gas_line_pack_sm3) < 0.01
    assert mech.gas_line_pack_mass_kg > 1000.0

    # Compare mass against trapezoidal PV = ZnRT check across simulation nodes
    r_gas = 8.314462618
    mw_ch4 = 0.0160425
    area = 0.25 * math.pi * (proj.sections[0].diameter_m ** 2)
    z_avg = 0.87  # CH4 PR at ~69 bar, 300 K
    mass_approx = sum(
        0.5 * (res.nodes[i].pressure_pa + res.nodes[i + 1].pressure_pa)
        * (res.nodes[i + 1].distance_m - res.nodes[i].distance_m)
        * area
        * mw_ch4
        / (z_avg * r_gas * 300.0)
        for i in range(len(res.nodes) - 1)
    )
    assert abs(mech.gas_line_pack_mass_kg - mass_approx) / mech.gas_line_pack_mass_kg < 0.05


def test_a9_single_section_coupled_sizing() -> None:
    """A9: Sizing target_section_index modifies only the selected section while leaving others fixed."""
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    proj.sections = [
        PipeSectionConfig(name="Upstream Trunk", length_m=1500.0, od_m=0.27305, wall_thickness_m=0.00927, n_increments=8),
        PipeSectionConfig(name="Target Riser", section_type="Vertical up", length_m=50.0, angle_deg=90.0, elevation_m=50.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=5),
    ]
    study = run_coupled_sizing_study(
        proj,
        SizingConstraintSpec(max_dp_pa=1_500_000.0, max_erosional_ratio=1.0, max_velocity_m_s=25.0),
        max_workers=2,
        target_section_index=1,
        full_sweep=True,
    )
    assert study.target_section_index == 1
    assert "Target Riser" in study.target_section_label
    assert len(study.candidates) >= 10
    assert proj.sections[0].od_m == 0.27305  # original project not mutated


def test_c_bisection_sizing_and_sample_accuracy() -> None:
    """Part C: OD bisection matches full sweep recommendation in fewer runs + sample accuracy <= 0.1%."""
    import pathlib
    from core.results import load_project_json

    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
    proj.sections = [PipeSectionConfig(name="Flowline", length_m=1000.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=8)]
    spec = SizingConstraintSpec(max_dp_pa=1_000_000.0, max_erosional_ratio=1.0, max_velocity_m_s=25.0)
    fast = run_coupled_sizing_study(proj, spec, max_workers=2, full_sweep=False)
    full = run_coupled_sizing_study(proj, spec, max_workers=2, full_sweep=True)
    assert fast.evaluated_count < fast.total_catalog_count
    assert fast.recommended_label == full.recommended_label

    # Accuracy preservation vs pre-Part-C sample wet gas baseline (3.153277 bar, 0.221179 HL)
    sample_path = pathlib.Path(__file__).resolve().parents[1] / "projects" / "sample_wet_gas_flowline.json"
    sample = load_project_json(sample_path.read_text(encoding="utf-8"))
    res = run_pipeline_simulation(sample)
    assert res.success
    assert abs((res.total_dp_pa / 1e5) - 3.153277) / 3.153277 <= 0.001
    assert abs(res.max_holdup - 0.221179) / 0.221179 <= 0.001


def test_d_thermal_single_phase_liquid_analytic_inside_u() -> None:
    """Part D: Long single-phase liquid pipe matches analytical inside-area exponential decay T(L)."""
    from core.results import ComponentSpec, FluidConfig, OperatingConditions, ProjectConfig

    t_in_k = 343.15   # 70 C
    t_amb_k = 283.15  # 10 C
    d_m = 0.200
    l_m = 2000.0
    u_w_m2k = 20.0
    m_dot_kg_s = 15.0

    proj = ProjectConfig(
        project_name="Thermal Liquid Analytic U Check",
        fluid=FluidConfig(eos="CPA", basis="mol%", components=[ComponentSpec(name="water", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=3_000_000.0,
            inlet_temperature_k=t_in_k,
            flow_value=m_dot_kg_s,
            flow_unit="kg/s",
            ambient_temperature_k=t_amb_k,
            u_value_w_m2k=u_w_m2k,
            thermal_mode="SPECIFIED_U",
        ),
        sections=[PipeSectionConfig(name="Water Pipe", length_m=l_m, diameter_m=d_m, wall_thickness_m=0.010, n_increments=30)],
    )
    res = run_pipeline_simulation(proj)
    assert res.success

    # Analytic: T_out = T_amb + (T_in - T_amb) * exp(-U * pi * D_in * L / (m_dot * cp_water))
    cp_water = 4185.0  # J/(kg*K) ~ 4.185 kJ/(kg*K) around 40-70 C
    ntu = (u_w_m2k * math.pi * d_m * l_m) / (m_dot_kg_s * cp_water)
    t_out_analytic = t_amb_k + (t_in_k - t_amb_k) * math.exp(-ntu)
    assert abs(res.outlet_temperature_k - t_out_analytic) <= 1.5  # within ~1.5 K over 60 K cooling drop (< 2.5%)
