"""Error-path, cancellation, validation, and boundary behavior tests for core modules."""

from __future__ import annotations

import pytest

from core.cases import build_project_for_case, run_operating_cases
from core.checks import has_blocking_errors, validate_project
from core.concurrency import run_parallel_jvm_tasks
from core.crosscheck import (
    compute_fitting_k,
    run_hydraulic_crosschecks,
    solve_single_point_calibration,
)
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    DesignBasisConfig,
    FluidConfig,
    InlineFittingSpec,
    OperatingCaseSpec,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
    SimulationResult,
)
from core.scenarios import SavedScenario, build_scenario_deltas, summarize_input_diff
from core.uncertainty import UncertaintySpec, run_monte_carlo_uncertainty
from core.units import UnitPreferences


def _base_gas_project() -> ProjectConfig:
    return ProjectConfig(
        project_name="Error Path Gas Line",
        fluid=FluidConfig(
            eos="PR",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=95.0), ComponentSpec(name="ethane", amount=5.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=320.0,
            flow_value=5.0,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            ambient_temperature_k=285.0,
            u_value_w_m2k=15.0,
        ),
        sections=[
            PipeSectionConfig(
                name="Sec-1",
                length_m=1000.0,
                od_m=0.21908,
                wall_thickness_m=0.00818,
                roughness_m=4.5e-5,
                n_increments=8,
            )
        ],
    )


def test_concurrency_empty_cancel_and_exception_propagation() -> None:
    """run_parallel_jvm_tasks handles empty input, sequential/parallel cancel, and worker exceptions."""
    res_empty, can_empty = run_parallel_jvm_tasks([], lambda x: x)
    assert res_empty == []
    assert can_empty is False

    seen_progress: list[tuple[int, int]] = []
    calls = {"n": 0}

    def _cancel_after_one() -> bool:
        return calls["n"] >= 1

    def _work(x: int) -> int:
        calls["n"] += 1
        return x * 2

    res_seq, can_seq = run_parallel_jvm_tasks(
        [1, 2, 3],
        _work,
        max_workers=1,
        progress_cb=lambda d, t: seen_progress.append((d, t)),
        cancel_check=_cancel_after_one,
    )
    assert can_seq is True
    assert res_seq == [2, None, None]
    assert seen_progress == [(1, 3)]

    def _bad_worker(x: int) -> int:
        if x == 2:
            raise ValueError("worker exploded on 2")
        return x

    with pytest.raises(ValueError, match="worker exploded on 2"):
        run_parallel_jvm_tasks([1, 2], _bad_worker, max_workers=2)


def test_checks_flags_all_invalid_conditions_and_pipe_branches() -> None:
    """validate_project flags invalid P, T, flow, U, C-factor, B31.8/B31.3, GERG polar, and pipe fields."""
    bad = ProjectConfig(
        project_name="Invalid Project",
        fluid=FluidConfig(
            eos="GERG-2008",
            basis="flow",
            components=[ComponentSpec(name="methane", amount=90.0), ComponentSpec(name="methanol", amount=10.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=-1.0,
            inlet_temperature_k=0.0,
            flow_value=0.0,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            u_value_w_m2k=-2.0,
            erosional_c_factor=0.0,
        ),
        design_basis=DesignBasisConfig(
            design_code="ASME B31.8",
            location_class="Class 99 (Invalid)",  # type: ignore[arg-type]
        ),
        sections=[],
    )
    issues = validate_project(bad)
    assert has_blocking_errors(issues)
    msgs = "\n".join(i.message for i in issues)
    assert "Inlet pressure" in msgs
    assert "Inlet temperature" in msgs
    assert "Total flow rate" in msgs
    assert "U cannot be negative" in msgs
    assert "erosional C-factor" in msgs
    assert "Invalid ASME B31.8 location class" in msgs
    assert "GERG-2008 is designed for natural gas" in msgs
    assert "at least one section" in msgs

    # Check per-section validation errors and B31.3 elevated-T warning
    bad_pipe = _base_gas_project()
    bad_pipe.design_basis.design_code = "ASME B31.3"
    bad_pipe.design_basis.design_temperature_k = 350.0
    bad_pipe.design_basis.custom_allowable_stress_mpa = None
    bad_pipe.sections = [
        PipeSectionConfig.model_construct(
            name="BadSec",
            section_type="Inclined",
            length_m=0.0,
            diameter_m=0.015,
            od_m=0.02,
            wall_thickness_m=-0.001,
            roughness_m=-1e-5,
            k_minor=0.0,
            elevation_m=50.0,
            angle_deg=0.0,
            n_increments=0,
            location_class_override="Bogus Class",
            inline_fittings=[],
        ),
        PipeSectionConfig.model_construct(
            name="ZeroDiam",
            section_type="Horizontal",
            length_m=10.0,
            diameter_m=0.0,
            od_m=0.0,
            wall_thickness_m=0.0,
            roughness_m=4.5e-5,
            k_minor=0.0,
            elevation_m=0.0,
            angle_deg=0.0,
            n_increments=2,
            inline_fittings=[],
        ),
    ]
    sec_issues = validate_project(bad_pipe)
    assert has_blocking_errors(sec_issues)
    sec_msgs = "\n".join(i.message for i in sec_issues)
    assert "ASME B31.3 design temperature" in sec_msgs
    assert "inner diameter must be > 0" in sec_msgs
    assert "pipe length must be > 0" in sec_msgs
    assert "cannot be negative" in sec_msgs
    assert "invalid location class override" in sec_msgs
    assert "increments must be >= 1" in sec_msgs
    assert "cannot exceed length" in sec_msgs


def test_cases_water_overrides_failure_row_and_cancel() -> None:
    """build_project_for_case handles all water modes and run_operating_cases handles failed & cancelled runs."""
    base = _base_gas_project()
    base.fluid.components.append(ComponentSpec(name="water", amount=1.0))

    c_sat = build_project_for_case(
        base,
        OperatingCaseSpec(
            name="Sat",
            flow_value=5.0,
            flow_unit="kg/s",
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=320.0,
            water_spec_mode="saturate",
        ),
    )
    assert c_sat.fluid.water_spec_mode == "saturate"
    assert all(c.name.lower() != "water" for c in c_sat.fluid.components)

    c_comp = build_project_for_case(
        base,
        OperatingCaseSpec(
            name="CompOv",
            flow_value=5.0,
            flow_unit="kg/s",
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=320.0,
            water_spec_mode="components",
            water_cut_or_amount=4.5,
        ),
    )
    assert any(c.name.lower() == "water" and c.amount == pytest.approx(4.5, rel=1e-9) for c in c_comp.fluid.components)

    c_inh = build_project_for_case(
        base,
        OperatingCaseSpec(
            name="InhCut",
            flow_value=5.0,
            flow_unit="kg/s",
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=320.0,
            water_spec_mode="inherit",
            water_cut_or_amount=3.0,
        ),
    )
    assert c_inh.fluid.water_spec_mode == "water_cut_pct"
    assert c_inh.fluid.water_spec_value == pytest.approx(3.0, rel=1e-9)

    env_fail = run_operating_cases(
        base,
        cases=[
            OperatingCaseSpec(
                name="Extreme Choke",
                flow_value=5000.0,
                flow_unit="kg/s",
                inlet_pressure_pa=500_000.0,
                inlet_temperature_k=320.0,
            )
        ],
        max_workers=1,
    )
    assert len(env_fail.rows) == 1
    assert env_fail.rows[0].success is False
    assert env_fail.rows[0].error_message

    env_can = run_operating_cases(
        base,
        cases=[
            OperatingCaseSpec(
                name="Cancelled Case",
                flow_value=5.0,
                flow_unit="kg/s",
                inlet_pressure_pa=5_000_000.0,
                inlet_temperature_k=320.0,
            )
        ],
        max_workers=1,
        cancel_check=lambda: True,
    )
    assert env_can.cancelled is True
    assert env_can.rows[0].success is False
    assert env_can.rows[0].error_message == "Cancelled"


def test_crosscheck_liquid_fittings_and_calibration_error_paths() -> None:
    """run_hydraulic_crosschecks covers failed runs & liquid Darcy; calibration handles failed/out-of-range T."""
    proj = _base_gas_project()
    failed = SimulationResult(success=False, pipe_model="PipeBeggsAndBrills", eos="PR")
    cc_unk = run_hydraulic_crosschecks(proj, failed)
    assert cc_unk.fluid_regime_type == "Unknown"
    assert cc_unk.items == []

    cal_fail = solve_single_point_calibration(proj, failed, measured_dp_pa=50_000.0)
    assert cal_fail.implied_friction_multiplier is None
    assert "successful simulation" in cal_fail.note.lower()

    # Single-phase liquid cross-check branch (Darcy-Weisbach + Colebrook)
    liq_proj = ProjectConfig(
        project_name="Pure Water Line",
        fluid=FluidConfig(eos="CPA", basis="mol%", components=[ComponentSpec(name="water", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=1_500_000.0,
            inlet_temperature_k=330.0,
            flow_value=15.0,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            ambient_temperature_k=285.0,
            u_value_w_m2k=25.0,
        ),
        sections=[PipeSectionConfig(name="WaterMain", length_m=1500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=10)],
    )
    liq_res = run_pipeline_simulation(liq_proj)
    assert liq_res.success
    cc_liq = run_hydraulic_crosschecks(liq_proj, liq_res)
    assert cc_liq.fluid_regime_type == "Single-Phase Liquid"
    assert cc_liq.items and "Darcy-Weisbach" in cc_liq.items[0].method

    # Calibration with valid vs non-monotonic measured outlet temperature
    cal_ok = solve_single_point_calibration(
        liq_proj,
        liq_res,
        measured_dp_pa=liq_res.total_dp_pa * 1.15,
        measured_outlet_temp_k=0.5 * (liq_res.inlet_temperature_k + liq_res.outlet_temperature_k),
    )
    assert cal_ok.implied_friction_multiplier is not None
    assert cal_ok.implied_u_multiplier is not None

    cal_oob = solve_single_point_calibration(
        liq_proj,
        liq_res,
        measured_dp_pa=liq_res.total_dp_pa,
        measured_outlet_temp_k=280.0,  # below T_amb=285 K -> outside monotonic approach
    )
    assert cal_oob.implied_u_multiplier is None
    assert "monotonic" in cal_oob.note.lower()

    # Darby 3-K & invalid diameter guard in compute_fitting_k
    fit = InlineFittingSpec(fitting_label="90 deg standard elbow (R/D = 1.0)", count=2, k_method="Darby 3-K")
    k_3k = compute_fitting_k(fit, reynolds=100_000.0, diameter_m=0.20, default_method="Darby 3-K")
    assert k_3k > 0.0
    assert compute_fitting_k(fit, reynolds=-5.0, diameter_m=0.0, default_method="Crane") > 0.0


def test_uncertainty_normal_distribution_and_cancellation() -> None:
    """Normal LHS sampling runs cleanly and immediate cancellation sets cancelled=True with 0 successes."""
    proj = _base_gas_project()

    res_can = run_monte_carlo_uncertainty(
        proj,
        UncertaintySpec(n_samples=6, distribution="normal", seed=7),
        max_workers=1,
        cancel_check=lambda: True,
    )
    assert res_can.cancelled is True
    assert res_can.n_succeeded == 0

    res_norm = run_monte_carlo_uncertainty(
        proj,
        UncertaintySpec(
            n_samples=5,
            distribution="normal",
            roughness_rel_pct=15.0,
            flow_rel_pct=10.0,
            u_value_rel_pct=10.0,
            inlet_t_abs_k=2.0,
            seed=11,
        ),
        max_workers=1,
    )
    assert res_norm.n_succeeded == 5
    assert res_norm.dp_p10_pa <= res_norm.dp_p50_pa <= res_norm.dp_p90_pa


def test_scenarios_empty_and_input_diff_branches() -> None:
    """build_scenario_deltas handles empty list and summarize_input_diff reports every parameter change."""
    assert build_scenario_deltas([]) == []

    base = _base_gas_project()
    diff_eos = _base_gas_project()
    diff_eos.fluid.eos = "SRK"
    diff_eos.fluid.components[0].amount = 90.0
    diff_eos.fluid.components[1].amount = 10.0
    diff_eos.conditions.pipe_model = "TwoFluidPipe"
    diff_eos.conditions.thermal_mode = "ADIABATIC"
    diff_eos.conditions.inlet_pressure_pa = 6_000_000.0
    diff_eos.conditions.inlet_temperature_k = 330.0
    diff_eos.conditions.flow_value = 8.0
    diff_eos.sections.append(PipeSectionConfig(name="Sec-2", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=5))

    txt = summarize_input_diff(base, diff_eos, UnitPreferences())
    for expected in ("EoS:", "Fluid composition", "Model:", "Thermal:", "Pin:", "Tin:", "Flow:", "Sections:"):
        assert expected in txt

    diff_geom = _base_gas_project()
    diff_geom.sections[0].length_m = 2000.0
    assert "L:" in summarize_input_diff(base, diff_geom, UnitPreferences())

    diff_eps = _base_gas_project()
    diff_eps.sections[0].roughness_m = 1e-4
    assert "Sec-1" in summarize_input_diff(base, diff_eps, UnitPreferences())

    sim_dummy = SimulationResult(
        success=True,
        pipe_model="PR",
        eos="PR",
        total_dp_pa=100_000.0,
        outlet_pressure_pa=4_900_000.0,
        outlet_temperature_k=310.0,
        max_holdup=0.1,
        total_length_m=1000.0,
    )
    rows = build_scenario_deltas(
        [
            SavedScenario(name="Base", timestamp_utc="now", project=base, result=sim_dummy),
            SavedScenario(name="Alt", timestamp_utc="now", project=diff_geom, result=sim_dummy),
        ],
        baseline_name="Base",
    )
    assert len(rows) == 2
    assert rows[0].input_changes == "Baseline"
    assert "L:" in rows[1].input_changes
