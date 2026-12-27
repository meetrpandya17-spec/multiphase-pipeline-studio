"""Analysis workspace: Sensitivity, Monte Carlo, Scenarios, and Measured Data."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app._logic import default_operating_cases, parse_operating_cases_rows
from app.chart_theme import get_chart_config
from app.charts import (
    build_measured_overlay_figure,
    build_measured_parity_figure,
    build_operating_cases_overlay_figure,
    build_scenario_overlay_figure,
    build_sizing_candidates_figure,
    build_sizing_heatmap_figure,
    build_sweep_figure,
    build_tornado_figure,
    build_uncertainty_dp_histogram_figure,
    build_uncertainty_pressure_band_figure,
)
from app.widgets import append_run_log, prop_row, section_header
from core.cases import run_operating_cases
from core.checks import has_blocking_errors, validate_project
from core.measured import compare_measured_to_simulation, parse_measured_csv
from core.results import ProjectConfig, SimulationResult
from core.scenarios import build_scenario_deltas, make_saved_scenario
from core.sensitivity import run_diameter_sweep, run_flow_sweep, run_tornado_sensitivity
from core.sizing import SizingConstraintSpec, run_coupled_sizing_study, run_diameter_flow_heatmap
from core.uncertainty import UncertaintySpec, run_monte_carlo_uncertainty
from core.hosted import IS_HOSTED, one_at_a_time
from core.inverse import solve_inlet_pressure_for_target_outlet, solve_max_rate_for_target_outlet
from core.network import NetworkBranchSpec, solve_parallel_split_merge_network
from core.units import (
    FLOW_UNITS,
    UnitPreferences,
    length_from_si,
    pressure_from_si,
    pressure_to_si,
    temp_delta_to_si,
    temperature_from_si,
)

run_coupled_sizing_study = one_at_a_time(run_coupled_sizing_study)
run_diameter_flow_heatmap = one_at_a_time(run_diameter_flow_heatmap)
run_operating_cases = one_at_a_time(run_operating_cases)
run_flow_sweep = one_at_a_time(run_flow_sweep)
run_diameter_sweep = one_at_a_time(run_diameter_sweep)
run_tornado_sensitivity = one_at_a_time(run_tornado_sensitivity)
run_monte_carlo_uncertainty = one_at_a_time(run_monte_carlo_uncertainty)
solve_inlet_pressure_for_target_outlet = one_at_a_time(solve_inlet_pressure_for_target_outlet)
solve_max_rate_for_target_outlet = one_at_a_time(solve_max_rate_for_target_outlet)
solve_parallel_split_merge_network = one_at_a_time(solve_parallel_split_merge_network)


def render_studies_tab(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    subview: str | None = None,
) -> None:
    """Render Analysis subviews (sizing, cases, deliverability, tornado, montecarlo, scenarios)."""
    rev = int(st.session_state.get("project_rev", 0))
    view = subview or "montecarlo"
    if view == "sizing":
        _render_sizing_study(project, units, pal, rev)
    elif view == "cases":
        _render_operating_cases(project, units, pal, rev)
    elif view == "deliverability":
        _render_deliverability(project, units, pal, rev)
    elif view == "tornado":
        _render_tornado(project, units, pal, rev)
    elif view == "scenarios":
        _render_scenarios(project, result, units, pal, rev)
        st.divider()
        _render_measured(result, units, pal, rev)
    else:
        _render_uncertainty(project, units, pal, rev)


def _render_sizing_study(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render Coupled Mechanical + Hydraulic Sizing Solver & Diameter x Flow Heatmap."""
    p_u = units.pressure
    section_header("Coupled Mechanical + Hydraulic Sizing Solver", right_text="ASME Wall + NeqSim Multiphase")
    issues = validate_project(project)
    if has_blocking_errors(issues):
        st.error("Resolve blocking Fluid / Conditions / Pipe errors before running pipe sizing.")
        return

    c_l, c_r = st.columns(2, gap="medium")
    with c_l:
        def_dp = max(0.5, round(pressure_from_si(project.conditions.inlet_pressure_pa * 0.20, p_u), 2))
        max_dp_disp = prop_row(
            "Max Allowable Total dP",
            lambda: st.number_input("Max dP", min_value=0.05, value=float(def_dp), step=0.5, key=f"sz2_dp_{rev}", label_visibility="collapsed"),
            unit=p_u, required=True, pal=pal,
        )
        max_er = prop_row(
            "Max Erosional Ratio (v/v_e)",
            lambda: st.number_input("Max v/ve", min_value=0.1, max_value=5.0, value=1.0, step=0.1, key=f"sz2_er_{rev}", label_visibility="collapsed"),
            unit="-", pal=pal,
        )
        max_vel = prop_row(
            "Max Mixture Velocity",
            lambda: st.number_input("Max v_mix", min_value=1.0, max_value=100.0, value=25.0, step=1.0, key=f"sz2_vmax_{rev}", label_visibility="collapsed"),
            unit="m/s", pal=pal,
        )
    with c_r:
        min_vel = prop_row(
            "Min Sweeping Velocity",
            lambda: st.number_input("Min v_mix", min_value=0.0, max_value=30.0, value=0.0, step=0.5, key=f"sz2_vmin_{rev}", label_visibility="collapsed"),
            unit="m/s", pal=pal,
        )
        max_hl = prop_row(
            "Max Liquid Holdup",
            lambda: st.number_input("Max HL", min_value=0.05, max_value=1.0, value=1.0, step=0.05, key=f"sz2_hl_{rev}", label_visibility="collapsed"),
            unit="-", pal=pal,
        )
        pipe_idx_opts: list[int | None] = [None] + [
            i for i, s in enumerate(project.sections) if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")
        ]
        target_sec = prop_row(
            "Target Section to Size",
            lambda: st.selectbox(
                "Target Section",
                options=pipe_idx_opts,
                format_func=lambda idx: "All pipe sections" if idx is None else f"#{idx + 1}: {project.sections[idx].name}",
                key=f"sz2_tsec_{rev}",
                label_visibility="collapsed",
            ),
            unit="scope",
            pal=pal,
        )
        crit = prop_row(
            "Optimization Objective",
            lambda: st.selectbox(
                "Objective", options=["smallest_id", "lowest_steel_mass", "lowest_cost"],
                format_func=lambda k: {
                    "smallest_id": "Smallest passing ID",
                    "lowest_steel_mass": "Lowest steel mass",
                    "lowest_cost": "Lowest CAPEX + OPEX proxy ($)",
                }[k],
                key=f"sz2_crit_{rev}", label_visibility="collapsed",
            ),
            unit="rule", pal=pal,
        )

    with st.expander("Optional Sizing Cost Proxy Inputs (+)", expanded=False):
        cc1, cc2, cc3 = st.columns(3)
        st_cost = cc1.number_input("Steel Price ($/kg)", min_value=0.0, value=3.5, step=0.5, key=f"sz2_stcost_{rev}")
        inh_cost = cc2.number_input("Inhibitor Price ($/m3)", min_value=0.0, value=2500.0, step=100.0, key=f"sz2_inhcost_{rev}")
        ann_inh = cc3.number_input("Annual Inhibitor (m3/yr)", min_value=0.0, value=0.0, step=5.0, key=f"sz2_anninh_{rev}")

    full_sweep_chk = st.checkbox(
        "Full sweep across every standard OD (unchecked = fast OD bisection + neighbor window)",
        value=False,
        key=f"sz2_fullsw_{rev}",
    )
    b1, b2, b3 = st.columns([1.2, 1.2, 0.8])
    run_sz = b1.button("Solve Coupled Sizing Matrix", type="primary", use_container_width=True, key=f"btn_sz2_run_{rev}")
    run_hm = b2.button("Run Diameter x Flow Heatmap", use_container_width=True, key=f"btn_sz2_hm_{rev}")
    if b3.button("Cancel", use_container_width=True, key=f"btn_sz2_cancel_{rev}"):
        st.session_state["sz2_cancel"] = True

    constraints = SizingConstraintSpec(
        max_dp_pa=pressure_to_si(float(max_dp_disp), p_u),
        max_erosional_ratio=float(max_er),
        max_velocity_m_s=float(max_vel),
        min_velocity_m_s=float(min_vel),
        max_holdup=float(max_hl),
        selection_criterion=crit,  # type: ignore[arg-type]
        steel_cost_usd_per_kg=float(st_cost),
        inhibitor_cost_usd_per_m3=float(inh_cost),
        annual_inhibitor_m3_per_yr=float(ann_inh),
        project_life_years=float(project.design_basis.design_life_years),
    )

    if run_sz:
        st.session_state["sz2_cancel"] = False
        pb = st.progress(0.0, text="Evaluating standard OD + wall candidates...")
        study = run_coupled_sizing_study(
            project, constraints,
            progress_cb=lambda d, t: pb.progress(min(1.0, d / max(t, 1)), text=f"Evaluated {d}/{t} pipe sizes"),
            cancel_check=lambda: bool(st.session_state.get("sz2_cancel", False)),
            target_section_index=target_sec,
            full_sweep=bool(full_sweep_chk),
        )
        pb.empty()
        st.session_state["last_sizing"] = study
        append_run_log("Info", "I-240", f"Coupled sizing evaluated {len(study.candidates)} sizes.")

    if run_hm:
        st.session_state["sz2_cancel"] = False
        pb2 = st.progress(0.0, text="Solving 2D Diameter x Flow heatmap...")
        hm = run_diameter_flow_heatmap(
            project,
            progress_cb=lambda d, t: pb2.progress(min(1.0, d / max(t, 1)), text=f"Heatmap cell {d}/{t}"),
            cancel_check=lambda: bool(st.session_state.get("sz2_cancel", False)),
        )
        pb2.empty()
        st.session_state["last_sizing_hm"] = hm
        append_run_log("Info", "I-241", "Completed Diameter x Flow heatmap.")

    study = st.session_state.get("last_sizing")
    if study is not None and hasattr(study, "candidates"):
        if getattr(study, "recommended_label", None):
            st.success(
                f"Recommended Size ({getattr(study, 'target_section_label', 'All sections')}): **{study.recommended_label}** "
                f"(ID = {study.recommended_id_m * 1000:.1f} mm, WT = {study.recommended_wall_m * 1000:.2f} mm, "
                f"Steel = {study.recommended_steel_mass_kg / 1000:.2f} t)."
            )
            if st.button("Apply Recommended OD & Wall to Pipe Sections", key=f"btn_sz2_apply_{rev}"):
                for sec in project.sections:
                    if sec.section_type not in ("Elbow 90 deg", "Generic fitting (K only)"):
                        sec.apply_od_wt(
                            float(study.recommended_od_m),
                            float(study.recommended_wall_m),
                            study.recommended_label,
                        )
                st.session_state["project_rev"] = rev + 1
                st.session_state["result_dirty"] = True
                st.rerun()
        else:
            st.warning("No standard pipe size satisfied all simultaneous constraints.")

        st.plotly_chart(build_sizing_candidates_figure(study, units, pal), use_container_width=True, key="chart_sz2_cands", config=get_chart_config("sizing_candidates"))
        rows = [
            {
                "Size": c.nps,
                "Schedule": c.schedule,
                "OD (mm)": round(c.od_mm, 1),
                "WT (mm)": round(c.wall_mm, 2),
                "ID (mm)": round(c.id_mm, 1),
                "Steel (t)": round(c.steel_mass_kg / 1000.0, 2),
                "Est Cost ($k) +": round(c.est_cost_usd / 1000.0, 1),
                f"dP ({p_u})": round(pressure_from_si(c.dp_pa, p_u), 3) if c.dp_pa is not None else None,
                "Max v_mix (m/s)": round(c.v_mix_max_m_s, 2) if c.v_mix_max_m_s is not None else None,
                "Max v/v_e": round(c.erosional_ratio, 2) if c.erosional_ratio is not None else None,
                "Max HL": round(c.max_holdup, 3) if c.max_holdup is not None else None,
                "Status": "Recommended" if c.recommended else ("Pass" if c.passes_all else "Fail"),
            }
            for c in study.candidates
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    hm = st.session_state.get("last_sizing_hm")
    if hm is not None:
        section_header("Diameter x Flow Rate Design Map")
        m_sel = st.radio("Heatmap Quantity", ["dp", "erosional"], format_func=lambda k: f"Total dP ({p_u})" if k == "dp" else "Max Erosional Ratio (v/v_e)", horizontal=True, key=f"hm_metric_{rev}")
        st.plotly_chart(build_sizing_heatmap_figure(hm, units, pal, metric=m_sel), use_container_width=True, key="chart_sz2_hm", config=get_chart_config("sizing_heatmap"))


def _render_operating_cases(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render Operating Cases Matrix & Worst-Case Envelope."""
    p_u = units.pressure
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    section_header("Operating Cases Matrix & Envelope", right_text="Turn-down / Normal / Peak / Late-life")
    issues = validate_project(project)
    if has_blocking_errors(issues):
        st.error("Resolve blocking input errors before running operating cases.")
        return

    if not project.operating_cases:
        project.operating_cases = default_operating_cases(project.conditions)

    case_df = pd.DataFrame(
        [
            {
                "Case": oc.name,
                "Flow Value": round(oc.flow_value, 4),
                "Flow Unit": oc.flow_unit,
                f"Inlet P ({p_u})": round(pressure_from_si(oc.inlet_pressure_pa, p_u), 3),
                f"Inlet T ({t_disp})": round(temperature_from_si(oc.inlet_temperature_k, t_u), 2),
                "Water Mode": oc.water_spec_mode,
                "Water Value": oc.water_cut_or_amount,
            }
            for oc in project.operating_cases
        ]
    )
    edited = st.data_editor(
        case_df, num_rows="dynamic", use_container_width=True, hide_index=True, key=f"cases_ed_{rev}",
        column_config={
            "Case": st.column_config.TextColumn(required=True),
            "Flow Value": st.column_config.NumberColumn(min_value=1e-4, format="%.4g"),
            "Flow Unit": st.column_config.SelectboxColumn(options=list(FLOW_UNITS)),
            f"Inlet P ({p_u})": st.column_config.NumberColumn(min_value=0.1, format="%.3f"),
            f"Inlet T ({t_disp})": st.column_config.NumberColumn(format="%.2f"),
            "Water Mode": st.column_config.SelectboxColumn(
                options=["inherit", "water_cut_pct", "bbl_per_mmscf", "mg_per_sm3", "lb_per_mmscf", "saturate", "components"]
            ),
        },
    )
    parsed_cases = parse_operating_cases_rows(
        edited.to_dict("records"),
        pressure_unit=p_u,
        temp_unit=t_u,
        default_flow_unit=project.conditions.flow_unit,
    )
    if parsed_cases:
        project.operating_cases = parsed_cases

    if st.button("Run All Operating Cases", type="primary", key=f"btn_cases_run_{rev}"):
        pb = st.progress(0.0, text="Solving operating cases...")
        env = run_operating_cases(
            project,
            progress_cb=lambda d, t: pb.progress(min(1.0, d / max(t, 1)), text=f"Case {d}/{t}"),
        )
        pb.empty()
        st.session_state["last_cases"] = env
        append_run_log("Info", "I-250", f"Executed {len(env.rows)} operating cases.")

    env = st.session_state.get("last_cases")
    if env is not None and env.rows:
        worst_t = f"{temperature_from_si(env.worst_min_temp_k, t_u):.2f} {t_disp}" if env.worst_min_temp_k is not None else "N/A"
        st.markdown(
            f'<div class="wb-key-strip">'
            f'<div class="wb-key-item"><strong>Coldest Node Case:</strong><span>{env.worst_min_temp_case or "N/A"} ({worst_t})</span></div>'
            f'<div class="wb-key-item"><strong>Peak Water Rate:</strong><span>{env.max_water_case or "N/A"} ({env.max_water_mass_flow_kg_s:.4f} kg/s)</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Case": r.name,
                        "Flow": f"{r.flow_value:.3g} {r.flow_unit}",
                        "Status": "OK" if r.success else f"Fail: {r.error_message}",
                        f"dP ({p_u})": round(pressure_from_si(r.dp_pa, p_u), 3),
                        f"Out P ({p_u})": round(pressure_from_si(r.outlet_pressure_pa, p_u), 3),
                        f"Min T ({t_disp})": round(temperature_from_si(r.min_node_temp_k, t_u), 2),
                        "Max HL": round(r.max_holdup, 4),
                        "Max v_mix (m/s)": round(r.max_v_mix_m_s, 2),
                        "Max v/v_e": round(r.max_erosional_ratio, 2) if r.max_erosional_ratio is not None else None,
                        "Water (kg/s)": round(r.water_mass_flow_kg_s, 4),
                    }
                    for r in env.rows
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.plotly_chart(build_operating_cases_overlay_figure(env, units, pal), use_container_width=True, key="chart_cases_overlay", config=get_chart_config("operating_cases"))


def _render_deliverability(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render Deliverability & Turndown Flow Sweep."""
    section_header("Deliverability & Turndown Curve", right_text="30% to 150% of nominal flow")
    issues = validate_project(project)
    if has_blocking_errors(issues):
        st.error("Resolve blocking input errors before running deliverability sweep.")
        return

    c1, c2 = st.columns(2)
    min_mult = c1.number_input("Min Flow Multiplier", min_value=0.1, max_value=1.0, value=0.3, step=0.1, key=f"del_min_{rev}")
    max_mult = c2.number_input("Max Flow Multiplier", min_value=1.0, max_value=3.0, value=1.5, step=0.1, key=f"del_max_{rev}")
    if st.button("Run Deliverability / Turndown Sweep", type="primary", key=f"btn_del_run_{rev}"):
        with st.spinner("Running 9-point deliverability flow sweep..."):
            lo_m = float(min_mult)
            hi_m = max(lo_m, float(max_mult))
            n_pts = 9
            factors = tuple(lo_m + (hi_m - lo_m) * i / (n_pts - 1) for i in range(n_pts))
            sw = run_flow_sweep(project, factors=factors)
        st.session_state["last_sweep"] = sw
        append_run_log("Info", "I-202", f"Completed deliverability sweep ({len(sw.points)} points).")

    sw = st.session_state.get("last_sweep")
    if sw is not None and sw.parameter == "Flow rate":
        x_vals = [pt.x_value for pt in sw.points]
        st.plotly_chart(build_sweep_figure(sw, f"Flow rate, {project.conditions.flow_unit}", x_vals, units, pal), use_container_width=True, key="chart_deliv_sw", config=get_chart_config("parametric_sweep"))
        p_u = units.pressure
        t_u = units.temperature
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        f"Flow ({project.conditions.flow_unit})": round(pt.x_value, 3),
                        f"Total dP ({p_u})": round(pressure_from_si(pt.dp_pa, p_u), 3) if pt.dp_pa is not None else None,
                        f"Outlet P ({p_u})": round(pressure_from_si(pt.outlet_p_pa, p_u), 3) if pt.outlet_p_pa is not None else None,
                        f"Arrival T ({t_u})": round(temperature_from_si(pt.outlet_t_k, t_u), 2) if pt.outlet_t_k is not None else None,
                        "Max HL": round(pt.max_holdup, 4) if pt.max_holdup is not None else None,
                        "Max v/v_e": round(pt.max_erosional_ratio, 2) if pt.max_erosional_ratio is not None else None,
                        "Status": "OK" if pt.success else pt.error_message,
                    }
                    for pt in sw.points
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    section_header("Target Arrival-Pressure Solver (+)", right_text="Bisection verified against forward solver")
    p_u_inv = units.pressure
    default_target_p = max(1.5, round(pressure_from_si(project.conditions.inlet_pressure_pa * 0.8, p_u_inv), 2))
    target_p_disp = prop_row(
        "Target Arrival (Outlet) Pressure",
        lambda: st.number_input("Target P_out", min_value=1.05, value=float(default_target_p), step=1.0, key=f"inv_ptgt_{rev}", label_visibility="collapsed"),
        unit=p_u_inv,
        required=True,
        pal=pal,
    )
    target_p_pa = pressure_to_si(float(target_p_disp), p_u_inv)
    ib1, ib2 = st.columns(2)
    if ib1.button("Solve Required Inlet Pressure", key=f"btn_inv_pin_{rev}", use_container_width=True):
        with st.spinner("Solving inlet pressure by bisection..."):
            st.session_state["last_inv_res"] = solve_inlet_pressure_for_target_outlet(project, target_p_pa)
    if ib2.button("Solve Maximum Deliverable Rate", key=f"btn_inv_qmax_{rev}", use_container_width=True):
        with st.spinner("Solving maximum rate by bisection..."):
            st.session_state["last_inv_res"] = solve_max_rate_for_target_outlet(project, target_p_pa)

    inv_res = st.session_state.get("last_inv_res")
    if inv_res is not None:
        if not inv_res.success:
            st.error(inv_res.error_message)
        elif inv_res.mode == "inlet_pressure" and inv_res.solved_inlet_pressure_pa is not None:
            st.success(
                f"Required inlet P = **{pressure_from_si(inv_res.solved_inlet_pressure_pa, p_u_inv):.3f} {p_u_inv}** "
                f"(verified outlet P = {pressure_from_si(inv_res.verified_outlet_pressure_pa or 0.0, p_u_inv):.3f} {p_u_inv}, "
                f"error = {(inv_res.outlet_error_pa or 0.0) / 1e5:+.4f} bar, {inv_res.iterations} runs)."
            )
            if st.button("Apply Solved Inlet Pressure", key=f"btn_inv_apply_p_{rev}"):
                project.conditions.inlet_pressure_pa = float(inv_res.solved_inlet_pressure_pa)
                st.session_state["result_dirty"] = True
                st.rerun()
        elif inv_res.mode == "max_rate" and inv_res.solved_flow_value is not None:
            st.success(
                f"Maximum rate = **{inv_res.solved_flow_value:.4g} {inv_res.flow_unit}** "
                f"(verified outlet P = {pressure_from_si(inv_res.verified_outlet_pressure_pa or 0.0, p_u_inv):.3f} {p_u_inv}, "
                f"error = {(inv_res.outlet_error_pa or 0.0) / 1e5:+.4f} bar, {inv_res.iterations} runs)."
            )
            if st.button("Apply Solved Maximum Rate", key=f"btn_inv_apply_q_{rev}"):
                project.conditions.flow_value = float(inv_res.solved_flow_value)
                st.session_state["result_dirty"] = True
                st.rerun()

    with st.expander("Parallel Branch Split-Merge Check (+)", expanded=False):
        st.caption("Splits total feed between two parallel loops (using the current pipeline layout), solves each branch, and verifies exact mass balance at both split and merge nodes.")
        nc1, nc2 = st.columns(2)
        split_a_pct = nc1.number_input("Branch A Flow Share (%)", min_value=5.0, max_value=95.0, value=50.0, step=5.0, key=f"net_split_{rev}")
        b_scale = nc2.number_input("Branch B Diameter Factor", min_value=0.5, max_value=2.0, value=1.0, step=0.05, key=f"net_dscale_{rev}")
        if st.button("Solve Parallel Split-Merge Network", key=f"btn_net_run_{rev}"):
            b_a = project.model_copy(deep=True)
            b_b = project.model_copy(deep=True)
            for s in b_b.sections:
                if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)"):
                    s.diameter_m = float(s.diameter_m) * float(b_scale)
            fa = float(split_a_pct) / 100.0
            with st.spinner("Solving parallel branches and checking node mass balances..."):
                st.session_state["last_net_res"] = solve_parallel_split_merge_network(
                    project,
                    branches=[NetworkBranchSpec(name="Branch A", project=b_a), NetworkBranchSpec(name="Branch B", project=b_b)],
                    split_fractions=[fa, 1.0 - fa],
                )
        net_res = st.session_state.get("last_net_res")
        if net_res is not None:
            if not net_res.success:
                st.error(net_res.error_message)
            else:
                p_u_n = units.pressure
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Branch": bname,
                                f"Flow (kg/s)": round(bres.mass_flow_kg_s, 4),
                                f"dP ({p_u_n})": round(pressure_from_si(bres.total_dp_pa, p_u_n), 3),
                                f"Outlet P ({p_u_n})": round(pressure_from_si(bres.outlet_pressure_pa, p_u_n), 3),
                                "Max HL": round(bres.max_holdup, 4),
                            }
                            for bname, bres in net_res.branches.items()
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Node": nb.node_id,
                                "Type": nb.node_type,
                                "In (kg/s)": round(nb.inlet_mass_kg_s, 4),
                                "Out (kg/s)": round(nb.outlet_mass_kg_s, 4),
                                "Err (kg/s)": f"{nb.mass_balance_error_kg_s:.2e}",
                                f"P ({p_u_n})": round(pressure_from_si(nb.pressure_pa, p_u_n), 3),
                            }
                            for nb in net_res.node_balances
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_tornado(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render One-at-a-Time Tornado Sensitivity Ranking & 1D Sweeps."""
    p_u = units.pressure
    d_u = units.diameter
    section_header("Parametric Sensitivity & Tornado Ranking", right_text="One-at-a-time perturbation (+)")
    issues = validate_project(project)
    if has_blocking_errors(issues):
        st.error("Resolve blocking input errors before running sensitivity sweeps.")
        return

    c_l, c_r = st.columns([1.0, 1.0], gap="medium")
    with c_l:
        delta_pct = prop_row(
            "Perturbation Band",
            lambda: st.number_input("Delta %", min_value=5.0, max_value=50.0, value=20.0, step=5.0, key=f"sens_delta_{rev}", label_visibility="collapsed"),
            unit="% +/-", pal=pal,
        )
        if st.button("Run Tornado Sensitivity", type="primary", key=f"btn_run_tornado_{rev}"):
            with st.spinner("Running 12-case tornado perturbation sweep..."):
                tor = run_tornado_sensitivity(project, delta_frac=float(delta_pct) / 100.0)
            st.session_state["last_tornado"] = tor
            append_run_log("Info", "I-201", f"Completed Tornado sensitivity (+/-{delta_pct:.0f}%).")

    with c_r:
        sweep_param = prop_row(
            "1D Sweep Variable",
            lambda: st.selectbox("Sweep Variable", options=["Flow rate", "Pipe diameter"], key=f"sens_sw_p_{rev}", label_visibility="collapsed"),
            unit="parameter", pal=pal,
        )
        if st.button("Run 1D Parameter Sweep", key=f"btn_run_sweep_{rev}"):
            with st.spinner(f"Running {sweep_param} sweep..."):
                sw = run_flow_sweep(project) if sweep_param == "Flow rate" else run_diameter_sweep(project)
            st.session_state["last_sweep"] = sw
            append_run_log("Info", "I-202", f"Completed {sweep_param} sweep ({len(sw.points)} points).")

    tor = st.session_state.get("last_tornado")
    if tor is not None and tor.base_success:
        st.plotly_chart(build_tornado_figure(tor, units, pal), use_container_width=True, key="chart_sens_tornado", config=get_chart_config("tornado"))
        tor_rows = [
            {
                "Parameter": b.parameter,
                f"Low dP ({p_u})": round(pressure_from_si(b.low_dp_pa, p_u), 3) if b.low_dp_pa is not None else None,
                f"Base dP ({p_u})": round(pressure_from_si(tor.base_dp_pa, p_u), 3),
                f"High dP ({p_u})": round(pressure_from_si(b.high_dp_pa, p_u), 3) if b.high_dp_pa is not None else None,
                f"Swing ({p_u})": round(pressure_from_si(b.swing_pa, p_u), 3),
                "Status": "Active" if b.available else b.note,
            }
            for b in tor.bars
        ]
        st.dataframe(pd.DataFrame(tor_rows), use_container_width=True, hide_index=True)

    sw = st.session_state.get("last_sweep")
    if sw is not None:
        if sw.parameter == "Diameter":
            x_lbl = f"Pipe ID, {d_u}"
            x_disp = [length_from_si(pt.x_value, d_u) for pt in sw.points]
        else:
            x_lbl = f"Flow rate, {project.conditions.flow_unit}"
            x_disp = [pt.x_value for pt in sw.points]
        st.plotly_chart(build_sweep_figure(sw, x_lbl, x_disp, units, pal), use_container_width=True, key="chart_sens_sweep", config=get_chart_config("parametric_sweep"))


def _render_uncertainty(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    p_u = units.pressure
    t_u = units.temperature
    issues = validate_project(project)
    if has_blocking_errors(issues):
        st.error("Resolve blocking configuration errors before running Monte Carlo uncertainty.")
        return

    mc_cap = 50 if IS_HOSTED else 200
    section_header(f"Monte Carlo Uncertainty Propagation (N <= {mc_cap})", right_text="Latin Hypercube Sampling (+)")
    if IS_HOSTED:
        st.caption("Hosted mode caps Monte Carlo at 50 runs to stay within server memory/timeout limits.")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        n_samples = prop_row(
            "Sample Count (N)",
            lambda: st.number_input("Samples", min_value=5, max_value=mc_cap, value=30, step=5, key=f"mc_n_{rev}", label_visibility="collapsed"),
            unit="runs",
            required=True,
            pal=pal,
        )
        dist_type = prop_row(
            "Distribution",
            lambda: st.selectbox("Sampling", options=["uniform", "normal"], index=0, key=f"mc_dist_{rev}", label_visibility="collapsed"),
            unit="LHS",
            pal=pal,
        )
        r_pct = prop_row(
            "Roughness Uncertainty",
            lambda: st.number_input("Roughness %", min_value=0.0, max_value=90.0, value=20.0, step=5.0, key=f"mc_rough_{rev}", label_visibility="collapsed"),
            unit="% +/-",
            pal=pal,
        )
    with c2:
        f_pct = prop_row(
            "Flow Rate Uncertainty",
            lambda: st.number_input("Flow %", min_value=0.0, max_value=80.0, value=10.0, step=2.0, key=f"mc_flow_{rev}", label_visibility="collapsed"),
            unit="% +/-",
            pal=pal,
        )
        u_pct = prop_row(
            "Heat Transfer U Uncertainty",
            lambda: st.number_input("U %", min_value=0.0, max_value=90.0, value=20.0, step=5.0, key=f"mc_u_{rev}", label_visibility="collapsed"),
            unit="% +/-",
            pal=pal,
        )
        t_unit_lbl = "degF +/-" if t_u == "F" else "K +/-"
        t_val = prop_row(
            "Inlet Temperature Uncertainty",
            lambda: st.number_input("Inlet T", min_value=0.0, max_value=50.0, value=3.0, step=0.5, key=f"mc_tin_{rev}", label_visibility="collapsed"),
            unit=t_unit_lbl,
            pal=pal,
        )
        t_abs_k = temp_delta_to_si(float(t_val), t_u)

    b1, b2, b3 = st.columns([1.2, 0.9, 1.8])
    with b1:
        run_mc = st.button("Run Monte Carlo", type="primary", use_container_width=True, key=f"btn_run_mc_{rev}")
    with b2:
        if st.button("Cancel Run", use_container_width=True, key=f"btn_cancel_mc_{rev}"):
            st.session_state["mc_cancel"] = True
    with b3:
        with st.popover("Method: Monte Carlo"):
            st.markdown(
                "- Uses Latin Hypercube Sampling (`seed=42`) across roughness, flow, overall U, and inlet T.\n"
                "- Empirical P10, P50 (median), and P90 pressure & solved-holdup bands computed across valid runs (`N <= 200`)."
            )

    spec = UncertaintySpec(
        n_samples=int(n_samples),
        distribution=dist_type,  # type: ignore[arg-type]
        roughness_rel_pct=float(r_pct),
        flow_rel_pct=float(f_pct),
        u_value_rel_pct=float(u_pct),
        inlet_t_abs_k=t_abs_k,
    )
    if run_mc:
        st.session_state["mc_cancel"] = False
        prog_bar = st.progress(0, text="Running Monte Carlo samples...")
        mc_res = run_monte_carlo_uncertainty(
            project,
            spec,
            progress_cb=lambda d, tot: prog_bar.progress(min(1.0, d / max(tot, 1)), text=f"Sample {d}/{tot}"),
            cancel_check=lambda: bool(st.session_state.get("mc_cancel", False)),
        )
        prog_bar.empty()
        st.session_state["last_uncertainty"] = mc_res
        append_run_log("Info", "I-210", f"Monte Carlo completed ({mc_res.n_succeeded}/{mc_res.n_requested} succeeded).")

    unc = st.session_state.get("last_uncertainty")
    if unc is not None:
        if unc.n_succeeded == 0:
            st.error(f"All {unc.n_completed} Monte Carlo samples failed or were cancelled.")
            return
        if unc.cancelled:
            st.warning(f"Cancelled after {unc.n_completed}/{unc.n_requested} runs ({unc.n_succeeded} succeeded).")
        elif unc.n_failed > 0:
            st.warning(f"{unc.n_failed} of {unc.n_completed} sample(s) failed solver convergence.")

        st.markdown(
            f'<div class="wb-key-strip">'
            f'<div class="wb-key-item"><strong>P10 dP:</strong><span>{pressure_from_si(unc.dp_p10_pa, p_u):.2f} {p_u}</span></div>'
            f'<div class="wb-key-item"><strong>P50 Median dP:</strong><span>{pressure_from_si(unc.dp_p50_pa, p_u):.2f} {p_u}</span></div>'
            f'<div class="wb-key-item"><strong>P90 dP:</strong><span>{pressure_from_si(unc.dp_p90_pa, p_u):.2f} {p_u}</span></div>'
            f'<div class="wb-key-item"><strong>Std Dev:</strong><span>{pressure_from_si(unc.dp_std_pa, p_u):.3f} {p_u}</span></div>'
            f'<div class="wb-key-item"><strong>Succeeded:</strong><span>{unc.n_succeeded}/{unc.n_requested}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        uc1, uc2 = st.columns(2, gap="medium")
        with uc1:
            st.plotly_chart(build_uncertainty_pressure_band_figure(unc, units, pal), use_container_width=True, key="chart_mc_band", config=get_chart_config("mc_pressure_band"))
        with uc2:
            st.plotly_chart(build_uncertainty_dp_histogram_figure(unc, units, pal), use_container_width=True, key="chart_mc_hist", config=get_chart_config("mc_histogram"))

        t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Output Quantity": f"Total dP ({p_u})",
                        "P10": round(pressure_from_si(unc.dp_p10_pa, p_u), 3),
                        "P50 (Median)": round(pressure_from_si(unc.dp_p50_pa, p_u), 3),
                        "P90": round(pressure_from_si(unc.dp_p90_pa, p_u), 3),
                    },
                    {
                        "Output Quantity": f"Outlet Pressure ({p_u})",
                        "P10": round(pressure_from_si(unc.outlet_p_p10_pa, p_u), 3),
                        "P50 (Median)": round(pressure_from_si(unc.outlet_p_p50_pa, p_u), 3),
                        "P90": round(pressure_from_si(unc.outlet_p_p90_pa, p_u), 3),
                    },
                    {
                        "Output Quantity": f"Arrival Temperature ({t_disp})",
                        "P10": round(temperature_from_si(unc.outlet_t_p10_k, t_u), 2),
                        "P50 (Median)": round(temperature_from_si(unc.outlet_t_p50_k, t_u), 2),
                        "P90": round(temperature_from_si(unc.outlet_t_p90_k, t_u), 2),
                    },
                    {
                        "Output Quantity": "Max Liquid Holdup (-)",
                        "P10": round(unc.holdup_p10, 4),
                        "P50 (Median)": round(unc.holdup_p50, 4),
                        "P90": round(unc.holdup_p90, 4),
                    },
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


def _render_scenarios(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    p_u = units.pressure
    t_u = units.temperature
    section_header("Scenario Comparison Manager", right_text="Save & overlay solved runs")
    scenarios: list = st.session_state.setdefault("saved_scenarios", [])

    c_n, c_btn = st.columns([2.2, 1.0], vertical_alignment="center")
    with c_n:
        sc_name = prop_row(
            "Scenario Name",
            lambda: st.text_input("Scenario Name", value=f"Case {len(scenarios) + 1}", key=f"sc_name_{rev}", label_visibility="collapsed"),
            unit="label",
            pal=pal,
        )
    with c_btn:
        can_save = result is not None and result.success
        if st.button("Save Current Solved Case", type="primary", disabled=not can_save, use_container_width=True, key=f"btn_sc_save_{rev}"):
            if result is not None:
                scenarios = [s for s in scenarios if s.name != sc_name]
                scenarios.append(make_saved_scenario(sc_name.strip() or f"Case {len(scenarios) + 1}", project, result))
                st.session_state["saved_scenarios"] = scenarios
                append_run_log("Info", "I-220", f"Saved scenario '{sc_name}'.")
                st.rerun()

    if not can_save:
        st.caption("Run a simulation first before capturing it as a comparison scenario.")

    if len(scenarios) > 0:
        base_opts = [s.name for s in scenarios]
        base_sel = st.selectbox("Baseline Scenario", options=base_opts, index=0, key=f"sc_base_sel_{rev}")
        deltas = build_scenario_deltas(scenarios, baseline_name=base_sel, units=units)
        df_sc = pd.DataFrame(
            [
                {
                    "Scenario": d.name,
                    "Changes vs Baseline": d.input_changes,
                    "EoS": d.eos,
                    "Pipe Model": d.pipe_model.replace("Pipe", ""),
                    f"dP ({p_u})": round(pressure_from_si(d.total_dp_pa, p_u), 3),
                    f"Delta dP ({p_u})": round(pressure_from_si(d.delta_dp_pa, p_u), 3),
                    "Delta %": round(d.delta_dp_pct, 2),
                    f"Out T ({t_u})": round(temperature_from_si(d.outlet_t_k, t_u), 2),
                    "Max HL": round(d.max_holdup, 4),
                    "Regime": d.dominant_regime,
                }
                for d in deltas
            ]
        )
        st.dataframe(df_sc, use_container_width=True, hide_index=True)
        st.plotly_chart(build_scenario_overlay_figure(scenarios, units, pal), use_container_width=True, key="chart_sc_overlay", config=get_chart_config("scenario_overlay"))
        if st.button("Clear All Scenarios", key=f"btn_sc_clear_{rev}"):
            st.session_state["saved_scenarios"] = []
            st.rerun()
    else:
        st.info("No saved scenarios yet. Solve the active project and click Save Current Solved Case.")


def _render_measured(
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    section_header("Field / Experimental Measured Data Comparison", right_text="Overlay & 1:1 Parity Diagnostics")
    if result is None or not result.success:
        st.info("Solve the pipeline simulation first to compare simulated profiles against measured gauge data.")
        return

    up = st.file_uploader("Upload Measured CSV (distance, P, T, holdup)", type=["csv", "txt"], key=f"meas_up_{rev}")
    if up is not None:
        try:
            ds = parse_measured_csv(
                up.getvalue().decode("utf-8-sig"),
                length_unit=units.length,
                pressure_unit=units.pressure,
                temp_unit=units.temperature,
            )
            comp = compare_measured_to_simulation(ds, result)
            st.session_state["measured_comp"] = comp
            append_run_log("Info", "I-230", f"Compared {len(comp.points)} measured points.")
        except Exception as exc:
            st.error(f"Could not parse measured CSV: {exc}")

    comp = st.session_state.get("measured_comp")
    if comp is not None:
        for w in comp.warnings:
            st.warning(w)
        st.plotly_chart(build_measured_overlay_figure(comp, result, units, pal), use_container_width=True, key="chart_meas_overlay", config=get_chart_config("measured_overlay"))
        q_opts = [q for q in ("pressure", "temperature", "holdup") if q in comp.metrics]
        if q_opts:
            q_sel = st.selectbox("Parity Variable", options=q_opts, key=f"meas_q_{rev}")
            st.plotly_chart(build_measured_parity_figure(comp, units, pal, quantity=q_sel), use_container_width=True, key="chart_meas_parity", config=get_chart_config("measured_parity"))
    else:
        st.info("Upload a CSV with header columns such as `distance (m), P (bar), T (C), holdup` to overlay parity and compute RMSE / MAPE.")
