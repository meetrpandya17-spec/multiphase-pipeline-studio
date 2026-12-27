"""Streamlit entry point for Multiphase Pipeline Studio — Engineering Workbench shell."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.fluids import _ensure_java_home, get_component_database, get_jneqsim

_ensure_java_home()

import pandas as pd
import streamlit as st

from app.layout import (
    INPUT_SEQUENCE,
    compute_node_states,
    compute_project_input_hash,
    execute_simulation,
    render_command_bar,
    render_help_panel_if_open,
    render_navigator_tree,
    render_title_bar,
    resolve_active_nav,
)
from app.style import apply_custom_css
from app.ui_conditions import render_conditions_tab
from app.ui_extensions import (
    render_black_oil_view,
    render_deposits_view,
    render_erosion_view,
    render_terrain_import_view,
)
from app.ui_flow_assurance import render_flow_assurance_tab
from app.ui_fluid import render_fluid_tab
from app.ui_pipe import render_pipe_tab
from app.ui_results import render_results_tab
from app.ui_studies import render_studies_tab
from app.widgets import (
    append_run_log,
    messages_dock,
    prop_row,
    render_next_step_bar,
    section_header,
    status_bar,
)
from core.checks import has_blocking_errors, validate_project
from core.logging_config import get_logger
from core.results import ProjectConfig, new_empty_project
from core.standards import get_b318_location_factors, get_material_grades, get_materials_meta
from core.units import (
    UnitPreferences,
    pressure_from_si,
    pressure_to_si,
    temperature_from_si,
    temperature_to_si,
)
from core.verification import run_mesh_convergence
from core.hosted import one_at_a_time

run_mesh_convergence = one_at_a_time(run_mesh_convergence)

logger = get_logger(__name__)

PIPE_MODEL_LABELS = {
    "PipeBeggsAndBrills": "Beggs & Brill (Default)",
    "TwoFluidPipe": "Two-Fluid Mechanistic Model (TwoFluidPipe)",
    "PipeGray": "Gray Wet-Gas Model (PipeGray)",
}

PIPE_MODEL_DESCRIPTIONS = {
    "PipeBeggsAndBrills": "Full steady-state multiphase pressure drop, liquid holdup, flow regime, and thermal profiles.",
    "TwoFluidPipe": "1D steady-state mechanistic two-fluid model with separate momentum balances and stratified/annular/slug closures.",
    "PipeGray": "Wet-gas and condensate pipeline correlation (restricted to ISOTHERMAL mode in NeqSim).",
}


@st.cache_data(show_spinner=False)
def _get_neqsim_version() -> str:
    """Cache NeqSim package version lookup so reruns never scan dist-info on disk."""
    import importlib.metadata

    try:
        return importlib.metadata.version("neqsim")
    except importlib.metadata.PackageNotFoundError:
        return "3.30.0"


@st.cache_resource(show_spinner="Initializing NeqSim thermodynamic engine...")
def init_neqsim_engine() -> list[str]:
    """Initialize JVM + NeqSim once per server process and cache component DB."""
    get_jneqsim()
    return get_component_database()


def _init_session_state() -> None:
    if "project" not in st.session_state:
        st.session_state["project"] = new_empty_project()
    if "project_rev" not in st.session_state:
        st.session_state["project_rev"] = 0
    if "units" not in st.session_state:
        st.session_state["units"] = UnitPreferences()
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    if "sim_result" not in st.session_state:
        st.session_state["sim_result"] = None
    if "result_dirty" not in st.session_state:
        st.session_state["result_dirty"] = False
    if "file_modified" not in st.session_state:
        st.session_state["file_modified"] = False
    if "active_nav" not in st.session_state:
        st.session_state["active_nav"] = "prop_components"
    if "run_logs" not in st.session_state:
        st.session_state["run_logs"] = []
        append_run_log("Info", "I-001", "Workbench initialized with an empty project (schema v2).")


def main() -> None:
    st.set_page_config(
        page_title="Multiphase Pipeline Studio — Workbench",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_session_state()

    try:
        db_components = init_neqsim_engine()
    except Exception as exc:
        st.error(
            f"Failed to initialize NeqSim JVM engine: {exc}. "
            "Verify Java JDK 17+ installation (`java -version`)."
        )
        return

    pal = apply_custom_css(bool(st.session_state["dark_mode"]))
    project: ProjectConfig = st.session_state["project"]
    units: UnitPreferences = st.session_state["units"]
    sim_res = st.session_state.get("sim_result")
    # Bug #4 fix: invalidate cached flow-assurance/design-check results whenever inputs change
    cur_hash = compute_project_input_hash(project)
    prev_hash = st.session_state.get("_last_solved_hash")
    if prev_hash is not None and cur_hash != prev_hash:
        for _sk in (
            "last_hydrate",
            "last_hydrate_envelope",
            "last_corrosion",
            "last_corr_env",
            "last_cases",
            "last_scale_res",
            "last_design_check",
            "last_design_check_sig",
            "last_sanity_sig",
            "last_sanity_comp",
            "last_bb_ref",
            "last_all_models",
            "last_all_models_sig",
        ):
            st.session_state.pop(_sk, None)
        if sim_res is not None:
            st.session_state["result_dirty"] = True
    st.session_state["_last_solved_hash"] = cur_hash
    issues = validate_project(project)
    blocking = has_blocking_errors(issues)

    if blocking:
        wb_state = "Required Input Incomplete"
    elif sim_res is not None and sim_res.success and not st.session_state.get("result_dirty", False):
        wb_state = "Results Available"
    elif sim_res is not None and st.session_state.get("result_dirty", False):
        wb_state = "Results Out of Date"
    else:
        wb_state = "Ready to Run"

    node_states = compute_node_states(project, issues, sim_res)
    active_nav = resolve_active_nav()

    # Left navigator tree
    render_navigator_tree(active_nav, node_states)

    # Top title bar & flat command bar
    render_title_bar(project, units, wb_state, pal)
    new_units = render_command_bar(project, units, blocking, sim_res)
    if new_units != units:
        st.session_state["units"] = new_units
        st.rerun()

    render_help_panel_if_open()
    for _mw in st.session_state.get("pending_migration_warnings", []):
        st.warning(_mw)

    # Main Workspace Router
    rev = int(st.session_state.get("project_rev", 0))
    if active_nav == "project":
        _render_project_page(project, units, node_states, pal, rev)
    elif active_nav in ("prop_components", "prop_char", "prop_thermo", "prop_feed"):
        sub_map = {
            "prop_components": "components",
            "prop_char": "characterization",
            "prop_thermo": "thermo",
            "prop_feed": "feed",
        }
        render_fluid_tab(project, units, db_components, pal, subview=sub_map[active_nav])
        render_next_step_bar(active_nav, INPUT_SEQUENCE, node_states)
    elif active_nav == "pipe_conditions":
        cond_units = render_conditions_tab(project, units, pal=pal)
        if cond_units != units:
            st.session_state["units"] = cond_units
            st.rerun()
        render_next_step_bar(active_nav, INPUT_SEQUENCE, node_states)
    elif active_nav in ("pipe_sections", "pipe_material", "pipe_insulation", "pipe_fittings"):
        p_sub = {
            "pipe_sections": "sections",
            "pipe_material": "material",
            "pipe_insulation": "insulation",
            "pipe_fittings": "fittings",
        }[active_nav]
        render_pipe_tab(project, units, pal, subview=p_sub)
        render_next_step_bar(active_nav, INPUT_SEQUENCE, node_states)
    elif active_nav == "sim_run":
        _render_run_tab(project, units, issues, pal, rev)
    elif active_nav == "prop_black_oil":
        render_black_oil_view(project, units, pal, rev)
    elif active_nav == "pipe_terrain":
        render_terrain_import_view(project, units, pal, rev)
    elif active_nav in ("fa_hydrates", "fa_corrosion", "fa_slugging", "fa_cooldown"):
        fa_sub = active_nav.replace("fa_", "")
        render_flow_assurance_tab(project, sim_res, units, pal, subview=fa_sub)
    elif active_nav == "fa_erosion":
        render_erosion_view(project, sim_res, units, pal, rev)
    elif active_nav == "fa_deposits":
        render_deposits_view(project, sim_res, units, pal, rev)
    elif active_nav in (
        "res_design_check",
        "res_summary",
        "res_profiles",
        "res_phase",
        "res_mechanical",
        "res_inventory",
    ):
        res_sub = {
            "res_design_check": "design_check",
            "res_summary": "summary",
            "res_profiles": "profiles",
            "res_phase": "phase",
            "res_mechanical": "mechanical",
            "res_inventory": "inventory",
        }[active_nav]
        render_results_tab(project, sim_res, units, pal, subview=res_sub)
    elif active_nav in (
        "ana_sizing",
        "ana_cases",
        "ana_deliverability",
        "ana_tornado",
        "ana_montecarlo",
        "ana_scenarios",
    ):
        ana_sub = {
            "ana_sizing": "sizing",
            "ana_cases": "cases",
            "ana_deliverability": "deliverability",
            "ana_tornado": "tornado",
            "ana_montecarlo": "montecarlo",
            "ana_scenarios": "scenarios",
        }[active_nav]
        render_studies_tab(project, sim_res, units, pal, subview=ana_sub)

    # Bottom dock: Messages + Status bar
    messages_dock(issues, st.session_state.get("run_logs", []), pal)
    neqsim_ver = _get_neqsim_version()
    last_run_str = str(st.session_state.get("last_run_ts", "Not run"))
    status_bar(project, units, wb_state, neqsim_ver, last_run_str, pal)


def _render_project_page(
    project: ProjectConfig,
    units: UnitPreferences,
    node_states: dict[str, str],
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render Project Design Basis, mechanical code defaults & readiness checklist."""
    p_u = units.pressure
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    db = project.design_basis

    section_header("Project & Mechanical Design Basis", right_text=f"Schema v{project.schema_version}")
    c_left, c_right = st.columns([1.25, 1.25], gap="medium")
    with c_left:
        err_name = "Project name must not be empty." if not project.project_name.strip() else ""
        new_name = prop_row(
            "Project Name",
            lambda: st.text_input(
                "Project Name",
                value=project.project_name,
                key=f"proj_name_inp_{rev}",
                label_visibility="collapsed",
            ),
            unit="text",
            required=True,
            error=err_name,
            pal=pal,
        )
        if new_name != project.project_name:
            project.project_name = new_name
            st.session_state["file_modified"] = True

        new_life = prop_row(
            "Design Life",
            lambda: st.number_input(
                "Design Life", min_value=1.0, max_value=100.0,
                value=float(db.design_life_years), step=1.0,
                key=f"db_life_{rev}", label_visibility="collapsed",
            ),
            unit="years", pal=pal,
        )
        if abs(new_life - db.design_life_years) > 1e-6:
            db.design_life_years = float(new_life)
            st.session_state["file_modified"] = True

        dp_disp = pressure_from_si(db.design_pressure_pa, p_u)
        new_dp = prop_row(
            "Design Pressure",
            lambda: st.number_input(
                "Design Pressure", min_value=0.1, max_value=100000.0,
                value=float(round(dp_disp, 3)), step=1.0,
                key=f"db_dp_{rev}", label_visibility="collapsed",
            ),
            unit=p_u, required=True, pal=pal,
        )
        new_dp_pa = pressure_to_si(float(new_dp), p_u)
        if abs(new_dp_pa - db.design_pressure_pa) > 1.0:
            db.design_pressure_pa = new_dp_pa
            st.session_state["file_modified"] = True

        dt_disp = temperature_from_si(db.design_temperature_k, t_u)
        new_dt = prop_row(
            "Design Temperature",
            lambda: st.number_input(
                "Design Temperature", min_value=-200.0, max_value=800.0,
                value=float(round(dt_disp, 2)), step=1.0,
                key=f"db_dt_{rev}", label_visibility="collapsed",
            ),
            unit=t_disp, required=True, pal=pal,
        )
        new_dt_k = temperature_to_si(float(new_dt), t_u)
        if abs(new_dt_k - db.design_temperature_k) > 0.01:
            db.design_temperature_k = new_dt_k
            st.session_state["file_modified"] = True

        code_opts = ["ASME B31.8", "ASME B31.3", "ASME B31.4"]
        new_code = prop_row(
            "Design Code",
            lambda: st.selectbox(
                "Design Code", options=code_opts,
                index=code_opts.index(db.design_code) if db.design_code in code_opts else 0,
                key=f"db_code_{rev}", label_visibility="collapsed",
            ),
            unit="standard", pal=pal,
        )
        if new_code != db.design_code:
            db.design_code = new_code  # type: ignore[assignment]
            st.session_state["file_modified"] = True

        if db.design_code == "ASME B31.8":
            loc_opts = list(get_b318_location_factors().keys())
            new_loc = prop_row(
                "B31.8 Location Class",
                lambda: st.selectbox(
                    "B31.8 Location Class", options=loc_opts,
                    index=loc_opts.index(db.location_class) if db.location_class in loc_opts else 0,
                    key=f"db_loc_{rev}", label_visibility="collapsed",
                ),
                unit="F factor", pal=pal,
            )
            if new_loc != db.location_class:
                db.location_class = new_loc
                st.session_state["file_modified"] = True

        mat_grades = list(get_material_grades().keys())
        new_mat = prop_row(
            "Pipe Material Grade",
            lambda: st.selectbox(
                "Material Grade", options=mat_grades,
                index=mat_grades.index(db.material_grade) if db.material_grade in mat_grades else 0,
                key=f"db_mat_{rev}", label_visibility="collapsed",
            ),
            unit="spec", pal=pal,
        )
        if new_mat != db.material_grade:
            db.material_grade = new_mat
            st.session_state["file_modified"] = True

        ca_mm = prop_row(
            "Corrosion Allowance",
            lambda: st.number_input(
                "Corrosion Allowance", min_value=0.0, max_value=50.0,
                value=float(round(db.corrosion_allowance_m * 1000.0, 2)), step=0.5,
                key=f"db_ca_{rev}", label_visibility="collapsed",
            ),
            unit="mm", pal=pal,
        )
        if abs(ca_mm / 1000.0 - db.corrosion_allowance_m) > 1e-6:
            db.corrosion_allowance_m = float(ca_mm) / 1000.0
            st.session_state["file_modified"] = True

        mill_pct = prop_row(
            "Mill Tolerance",
            lambda: st.number_input(
                "Mill Tolerance", min_value=0.0, max_value=30.0,
                value=float(round(db.mill_tolerance_frac * 100.0, 2)), step=0.5,
                key=f"db_mill_{rev}", label_visibility="collapsed",
            ),
            unit="%", pal=pal,
        )
        if abs(mill_pct / 100.0 - db.mill_tolerance_frac) > 1e-6:
            db.mill_tolerance_frac = float(mill_pct) / 100.0
            st.session_state["file_modified"] = True

        wj_e = prop_row(
            "Weld Joint Factor E",
            lambda: st.number_input(
                "Weld Factor E", min_value=0.5, max_value=1.0,
                value=float(db.weld_joint_factor), step=0.05,
                key=f"db_we_{rev}", label_visibility="collapsed",
            ),
            unit="-", pal=pal,
        )
        if abs(wj_e - db.weld_joint_factor) > 1e-6:
            db.weld_joint_factor = float(wj_e)
            st.session_state["file_modified"] = True

        sched_opts = ["ASME", "API5L", "DN"]
        new_sched = prop_row(
            "Pipe Schedule Catalog",
            lambda: st.selectbox(
                "Schedule Standard", options=sched_opts,
                index=sched_opts.index(db.schedule_standard) if db.schedule_standard in sched_opts else 0,
                key=f"db_sched_{rev}", label_visibility="collapsed",
            ),
            unit="standard", pal=pal,
        )
        if new_sched != db.schedule_standard:
            db.schedule_standard = new_sched  # type: ignore[assignment]
            st.session_state["file_modified"] = True

        ht_lim = prop_row(
            "Hydrotest Hoop Limit",
            lambda: st.number_input(
                "Hydrotest Limit", min_value=50.0, max_value=105.0,
                value=float(round(db.hydrotest_max_pct_smys, 1)), step=1.0,
                key=f"db_htlim_{rev}", label_visibility="collapsed",
            ),
            unit="% SMYS", pal=pal,
        )
        if abs(ht_lim - db.hydrotest_max_pct_smys) > 1e-6:
            db.hydrotest_max_pct_smys = float(ht_lim)
            st.session_state["file_modified"] = True

        _, mat_ed = get_materials_meta()
        st.caption(f"{mat_ed} Mechanical wall design & stress checks are computed outside NeqSim (+).")

    with c_right:
        n_active = len([c for c in project.fluid.components if c.amount > 0])
        n_cuts = len([c for c in project.fluid.characterization.tbp_cuts if c.amount > 0]) + (
            1 if (project.fluid.characterization.plus_fraction and project.fluid.characterization.plus_fraction.amount > 0) else 0
        )
        section_header("Project Summary & Readiness", right_text="No built-in presets")
        prop_row("Active Components / C7+", lambda: st.markdown(f"`{n_active} pure + {n_cuts} heavy`"), unit="count", value_kind="calc", pal=pal)
        prop_row("Thermodynamic Model", lambda: st.markdown(f"`{project.fluid.eos}`"), unit="EoS", value_kind="calc", pal=pal)
        prop_row("Pipe Sections / Fittings", lambda: st.markdown(f"`{len(project.sections)}`"), unit="items", value_kind="calc", pal=pal)
        st.info(
            "Build a custom fluid in **Properties -> Components** (or paste an Excel/CSV gas analysis), "
            "or open an existing project JSON via **Open** in the top bar."
        )
        summary_rows = [
            {"Step": label, "Status": state.replace("_", " ").title()}
            for nid, label in INPUT_SEQUENCE
            for state in [node_states.get(nid, "not_started")]
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True, height=280)

        with st.expander("Service Velocity Criteria & Design Check Limits (+)", expanded=False):
            vc = db.velocity_criteria
            vel_df = pd.DataFrame(
                [
                    {"Service": "Gas", "Min (m/s)": vc.gas_min_m_s, "Max (m/s)": vc.gas_max_m_s},
                    {"Service": "Liquid", "Min (m/s)": vc.liquid_min_m_s, "Max (m/s)": vc.liquid_max_m_s},
                    {"Service": "Multiphase", "Min (m/s)": vc.multiphase_min_m_s, "Max (m/s)": vc.multiphase_max_m_s},
                ]
            )
            ed_vel = st.data_editor(
                vel_df,
                hide_index=True,
                use_container_width=True,
                disabled=["Service"],
                key=f"db_vel_ed_{rev}",
                column_config={
                    "Min (m/s)": st.column_config.NumberColumn(min_value=0.0, max_value=50.0, format="%.2f"),
                    "Max (m/s)": st.column_config.NumberColumn(min_value=0.5, max_value=150.0, format="%.2f"),
                },
            )
            for _, vr in ed_vel.iterrows():
                srv = str(vr["Service"])
                vmin_v = float(vr["Min (m/s)"])
                vmax_v = float(vr["Max (m/s)"])
                if srv == "Gas":
                    vc.gas_min_m_s, vc.gas_max_m_s = vmin_v, vmax_v
                elif srv == "Liquid":
                    vc.liquid_min_m_s, vc.liquid_max_m_s = vmin_v, vmax_v
                else:
                    vc.multiphase_min_m_s, vc.multiphase_max_m_s = vmin_v, vmax_v

            l1, l2, l3 = st.columns(3)
            vc.max_rho_v2_pa = float(
                l1.number_input("Max rho*v^2 (kPa)", min_value=10.0, max_value=2000.0, value=float(round(vc.max_rho_v2_pa / 1000.0, 1)), step=10.0, key=f"db_rhov2_{rev}")
            ) * 1000.0
            vc.max_erosional_ratio = float(
                l2.number_input("Max v/v_e Ratio", min_value=0.2, max_value=2.0, value=float(vc.max_erosional_ratio), step=0.05, key=f"db_er_{rev}")
            )
            db.required_no_touch_hours = float(
                l3.number_input("Req. No-Touch (h)", min_value=0.5, max_value=120.0, value=float(db.required_no_touch_hours), step=1.0, key=f"db_nt_{rev}")
            )

            l4, l5, l6 = st.columns(3)
            db.slug_catcher_capacity_m3 = float(
                l4.number_input("Slug Catcher (m3)", min_value=0.1, max_value=5000.0, value=float(db.slug_catcher_capacity_m3), step=1.0, key=f"db_sc_{rev}")
            )
            db.inhibitor_capacity_kg_h = float(
                l5.number_input("Inhibitor Cap. (kg/h)", min_value=1.0, max_value=50000.0, value=float(db.inhibitor_capacity_kg_h), step=50.0, key=f"db_ic_{rev}")
            )
            min_p_disp = l6.number_input(
                f"Min Out P ({p_u})", min_value=0.1, max_value=50000.0,
                value=float(round(pressure_from_si(db.min_outlet_pressure_pa, p_u), 2)), step=1.0, key=f"db_moutp_{rev}"
            )
            db.min_outlet_pressure_pa = pressure_to_si(float(min_p_disp), p_u)

    render_next_step_bar("project", INPUT_SEQUENCE, node_states)


def _render_run_tab(
    project: ProjectConfig,
    units: UnitPreferences,
    issues: list,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render Simulation -> Run and solver view."""
    del pal
    cond = project.conditions
    p_u = units.pressure
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u

    section_header("Solver & Pipe Correlation", right_text=f"Flowsheet: {project.project_name}")

    # Compact flowsheet readiness summary strip (replaces st.metric)
    n_comps = len([c for c in project.fluid.components if c.amount > 0])
    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Fluid:</strong><span>{project.fluid.eos} ({n_comps} comps)</span></div>'
        f'<div class="wb-key-item"><strong>Inlet State:</strong><span>{pressure_from_si(cond.inlet_pressure_pa, p_u):.2f} {p_u}, '
        f'{temperature_from_si(cond.inlet_temperature_k, t_u):.2f} {t_disp}</span></div>'
        f'<div class="wb-key-item"><strong>Flow:</strong><span>{cond.flow_value:.4g} {cond.flow_unit}</span></div>'
        f'<div class="wb-key-item"><strong>Segments:</strong><span>{len(project.sections)}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    from core.advisor import advise_models

    advise_models = one_at_a_time(advise_models)

    model_opts = list(PIPE_MODEL_LABELS.keys())
    sel_model = prop_row(
        "Pressure-Drop Correlation",
        lambda: st.selectbox(
            "Pressure-Drop Correlation",
            options=model_opts,
            index=model_opts.index(cond.pipe_model) if cond.pipe_model in model_opts else 0,
            format_func=lambda k: PIPE_MODEL_LABELS[k],
            key=f"run_pipe_model_{rev}",
            label_visibility="collapsed",
        ),
        unit="1D model",
        required=True,
    )
    if sel_model != cond.pipe_model:
        cond.pipe_model = sel_model  # type: ignore[assignment]
        st.session_state["result_dirty"] = True
    st.caption(PIPE_MODEL_DESCRIPTIONS[cond.pipe_model])
    if cond.pipe_model == "PipeGray" and cond.thermal_mode != "ISOTHERMAL":
        gc1, gc2 = st.columns([3.0, 1.2])
        gc1.warning("Gray Wet-Gas Model (`PipeGray`) requires `ISOTHERMAL` thermal mode in NeqSim.")
        if gc2.button("Switch to ISOTHERMAL", key=f"btn_gray_iso_{rev}", use_container_width=True):
            cond.thermal_mode = "ISOTHERMAL"
            st.session_state["result_dirty"] = True
            st.rerun()

    c_opt1, c_opt2 = st.columns([1.0, 1.0], gap="medium")
    with c_opt1:
        k_opts = ["Crane", "Hooper 2-K", "Darby 3-K"]
        new_km = prop_row(
            "Fitting K Method",
            lambda: st.selectbox("K Method", options=k_opts, index=k_opts.index(cond.fitting_k_method), key=f"run_k_meth_{rev}", label_visibility="collapsed"),
            unit="method",
        )
        if new_km != cond.fitting_k_method:
            cond.fitting_k_method = new_km  # type: ignore[assignment]
            st.session_state["result_dirty"] = True
    with c_opt2:
        new_eff = prop_row(
            "Single-Phase Efficiency",
            lambda: st.number_input("Efficiency", min_value=0.50, max_value=1.0, value=float(cond.single_phase_efficiency), step=0.01, format="%.2f", key=f"run_eff_{rev}", label_visibility="collapsed"),
            unit="E (-)",
        )
        if abs(new_eff - cond.single_phase_efficiency) > 1e-6:
            cond.single_phase_efficiency = float(new_eff)
    adap = st.checkbox("Adaptive Axial Increments", value=bool(cond.adaptive_increments), key=f"run_adap_{rev}")
    if adap != cond.adaptive_increments:
        cond.adaptive_increments = bool(adap)
        st.session_state["result_dirty"] = True

    if project.fluid.components and not has_blocking_errors(issues):
        adv = advise_models(
            project.fluid.components,
            cond.inlet_temperature_k,
            cond.inlet_pressure_pa,
            project.sections,
            fluid_basis=project.fluid.basis,
            current_eos=project.fluid.eos,
            check_critical=False,
            thermal_mode=cond.thermal_mode,
        )
        top_pipe = adv.recommended_pipe_models[0] if adv.recommended_pipe_models else "PipeBeggsAndBrills"
        pipe_secs_only = [s for s in project.sections if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")]
        max_ang_disp = max((abs(s.angle_deg) for s in pipe_secs_only), default=0.0)
        rec_c1, rec_c2 = st.columns([3.0, 1.2], gap="small")
        with rec_c1:
            ranked_txt = "  >  ".join(PIPE_MODEL_LABELS.get(m, m) for m in adv.recommended_pipe_models)
            st.info(
                f"**Recommended model for your layout** "
                f"({len(pipe_secs_only)} pipe section(s), max angle {max_ang_disp:.1f} deg, "
                f"{pressure_from_si(cond.inlet_pressure_pa, p_u):.1f} {p_u}, {cond.thermal_mode}):\n\n"
                f"**Ranking:** {ranked_txt}\n\n"
                f"{adv.pipe_model_advice}"
            )
        with rec_c2:
            if top_pipe != cond.pipe_model:
                if st.button(
                    "Apply Recommended",
                    use_container_width=True,
                    key=f"btn_apply_rec_pm_{rev}",
                ):
                    cond.pipe_model = top_pipe  # type: ignore[assignment]
                    if top_pipe == "PipeGray" and cond.thermal_mode != "ISOTHERMAL":
                        cond.thermal_mode = "ISOTHERMAL"
                    st.session_state["result_dirty"] = True
                    st.rerun()
            else:
                st.success("Recommended model active")
            with st.expander("Flow assurance notes", expanded=False):
                st.caption(f"**Materials:** {adv.material_advice}")
                if adv.module_guidance:
                    st.caption(" | ".join(f"{k.title()}: {v}" for k, v in adv.module_guidance.items()))

    section_header("Pre-Run Validation Summary")
    blocking = has_blocking_errors(issues)
    if blocking:
        err_msgs = [f"[{i.category}] {i.message}" for i in issues if i.level == "error"]
        st.error("Run blocked: resolve required input errors before solving — " + " | ".join(err_msgs))

    val_rows = [
        {
            "Severity": i.level.upper(),
            "Category": i.category,
            "Message": i.message,
        }
        for i in issues
    ]
    st.dataframe(pd.DataFrame(val_rows), use_container_width=True, hide_index=True, height=165)

    b_run, b_mesh, _ = st.columns([1.2, 1.4, 1.6])
    with b_run:
        run_clicked = st.button(
            "Run Simulation",
            type="primary",
            disabled=blocking,
            use_container_width=True,
            key="btn_run_sim",
        )
    with b_mesh:
        mesh_clicked = st.button(
            "Mesh Convergence Check",
            disabled=blocking,
            use_container_width=True,
            key="btn_run_mesh",
        )

    if mesh_clicked:
        with st.spinner("Running mesh convergence sweep (n = 1..50)..."):
            mres = run_mesh_convergence(project)
        st.session_state["mesh_check_result"] = mres
        append_run_log("Info", "I-105", f"Mesh check: {mres.note}")
        st.info(mres.note)
        mesh_df = pd.DataFrame(
            [
                {
                    "Increments (n)": pt.n_increments,
                    f"dP ({p_u})": round(pressure_from_si(pt.total_dp_pa, p_u), 4),
                    "Rel Change (%)": round(pt.rel_change_pct, 3) if pt.rel_change_pct is not None else None,
                }
                for pt in mres.points
            ]
        )
        st.dataframe(mesh_df, use_container_width=True, hide_index=True)

    if run_clicked:
        execute_simulation(project, units)
        res = st.session_state.get("sim_result")
        if res and res.success:
            st.session_state["active_nav"] = "res_summary"
            st.rerun()
        elif res:
            st.error(f"Simulation failed: {res.error_message}")
            if res.error_details:
                with st.expander("Technical Error Details"):
                    st.code(res.error_details, language="text")


if __name__ == "__main__":
    main()
