"""Engineering Workbench application shell: Title bar, Command bar, Navigator tree, Help dialog."""

from __future__ import annotations

import hashlib
import html
from datetime import datetime
from pathlib import Path

import streamlit as st

from app.widgets import NODE_MARKER_TEXT, append_run_log
from core.checks import has_blocking_errors
from core.fluids import EOS_CATALOG
from core.hosted import is_hosted_env, one_at_a_time
from core.pipeline import run_pipeline_simulation as _run_pipeline_simulation

run_pipeline_simulation = one_at_a_time(_run_pipeline_simulation)
from core.results import (
    ProjectConfig,
    SimulationResult,
    ValidationIssue,
    load_project_json,
    new_empty_project,
)
from core.units import (
    DIAMETER_UNITS,
    FLOW_UNITS,
    LENGTH_UNITS,
    PRESSURE_UNITS,
    TEMP_UNITS,
    UnitPreferences,
    pressure_from_si,
    temperature_from_si,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PROJECTS_DIR = ROOT_DIR / "projects"

# Exact ordered left-tree definition (causal flow-assurance workflow:
# Fluid + P/T/Flow -> Flash & Envelope -> Pipeline Layout -> Select Model & Run)
NAV_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Project", [("project", "Project setup")]),
    (
        "Fluid & Conditions",
        [
            ("prop_components", "Components & composition"),
            ("prop_char", "Heavy ends (C7+)"),
            ("pipe_conditions", "Pressure, T & flow"),
            ("prop_thermo", "Thermodynamic model"),
            ("prop_feed", "Flash & phase envelope"),
            ("prop_black_oil", "Black-oil PVT"),
        ],
    ),
    (
        "Pipeline Layout",
        [
            ("pipe_sections", "Sections & elevation"),
            ("pipe_terrain", "Terrain import (RDP)"),
            ("pipe_material", "Pipe material & wall"),
            ("pipe_insulation", "Insulation & ambient"),
            ("pipe_fittings", "Fittings"),
        ],
    ),
    ("Model & Run", [("sim_run", "Select model & run")]),
    (
        "Results",
        [
            ("res_summary", "Summary & stream table"),
            ("res_profiles", "Profiles"),
            ("res_phase", "Phase & hydrate"),
            ("res_mechanical", "Mechanical design"),
            ("res_inventory", "Liquid inventory"),
        ],
    ),
    (
        "Flow assurance",
        [
            ("fa_hydrates", "Hydrates & inhibitor"),
            ("fa_corrosion", "Corrosion"),
            ("fa_slugging", "Slugging & velocity"),
            ("fa_erosion", "Sand erosion"),
            ("fa_deposits", "Scale & asphaltenes"),
            ("fa_cooldown", "Cooldown & shutdown"),
        ],
    ),
    (
        "Studies",
        [
            ("ana_sizing", "Pipe sizing"),
            ("ana_deliverability", "Deliverability / turndown"),
            ("ana_tornado", "Tornado sensitivity"),
            ("ana_montecarlo", "Monte Carlo"),
        ],
    ),
]

INPUT_SEQUENCE: list[tuple[str, str]] = [
    ("prop_components", "Components & composition"),
    ("pipe_conditions", "Pressure, T & flow"),
    ("prop_thermo", "Thermodynamic model"),
    ("prop_feed", "Flash & phase envelope"),
    ("pipe_sections", "Sections & elevation"),
    ("pipe_material", "Pipe material & wall"),
    ("pipe_insulation", "Insulation & ambient"),
    ("pipe_fittings", "Fittings"),
    ("sim_run", "Select model & run"),
]

LEGACY_NAV_MAP = {
    "fluid": "prop_components",
    "conditions": "pipe_conditions",
    "pipe": "pipe_sections",
    "run": "sim_run",
    "results": "res_summary",
    "studies": "ana_montecarlo",
    "res_design_check": "res_summary",
    "ana_cases": "ana_sizing",
    "ana_scenarios": "res_summary",
}


def resolve_active_nav() -> str:
    raw = str(st.session_state.get("active_nav", "prop_components"))
    mapped = LEGACY_NAV_MAP.get(raw, raw)
    valid = {nid for _, items in NAV_GROUPS for nid, _ in items}
    if mapped not in valid:
        mapped = "prop_components"
    st.session_state["active_nav"] = mapped
    return mapped


def compute_project_input_hash(project: ProjectConfig) -> str:
    """Return a short deterministic hash of all engineering inputs for stale-result detection."""
    payload = project.model_dump_json(exclude={"project_name"})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_project_into_state(new_project: ProjectConfig, source_label: str = "Loaded project") -> None:
    """Replace active project cleanly, bump revision key, and clear stale caches."""
    st.session_state["project"] = new_project.model_copy(deep=True)
    st.session_state["project_rev"] = int(st.session_state.get("project_rev", 0)) + 1
    st.session_state["sim_result"] = None
    st.session_state["result_dirty"] = False
    st.session_state["file_modified"] = False
    for k in (
        "last_flash_sig",
        "last_flash_res",
        "last_env_res",
        "results_env_sig",
        "results_env_res",
        "last_sanity_sig",
        "last_sanity_comp",
        "last_bb_ref",
        "last_all_models",
        "last_all_models_sig",
        "last_eos_agreement",
        "last_hydrate",
        "last_hydrate_envelope",
        "last_corrosion",
        "last_corr_env",
        "last_scale_res",
        "last_design_check",
        "last_design_check_sig",
        "last_mechanical",
        "last_sizing",
        "last_sizing_hm",
        "last_cases",
        "last_tornado",
        "last_sweep",
        "last_uncertainty",
        "measured_comp",
    ):
        st.session_state.pop(k, None)
    st.session_state["pending_migration_warnings"] = list(getattr(new_project, "migration_warnings", []))
    for _mw in st.session_state["pending_migration_warnings"]:
        append_run_log("Warning", "W-025", _mw)
    append_run_log("Info", "I-010", f"{source_label}: {new_project.project_name} ({new_project.fluid.eos}, {len(new_project.sections)} sections)")


def compute_node_states(
    project: ProjectConfig,
    issues: list[ValidationIssue],
    sim_res: SimulationResult | None,
) -> dict[str, str]:
    """Compute workbench status token for every navigator tree node."""
    dirty = bool(st.session_state.get("result_dirty", False))
    has_comps = any(c.amount > 0 for c in project.fluid.components)
    has_heavy = bool(
        any(c.amount > 0 for c in project.fluid.characterization.tbp_cuts)
        or (project.fluid.characterization.plus_fraction and project.fluid.characterization.plus_fraction.amount > 0)
    )
    has_active_comps = has_comps or has_heavy
    fluid_err = any(i.level == "error" and i.category == "Fluid" for i in issues)
    cond_err = any(i.level == "error" and i.category == "Conditions" for i in issues)
    pipe_err = any(i.level == "error" and i.category == "Pipe" for i in issues)

    eos_ok = project.fluid.eos in EOS_CATALOG
    plus_amt = float(project.fluid.characterization.plus_fraction.amount) if project.fluid.characterization.plus_fraction else 0.0
    total_amt = (
        sum(c.amount for c in project.fluid.components if c.amount > 0)
        + sum(c.amount for c in project.fluid.characterization.tbp_cuts if c.amount > 0)
        + max(0.0, plus_amt)
    )
    feed_ok = has_active_comps and not fluid_err and (
        project.fluid.basis == "flow" or abs(total_amt - 100.0) <= 5.0
    )

    pipe_sections_list = [s for s in project.sections if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")]
    fittings_list = [s for s in project.sections if s.section_type in ("Elbow 90 deg", "Generic fitting (K only)")]

    has_res = sim_res is not None and sim_res.success
    res_state = "results_stale" if (has_res and dirty) else ("results_ok" if has_res else "not_started")

    if has_blocking_errors(issues):
        run_state = "incomplete"
    elif has_res and not dirty:
        run_state = "results_ok"
    elif has_res and dirty:
        run_state = "results_stale"
    else:
        run_state = "complete"

    return {
        "project": "complete" if project.project_name.strip() else "incomplete",
        "prop_components": "complete" if (len(project.fluid.components) > 0 or has_heavy) else "incomplete",
        "prop_char": "complete" if has_heavy else "not_started",
        "prop_thermo": "complete" if eos_ok else "incomplete",
        "prop_feed": "complete" if feed_ok else "incomplete",
        "prop_black_oil": "not_started",
        "pipe_conditions": "complete" if not cond_err else "incomplete",
        "pipe_sections": "complete" if (len(pipe_sections_list) > 0 and not pipe_err) else "incomplete",
        "pipe_terrain": "not_started",
        "pipe_material": "complete" if len(pipe_sections_list) > 0 else "not_started",
        "pipe_insulation": "complete" if project.insulation.use_multilayer_u else "not_started",
        "pipe_fittings": "complete" if len(fittings_list) > 0 else "not_started",
        "sim_run": run_state,
        "fa_hydrates": "results_ok" if (st.session_state.get("last_hydrate") and st.session_state["last_hydrate"].available) else "not_started",
        "fa_corrosion": "results_ok" if (st.session_state.get("last_corrosion") and st.session_state["last_corrosion"].available) else "not_started",
        "fa_slugging": res_state,
        "fa_erosion": res_state,
        "fa_deposits": "results_ok" if (st.session_state.get("last_scale_res") and st.session_state["last_scale_res"].available) else "not_started",
        "fa_cooldown": res_state,
        "res_design_check": res_state,
        "res_summary": res_state,
        "res_profiles": res_state,
        "res_phase": res_state,
        "res_mechanical": "complete" if (len(pipe_sections_list) > 0 and has_res) else "not_started",
        "res_inventory": res_state,
        "ana_sizing": "results_ok" if st.session_state.get("last_sizing") else "not_started",
        "ana_cases": "results_ok" if st.session_state.get("last_cases") else "not_started",
        "ana_deliverability": "results_ok" if st.session_state.get("last_sweep") else "not_started",
        "ana_tornado": "results_ok" if st.session_state.get("last_tornado") else "not_started",
        "ana_montecarlo": "results_ok" if st.session_state.get("last_uncertainty") else "not_started",
        "ana_scenarios": "results_ok" if st.session_state.get("saved_scenarios") else "not_started",
    }


def render_title_bar(
    project: ProjectConfig,
    units: UnitPreferences,
    state_label: str,
    pal: dict[str, str],
) -> None:
    """Render dense flat title bar with project name and active unit system."""
    u_short = f"{units.pressure}, {units.temperature}, {project.conditions.flow_unit}, {units.length}, {units.diameter}"
    state_clr = {
        "Results Available": pal["ok"],
        "Results Out of Date": pal["warn"],
        "Required Input Incomplete": pal["err"],
    }.get(state_label, pal["accent"])

    st.markdown(
        f'<div class="wb-titlebar">'
        f'<div class="wb-title-left">Multiphase Pipeline Studio &mdash; '
        f'<span style="color:{pal["accent"]};">{html.escape(project.project_name or "Untitled")}</span></div>'
        f'<div style="display:flex;align-items:center;gap:12px;">'
        f'<span class="wb-title-meta">Units: {html.escape(u_short)}</span>'
        f'<span class="wb-badge" style="border-left:3px solid {state_clr};">{html.escape(state_label)}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def execute_simulation(project: ProjectConfig, units: UnitPreferences) -> None:
    """Execute pipeline simulation cleanly and record timestamped run logs."""
    p_u = units.pressure
    t_u = units.temperature
    with st.spinner("Solving multiphase pipeline in NeqSim..."):
        res = run_pipeline_simulation(project)
    st.session_state["sim_result"] = res
    st.session_state["result_dirty"] = False
    st.session_state["last_run_ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if res.success:
        append_run_log(
            "Info",
            "I-100",
            f"Run solved ({project.fluid.eos}, {project.conditions.pipe_model}): "
            f"dP={pressure_from_si(res.total_dp_pa, p_u):.3f} {p_u}, "
            f"Tout={temperature_from_si(res.outlet_temperature_k, t_u):.2f} {t_u}, "
            f"max HL={res.max_holdup:.4f}.",
        )
    else:
        append_run_log("Error", "E-900", f"Solver failed: {res.error_message}")


def render_command_bar(
    project: ProjectConfig,
    units: UnitPreferences,
    blocking: bool,
    sim_res: SimulationResult | None,
) -> UnitPreferences:
    """Render flat workbench command toolbar: Run, Reset, Open, Save, Units, Help, Theme."""
    del sim_res
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    updated_units = units
    c_run, c_rst, c_open, c_save, c_unit, c_help, c_thm = st.columns(
        [0.85, 1.05, 0.85, 0.85, 0.85, 0.72, 0.83]
    )

    with c_run:
        if st.button(
            "Run",
            type="primary",
            disabled=blocking,
            width="stretch",
            key="cmd_run",
            help="Solve full multiphase pipeline simulation" if not blocking else "Blocked: fix required input errors first",
        ):
            execute_simulation(project, units)
            st.session_state["active_nav"] = "res_summary"
            st.rerun()

    with c_rst:
        if st.button("New / Reset", width="stretch", key="cmd_reset", help="Start a clean empty project (no components)"):
            load_project_into_state(new_empty_project(), "Initialized empty project")
            st.rerun()

    with c_open:
        with st.popover("Open", width="stretch"):
            saved_files = [f.name for f in sorted(PROJECTS_DIR.glob("*.json")) if f.name != "custom_fluid.json"]
            if saved_files:
                sel_file = st.selectbox("Example / Saved Project", options=saved_files, key="cmd_open_file")
                if st.button("Open Selected File", width="stretch", key="cmd_open_file_btn"):
                    raw = (PROJECTS_DIR / sel_file).read_text(encoding="utf-8")
                    load_project_into_state(load_project_json(raw), f"Opened projects/{sel_file}")
                    st.rerun()
            st.divider()
            up_json = st.file_uploader("Upload Project JSON", type=["json"], key="cmd_upload_json")
            if up_json is not None and st.button("Load Uploaded JSON", width="stretch", key="cmd_load_up_btn"):
                try:
                    loaded = load_project_json(up_json.getvalue().decode("utf-8"))
                    load_project_into_state(loaded, f"Opened {up_json.name}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Invalid project JSON: {exc}")

    with c_save:
        with st.popover("Save", width="stretch"):
            is_hosted = is_hosted_env()
            slug = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in project.project_name.strip().lower()).strip("_") or "pipeline_project"
            if not is_hosted:
                if st.button("Save to projects/", width="stretch", key="cmd_save_local"):
                    out_path = PROJECTS_DIR / f"{slug}.json"
                    out_path.write_text(project.model_dump_json(indent=2), encoding="utf-8")
                    st.session_state["file_modified"] = False
                    append_run_log("Info", "I-020", f"Saved projects/{out_path.name}")
                    st.success(f"Saved projects/{out_path.name}")
            else:
                st.caption("Public deployment: use Download JSON below (server folder save disabled to keep user files private).")
            st.download_button(
                "Download Project JSON",
                data=project.model_dump_json(indent=2).encode("utf-8"),
                file_name=f"{slug}.json",
                mime="application/json",
                width="stretch",
                key="cmd_dl_json",
            )

    with c_unit:
        with st.popover("Units", width="stretch"):
            u_p = st.selectbox("Pressure", list(PRESSURE_UNITS), index=list(PRESSURE_UNITS).index(units.pressure), key="cmd_u_p")
            u_t = st.selectbox("Temperature", list(TEMP_UNITS), index=list(TEMP_UNITS).index(units.temperature), key="cmd_u_t")
            u_f = st.selectbox(
                "Flow basis",
                list(FLOW_UNITS),
                index=list(FLOW_UNITS).index(project.conditions.flow_unit if project.conditions.flow_unit in FLOW_UNITS else "kg/s"),
                key="cmd_u_f",
            )
            u_l = st.selectbox("Length / Elev", list(LENGTH_UNITS), index=list(LENGTH_UNITS).index(units.length), key="cmd_u_l")
            u_d = st.selectbox("Diameter", list(DIAMETER_UNITS), index=list(DIAMETER_UNITS).index(units.diameter), key="cmd_u_d")
            if u_f != project.conditions.flow_unit:
                project.conditions.flow_unit = u_f  # type: ignore[assignment]
                st.session_state["result_dirty"] = True
            if (u_p, u_t, u_f, u_l, u_d) != (units.pressure, units.temperature, units.flow, units.length, units.diameter):
                updated_units = UnitPreferences(pressure=u_p, temperature=u_t, flow=u_f, length=u_l, diameter=u_d)

    with c_help:
        if st.button("Help", width="stretch", key="cmd_help"):
            st.session_state["show_help_dialog"] = True

    with c_thm:
        is_dark = bool(st.session_state.get("dark_mode", False))
        lbl = "Light UI" if is_dark else "Dark UI"
        if st.button(lbl, width="stretch", key="cmd_theme"):
            st.session_state["dark_mode"] = not is_dark
            st.rerun()

    return updated_units


def render_navigator_tree(
    active_nav: str,
    node_states: dict[str, str],
) -> None:
    """Render structured left workbench navigator tree with status markers."""
    with st.sidebar:
        st.markdown(
            '<div style="font-size:12px;font-weight:700;padding:2px 2px 4px 2px;'
            'border-bottom:1px solid #BFBFBF;">Simulation Navigator</div>',
            unsafe_allow_html=True,
        )
        for group_name, items in NAV_GROUPS:
            st.markdown(f'<div class="wb-nav-group">{html.escape(group_name)}</div>', unsafe_allow_html=True)
            for nid, label in items:
                st_code = node_states.get(nid, "not_started")
                marker = NODE_MARKER_TEXT.get(st_code, "[ ]")
                is_active = nid == active_nav
                if st.button(
                    f"{marker} {label}",
                    key=f"nav_tree_{nid}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["active_nav"] = nid
                    st.rerun()

        st.markdown(
            '<div style="margin-top:10px;padding-top:6px;border-top:1px solid #BFBFBF;'
            'font-size:10.5px;color:#525252;line-height:1.4;">'
            '<strong>Markers:</strong> [+] Complete | [!] Incomplete | [*] Solved | [~] Stale | [ ] Idle<br><br>'
            'Developer: Meet Pandya'
            '</div>',
            unsafe_allow_html=True,
        )


def render_help_panel_if_open() -> None:
    """Render concise technical Help & Equation Reference modal or container when triggered."""
    if not st.session_state.get("show_help_dialog", False):
        return

    def _draw_help_body() -> None:
        st.markdown(
            "**Workflow:** Define components and inlet **Pressure, T & flow**, choose EoS and run **Flash & phase envelope**, "
            "build your **Pipeline Layout** (sections, angles, wall, insulation, fittings), then go to **Model & Run** to pick the recommended pipe correlation and solve."
        )
        st.markdown(
            "**Status Markers:** `[+]` Input complete | `[!]` Required input missing/invalid | `[*]` Results current | `[~]` Inputs changed after run | `[ ]` Not started."
        )
        st.markdown(
            "**Color Semantics:** Blue numbers indicate user-entered specifications; Black indicates calculated read-only outputs; "
            "Grey indicates inactive/default values; Red border indicates an out-of-range specification."
        )
        st.markdown(
            "**Physical Closures & Disclaimers:**\n"
            "- Multiphase pipe correlations solve in NeqSim (`PipeBeggsAndBrills` default with Haaland 1983 friction).\n"
            "- Terms marked with a dagger (`†`) — section dP decomposition, Crane fitting losses, liquid inventory, flow-map boundaries, and Monte Carlo quantiles — are computed outside NeqSim."
        )
        st.markdown(
            "**Benchmark Summary & Model Limits (`docs/VALIDATION.md`):**\n"
            "- **Single-phase smooth pipe (McKeon 2004 Superpipe, n=18):** `~1.1%` Darcy `f` MAPE (`100%` within `±5%`).\n"
            "- **Vertical 3-phase (TUFFP / OSTI 940760, 401 cases):** Beggs & Brill `~20.4%` MAPE.\n"
            "- **Horizontal / slug 3-phase (OSTI 940760):** Beggs & Brill `~233%` MAPE (438 cases) / `~93%` MAPE in Hall slug flow (107 cases). Always compare models and calibrate to field data before final design.\n"
            "- **Intermittent over-prediction (Tengesdal 2002, 55 runs):** Beggs & Brill flagged `8/15` stable flowline and `9/15` stable riser runs as `INTERMITTENT`."
        )
        if st.button("Close Help", type="primary", key="btn_close_help"):
            st.session_state["show_help_dialog"] = False
            st.rerun()

    if hasattr(st, "dialog"):
        @st.dialog("Workbench Help & Reference", width="large")
        def _dlg():
            _draw_help_body()
        _dlg()
    else:
        with st.expander("Workbench Help & Reference", expanded=True):
            _draw_help_body()
