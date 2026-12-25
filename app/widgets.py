"""Reusable Engineering Workbench UI primitives (prop_row, headers, stream tables, dock, status bar)."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Callable

import pandas as pd
import streamlit as st

from core.results import ProjectConfig, SimulationResult, ValidationIssue
from core.units import (
    UnitPreferences,
    flow_from_kg_s,
    length_from_si,
    pressure_from_si,
    temperature_from_si,
)

# Plain-text status markers (zero emoji)
NODE_MARKER_TEXT = {
    "not_started": "[ ]",
    "incomplete": "[!]",
    "complete": "[+]",
    "results_ok": "[*]",
    "results_stale": "[~]",
}

NODE_MARKER_COLORS = {
    "not_started": "#737373",
    "incomplete": "#B91C1C",
    "complete": "#15803D",
    "results_ok": "#005A9E",
    "results_stale": "#B45309",
}


def status_marker(state: str, pal: dict[str, str] | None = None, text: str = "") -> str:
    """Return HTML span for a crisp CSS square status marker (zero emoji)."""
    color = NODE_MARKER_COLORS.get(state, "#737373")
    if pal and state == "incomplete":
        color = pal["err"]
    elif pal and state == "complete":
        color = pal["ok"]
    elif pal and state == "results_ok":
        color = pal["accent"]
    elif pal and state == "results_stale":
        color = pal["warn"]
    label_html = f" <span>{html.escape(text)}</span>" if text else ""
    return (
        f'<span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;font-weight:600;">'
        f'<span style="display:inline-block;width:8px;height:8px;background:{color};border-radius:1px;"></span>'
        f'{label_html}</span>'
    )


def section_header(title: str, subtitle: str = "", right_text: str = "") -> None:
    """Render flat steel-grey engineering panel header bar."""
    right = right_text or subtitle
    st.markdown(
        f'<div class="wb-sec-hdr">'
        f'<span class="wb-sec-hdr-title">{html.escape(title)}</span>'
        f'<span class="wb-sec-hdr-sub">{html.escape(right)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def prop_row(
    label: str,
    render_value: Callable[[], Any],
    unit: str = "",
    render_unit: Callable[[], Any] | None = None,
    required: bool = False,
    value_kind: str = "user",
    error: str = "",
    help_text: str = "",
    pal: dict[str, str] | None = None,
) -> Any:
    """Render single-line dense property row: Label | Value | Unit, with inline range validation."""
    del value_kind  # Applied consistently via workbench CSS & semantics legend
    del pal
    req_html = '<span class="wb-prop-req">*</span>' if required else ""
    title_attr = f' title="{html.escape(help_text)}"' if help_text else ""

    c_lbl, c_val, c_unit = st.columns([1.85, 1.55, 0.90], vertical_alignment="center")
    with c_lbl:
        st.markdown(
            f'<div class="wb-prop-lbl"{title_attr}>{html.escape(label)}{req_html}</div>',
            unsafe_allow_html=True,
        )
    with c_val:
        result = render_value()
    with c_unit:
        if render_unit is not None:
            render_unit()
        elif unit:
            st.markdown(
                f'<div class="wb-prop-unit">{html.escape(unit)}</div>',
                unsafe_allow_html=True,
            )
    if error:
        st.markdown(f'<div class="wb-prop-err">{html.escape(error)}</div>', unsafe_allow_html=True)
    return result


def render_input_legend(pal: dict[str, str]) -> None:
    """Render concise HYSYS-style color-semantics legend at the bottom of input views."""
    st.markdown(
        f'<div class="wb-legend">'
        f'<span><strong style="color:{pal["val_user"]};">Blue text</strong>: User input</span>'
        f'<span><strong style="color:{pal["val_calc"]};">Black text</strong>: Calculated / Read-only</span>'
        f'<span><strong style="color:{pal["val_default"]};">Grey text</strong>: Default / Inactive</span>'
        f'<span><strong style="color:{pal["val_err"]};">Red rule</strong>: Invalid / Out of range</span>'
        f'<span><strong style="color:{pal["err"]};">*</strong> Required field</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_next_step_bar(
    current_node: str,
    ordered_input_nodes: list[tuple[str, str]],
    node_states: dict[str, str],
) -> None:
    """Render compact footer bar with 'Next' button advancing to the next incomplete input or Run."""
    incomplete = [
        (nid, lbl)
        for nid, lbl in ordered_input_nodes
        if nid != current_node and node_states.get(nid) in ("incomplete", "not_started")
    ]
    if incomplete:
        target_id, target_lbl = incomplete[0]
        btn_text = f"Next incomplete: {target_lbl} >"
    else:
        ids = [nid for nid, _ in ordered_input_nodes]
        if current_node in ids and ids.index(current_node) + 1 < len(ids):
            target_id, target_lbl = ordered_input_nodes[ids.index(current_node) + 1]
            btn_text = f"Next: {target_lbl} >"
        else:
            target_id, target_lbl = "sim_run", "Run and solver"
            btn_text = "Next: Run and solver >"

    c_sp, c_btn = st.columns([3.0, 1.35])
    with c_sp:
        st.caption(f"Target step: {target_lbl}")
    with c_btn:
        if st.button(btn_text, key=f"next_btn_{current_node}", use_container_width=True):
            st.session_state["active_nav"] = target_id
            st.rerun()


def key_results_strip(result: SimulationResult, units: UnitPreferences) -> None:
    """Render dense horizontal summary readout strip replacing rounded KPI cards."""
    p_u = units.pressure
    t_u = units.temperature
    l_u = units.length
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    er_txt = f"{result.max_erosional_ratio:.2f}" if result.max_erosional_ratio is not None else "N/A"
    items = [
        ("Total dP", f"{pressure_from_si(result.total_dp_pa, p_u):.2f} {p_u}"),
        ("Outlet P", f"{pressure_from_si(result.outlet_pressure_pa, p_u):.2f} {p_u}"),
        ("Outlet T", f"{temperature_from_si(result.outlet_temperature_k, t_u):.2f} {t_disp}"),
        ("Max Holdup", f"{result.max_holdup:.3f} @ {length_from_si(result.max_holdup_distance_m, l_u):.0f} {l_u}"),
        ("Regime", result.dominant_flow_regime.replace("_", " ").title()),
        ("Max v/v_e", er_txt),
        ("Length", f"{length_from_si(result.total_length_m, l_u):.0f} {l_u}"),
    ]
    spans = "".join(
        f'<div class="wb-key-item"><strong>{html.escape(k)}:</strong><span>{html.escape(v)}</span></div>'
        for k, v in items
    )
    st.markdown(f'<div class="wb-key-strip">{spans}</div>', unsafe_allow_html=True)


def stream_table(
    project: ProjectConfig,
    result: SimulationResult,
    units: UnitPreferences,
) -> None:
    """Render Material Stream Workbook table (rows = property+units, cols = Feed (Inlet) | Product (Outlet))."""
    p_u = units.pressure
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    f_u = project.conditions.flow_unit

    n_in = result.nodes[0]
    n_out = result.nodes[-1]

    # Mixture molar mass at inlet/outlet estimate from density or flash mass_flow
    mass_flow = result.mass_flow_kg_s
    mw_approx = getattr(st.session_state.get("last_flash_res"), "molar_mass_kg_mol", None)

    def _fmt_flow(m_kg_s: float) -> str:
        if f_u == "kg/s":
            return f"{m_kg_s:.4f}"
        if f_u == "kg/h":
            return f"{m_kg_s * 3600.0:.2f}"
        if mw_approx and mw_approx > 0:
            return f"{flow_from_kg_s(m_kg_s, f_u, mw_approx):.2f}"
        return f"{m_kg_s:.4f} kg/s"

    rows = [
        {"Property": "Pressure", "Units": p_u, "Feed (Inlet)": round(pressure_from_si(n_in.pressure_pa, p_u), 3), "Product (Outlet)": round(pressure_from_si(n_out.pressure_pa, p_u), 3)},
        {"Property": "Temperature", "Units": t_disp, "Feed (Inlet)": round(temperature_from_si(n_in.temperature_k, t_u), 2), "Product (Outlet)": round(temperature_from_si(n_out.temperature_k, t_u), 2)},
        {"Property": f"Total Flow ({f_u})", "Units": f_u, "Feed (Inlet)": _fmt_flow(mass_flow), "Product (Outlet)": _fmt_flow(mass_flow)},
        {"Property": "Mass Flow Rate", "Units": "kg/s", "Feed (Inlet)": round(mass_flow, 4), "Product (Outlet)": round(mass_flow, 4)},
        {"Property": "Vapor Mole Fraction", "Units": "-", "Feed (Inlet)": round(n_in.phase_frac_gas, 4), "Product (Outlet)": round(n_out.phase_frac_gas, 4)},
        {"Property": "Oil Mole Fraction", "Units": "-", "Feed (Inlet)": round(n_in.phase_frac_oil, 4), "Product (Outlet)": round(n_out.phase_frac_oil, 4)},
        {"Property": "Aqueous Mole Fraction", "Units": "-", "Feed (Inlet)": round(n_in.phase_frac_aq, 4), "Product (Outlet)": round(n_out.phase_frac_aq, 4)},
        {"Property": "Liquid Holdup (In-Situ)", "Units": "-", "Feed (Inlet)": round(n_in.liquid_holdup, 4), "Product (Outlet)": round(n_out.liquid_holdup, 4)},
        {"Property": "Mixture Density", "Units": "kg/m³", "Feed (Inlet)": round(n_in.rho_mix_kg_m3, 2), "Product (Outlet)": round(n_out.rho_mix_kg_m3, 2)},
        {"Property": "Mixture Velocity", "Units": "m/s", "Feed (Inlet)": round(n_in.v_mix_m_s, 3), "Product (Outlet)": round(n_out.v_mix_m_s, 3)},
        {"Property": "Superficial Gas Velocity", "Units": "m/s", "Feed (Inlet)": round(n_in.v_sg_m_s, 3), "Product (Outlet)": round(n_out.v_sg_m_s, 3)},
        {"Property": "Superficial Liquid Velocity", "Units": "m/s", "Feed (Inlet)": round(n_in.v_sl_m_s, 3), "Product (Outlet)": round(n_out.v_sl_m_s, 3)},
        {"Property": "Mixture Viscosity", "Units": "mPa·s", "Feed (Inlet)": round(n_in.mu_mix_pa_s * 1000.0, 4), "Product (Outlet)": round(n_out.mu_mix_pa_s * 1000.0, 4)},
    ]
    df = pd.DataFrame(rows)
    df["Feed (Inlet)"] = df["Feed (Inlet)"].astype(str)
    df["Product (Outlet)"] = df["Product (Outlet)"].astype(str)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        height=392,
        column_config={
            "Property": st.column_config.TextColumn("Property", width=190),
            "Units": st.column_config.TextColumn("Units", width=70),
            "Feed (Inlet)": st.column_config.TextColumn("Feed (Inlet)", width=130),
            "Product (Outlet)": st.column_config.TextColumn("Product (Outlet)", width=130),
        },
    )


def stream_composition_table(project: ProjectConfig, result: SimulationResult) -> None:
    """Render component molar composition table at Feed and Product."""
    active = [c for c in project.fluid.components if c.amount > 0]
    total = sum(c.amount for c in active) or 1.0
    n_in = result.nodes[0]
    n_out = result.nodes[-1]
    rows = []
    for c in active:
        feed_pct = (c.amount / total) * 100.0 if project.fluid.basis != "flow" else (c.amount / total) * 100.0
        # Weighted phase sum if node breakdown exists
        in_val = None
        out_val = None
        if n_in.phase_comp_x:
            in_val = sum(
                (n_in.phase_frac_gas if ph == "gas" else (n_in.phase_frac_oil if ph == "oil" else n_in.phase_frac_aq))
                * comps.get(c.name, 0.0)
                for ph, comps in n_in.phase_comp_x.items()
            ) * 100.0
        if n_out.phase_comp_x:
            out_val = sum(
                (n_out.phase_frac_gas if ph == "gas" else (n_out.phase_frac_oil if ph == "oil" else n_out.phase_frac_aq))
                * comps.get(c.name, 0.0)
                for ph, comps in n_out.phase_comp_x.items()
            ) * 100.0
        rows.append(
            {
                "Component": c.name,
                f"Specified ({project.fluid.basis})": round(c.amount, 4),
                "Normalized Feed (mol%)": round(in_val if in_val is not None else feed_pct, 3),
                "Outlet Bulk (mol%)": round(out_val if out_val is not None else feed_pct, 3),
            }
        )
    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )


def _issue_code(issue: ValidationIssue, idx: int) -> str:
    msg_l = issue.message.lower()
    if "steep" in msg_l or "15 deg" in msg_l or "vertical" in msg_l:
        return "W-012"
    if "diameter" in msg_l and "small" in msg_l:
        return "W-014"
    if "normalize" in msg_l or "100%" in msg_l:
        return "W-003"
    if "gerg" in msg_l:
        return "W-005"
    if issue.level == "error":
        return f"E-{idx + 1:03d}"
    if issue.level == "warning":
        return f"W-{idx + 10:03d}"
    return f"I-{idx + 1:03d}"


def append_run_log(severity: str, code: str, message: str) -> None:
    """Append a timestamped log record to the Messages dock."""
    logs: list[dict[str, str]] = st.session_state.setdefault("run_logs", [])
    ts = datetime.now().strftime("%H:%M:%S")
    logs.append({"ts": ts, "level": severity, "code": code, "msg": message})
    if len(logs) > 40:
        del logs[: len(logs) - 40]


def messages_dock(
    issues: list[ValidationIssue],
    run_logs: list[dict[str, str]],
    pal: dict[str, str],
) -> None:
    """Render bottom 'Messages' dock combining validation checks and timestamped run log."""
    now_ts = datetime.now().strftime("%H:%M:%S")
    n_val = sum(1 for i in issues if i.level != "ok")
    n_ev = len(run_logs)
    ev_lbl = "session event" if n_ev == 1 else "session events"
    section_header("Messages", right_text=f"{n_val} validation | {n_ev} {ev_lbl}")
    rows_html: list[str] = []
    # Show errors/warnings from core.checks first with deterministic short codes
    for idx, iss in enumerate(issues):
        if iss.level == "ok":
            continue
        sev = "Error" if iss.level == "error" else "Warning"
        clr = pal["err"] if iss.level == "error" else pal["warn"]
        code = _issue_code(iss, idx)
        rows_html.append(
            f'<div class="wb-dock-row">'
            f'<span style="color:{pal["muted"]};">[{now_ts}]</span> '
            f'<strong style="color:{clr};">[{sev}] [{code}]</strong> '
            f'[{html.escape(iss.category)}] {html.escape(iss.message)}'
            f'</div>'
        )
    # Show latest run logs (newest first)
    for rec in reversed(run_logs[-12:]):
        clr = pal["err"] if rec["level"] == "Error" else (pal["warn"] if rec["level"] == "Warning" else pal["ok"])
        rows_html.append(
            f'<div class="wb-dock-row">'
            f'<span style="color:{pal["muted"]};">[{html.escape(rec["ts"])}]</span> '
            f'<strong style="color:{clr};">[{html.escape(rec["level"])}] [{html.escape(rec["code"])}]</strong> '
            f'{html.escape(rec["msg"])}'
            f'</div>'
        )
    if not rows_html:
        rows_html.append(
            f'<div class="wb-dock-row"><span style="color:{pal["muted"]};">[{now_ts}]</span> '
            f'<strong style="color:{pal["ok"]};">[Info] [I-000]</strong> Ready. All input checks passed.</div>'
        )
    st.markdown(f'<div class="wb-dock">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def status_bar(
    project: ProjectConfig,
    units: UnitPreferences,
    state_label: str,
    neqsim_ver: str,
    last_run_str: str,
    pal: dict[str, str],
) -> None:
    """Render bottom simulator status bar."""
    del pal
    u_txt = f"{units.pressure} / {units.temperature} / {project.conditions.flow_unit} / {units.length} / {units.diameter}"
    _pm_disp = {
        "PipeBeggsAndBrills": "Beggs & Brill",
        "TwoFluidPipe": "Two-Fluid",
        "PipeGray": "Gray Wet-Gas",
    }.get(project.conditions.pipe_model, project.conditions.pipe_model.replace("Pipe", ""))
    st.markdown(
        f'<div class="wb-statusbar">'
        f'<span><strong>Project:</strong> {html.escape(project.project_name or "Untitled")}</span>'
        f'<span><strong>EOS:</strong> {html.escape(project.fluid.eos)}</span>'
        f'<span><strong>Pipe Model:</strong> {html.escape(_pm_disp)}</span>'
        f'<span><strong>Units:</strong> {html.escape(u_txt)}</span>'
        f'<span><strong>State:</strong> {html.escape(state_label)}</span>'
        f'<span><strong>NeqSim:</strong> {html.escape(neqsim_ver)}</span>'
        f'<span><strong>Last Run:</strong> {html.escape(last_run_str)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
