"""Results workspace: PFD flowsheet, Material Stream Workbook, Profiles, Phase Behaviour, and Inventory."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from app.chart_theme import get_chart_config
from app.charts import (
    build_composition_profile_figure,
    build_dp_decomposition_bar_figure,
    build_mechanical_design_figure,
    build_phase_density_figure,
    build_phase_envelope_figure,
    build_phase_fractions_figure,
    build_phase_viscosity_figure,
    build_pipeline_profile_figure,
    build_pipeline_schematic_figure,
    build_pressure_waterfall_figure,
    humanize_regime,
)
from app.widgets import (
    key_results_strip,
    section_header,
    stream_composition_table,
    stream_table,
)
from core.advisor import compute_accuracy_evidence_badge
from core.blowdown import simulate_approximate_blowdown
from core.bb_reference import BbReferenceResult, run_all_models_comparison, run_bb_reference
from core.cases import run_operating_cases
from core.crosscheck import (
    CalibrationPointInput,
    run_hydraulic_crosschecks,
    solve_multi_point_calibration,
    solve_single_point_calibration,
)
from core.hosted import one_at_a_time

solve_multi_point_calibration = one_at_a_time(solve_multi_point_calibration)
from core.design_check import evaluate_design_check_summary
from core.export import (
    export_excel_bytes,
    export_html_report,
    export_pdf_report,
    export_sections_csv,
)
from core.fluids import analyze_phase_envelope_path, compute_phase_envelope, compute_water_content_summary
from core.hydrates import compute_hydrate_analysis
from core.inventory import compute_liquid_inventory
from core.mechanical import calculate_mechanical_design
from core.results import ProjectConfig, SimulationResult
from core.standards import get_materials_meta
from core.units import (
    UnitPreferences,
    length_from_si,
    pressure_from_si,
    pressure_to_si,
    temp_delta_from_si,
    temperature_from_si,
)
from core.hosted import one_at_a_time
from core.verification import run_independent_sanity_check

run_operating_cases = one_at_a_time(run_operating_cases)
run_all_models_comparison = one_at_a_time(run_all_models_comparison)
run_bb_reference = one_at_a_time(run_bb_reference)
run_independent_sanity_check = one_at_a_time(run_independent_sanity_check)
compute_phase_envelope = one_at_a_time(compute_phase_envelope)


def _render_pfd_svg(
    project: ProjectConfig,
    result: SimulationResult,
    units: UnitPreferences,
    pal: dict[str, str],
) -> None:
    """Render compact rectilinear PFD block diagram (Feed -> sections/fittings -> Product)."""
    p_u = units.pressure
    t_u = units.temperature
    l_u = units.length
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u

    n_in = result.nodes[0]
    n_out = result.nodes[-1]
    secs = result.sections

    # Layout horizontally in SVG viewBox
    n_blocks = len(secs) + 2  # Feed + sections + Product
    blk_w = 136
    gap = 38
    margin_x = 16
    total_w = max(760, margin_x * 2 + n_blocks * blk_w + (n_blocks - 1) * gap)
    total_h = 138
    y_mid = 66

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" '
        f'style="width:100%;height:auto;max-height:155px;background:{pal["surface"]};'
        f'border:1px solid {pal["border"]};border-radius:2px;font-family:Segoe UI,Tahoma,Arial,sans-serif;">'
        '<defs><marker id="wb-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{pal["accent"]}"/></marker></defs>'
    ]

    def _box(x: int, y: int, w: int, h: int, title: str, lines: list[str], border_c: str, fill_c: str) -> None:
        elems.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" ry="2" '
            f'fill="{fill_c}" stroke="{border_c}" stroke-width="1.3"/>'
        )
        elems.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="18" fill="{pal["header_bg"]}" stroke="{border_c}" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{x + 6}" y="{y + 12}" font-size="10" font-weight="700" fill="{pal["header_text"]}">{html.escape(title[:20])}</text>'
        )
        for li, txt in enumerate(lines):
            elems.append(
                f'<text x="{x + 6}" y="{y + 33 + li * 14}" font-size="9.5" fill="{pal["text"]}">{html.escape(txt[:24])}</text>'
            )

    # Feed Stream Tag
    x_pos = margin_x
    _box(
        x_pos,
        24,
        blk_w,
        82,
        "S-1 Feed",
        [
            f"P: {pressure_from_si(n_in.pressure_pa, p_u):.2f} {p_u}",
            f"T: {temperature_from_si(n_in.temperature_k, t_u):.1f} {t_disp}",
            f"m: {result.mass_flow_kg_s:.2f} kg/s",
            f"Vf: {n_in.phase_frac_gas:.3f}",
        ],
        pal["accent"],
        pal["surface"],
    )

    for s in secs:
        x_next = x_pos + blk_w + gap
        # Stream connector arrow
        elems.append(
            f'<line x1="{x_pos + blk_w}" y1="{y_mid}" x2="{x_next - 3}" y2="{y_mid}" '
            f'stroke="{pal["accent"]}" stroke-width="1.5" marker-end="url(#wb-arrow)"/>'
        )
        is_fit = s.section_type in ("Elbow 90 deg", "Generic fitting (K only)")
        b_col = pal["warn"] if is_fit else pal["border_strong"]
        fill_c = pal["surface_alt"] if is_fit else pal["surface"]
        k_val = project.sections[s.index].k_minor if s.index < len(project.sections) else 0.0
        lines = [
            s.section_type[:20],
            f"dP: {pressure_from_si(s.dp_total_pa, p_u):.2f} {p_u}",
            f"Out: {pressure_from_si(s.p_out_pa, p_u):.2f} {p_u}",
            f"K={k_val:.2f}" if is_fit else f"L={length_from_si(s.length_m, l_u):.0f}{l_u} HL={s.max_holdup:.2f}",
        ]
        _box(x_next, 24, blk_w, 82, f"{s.index + 1}. {s.name}", lines, b_col, fill_c)
        x_pos = x_next

    # Arrow to Product Stream
    x_prod = x_pos + blk_w + gap
    elems.append(
        f'<line x1="{x_pos + blk_w}" y1="{y_mid}" x2="{x_prod - 3}" y2="{y_mid}" '
        f'stroke="{pal["accent"]}" stroke-width="1.5" marker-end="url(#wb-arrow)"/>'
    )
    _box(
        x_prod,
        24,
        blk_w,
        82,
        "S-2 Product",
        [
            f"P: {pressure_from_si(n_out.pressure_pa, p_u):.2f} {p_u}",
            f"T: {temperature_from_si(n_out.temperature_k, t_u):.1f} {t_disp}",
            f"m: {result.mass_flow_kg_s:.2f} kg/s",
            f"Vf: {n_out.phase_frac_gas:.3f}",
        ],
        pal["ok"],
        pal["surface"],
    )
    elems.append("</svg>")
    st.markdown("".join(elems), unsafe_allow_html=True)


def _render_mechanical_results(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
) -> None:
    p_u = units.pressure
    section_header("Mechanical Design, MAOP, Hydrotest & Line Pack", right_text="Computed outside NeqSim (+)")
    pipe_secs = [i for i, s in enumerate(project.sections) if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")]
    if not pipe_secs:
        st.warning("No pipe sections configured. Add a pipe section under Pipeline -> Sections and elevation.")
        return

    mech = calculate_mechanical_design(project, result, reference_section_index=pipe_secs[0])
    for w in mech.warnings:
        st.warning(w)
    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Code / Grade:</strong><span>{mech.design_code} ({mech.material_grade})</span></div>'
        f'<div class="wb-key-item"><strong>Req. Nom. WT +:</strong><span>{mech.nominal_required_wall_m * 1000:.2f} mm</span></div>'
        f'<div class="wb-key-item"><strong>MAOP +:</strong><span>{pressure_from_si(mech.maop_pa, p_u):.2f} {p_u}</span></div>'
        f'<div class="wb-key-item"><strong>Hydrotest ({mech.hydrotest_factor:.2f}x) +:</strong><span>{pressure_from_si(mech.hydrotest_pressure_pa, p_u):.2f} {p_u} ({mech.pct_smys_hydrotest:.1f}% SMYS)</span></div>'
        f'<div class="wb-key-item"><strong>Steel Mass +:</strong><span>{mech.total_steel_mass_kg / 1000.0:,.2f} t</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(build_mechanical_design_figure(mech, units, pal), width="stretch", key="chart_res_mech", config=get_chart_config("mechanical_design"))

    if mech.sections:
        section_header("Per-Section Mechanical Design Table (+)", right_text=f"Hydrotest limit {mech.hydrotest_max_pct_smys:.0f}% SMYS")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "#": r.section_index + 1,
                        "Section": r.section_name,
                        "OD (mm)": round(r.od_m * 1000.0, 1),
                        "Nom WT (mm)": round(r.current_wall_m * 1000.0, 2),
                        "Req WT (mm)": round(r.nominal_required_wall_m * 1000.0, 2),
                        "Corr WT (mm)": round(r.corroded_wall_m * 1000.0, 2),
                        f"Design P ({p_u})": round(pressure_from_si(r.design_pressure_pa, p_u), 2),
                        "Loc Class": r.location_class if mech.design_code == "ASME B31.8" else "-",
                        "CA (mm)": round(r.corrosion_allowance_m * 1000.0, 2),
                        "Design % SMYS": round(r.pct_smys_design, 1),
                        f"MAOP ({p_u})": round(pressure_from_si(r.maop_pa, p_u), 2),
                        f"Hydrotest ({p_u})": round(pressure_from_si(r.hydrotest_pressure_pa, p_u), 2),
                        "Test % SMYS": round(r.pct_smys_hydrotest, 1),
                        "Status": "FAIL" if (not r.passes_wall_check or not r.passes_hydrotest_check) else "PASS",
                    }
                    for r in mech.sections
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    rows = [
        {"Quantity": "Reference Outside Diameter (OD, governing/ref)", "Value": f"{mech.od_m * 1000:.2f}", "Unit": "mm"},
        {"Quantity": "Installed Nominal Wall Thickness", "Value": f"{mech.current_wall_m * 1000:.2f}", "Unit": "mm"},
        {"Quantity": "Corroded Effective Wall Thickness", "Value": f"{mech.corroded_wall_m * 1000:.2f}", "Unit": "mm"},
        {"Quantity": "Minimum Nominal Required Wall (incl. CA + mill tol)", "Value": f"{mech.nominal_required_wall_m * 1000:.2f}", "Unit": "mm"},
        {"Quantity": "Code Recommended Standard Schedule Wall", "Value": mech.selected_schedule_label or "None in catalog", "Unit": "-"},
        {"Quantity": "Governing Barlow Hoop Stress (corroded wall)", "Value": f"{mech.hoop_stress_mpa:.1f} ({mech.pct_smys_design:.1f}% SMYS)", "Unit": "MPa"},
        {"Quantity": "Governing MAOP / Hydrotest Pressure", "Value": f"{pressure_from_si(mech.maop_pa, p_u):.2f} / {pressure_from_si(mech.hydrotest_pressure_pa, p_u):.2f} ({mech.pct_smys_hydrotest:.1f}% SMYS, limit {mech.hydrotest_max_pct_smys:.0f}%)", "Unit": p_u},
        {"Quantity": "Total Carbon/Alloy Steel Mass", "Value": f"{mech.total_steel_mass_kg / 1000.0:,.2f} ({mech.steel_mass_per_m_kg:.1f} kg/m)", "Unit": "tonnes"},
        {"Quantity": "Total Internal Volume / Hydrotest Water Fill", "Value": f"{mech.total_internal_volume_m3:,.2f}", "Unit": "m3"},
        {"Quantity": f"Gas Line Pack (actual / {mech.standard_ref_note})", "Value": f"{mech.gas_line_pack_actual_m3:,.2f} m3 | {mech.gas_line_pack_mass_kg:,.1f} kg | {mech.gas_line_pack_sm3:,.0f} Sm3", "Unit": "Sm3"},
        {"Quantity": f"Liquid Line Pack (actual / {mech.standard_ref_note})", "Value": f"{mech.liquid_line_pack_actual_m3:,.2f} m3 | {mech.liquid_line_pack_mass_kg:,.1f} kg | {mech.liquid_line_pack_sm3:,.2f} Sm3", "Unit": "Sm3"},
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    section_header(
        "ASME B16.5 Flange Class Screening (+)",
        right_text=f"Minimum Class: {mech.minimum_flange_class or 'Exceeds Class 2500'}",
    )
    if mech.flange_ratings_table:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ASME Class": r["flange_class"],
                        "Allowable P at Design T (barg)": r["rating_barg"],
                        "Status": "PASS" if r.get("passes") else "Insufficient",
                        "Recommended": "Minimum Class" if r["flange_class"] == mech.minimum_flange_class else "",
                    }
                    for r in mech.flange_ratings_table
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if mech.flange_source_note:
        st.caption(mech.flange_source_note)

    _, mat_ed = get_materials_meta()
    st.caption(f"{mat_ed} Standard reference: {mech.standard_ref_note}. (+) Mechanical wall design, stress checks & volume integration run outside NeqSim.")

    with st.expander("Approximate Line Pack & Gas Blowdown Screening (+)", expanded=False):
        st.caption(
            "Approximate 0D lumped-volume gas depressurization through an orifice (computed outside NeqSim). "
            "Not equivalent to OLGA or transient multiphase blowdown simulators."
        )
        bc1, bc2, bc3 = st.columns(3)
        orifice_mm = bc1.number_input("Orifice Diameter (mm)", min_value=1.0, max_value=300.0, value=50.0, step=5.0, key="bd_orifice_mm")
        tgt_p_disp = bc2.number_input(
            f"Target Pressure ({p_u})",
            min_value=1.1,
            value=float(round(pressure_from_si(7.0e5, p_u), 2)),
            step=1.0,
            key="bd_tgt_p",
        )
        max_t_s = bc3.number_input("Max Time (s)", min_value=60.0, max_value=14400.0, value=3600.0, step=300.0, key="bd_max_t")
        if st.button("Run Approximate Blowdown", key="btn_bd_run"):
            tgt_pa = pressure_to_si(float(tgt_p_disp), p_u)
            st.session_state["last_bd_res"] = simulate_approximate_blowdown(
                project,
                result,
                orifice_diameter_m=float(orifice_mm) / 1000.0,
                target_pressure_pa=tgt_pa,
                max_time_s=float(max_t_s),
            )
        bd_res = st.session_state.get("last_bd_res")
        if bd_res is not None:
            if not bd_res.success:
                st.error(bd_res.error_message)
            else:
                t_hit = f"{bd_res.time_to_target_s:.0f} s" if bd_res.time_to_target_s is not None else "Not reached"
                st.info(
                    f"Initial inventory: **{bd_res.initial_inventory_kg:,.1f} kg** ({bd_res.initial_volume_m3:,.1f} m³) | "
                    f"Vented: **{bd_res.blown_down_mass_kg:,.1f} kg** | Time to target: **{t_hit}** | "
                    f"Mass balance err: `{bd_res.mass_balance_error_kg:.2e} kg`."
                )
                import plotly.graph_objects as go
                from app.chart_theme import apply_workbench_layout

                fig_bd = go.Figure()
                fig_bd.add_trace(
                    go.Scatter(
                        x=[pt.time_s for pt in bd_res.points],
                        y=[pressure_from_si(pt.pressure_pa, p_u) for pt in bd_res.points],
                        mode="lines",
                        name=f"Pressure ({p_u})",
                    )
                )
                apply_workbench_layout(fig_bd, height=280, x_title="Time, s", y_title=f"Pressure, {p_u}")
                st.plotly_chart(fig_bd, width="stretch", key="chart_bd_curve")
                st.caption(bd_res.disclaimer)


def _render_design_check_summary(
    project: ProjectConfig,
    result: SimulationResult,
    units: UnitPreferences,
    pal: dict[str, str],
) -> None:
    """Render consolidated single-screen Design Check Summary with PASS/WARN/FAIL and page links."""
    section_header("Consolidated Engineering Design Check Summary", right_text="Worst Operating Case Screening (+)")

    sig = (
        project.model_dump_json(),
        round(result.total_dp_pa, 2),
        (units.pressure, units.temperature, units.length, units.diameter, units.flow),
        bool(st.session_state.get("last_cases") is not None),
        id(st.session_state.get("last_hydrate")),
        id(st.session_state.get("last_hydrate_envelope")),
        id(st.session_state.get("last_corrosion")),
    )
    c_btn1, c_btn2 = st.columns([1.4, 2.6])
    eval_all = c_btn1.button(
        "Evaluate Across All Operating Cases",
        type="primary",
        width="stretch",
        key="btn_dc_eval_cases",
    )
    c_btn2.caption(
        "Screens hydraulics, inventory, slugging, hydrates, inhibitor rate, arrival T, cooldown, mechanical SMYS/MAOP/hydrotest, corrosion & sour service."
    )

    if eval_all:
        with st.spinner("Evaluating operating cases, hydrates & corrosion envelope..."):
            cases_env = run_operating_cases(project)
            st.session_state["last_cases"] = cases_env
            dc = evaluate_design_check_summary(
                project,
                result,
                units,
                cases_env=cases_env,
                hydrate_env=st.session_state.get("last_hydrate_envelope"),
                hydrate_res=st.session_state.get("last_hydrate"),
                corr_res=None,
                run_all_operating_cases=False,
            )
            st.session_state["last_design_check"] = dc
            st.session_state["last_design_check_sig"] = sig
    elif st.session_state.get("last_design_check") is None or st.session_state.get("last_design_check_sig") != sig:
        with st.spinner("Computing consolidated Design Check Summary..."):
            dc = evaluate_design_check_summary(
                project,
                result,
                units,
                cases_env=st.session_state.get("last_cases"),
                hydrate_env=st.session_state.get("last_hydrate_envelope"),
                hydrate_res=st.session_state.get("last_hydrate"),
                corr_res=st.session_state.get("last_corrosion"),
            )
            st.session_state["last_design_check"] = dc
            st.session_state["last_design_check_sig"] = sig
    else:
        dc = st.session_state["last_design_check"]

    ov_col = pal["ok"] if dc.overall_status == "PASS" else (pal["warn"] if dc.overall_status == "WARN" else pal["err"])
    cases_txt = ", ".join(dc.evaluated_cases)
    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Overall Status:</strong><span style="color:{ov_col};font-weight:700;">{dc.overall_status}</span></div>'
        f'<div class="wb-key-item"><strong>PASS / WARN / FAIL:</strong><span>{dc.n_pass} / {dc.n_warn} / {dc.n_fail}</span></div>'
        f'<div class="wb-key-item"><strong>Cases Screened:</strong><span>{html.escape(cases_txt)}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    df_dc = pd.DataFrame(
        [
            {
                "ID": r.criterion_id,
                "Status": r.status,
                "Criterion": r.criterion,
                "Value": r.value_display,
                "Limit": r.limit_display,
                "Margin": r.margin_display,
                "Governing Case": r.governing_case,
                "Category": r.category,
                "Explained In": r.target_page_label,
                "Notes": r.explanation,
            }
            for r in dc.rows
        ]
    )

    def _status_style(val: str) -> str:
        if val == "FAIL":
            return "background-color: #fde8e8; color: #9b1c1c; font-weight: 700;"
        if val == "WARN":
            return "background-color: #fef3c7; color: #92400e; font-weight: 700;"
        if val == "PASS":
            return "background-color: #def7ec; color: #03543f; font-weight: 700;"
        return ""

    st.dataframe(
        df_dc.style.map(_status_style, subset=["Status"]),
        width="stretch",
        hide_index=True,
    )

    section_header("Navigate to Explaining Discipline Page")
    seen_targets: list[tuple[str, str]] = []
    for r in dc.rows:
        pair = (r.target_nav, r.target_page_label)
        if pair not in seen_targets:
            seen_targets.append(pair)
    nav_cols = st.columns(len(seen_targets))
    for col, (t_nav, t_lbl) in zip(nav_cols, seen_targets):
        short_lbl = t_lbl.split("->")[-1].strip()
        if col.button(short_lbl, key=f"dc_jump_{t_nav}", width="stretch", help=f"Open {t_lbl}"):
            st.session_state["active_nav"] = t_nav
            st.rerun()

    for n in dc.notes:
        st.caption(n)

    section_header("Export Design Check & Engineering Package")
    slug = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in project.project_name.strip().lower()).strip("_") or "pipeline_report"
    dc_e1, dc_e2, dc_e3 = st.columns(3, gap="small")
    with dc_e1:
        st.download_button(
            "Download Excel Workbook (.xlsx)",
            data=export_excel_bytes(
                project,
                result,
                units,
                hydrate_res=st.session_state.get("last_hydrate"),
                corr_res=st.session_state.get("last_corrosion"),
                sizing_res=st.session_state.get("last_sizing"),
                cases_res=st.session_state.get("last_cases"),
                design_check_res=dc,
            ),
            file_name=f"{slug}_design_check.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key="dl_dc_xlsx",
        )
    with dc_e2:
        st.download_button(
            "Download HTML Report (.html)",
            data=export_html_report(
                project,
                result,
                units,
                hydrate_res=st.session_state.get("last_hydrate"),
                corr_res=st.session_state.get("last_corrosion"),
                design_check_res=dc,
            ),
            file_name=f"{slug}_design_check.html",
            mime="text/html",
            width="stretch",
            key="dl_dc_html",
        )
    with dc_e3:
        st.download_button(
            "Download PDF Summary (.pdf)",
            data=export_pdf_report(project, result, units, design_check_res=dc),
            file_name=f"{slug}_design_check.pdf",
            mime="application/pdf",
            width="stretch",
            key="dl_dc_pdf",
        )


def render_results_tab(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    subview: str | None = None,
) -> None:
    """Render Workbench Results view (design_check, summary, profiles, phase, mechanical, inventory)."""
    view = subview or "summary"
    if view == "mechanical":
        _render_mechanical_results(project, result, units, pal)
        return

    if result is None:
        st.info("No simulation results available. Complete inputs and select Run in the command bar or Simulation -> Run and solver.")
        return
    if not result.success:
        st.error(f"Simulation failed: {result.error_message}")
        if result.error_details:
            with st.expander("Technical Error Details"):
                st.code(result.error_details, language="text")
        return

    if st.session_state.get("result_dirty", False):
        st.warning("W-001 Inputs changed after the last solved run. Re-run Simulation to update results.")

    if view == "design_check":
        _render_design_check_summary(project, result, units, pal)
        return

    p_u = units.pressure
    t_u = units.temperature
    l_u = units.length
    d_u = units.diameter
    t_disp_u = f"deg{t_u}" if t_u in ("C", "F") else t_u

    # Top dense summary readout strip (replaces rounded KPI cards)
    key_results_strip(result, units)

    if result.single_phase_message:
        st.info(result.single_phase_message)

    # Independent Sanity Band (B6) & Independent Beggs & Brill E7 Cross-Check (on-demand for fast rendering)
    sanity_sig = (project.model_dump_json(), round(result.total_dp_pa, 2))
    sanity_ready = st.session_state.get("last_sanity_sig") == sanity_sig
    sanity_comp = st.session_state.get("last_sanity_comp") if sanity_ready else None
    bb_ref: BbReferenceResult | None = st.session_state.get("last_bb_ref") if sanity_ready else None
    if sanity_comp is not None and sanity_comp.sanity_dp_pa > 0:
        sb_msg = (
            f"B6 Independent sanity band: {pressure_from_si(sanity_comp.sanity_dp_pa, p_u):.2f} {p_u} "
            f"vs {pressure_from_si(sanity_comp.main_dp_pa, p_u):.2f} {p_u} ({sanity_comp.pct_diff:.1f}% diff). "
            f"{sanity_comp.disclaimer}"
        )
        if sanity_comp.exceeds_threshold:
            st.warning(sb_msg)
        else:
            st.info(sb_msg)
    if bb_ref is not None and bb_ref.success:
        st.info(
            f"Independent Beggs & Brill (E7, Computed Outside NeqSim): "
            f"Reference dP = {pressure_from_si(bb_ref.reference_dp_pa, p_u):.3f} {p_u} vs "
            f"NeqSim ({bb_ref.neqsim_pipe_model}) dP = {pressure_from_si(bb_ref.neqsim_dp_pa, p_u):.3f} {p_u} "
            f"({bb_ref.pct_diff:+.2f}% diff). Neither model is tuned to match the other."
        )
    elif bb_ref is not None and not bb_ref.success:
        st.warning(f"Independent Beggs & Brill (E7) could not complete: {bb_ref.error_message}")

    view = subview or "summary"

    # Build Plotly charts lazily only for the active view (cuts Summary render time dramatically)
    abs_hl = bool(st.session_state.get("abs_holdup_axis", False))
    fig_schematic = fig_profile = fig_waterfall = fig_dp = fig_pfrac = fig_prho = fig_pmu = None
    if view == "profiles":
        fig_schematic = build_pipeline_schematic_figure(result, units, pal)
        fig_profile = build_pipeline_profile_figure(result, units, pal, absolute_holdup_axis=abs_hl)
        fig_waterfall = build_pressure_waterfall_figure(result, units, pal)
        fig_dp = build_dp_decomposition_bar_figure(result, units, pal)
    elif view == "phase":
        fig_pfrac = build_phase_fractions_figure(result, units, pal)
        fig_prho = build_phase_density_figure(result, units, pal)
        fig_pmu = build_phase_viscosity_figure(result, units, pal)

    if view == "summary":
        ev_label, ev_tone, ev_detail = compute_accuracy_evidence_badge(result)
        if ev_tone == "ok":
            st.success(f"**Accuracy Evidence:** {ev_label} — {ev_detail}")
        else:
            st.warning(f"**Accuracy Evidence:** {ev_label} — {ev_detail}")
        section_header("Process Flowsheet Diagram (PFD)", right_text=f"{project.fluid.eos} | {project.conditions.pipe_model.replace('Pipe', '')}")
        _render_pfd_svg(project, result, units, pal)

        w_left, w_right = st.columns([1.15, 0.95], gap="medium")
        with w_left:
            section_header("Material Stream Workbook", right_text="Feed (S-1) vs Product (S-2)")
            stream_table(project, result, units)
        with w_right:
            section_header("Stream Component Composition", right_text=f"Input basis: {project.fluid.basis}")
            stream_composition_table(project, result)

        section_header("Cross-Checks & All Models Comparison", right_text="On-demand (keeps Run fast)")
        all_sig = (project.model_dump_json(), round(result.total_dp_pa, 2))
        xc1, xc2 = st.columns(2, gap="small")
        if xc1.button("Run Cross-Checks (B6 & Beggs-Brill E7)", width="stretch", key="btn_run_b6_e7"):
            with st.spinner("Running B6 sanity band & independent Beggs & Brill (E7)..."):
                st.session_state["last_sanity_comp"] = run_independent_sanity_check(project, main_result=result)
                st.session_state["last_bb_ref"] = run_bb_reference(project, main_result=result)
                st.session_state["last_sanity_sig"] = sanity_sig
                st.rerun()
        if xc2.button("Run All Models Comparison (dP, Tout, Holdup)", width="stretch", key="btn_run_all_models"):
            with st.spinner("Comparing PipeBeggsAndBrills, TwoFluidPipe, PipeGray & BB E7..."):
                st.session_state["last_all_models"] = run_all_models_comparison(project, main_result=result)
                st.session_state["last_all_models_sig"] = all_sig
        am_comp = st.session_state.get("last_all_models") if st.session_state.get("last_all_models_sig") == all_sig else None
        if am_comp is not None and am_comp.rows:
            for dw in am_comp.divergence_warnings:
                st.warning(dw)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": r.model_name,
                            "Status": r.status,
                            f"Total dP ({p_u})": round(pressure_from_si(r.dp_pa, p_u), 3) if r.dp_pa is not None else None,
                            f"Outlet T ({t_disp_u})": round(temperature_from_si(r.t_out_k, t_u), 2) if r.t_out_k is not None else None,
                            "Max Holdup": round(r.max_holdup, 4) if r.max_holdup is not None else None,
                            "Scope / Notes": r.note,
                        }
                        for r in am_comp.rows
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            st.caption(am_comp.disclaimer)

        section_header("Engineering Deliverables & Exports", right_text="Includes Design Basis, Hydraulics & Standards (+)")
        slug = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in project.project_name.strip().lower()).strip("_") or "pipeline_report"
        exp_sig = (all_sig, bool(st.session_state.get("last_hydrate")), bool(st.session_state.get("last_corrosion")))
        ex1, ex2, ex3, ex4 = st.columns(4, gap="small")
        with ex1:
            if st.session_state.get("_exp_sig") == exp_sig and st.session_state.get("_exp_xlsx"):
                st.download_button(
                    "Download Excel (.xlsx)",
                    data=st.session_state["_exp_xlsx"],
                    file_name=f"{slug}_workbook.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                    key="dl_res_xlsx",
                )
            elif st.button("Prepare Excel (.xlsx)", width="stretch", key="btn_prep_xlsx"):
                st.session_state["_exp_xlsx"] = export_excel_bytes(
                    project,
                    result,
                    units,
                    hydrate_res=st.session_state.get("last_hydrate"),
                    corr_res=st.session_state.get("last_corrosion"),
                    sizing_res=st.session_state.get("last_sizing"),
                    cases_res=st.session_state.get("last_cases"),
                    design_check_res=st.session_state.get("last_design_check"),
                )
                st.session_state["_exp_sig"] = exp_sig
                st.rerun()
        with ex2:
            if st.session_state.get("_exp_sig_h") == exp_sig and st.session_state.get("_exp_html"):
                st.download_button(
                    "Download HTML (.html)",
                    data=st.session_state["_exp_html"],
                    file_name=f"{slug}_report.html",
                    mime="text/html",
                    width="stretch",
                    key="dl_res_html",
                )
            elif st.button("Prepare HTML (.html)", width="stretch", key="btn_prep_html"):
                st.session_state["_exp_html"] = export_html_report(
                    project,
                    result,
                    units,
                    hydrate_res=st.session_state.get("last_hydrate"),
                    corr_res=st.session_state.get("last_corrosion"),
                    design_check_res=st.session_state.get("last_design_check"),
                )
                st.session_state["_exp_sig_h"] = exp_sig
                st.rerun()
        with ex3:
            if st.session_state.get("_exp_sig_p") == exp_sig and st.session_state.get("_exp_pdf"):
                st.download_button(
                    "Download PDF (.pdf)",
                    data=st.session_state["_exp_pdf"],
                    file_name=f"{slug}_summary.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key="dl_res_pdf",
                )
            elif st.button("Prepare PDF (.pdf)", width="stretch", key="btn_prep_pdf"):
                st.session_state["_exp_pdf"] = export_pdf_report(
                    project,
                    result,
                    units,
                    design_check_res=st.session_state.get("last_design_check"),
                )
                st.session_state["_exp_sig_p"] = exp_sig
                st.rerun()
        with ex4:
            st.download_button(
                "Download Sections CSV (.csv)",
                data=export_sections_csv(result, units),
                file_name=f"{slug}_sections.csv",
                mime="text/csv",
                width="stretch",
                key="dl_res_csv",
            )

        with st.expander("Compare With One Measured Field dP / Outlet Temperature (+)", expanded=False):
            cal1, cal2, cal3 = st.columns(3)
            m_dp_disp = cal1.number_input(
                f"Measured Total dP ({p_u})",
                min_value=0.0,
                value=float(round(pressure_from_si(result.total_dp_pa, p_u), 3)),
                step=0.1,
                key="cal_meas_dp",
            )
            use_mt = cal2.checkbox("Match measured outlet T", value=False, key="cal_use_mt")
            m_t_disp = cal2.number_input(
                f"Measured Outlet T ({t_disp_u})",
                value=float(round(temperature_from_si(result.outlet_temperature_k, t_u), 2)),
                step=0.5,
                disabled=not use_mt,
                key="cal_meas_t",
            )
            from core.units import pressure_to_si, temperature_to_si

            cal_res = solve_single_point_calibration(
                project,
                result,
                measured_dp_pa=pressure_to_si(float(m_dp_disp), p_u),
                measured_outlet_temp_k=temperature_to_si(float(m_t_disp), t_u) if use_mt else None,
            )
            cal3.info(cal_res.note)
            if cal_res.implied_friction_multiplier is not None and cal3.button("Apply Friction Multiplier", key="cal_apply_f"):
                project.conditions.friction_multiplier = float(cal_res.implied_friction_multiplier)
                st.session_state["result_dirty"] = True
                st.rerun()

        with st.expander("Multi-Point Friction Calibration (+)", expanded=False):
            st.caption("Fits one shared `friction_multiplier` across several measured operating points and reports error per point.")
            f_u_cal = project.conditions.flow_unit
            p_in_def = round(pressure_from_si(project.conditions.inlet_pressure_pa, p_u), 2)
            t_in_def = round(temperature_from_si(project.conditions.inlet_temperature_k, t_u), 1)
            dp_def = round(pressure_from_si(result.total_dp_pa, p_u), 3)
            mp_df_def = pd.DataFrame(
                [
                    {"Label": "Pt 1", f"Flow ({f_u_cal})": round(project.conditions.flow_value * 0.8, 3), f"Inlet P ({p_u})": p_in_def, f"Inlet T ({t_disp_u})": t_in_def, f"Measured dP ({p_u})": round(dp_def * 0.65, 3)},
                    {"Label": "Pt 2", f"Flow ({f_u_cal})": round(project.conditions.flow_value, 3), f"Inlet P ({p_u})": p_in_def, f"Inlet T ({t_disp_u})": t_in_def, f"Measured dP ({p_u})": dp_def},
                ]
            )
            edited_mp = st.data_editor(mp_df_def, num_rows="dynamic", width="stretch", hide_index=True, key="mp_cal_editor")
            if st.button("Fit Shared Friction Multiplier", key="btn_mp_cal_fit"):
                pts_in: list[CalibrationPointInput] = []
                for _, erow in edited_mp.iterrows():
                    fv = float(erow[f"Flow ({f_u_cal})"])
                    pi = pressure_to_si(float(erow[f"Inlet P ({p_u})"]), p_u)
                    ti = temperature_to_si(float(erow[f"Inlet T ({t_disp_u})"]), t_u)
                    dm = pressure_to_si(float(erow[f"Measured dP ({p_u})"]), p_u)
                    if fv > 0.0 and pi > 0.0 and ti > 0.0 and dm > 0.0:
                        pts_in.append(CalibrationPointInput(label=str(erow["Label"]), flow_value=fv, inlet_pressure_pa=pi, inlet_temperature_k=ti, measured_dp_pa=dm))
                with st.spinner("Fitting shared friction multiplier..."):
                    st.session_state["last_mp_cal"] = solve_multi_point_calibration(project, pts_in)
            mp_res = st.session_state.get("last_mp_cal")
            if mp_res is not None:
                if not mp_res.success:
                    st.error(mp_res.note)
                else:
                    st.success(mp_res.note)
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Label": pt.label,
                                    f"Flow ({f_u_cal})": round(pt.flow_value, 3),
                                    f"Measured dP ({p_u})": round(pressure_from_si(pt.measured_dp_pa, p_u), 3),
                                    f"Fitted dP ({p_u})": round(pressure_from_si(pt.fitted_dp_pa, p_u), 3) if pt.success else None,
                                    f"Error ({p_u})": round(pressure_from_si(pt.error_pa, p_u), 3) if pt.success else None,
                                    "Error (%)": round(pt.error_pct, 2) if pt.success else None,
                                    "Status": "OK" if pt.success else pt.note,
                                }
                                for pt in mp_res.points
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                    if mp_res.fitted_friction_multiplier is not None and st.button("Apply Fitted Multiplier", key="btn_mp_apply"):
                        project.conditions.friction_multiplier = float(mp_res.fitted_friction_multiplier)
                        st.session_state["result_dirty"] = True
                        st.rerun()

    elif view == "profiles":
        section_header("Pipeline Elevation & Axial Hydraulics", right_text="Stacked Shared-X Profiles")
        _all_sig_p = (project.model_dump_json(), round(result.total_dp_pa, 2))
        _am_p = st.session_state.get("last_all_models") if st.session_state.get("last_all_models_sig") == _all_sig_p else None
        if _am_p is not None and _am_p.rows:
            for _dw in _am_p.divergence_warnings:
                st.warning(_dw)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": r.model_name,
                            "Status": r.status,
                            f"dP ({p_u})": round(pressure_from_si(r.dp_pa, p_u), 3) if r.dp_pa is not None else None,
                            "Max Holdup": round(r.max_holdup, 4) if r.max_holdup is not None else None,
                        }
                        for r in _am_p.rows
                        if r.model_name.startswith(("PipeBeggsAndBrills", "TwoFluidPipe", "PipeGray"))
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        st.plotly_chart(fig_schematic, width="stretch", key="chart_hyd_schematic", config=get_chart_config("pipeline_schematic"))
        st.plotly_chart(fig_profile, width="stretch", key="chart_hyd_profile", config=get_chart_config("pipeline_profile"))
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            section_header("Cumulative Pressure Waterfall", right_text=p_u)
            st.plotly_chart(fig_waterfall, width="stretch", key="chart_hyd_waterfall", config=get_chart_config("pressure_waterfall"))
        with c2:
            section_header("Section Mechanism Decomposition", right_text="Terms marked + computed outside NeqSim")
            st.plotly_chart(fig_dp, width="stretch", key="chart_hyd_dp_bar", config=get_chart_config("dp_breakdown"))

        section_header("Ordered Section Summary Table", right_text="Friction/Gravity/Accel computed outside NeqSim (+)")
        adv_cols = st.checkbox("Show dP breakdown columns (+)", value=True, key="res_show_adv_cols")
        rows = []
        for s in result.sections:
            row = {
                "#": s.index + 1,
                "Section": s.name,
                "Type": s.section_type,
                f"Len ({l_u})": round(length_from_si(s.length_m, l_u), 1),
                f"ID ({d_u})": round(length_from_si(s.diameter_m, d_u), 1),
                f"dP ({p_u})": round(pressure_from_si(s.dp_total_pa, p_u), 2),
                "% dP": round(s.dp_pct, 1),
                f"Out P ({p_u})": round(pressure_from_si(s.p_out_pa, p_u), 2),
                f"Out T ({t_disp_u})": round(temperature_from_si(s.t_out_k, t_u), 1),
                "Avg HL": round(s.avg_holdup, 3),
                "Max HL": round(s.max_holdup, 3),
                "Regime": humanize_regime(s.dominant_regime),
                "v_mix (m/s)": round(s.v_mix_max_m_s, 1),
                "v/v_e": round(s.erosional_ratio, 2) if s.erosional_ratio is not None else None,
            }
            if adv_cols:
                row[f"Fric + ({p_u})"] = round(pressure_from_si(s.dp_friction_pa, p_u), 3)
                row[f"Grav + ({p_u})"] = round(pressure_from_si(s.dp_gravity_pa, p_u), 3)
                row[f"Accel + ({p_u})"] = round(pressure_from_si(s.dp_accel_pa, p_u), 3)
                row[f"Fit + ({p_u})"] = round(pressure_from_si(s.dp_fitting_pa, p_u), 3)
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        cc = run_hydraulic_crosschecks(project, result)
        if cc.items:
            section_header("Classical Hydraulic Cross-Checks (+)", right_text=f"{cc.fluid_regime_type} | E={cc.efficiency_factor:.2f}")
            for w in cc.warnings:
                st.warning(w)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Classical Model": it.method,
                            "Applicability": it.applicability,
                            f"Classical dP ({p_u})": round(pressure_from_si(it.predicted_dp_pa, p_u), 3) if it.predicted_dp_pa is not None else None,
                            f"NeqSim dP ({p_u})": round(pressure_from_si(it.neqsim_dp_pa, p_u), 3),
                            "Diff (%)": f"{it.diff_pct:+.1f}%" if it.diff_pct is not None else "N/A",
                            "Notes": it.notes,
                        }
                        for it in cc.items
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    elif view == "phase":
        section_header("Phase Fractions & Fluid Properties", right_text="Axial Profiles along Pipe")
        ph1, ph2 = st.columns(2, gap="medium")
        with ph1:
            st.plotly_chart(fig_pfrac, width="stretch", key="chart_ph_frac", config=get_chart_config("phase_fractions"))
        with ph2:
            st.plotly_chart(fig_prho, width="stretch", key="chart_ph_rho", config=get_chart_config("phase_densities"))
        st.plotly_chart(fig_pmu, width="stretch", key="chart_ph_mu", config=get_chart_config("phase_viscosities"))

        section_header("Phase Envelope & Operating P-T Path")
        env_sig = (project.fluid.model_dump_json(), round(result.inlet_temperature_k, 4), round(result.inlet_pressure_pa, 2))
        if st.session_state.get("results_env_sig") != env_sig:
            if st.session_state.get("last_env_sig") == env_sig and st.session_state.get("last_env_res") is not None:
                st.session_state["results_env_res"] = st.session_state["last_env_res"]
            else:
                st.session_state["results_env_res"] = compute_phase_envelope(
                    project.fluid, result.inlet_temperature_k, result.inlet_pressure_pa
                )
            st.session_state["results_env_sig"] = env_sig
        res_env = st.session_state.get("results_env_res")
        path_info = analyze_phase_envelope_path(res_env, result.nodes) if res_env is not None else None
        if path_info is not None:
            for w_msg in path_info.warnings:
                st.warning(w_msg)
            if path_info.envelope_available and res_env is not None:
                dt_scale = temp_delta_from_si(1.0, t_u)
                dt_unit = "degF" if t_u == "F" else "K"
                dm_txt = f"{path_info.min_dew_dt_k * dt_scale:+.2f} {dt_unit}" if path_info.min_dew_dt_k is not None else "N/A"
                bm_txt = f"{path_info.min_bubble_dt_k * dt_scale:+.2f} {dt_unit}" if path_info.min_bubble_dt_k is not None else "N/A"
                ev_txt = ("Condensation" if path_info.condensation_detected else "") + (
                    " / " if path_info.condensation_detected and path_info.evaporation_detected else ""
                ) + ("Evaporation" if path_info.evaporation_detected else "")
                st.markdown(
                    f'<div class="wb-key-strip">'
                    f'<div class="wb-key-item"><strong>Min Dew dT +:</strong><span>{dm_txt}</span></div>'
                    f'<div class="wb-key-item"><strong>Min Bubble dT +:</strong><span>{bm_txt}</span></div>'
                    f'<div class="wb-key-item"><strong>Phase Transition:</strong><span>{ev_txt or "Stable"}</span></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                log_p_res = st.checkbox("Log pressure axis", value=False, key="res_env_log_p")
                show_hyd = st.checkbox("Overlay CPA hydrate equilibrium curve (if water present)", value=True, key="res_env_hyd_ov")
                hyd_res = st.session_state.get("last_hydrate")
                if show_hyd and hyd_res is None:
                    hyd_res = compute_hydrate_analysis(project, result)
                    st.session_state["last_hydrate"] = hyd_res
                fig_env_path = build_phase_envelope_figure(
                    res_env,
                    result.inlet_temperature_k,
                    result.inlet_pressure_pa,
                    units,
                    pal,
                    result=result,
                    log_pressure=log_p_res,
                    hydrate_analysis=hyd_res if show_hyd else None,
                )
                st.plotly_chart(fig_env_path, width="stretch", key="chart_ph_env_path", config=get_chart_config("phase_envelope_path"))
                wc = compute_water_content_summary(project.fluid, result.inlet_temperature_k, result.inlet_pressure_pa)
                if wc["water_mol_pct"] and wc["water_mol_pct"] > 0.0:
                    wdp_s = (
                        f"{temperature_from_si(wc['water_dew_point_k'], t_u):.2f} {t_disp_u}"
                        if wc["water_dew_point_k"] is not None
                        else "N/A"
                    )
                    wm_s = f"{wc['wdp_margin_k']:+.1f} K" if wc["wdp_margin_k"] is not None else "N/A"
                    st.markdown(
                        f'<div class="wb-key-strip">'
                        f'<div class="wb-key-item"><strong>Water Content:</strong><span>{wc["mg_per_sm3"]:.1f} mg/Sm3 ({wc["lb_per_mmscf"]:.2f} lb/MMscf)</span></div>'
                        f'<div class="wb-key-item"><strong>Inlet Water Dew Point:</strong><span>{wdp_s}</span></div>'
                        f'<div class="wb-key-item"><strong>Inlet WDP Margin:</strong><span>{wm_s}</span></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                if show_hyd and hyd_res is not None and hyd_res.available:
                    st.caption(f"Hydrate CPA overlay: max subcooling = {hyd_res.max_subcooling_k:+.1f} K (min margin = {hyd_res.min_margin_k:+.1f} K).")
                elif show_hyd and hyd_res is not None and not hyd_res.available:
                    st.caption(f"Hydrate curve unavailable: {hyd_res.unavailable_reason}")
                if res_env.note:
                    st.caption(res_env.note)

        section_header("Component Partitioning Across Phases")
        comp_options = [c.name for c in project.fluid.components if c.amount > 0]
        if comp_options:
            chosen_comp = st.selectbox("Component", options=comp_options, index=0, key="comp_profile_selector")
            fig_comp = build_composition_profile_figure(result, chosen_comp, units, pal)
            st.plotly_chart(fig_comp, width="stretch", key="chart_comp_profile", config=get_chart_config("composition_profile"))

    elif view == "inventory":
        section_header("Liquid Inventory & Low-Point Accumulation", right_text="Trapezoidal holdup integration (+)")
        inv = compute_liquid_inventory(result)
        for iw in inv.warnings:
            st.warning(iw)
        st.markdown(
            f'<div class="wb-key-strip">'
            f'<div class="wb-key-item"><strong>Liquid Vol +:</strong><span>{inv.total_liquid_volume_m3:.3f} m3</span></div>'
            f'<div class="wb-key-item"><strong>Liquid Mass +:</strong><span>{inv.total_liquid_mass_kg:,.1f} kg</span></div>'
            f'<div class="wb-key-item"><strong>Line Fill (Avg HL):</strong><span>{inv.overall_avg_holdup * 100.0:.2f}%</span></div>'
            f'<div class="wb-key-item"><strong>Pigging Est. +:</strong><span>{inv.pigging_sweep_min_m3:.2f}-{inv.pigging_sweep_max_m3:.2f} m3</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption(inv.pigging_sweep_note)
        inv_rows = [
            {
                "#": r.section_index + 1,
                "Section": r.section_name,
                "Len (m)": round(r.length_m, 1),
                "dZ (m)": round(r.elevation_change_m, 1),
                "Avg HL": round(r.avg_holdup, 4),
                "Liq Vol (m3)": round(r.liquid_volume_m3, 3),
                "Liq Mass (kg)": round(r.liquid_mass_kg, 1),
                "Risk Flag": r.risk_reason or "Normal",
            }
            for r in inv.sections
            if r.length_m > 0.0
        ]
        if inv_rows:
            st.dataframe(pd.DataFrame(inv_rows), width="stretch", hide_index=True)
