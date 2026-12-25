"""Pipeline Geometry, Elevation Profile, Fittings, and ASME NPS Schedule Sizing view."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from app._logic import (
    ambient_override_from_display,
    ambient_override_to_display,
    apply_fitting_preset_selection,
    match_pipe_schedule_label,
    parse_inline_fittings_rows,
)
from app.chart_theme import get_chart_config
from app.charts import (
    build_elevation_sketch_figure,
    build_mechanical_design_figure,
    build_thermal_resistance_figure,
)
from app.widgets import append_run_log, prop_row, render_input_legend, section_header
from core.checks import has_blocking_errors, validate_project
from core.logging_config import get_logger
from core.mechanical import calculate_mechanical_design, select_standard_wall_for_od
from core.pipeline import (
    TYPICAL_FITTING_K,
    resolve_section_geometry,
)
from core.results import PipeSectionConfig, ProjectConfig, ThermalLayerSpec
from core.sensitivity import solve_pipe_diameter
from core.standards import (
    get_b318_location_factors,
    get_fittings_catalog,
    get_material_grades,
    get_materials_meta,
    get_pipe_catalog,
    get_pipe_schedules_meta,
    get_roughness_presets,
)
from core.thermal import compute_multilayer_u
from core.units import (
    UnitPreferences,
    length_from_si,
    length_to_si,
    pressure_from_si,
    pressure_to_si,
)

logger = get_logger(__name__)

SECTION_TYPES = [
    "Horizontal",
    "Inclined",
    "Vertical up",
    "Vertical down",
    "Elbow 90 deg",
    "Generic fitting (K only)",
]


def render_pipe_tab(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    subview: str | None = None,
) -> None:
    """Render Pipeline view ('sections', 'material', 'insulation', or 'fittings')."""
    rev = int(st.session_state.get("project_rev", 0))
    view = subview or "sections"

    if view in ("sections", "fittings"):
        if project.sections:
            section_header("Pipeline Elevation Sketch", right_text=f"{len(project.sections)} total items")
            fig_sketch = build_elevation_sketch_figure(project.sections, units, pal)
            st.plotly_chart(fig_sketch, use_container_width=True, key=f"chart_pipe_sketch_{view}", config=get_chart_config("elevation_sketch"))
        else:
            st.warning("W-009 No pipeline segments defined. Add a pipe section below.")

    if view == "fittings":
        _render_fittings_view(project, units, pal, rev)
    elif view == "material":
        _render_material_view(project, units, pal, rev)
    elif view == "insulation":
        _render_insulation_view(project, units, pal, rev)
    else:
        _render_sections_view(project, units, pal, rev)

    render_input_legend(pal)


def _render_fittings_view(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    d_u = units.diameter
    section_header("Fittings & Minor-Loss Coefficients (Crane TP-410)", right_text="Computed outside NeqSim")

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Add 90 deg Elbow (K=0.75)", type="primary", use_container_width=True, key=f"fit_add_90_{rev}"):
        last_d = project.sections[-1].diameter_m if project.sections else 0.15
        project.sections.append(
            PipeSectionConfig(
                name=f"Elbow {len(project.sections) + 1}",
                section_type="Elbow 90 deg",
                length_m=0.0,
                diameter_m=last_d,
                k_minor=0.75,
                fitting_label="90 deg standard elbow (R/D = 1.0)",
                n_increments=1,
            )
        )
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        append_run_log("Info", "I-042", "Added 90 deg Elbow (K=0.75).")
        st.rerun()

    if b2.button("Add Generic Fitting (K=0.50)", use_container_width=True, key=f"fit_add_gen_{rev}"):
        last_d = project.sections[-1].diameter_m if project.sections else 0.15
        project.sections.append(
            PipeSectionConfig(
                name=f"Fitting {len(project.sections) + 1}",
                section_type="Generic fitting (K only)",
                length_m=0.0,
                diameter_m=last_d,
                k_minor=0.50,
                fitting_label="Custom K",
                n_increments=1,
            )
        )
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        append_run_log("Info", "I-043", "Added generic fitting (K=0.50).")
        st.rerun()

    fittings = [(i, s) for i, s in enumerate(project.sections) if s.section_type in ("Elbow 90 deg", "Generic fitting (K only)")]
    with b3:
        st.markdown(f'<div class="wb-prop-unit">Zero-length fittings: {len(fittings)}</div>', unsafe_allow_html=True)
    with b4:
        inline_k = sum(1 for s in project.sections if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)") and s.k_minor > 0)
        st.markdown(f'<div class="wb-prop-unit">Pipe exit K items: {inline_k}</div>', unsafe_allow_html=True)

    if not fittings:
        st.info("No standalone zero-length fittings configured. Use buttons above to insert elbows/valves between pipe segments.")
    else:
        to_del: int | None = None
        for idx, sec in fittings:
            with st.expander(
                f"#{idx + 1} - {sec.name} [{sec.section_type}] (K={sec.k_minor:.3f}, ID={length_from_si(sec.diameter_m, d_u):.1f} {d_u})",
                expanded=True,
            ):
                fc1, fc2 = st.columns([2.2, 0.8])
                with fc1:
                    new_n = prop_row(
                        "Fitting Name",
                        lambda idx=idx, sec=sec: st.text_input(
                            "Fitting Name", value=sec.name, key=f"fit_name_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit="label",
                        pal=pal,
                    )
                    if new_n != sec.name:
                        sec.name = new_n
                        st.session_state["result_dirty"] = True

                    preset_keys = list(TYPICAL_FITTING_K.keys())
                    sel_fit = prop_row(
                        "Crane Reference Type",
                        lambda idx=idx, sec=sec, preset_keys=preset_keys: st.selectbox(
                            "Fitting Reference",
                            options=preset_keys,
                            index=preset_keys.index(sec.fitting_label) if sec.fitting_label in preset_keys else 0,
                            key=f"fit_ref_{rev}_{idx}",
                            label_visibility="collapsed",
                        ),
                        unit="Crane TP-410",
                        pal=pal,
                    )
                    if apply_fitting_preset_selection(sec, sel_fit):
                        st.session_state["project_rev"] = rev + 1
                        st.session_state["result_dirty"] = True
                        st.rerun()

                    k_err = "K must be >= 0." if sec.k_minor < 0 else ""
                    new_k = prop_row(
                        "Loss Coefficient K",
                        lambda idx=idx, sec=sec: st.number_input(
                            "K", min_value=0.0, value=float(sec.k_minor), step=0.05, format="%.3f",
                            key=f"fit_k_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit="-",
                        required=True,
                        error=k_err,
                        pal=pal,
                    )
                    if abs(new_k - sec.k_minor) > 1e-9:
                        sec.k_minor = float(new_k)
                        st.session_state["result_dirty"] = True

                    diam_d = length_from_si(sec.diameter_m, d_u)
                    new_d = prop_row(
                        "Fitting Inner Diameter",
                        lambda idx=idx, diam_d=diam_d: st.number_input(
                            "Diam", min_value=0.0001, value=float(round(diam_d, 5)),
                            step=10.0 if d_u == "mm" else 0.05, format="%.4f",
                            key=f"fit_d_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit=d_u,
                        required=True,
                        pal=pal,
                    )
                    new_d_si = length_to_si(new_d, d_u)
                    if abs(new_d_si - sec.diameter_m) > 1e-9:
                        sec.diameter_m = new_d_si
                        st.session_state["result_dirty"] = True
                with fc2:
                    if st.button("Remove Fitting", key=f"fit_del_{rev}_{idx}", use_container_width=True):
                        to_del = idx
        if to_del is not None:
            project.sections.pop(to_del)
            st.session_state["project_rev"] = rev + 1
            st.session_state["result_dirty"] = True
            st.rerun()

    # Summary table of all K values across pipeline
    k_rows = [
        {
            "#": i + 1,
            "Element": s.name,
            "Type": s.section_type,
            f"ID ({d_u})": round(length_from_si(s.diameter_m, d_u), 1),
            "K (-)": round(s.k_minor, 3),
            "Reference": s.fitting_label or "-",
        }
        for i, s in enumerate(project.sections)
        if s.section_type in ("Elbow 90 deg", "Generic fitting (K only)") or s.k_minor > 0.0
    ]
    if k_rows:
        st.dataframe(pd.DataFrame(k_rows), use_container_width=True, hide_index=True)


def _render_sections_view(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    l_u = units.length
    d_u = units.diameter
    p_u = units.pressure

    b1, b2, b3, b4 = st.columns([1.15, 1.25, 1.0, 1.05])
    if b1.button("Add Pipe Section", type="primary", use_container_width=True, key=f"sec_add_pipe_{rev}"):
        n = len(project.sections) + 1
        last_d = project.sections[-1].diameter_m if project.sections else 0.15
        project.sections.append(
            PipeSectionConfig(
                name=f"Section {n}",
                section_type="Horizontal",
                length_m=500.0,
                diameter_m=last_d,
            )
        )
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        append_run_log("Info", "I-040", f"Added horizontal pipe section #{n}.")
        st.rerun()

    if b2.button("Add Inclined Pipe", use_container_width=True, key=f"sec_add_inc_{rev}"):
        n = len(project.sections) + 1
        last_d = project.sections[-1].diameter_m if project.sections else 0.15
        len_m = 200.0
        ang = 15.0
        elev_m = len_m * math.sin(math.radians(ang))
        project.sections.append(
            PipeSectionConfig(
                name=f"Inclined {n}",
                section_type="Inclined",
                length_m=len_m,
                diameter_m=last_d,
                angle_deg=ang,
                elevation_m=elev_m,
                n_increments=20,
            )
        )
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        append_run_log("Info", "I-041", f"Added inclined pipe section #{n} ({ang:.0f} deg; adjust angle below).")
        st.rerun()

    if b3.button("Add 90 deg Elbow", use_container_width=True, key=f"sec_add_elb_{rev}"):
        n = len(project.sections) + 1
        last_d = project.sections[-1].diameter_m if project.sections else 0.15
        project.sections.append(
            PipeSectionConfig(
                name=f"Elbow {n}",
                section_type="Elbow 90 deg",
                length_m=0.0,
                diameter_m=last_d,
                k_minor=0.75,
                fitting_label="90 deg standard elbow (R/D = 1.0)",
                n_increments=1,
            )
        )
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        st.rerun()

    if b4.button("Add Generic Fitting", use_container_width=True, key=f"sec_add_fit_{rev}"):
        n = len(project.sections) + 1
        last_d = project.sections[-1].diameter_m if project.sections else 0.15
        project.sections.append(
            PipeSectionConfig(
                name=f"Fitting {n}",
                section_type="Generic fitting (K only)",
                length_m=0.0,
                diameter_m=last_d,
                k_minor=0.50,
                fitting_label="Custom K",
                n_increments=1,
            )
        )
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        st.rerun()

    section_header(f"Ordered Pipeline Sections ({len(project.sections)})", right_text="Upstream to Downstream")
    if not project.sections:
        st.error("E-006 Pipeline has zero sections. Add at least one pipe section.")
        return

    action: tuple[str, int] | None = None
    for idx, sec in enumerate(project.sections):
        is_fitting = sec.section_type in ("Elbow 90 deg", "Generic fitting (K only)")
        if is_fitting:
            summary_len = f"K={sec.k_minor:.2f}"
        elif sec.section_type == "Inclined":
            summary_len = f"L={length_from_si(sec.length_m, l_u):.1f} {l_u}, {sec.angle_deg:.1f} deg, dZ={length_from_si(sec.elevation_m, l_u):.1f} {l_u}"
        else:
            summary_len = f"L={length_from_si(sec.length_m, l_u):.1f} {l_u}, dZ={length_from_si(sec.elevation_m, l_u):.1f} {l_u}"
        hdr = f"#{idx + 1} - {sec.name} [{sec.section_type}] ({summary_len}, ID={length_from_si(sec.diameter_m, d_u):.1f} {d_u})"

        with st.expander(hdr, expanded=(idx == len(project.sections) - 1 and len(project.sections) <= 4)):
            ac = st.columns([1, 1, 1, 1, 2.5])
            if ac[0].button("Move Up", key=f"sec_up_{rev}_{idx}", disabled=(idx == 0), use_container_width=True):
                action = ("up", idx)
            if ac[1].button("Move Down", key=f"sec_dn_{rev}_{idx}", disabled=(idx == len(project.sections) - 1), use_container_width=True):
                action = ("down", idx)
            if ac[2].button("Duplicate", key=f"sec_dup_{rev}_{idx}", use_container_width=True):
                action = ("dup", idx)
            if ac[3].button("Delete", key=f"sec_del_{rev}_{idx}", use_container_width=True):
                action = ("del", idx)

            col_a, col_b = st.columns([1.0, 1.0], gap="medium")
            with col_a:
                new_name = prop_row(
                    "Section Name",
                    lambda idx=idx, sec=sec: st.text_input(
                        "Section Name", value=sec.name, key=f"sec_name_{rev}_{idx}", label_visibility="collapsed"
                    ),
                    unit="label",
                    required=True,
                    pal=pal,
                )
                if new_name != sec.name:
                    sec.name = new_name
                    st.session_state["result_dirty"] = True

                new_type = prop_row(
                    "Section Type",
                    lambda idx=idx, sec=sec: st.selectbox(
                        "Section Type", options=SECTION_TYPES, index=SECTION_TYPES.index(sec.section_type),
                        key=f"sec_type_{rev}_{idx}", label_visibility="collapsed"
                    ),
                    unit="type",
                    required=True,
                    pal=pal,
                )
                if new_type != sec.section_type:
                    sec.section_type = new_type  # type: ignore[assignment]
                    if new_type in ("Elbow 90 deg", "Generic fitting (K only)"):
                        sec.length_m = 0.0
                        sec.elevation_m = 0.0
                        sec.angle_deg = 0.0
                        sec.k_minor = sec.k_minor if sec.k_minor > 0 else (0.75 if new_type == "Elbow 90 deg" else 0.50)
                        sec.n_increments = 1
                    else:
                        if sec.length_m <= 0.0:
                            sec.length_m = 100.0
                        if sec.n_increments < 2:
                            sec.n_increments = 15
                        if new_type == "Inclined" and abs(sec.angle_deg) < 1e-6 and abs(sec.elevation_m) < 1e-6:
                            sec.angle_deg = 15.0
                            sec.elevation_m = sec.length_m * math.sin(math.radians(15.0))
                        _, sec.elevation_m, sec.angle_deg = resolve_section_geometry(sec)
                    st.session_state["project_rev"] = rev + 1
                    st.session_state["result_dirty"] = True
                    st.rerun()

                catalog = get_pipe_catalog(project.design_basis.schedule_standard)
                sched_src, sched_ed = get_pipe_schedules_meta()
                nps_options = ["Custom OD / WT"] + [sp.label for sp in catalog]
                od_cur_m = sec.od_m if sec.od_m is not None else (sec.diameter_m + 2.0 * sec.wall_thickness_m)
                matched_nps = match_pipe_schedule_label(sec, catalog)
                sel_nps = prop_row(
                    f"Standard Size ({project.design_basis.schedule_standard})",
                    lambda idx=idx, matched_nps=matched_nps, nps_options=nps_options: st.selectbox(
                        "NPS Schedule", options=nps_options, index=nps_options.index(matched_nps),
                        key=f"sec_nps_{rev}_{idx}", label_visibility="collapsed"
                    ),
                    unit="schedule",
                    help_text=f"{sched_src} ({sched_ed})",
                    pal=pal,
                )
                if sel_nps != matched_nps and sel_nps != "Custom OD / WT":
                    chosen_sp = next(sp for sp in catalog if sp.label == sel_nps)
                    sec.apply_od_wt(chosen_sp.od_m, chosen_sp.wall_m, chosen_sp.nps, chosen_sp.schedule)
                    st.session_state["project_rev"] = rev + 1
                    st.session_state["result_dirty"] = True
                    st.rerun()

                od_disp = length_from_si(od_cur_m, d_u)
                wt_disp = length_from_si(sec.wall_thickness_m, d_u)
                od_round = float(round(od_disp, 5))
                wt_round = float(round(wt_disp, 5))
                od_err = "OD must exceed 2 * wall thickness." if od_cur_m <= 2.0 * sec.wall_thickness_m else ""
                new_od = prop_row(
                    "Outside Diameter (OD)",
                    lambda idx=idx, od_round=od_round: st.number_input(
                        "OD", min_value=0.0005, value=od_round,
                        step=10.0 if d_u == "mm" else 0.05, format="%.4f",
                        key=f"sec_od_{rev}_{idx}_{d_u}", label_visibility="collapsed"
                    ),
                    unit=d_u,
                    required=True,
                    error=od_err,
                    pal=pal,
                )
                new_wt = prop_row(
                    "Wall Thickness (WT)",
                    lambda idx=idx, wt_round=wt_round: st.number_input(
                        "WT", min_value=0.0, value=wt_round,
                        step=1.0 if d_u == "mm" else 0.01, format="%.4f",
                        key=f"sec_wt_{rev}_{idx}_{d_u}", label_visibility="collapsed"
                    ),
                    unit=d_u,
                    required=True,
                    pal=pal,
                )
                if abs(new_od - od_round) > 1e-5 or abs(new_wt - wt_round) > 1e-5:
                    new_od_si = length_to_si(new_od, d_u)
                    new_wt_si = length_to_si(new_wt, d_u)
                    if new_od_si > 2.0 * new_wt_si:
                        sec.apply_od_wt(new_od_si, new_wt_si)
                        st.session_state["project_rev"] = rev + 1
                        st.session_state["result_dirty"] = True
                        st.rerun()
                    else:
                        st.error("Outside diameter must strictly exceed 2 * wall thickness.")

                prop_row(
                    "Derived Inner Diameter (ID = OD - 2*WT)",
                    lambda sec=sec: st.markdown(f"`{length_from_si(sec.diameter_m, d_u):.3f}`"),
                    unit=d_u,
                    value_kind="calc",
                    pal=pal,
                )

            with col_b:
                if is_fitting:
                    preset_keys = list(TYPICAL_FITTING_K.keys())
                    sel_fit = prop_row(
                        "Crane Fitting Reference",
                        lambda idx=idx, sec=sec, preset_keys=preset_keys: st.selectbox(
                            "Fitting Ref", options=preset_keys,
                            index=preset_keys.index(sec.fitting_label) if sec.fitting_label in preset_keys else 0,
                            key=f"sec_fit_ref_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit="Crane K",
                        pal=pal,
                    )
                    if apply_fitting_preset_selection(sec, sel_fit):
                        st.session_state["project_rev"] = rev + 1
                        st.session_state["result_dirty"] = True
                        st.rerun()

                    new_k = prop_row(
                        "Minor-Loss K",
                        lambda idx=idx, sec=sec: st.number_input(
                            "K", min_value=0.0, value=float(sec.k_minor), step=0.05, format="%.3f",
                            key=f"sec_k_fit_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit="-",
                        required=True,
                        pal=pal,
                    )
                    if abs(new_k - sec.k_minor) > 1e-9:
                        sec.k_minor = float(new_k)
                        st.session_state["result_dirty"] = True
                else:
                    len_disp = length_from_si(sec.length_m, l_u)
                    len_round = float(round(len_disp, 4))
                    l_err = "Section length must be > 0." if sec.length_m <= 0.0 else ""
                    new_len = prop_row(
                        "Section Length",
                        lambda idx=idx, len_round=len_round: st.number_input(
                            "Length", min_value=0.001, value=len_round,
                            step=50.0 if l_u == "m" else 0.1, format="%.3f",
                            key=f"sec_len_{rev}_{idx}_{l_u}", label_visibility="collapsed"
                        ),
                        unit=l_u,
                        required=True,
                        error=l_err,
                        pal=pal,
                    )
                    if abs(new_len - len_round) > 1e-4:
                        new_len_si = length_to_si(new_len, l_u)
                        sec.length_m = new_len_si
                        if sec.section_type == "Inclined":
                            sec.elevation_m = sec.length_m * math.sin(math.radians(sec.angle_deg))
                        _, sec.elevation_m, sec.angle_deg = resolve_section_geometry(sec)
                        st.session_state["project_rev"] = rev + 1
                        st.session_state["result_dirty"] = True
                        st.rerun()

                    rough_presets = get_roughness_presets()
                    r_opts = ["Custom"] + [lbl for lbl, _ in rough_presets]
                    r_match = next(
                        (lbl for lbl, r_m in rough_presets if abs(r_m - sec.roughness_m) < 1e-7),
                        "Custom",
                    )
                    sel_r = prop_row(
                        "Pipe Roughness Material",
                        lambda idx=idx, r_match=r_match, r_opts=r_opts: st.selectbox(
                            "Roughness Preset", options=r_opts, index=r_opts.index(r_match),
                            key=f"sec_rpre_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit="Crane",
                        pal=pal,
                    )
                    if sel_r != r_match and sel_r != "Custom":
                        sec.roughness_m = dict(rough_presets)[sel_r]
                        st.session_state["project_rev"] = rev + 1
                        st.session_state["result_dirty"] = True
                        st.rerun()

                    rough_mm = sec.roughness_m * 1000.0
                    new_rough = prop_row(
                        "Wall Roughness",
                        lambda idx=idx, rough_mm=rough_mm: st.number_input(
                            "Roughness", min_value=0.0, value=float(round(rough_mm, 5)),
                            step=0.005, format="%.4f", key=f"sec_rough_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit="mm",
                        required=True,
                        pal=pal,
                    )
                    if abs(new_rough * 1e-3 - sec.roughness_m) > 1e-10:
                        sec.roughness_m = float(new_rough) * 1e-3
                        st.session_state["result_dirty"] = True

                    new_inc = prop_row(
                        "Calc Increments",
                        lambda idx=idx, sec=sec: st.number_input(
                            "Increments", min_value=1, max_value=200, value=int(sec.n_increments),
                            step=5, key=f"sec_inc_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit="nodes",
                        required=True,
                        pal=pal,
                    )
                    if int(new_inc) != sec.n_increments:
                        sec.n_increments = int(new_inc)
                        st.session_state["result_dirty"] = True

                    if sec.section_type == "Inclined":
                        ang_round = float(round(sec.angle_deg, 2))
                        new_ang = prop_row(
                            "Inclination Angle",
                            lambda idx=idx, ang_round=ang_round: st.number_input(
                                "Angle", min_value=-90.0, max_value=90.0,
                                value=ang_round,
                                step=5.0, format="%.2f", key=f"sec_ang_{rev}_{idx}", label_visibility="collapsed"
                            ),
                            unit="deg",
                            required=True,
                            help_text="Slope angle (-90 vertical down to +90 vertical up; e.g. 15 or 45 deg).",
                            pal=pal,
                        )
                        if abs(new_ang - ang_round) > 1e-4:
                            sec.angle_deg = float(new_ang)
                            sec.elevation_m = sec.length_m * math.sin(math.radians(sec.angle_deg))
                            st.session_state["project_rev"] = rev + 1
                            st.session_state["result_dirty"] = True
                            st.rerun()

                        elev_disp = length_from_si(sec.elevation_m, l_u)
                        elev_round = float(max(-len_round, min(len_round, round(elev_disp, 3))))
                        new_elev = prop_row(
                            "Elevation Change",
                            lambda idx=idx, elev_round=elev_round, len_round=len_round: st.number_input(
                                "dZ", min_value=float(-len_round), max_value=float(len_round),
                                value=elev_round,
                                step=1.0, format="%.3f", key=f"sec_elev_{rev}_{idx}_{l_u}", label_visibility="collapsed"
                            ),
                            unit=l_u,
                            pal=pal,
                        )
                        if abs(new_elev - elev_round) > 1e-3:
                            new_elev_si = length_to_si(new_elev, l_u)
                            sec.elevation_m = new_elev_si
                            sec.angle_deg = math.degrees(math.asin(max(-1.0, min(1.0, sec.elevation_m / sec.length_m))))
                            st.session_state["project_rev"] = rev + 1
                            st.session_state["result_dirty"] = True
                            st.rerun()
                    else:
                        _, sec.elevation_m, sec.angle_deg = resolve_section_geometry(sec)
                        prop_row(
                            "Resolved Angle / dZ",
                            lambda idx=idx, sec=sec: st.markdown(
                                f"`{sec.angle_deg:.1f} deg | dZ={length_from_si(sec.elevation_m, l_u):.2f} {l_u}`"
                            ),
                            unit="auto",
                            value_kind="calc",
                            pal=pal,
                        )

                    new_k_pipe = prop_row(
                        "Outlet Fitting K",
                        lambda idx=idx, sec=sec: st.number_input(
                            "Outlet K", min_value=0.0, value=float(sec.k_minor), step=0.1, format="%.3f",
                            key=f"sec_k_pipe_{rev}_{idx}", label_visibility="collapsed"
                        ),
                        unit="-",
                        value_kind="default" if sec.k_minor == 0 else "user",
                        pal=pal,
                    )
                    if abs(new_k_pipe - sec.k_minor) > 1e-9:
                        sec.k_minor = float(new_k_pipe)
                        st.session_state["result_dirty"] = True

            if not is_fitting:
                with st.expander(f"Inline Fittings on '{sec.name}' ({len(sec.inline_fittings)})", expanded=False):
                    fit_labels = sorted(get_fittings_catalog().keys())
                    inf_df = pd.DataFrame(
                        [
                            {
                                "Fitting": f.fitting_label,
                                "Distance (m)": round(f.distance_m, 1),
                                "Count": int(f.count),
                                "K Method": f.k_method,
                            }
                            for f in sec.inline_fittings
                        ]
                        if sec.inline_fittings
                        else []
                    )
                    if inf_df.empty:
                        inf_df = pd.DataFrame(columns=["Fitting", "Distance (m)", "Count", "K Method"])
                    ed_inf = st.data_editor(
                        inf_df,
                        num_rows="dynamic",
                        use_container_width=True,
                        hide_index=True,
                        key=f"sec_infit_{rev}_{idx}",
                        column_config={
                            "Fitting": st.column_config.SelectboxColumn(options=fit_labels),
                            "Distance (m)": st.column_config.NumberColumn(min_value=0.0, format="%.1f"),
                            "Count": st.column_config.NumberColumn(min_value=1, max_value=100, step=1),
                            "K Method": st.column_config.SelectboxColumn(options=["Crane", "Hooper 2-K", "Darby 3-K"]),
                        },
                    )
                    parsed_infit = parse_inline_fittings_rows(ed_inf.to_dict("records"))
                    if [x.model_dump() for x in parsed_infit] != [x.model_dump() for x in sec.inline_fittings]:
                        sec.inline_fittings = parsed_infit
                        st.session_state["result_dirty"] = True

                with st.expander(f"Section Mechanical Overrides for '{sec.name}'", expanded=False):
                    ov1, ov2, ov3 = st.columns(3)
                    dp_ov_on = ov1.checkbox(
                        "Override Design P",
                        value=(sec.design_pressure_override_pa is not None),
                        key=f"sec_dpov_chk_{rev}_{idx}",
                    )
                    if dp_ov_on:
                        cur_dp = pressure_from_si(sec.design_pressure_override_pa or project.design_basis.design_pressure_pa, p_u)
                        new_sec_dp = ov1.number_input(
                            f"Design P ({p_u})", min_value=0.5, max_value=100000.0, value=float(round(cur_dp, 2)), step=1.0,
                            key=f"sec_dpov_val_{rev}_{idx}_{p_u}",
                        )
                        sec.design_pressure_override_pa = pressure_to_si(float(new_sec_dp), p_u)
                    else:
                        sec.design_pressure_override_pa = None

                    from core.standards import get_b318_location_factors

                    loc_list = list(get_b318_location_factors().keys())
                    loc_opts = ["Inherit Design Basis"] + loc_list
                    loc_idx = 0 if sec.location_class_override not in loc_list else (loc_list.index(sec.location_class_override) + 1)
                    loc_choice = ov2.selectbox(
                        "Location Class (B31.8)",
                        options=loc_opts,
                        index=loc_idx,
                        key=f"sec_locov_{rev}_{idx}",
                    )
                    sec.location_class_override = None if loc_choice == "Inherit Design Basis" else str(loc_choice)

                    ca_ov_on = ov3.checkbox(
                        "Override CA (mm)",
                        value=(sec.corrosion_allowance_override_m is not None),
                        key=f"sec_caov_chk_{rev}_{idx}",
                    )
                    if ca_ov_on:
                        cur_ca_mm = (sec.corrosion_allowance_override_m if sec.corrosion_allowance_override_m is not None else project.design_basis.corrosion_allowance_m) * 1000.0
                        new_sec_ca = ov3.number_input(
                            "CA (mm)", min_value=0.0, max_value=50.0, value=float(round(cur_ca_mm, 2)), step=0.5,
                            key=f"sec_caov_val_{rev}_{idx}",
                        )
                        sec.corrosion_allowance_override_m = float(new_sec_ca) / 1000.0
                    else:
                        sec.corrosion_allowance_override_m = None

    if action is not None:
        act, idx = action
        if act == "up" and idx > 0:
            project.sections[idx - 1], project.sections[idx] = project.sections[idx], project.sections[idx - 1]
        elif act == "down" and idx < len(project.sections) - 1:
            project.sections[idx + 1], project.sections[idx] = project.sections[idx], project.sections[idx + 1]
        elif act == "dup":
            clone = project.sections[idx].model_copy(deep=True)
            clone.name = f"{clone.name} (copy)"
            project.sections.insert(idx + 1, clone)
        elif act == "del":
            project.sections.pop(idx)
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        st.rerun()

    # Pipe Diameter Sizing Solver (ASME NPS / Schedule)
    with st.expander("Pipe Diameter Sizing Solver (ASME B36.10M / API 5L)", expanded=False):
        issues = validate_project(project)
        if has_blocking_errors(issues):
            st.warning("Resolve blocking fluid or condition errors before solving pipe schedules.")
        else:
            sz1, sz2, sz3, sz4 = st.columns(4)
            sched_choice = sz1.selectbox("Wall Schedule", options=["STD", "XS", "All"], index=0, key=f"sz_sched_{rev}")
            def_dp = max(1.0, round(pressure_from_si(project.conditions.inlet_pressure_pa * 0.15, p_u), 2))
            max_dp_disp = sz2.number_input(f"Max Total dP ({p_u})", min_value=0.05, value=float(def_dp), step=0.5, key=f"sz_dp_{rev}")
            max_er = sz3.number_input("Max v/v_e Ratio", min_value=0.1, max_value=5.0, value=1.0, step=0.1, key=f"sz_er_{rev}")
            max_vel = sz4.number_input("Max v_mix (m/s)", min_value=1.0, max_value=100.0, value=20.0, step=1.0, key=f"sz_vel_{rev}")

            if st.button("Solve Standard NPS Candidates", type="primary", key=f"btn_sz_solve_{rev}"):
                with st.spinner("Evaluating ASME NPS candidates in NeqSim..."):
                    st.session_state["last_sizing"] = solve_pipe_diameter(
                        project,
                        max_dp_pa=pressure_to_si(float(max_dp_disp), p_u),
                        max_erosional_ratio=float(max_er),
                        max_velocity_m_s=float(max_vel),
                        schedule_filter=sched_choice,
                    )

            sizing = st.session_state.get("last_sizing")
            if sizing is not None:
                if sizing.recommended_label:
                    st.success(
                        f"Smallest passing candidate: {sizing.recommended_label} "
                        f"(ID={sizing.recommended_id_m * 1000.0:.1f} mm, wall={sizing.recommended_wall_m * 1000.0:.2f} mm)."
                    )
                    if st.button("Apply Recommended NPS ID & Wall to All Sections", key=f"btn_sz_apply_{rev}"):
                        for sec in project.sections:
                            sec.diameter_m = float(sizing.recommended_id_m)
                            sec.wall_thickness_m = float(sizing.recommended_wall_m)
                        st.session_state["project_rev"] = rev + 1
                        st.session_state["result_dirty"] = True
                        st.rerun()
                else:
                    st.warning("No candidate in this schedule satisfies all constraints simultaneously.")
                cand_rows = [
                    {
                        "NPS": f'{c.nps}" ({c.schedule})',
                        "ID (mm)": round(c.id_mm, 1),
                        "Wall (mm)": round(c.wall_mm, 2),
                        f"dP ({p_u})": round(pressure_from_si(c.dp_pa, p_u), 2) if c.dp_pa is not None else None,
                        "v_mix (m/s)": round(c.v_mix_max_m_s, 2) if c.v_mix_max_m_s is not None else None,
                        "v/v_e": round(c.erosional_ratio, 2) if c.erosional_ratio is not None else None,
                        "Max HL": round(c.max_holdup, 3) if c.max_holdup is not None else None,
                        "Status": "Recommended" if c.recommended else ("Pass" if c.passes_all else "Exceeded"),
                    }
                    for c in sizing.candidates
                ]
                st.dataframe(pd.DataFrame(cand_rows), use_container_width=True, hide_index=True)


def _render_material_view(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render Pipe Material, Wall-Thickness Design & Barlow Stress view."""
    p_u = units.pressure
    db = project.design_basis
    section_header("Pipe Material & Wall Thickness (ASME Code Check)", right_text="Computed outside NeqSim (+)")

    pipe_secs = [i for i, s in enumerate(project.sections) if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")]
    if not pipe_secs:
        st.warning("Add at least one pipe section in 'Sections and elevation' to compute wall thickness.")
        return

    c_l, c_r = st.columns([1.05, 1.35], gap="medium")
    with c_l:
        code_opts = ["ASME B31.8", "ASME B31.3", "ASME B31.4"]
        new_code = prop_row(
            "Design Code",
            lambda: st.selectbox("Code", options=code_opts, index=code_opts.index(db.design_code) if db.design_code in code_opts else 0, key=f"mat_code_{rev}", label_visibility="collapsed"),
            unit="standard", pal=pal,
        )
        if new_code != db.design_code:
            db.design_code = new_code  # type: ignore[assignment]
            st.session_state["result_dirty"] = True

        if db.design_code == "ASME B31.8":
            locs = list(get_b318_location_factors().keys())
            new_loc = prop_row(
                "Location Class",
                lambda: st.selectbox("Loc", options=locs, index=locs.index(db.location_class) if db.location_class in locs else 0, key=f"mat_loc_{rev}", label_visibility="collapsed"),
                unit="F", pal=pal,
            )
            if new_loc != db.location_class:
                db.location_class = new_loc
                st.session_state["result_dirty"] = True

        grades = list(get_material_grades().keys())
        new_grade = prop_row(
            "Material Grade",
            lambda: st.selectbox("Grade", options=grades, index=grades.index(db.material_grade) if db.material_grade in grades else 0, key=f"mat_grade_{rev}", label_visibility="collapsed"),
            unit="spec", pal=pal,
        )
        if new_grade != db.material_grade:
            db.material_grade = new_grade
            st.session_state["result_dirty"] = True

        dp_disp = pressure_from_si(db.design_pressure_pa, p_u)
        new_dp = prop_row(
            "Design Pressure",
            lambda: st.number_input("Design P", min_value=0.1, value=float(round(dp_disp, 3)), step=1.0, key=f"mat_dp_{rev}", label_visibility="collapsed"),
            unit=p_u, required=True, pal=pal,
        )
        if abs(pressure_to_si(float(new_dp), p_u) - db.design_pressure_pa) > 1.0:
            db.design_pressure_pa = pressure_to_si(float(new_dp), p_u)

        ref_idx = st.selectbox(
            "Reference Section",
            options=pipe_secs,
            format_func=lambda idx: f"#{idx + 1} - {project.sections[idx].name}",
            key=f"mat_ref_sec_{rev}",
        )
        sim_res = st.session_state.get("sim_result")
        mech = calculate_mechanical_design(project, sim_res, reference_section_index=int(ref_idx))

        rec_wall = select_standard_wall_for_od(mech.od_m, mech.nominal_required_wall_m, db.schedule_standard)
        if rec_wall is not None:
            st.info(
                f"Thinnest {db.schedule_standard} wall meeting design pressure: "
                f"**{rec_wall.label}** (WT = {rec_wall.wall_mm:.2f} mm -> ID = {rec_wall.id_mm:.1f} mm)."
            )
            if st.button("Apply Code-Compliant Standard Wall to All Pipe Sections", type="primary", key=f"btn_mat_apply_{rev}"):
                for sec in project.sections:
                    sec.apply_od_wt(rec_wall.od_m, rec_wall.wall_m, rec_wall.nps, rec_wall.schedule)
                st.session_state["project_rev"] = rev + 1
                st.session_state["result_dirty"] = True
                append_run_log("Info", "I-115", f"Applied standard wall {rec_wall.label} (ID={rec_wall.id_mm:.1f} mm) to pipeline.")
                st.rerun()
        else:
            st.warning(f"No standard {db.schedule_standard} schedule entry satisfies nominal WT >= {mech.nominal_required_wall_m * 1000:.2f} mm for OD={mech.od_m * 1000:.1f} mm.")

    with c_r:
        for w in mech.warnings:
            st.warning(w)
        if mech.passes_wall_check:
            st.success(f"Installed wall ({mech.current_wall_m * 1000:.2f} mm) PASSES {mech.design_code} wall & {mech.pct_smys_design:.1f}% SMYS checks.")
        else:
            st.error("Installed wall fails ASME wall thickness or MAOP checks.")
        st.plotly_chart(build_mechanical_design_figure(mech, units, pal), use_container_width=True, key="chart_pipe_mech", config=get_chart_config("mechanical_design"))
        _, mat_ed = get_materials_meta()
        st.caption(mat_ed)


def _render_insulation_view(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render Multilayer Radial Insulation, Coatings & External Ambient Model."""
    ins = project.insulation
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    section_header("Insulation, Coatings & Ambient Heat Transfer", right_text="Computed outside NeqSim (+)")

    pipe_secs = [s for s in project.sections if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")]
    if not pipe_secs:
        st.warning("Add at least one pipe section first so radial OD/ID dimensions exist.")
        return

    c_l, c_r = st.columns([1.1, 1.3], gap="medium")
    with c_l:
        use_ml = st.checkbox(
            "Use multilayer radial U-value in SPECIFIED_U thermal solver",
            value=bool(ins.use_multilayer_u),
            key=f"ins_use_ml_{rev}",
        )
        if use_ml != ins.use_multilayer_u:
            ins.use_multilayer_u = bool(use_ml)
            st.session_state["result_dirty"] = True

        env_opts = ["subsea", "buried", "above_ground"]
        new_env = prop_row(
            "Environment",
            lambda: st.selectbox("Environment", options=env_opts, index=env_opts.index(ins.environment), key=f"ins_env_{rev}", label_visibility="collapsed"),
            unit="regime", pal=pal,
        )
        if new_env != ins.environment:
            ins.environment = new_env  # type: ignore[assignment]
            st.session_state["result_dirty"] = True

        use_gn = st.checkbox(
            "Auto internal film h_in from fluid Re/Pr/k (Gnielinski E5)",
            value=bool(getattr(ins, "use_gnielinski_internal_h", False)),
            key=f"ins_gniel_{rev}",
        )
        if use_gn != bool(getattr(ins, "use_gnielinski_internal_h", False)):
            ins.use_gnielinski_internal_h = bool(use_gn)
            st.session_state["result_dirty"] = True

        new_hi = prop_row(
            "Inner Film Conv. h_in",
            lambda: st.number_input("h_in", min_value=1.0, max_value=20000.0, value=float(ins.internal_h_w_m2k), step=50.0, disabled=bool(getattr(ins, "use_gnielinski_internal_h", False)), key=f"ins_hi_{rev}", label_visibility="collapsed"),
            unit="W/(m2*K)", pal=pal,
        )
        if abs(new_hi - ins.internal_h_w_m2k) > 1e-6:
            ins.internal_h_w_m2k = float(new_hi)
            st.session_state["result_dirty"] = True

        if ins.environment == "buried":
            bd = prop_row(
                "Burial Depth (centerline)",
                lambda: st.number_input("Burial", min_value=0.1, max_value=20.0, value=float(ins.burial_depth_m), step=0.1, key=f"ins_bd_{rev}", label_visibility="collapsed"),
                unit="m", pal=pal,
            )
            sk = prop_row(
                "Soil Conductivity",
                lambda: st.number_input("Soil k", min_value=0.05, max_value=10.0, value=float(ins.soil_conductivity_w_mk), step=0.1, key=f"ins_sk_{rev}", label_visibility="collapsed"),
                unit="W/(m*K)", pal=pal,
            )
            if abs(bd - ins.burial_depth_m) > 1e-6 or abs(sk - ins.soil_conductivity_w_mk) > 1e-6:
                ins.burial_depth_m = float(bd)
                ins.soil_conductivity_w_mk = float(sk)
                st.session_state["result_dirty"] = True
        elif ins.environment == "above_ground":
            ws = prop_row(
                "Ambient Wind Speed",
                lambda: st.number_input("Wind", min_value=0.0, max_value=60.0, value=float(ins.wind_speed_m_s), step=0.5, key=f"ins_ws_{rev}", label_visibility="collapsed"),
                unit="m/s", pal=pal,
            )
            if abs(ws - ins.wind_speed_m_s) > 1e-6:
                ins.wind_speed_m_s = float(ws)
                st.session_state["result_dirty"] = True
        else:
            he = prop_row(
                "External Seawater h_out",
                lambda: st.number_input("h_out", min_value=1.0, max_value=20000.0, value=float(ins.external_h_w_m2k), step=25.0, key=f"ins_he_{rev}", label_visibility="collapsed"),
                unit="W/(m2*K)", pal=pal,
            )
            if abs(he - ins.external_h_w_m2k) > 1e-6:
                ins.external_h_w_m2k = float(he)
                st.session_state["result_dirty"] = True

        st.markdown("**Coating & Insulation Layers** (ordered inside to outside)")
        from core.cooldown import resolve_layer_rho_cp

        layer_df = pd.DataFrame(
            [
                {
                    "Layer": lyr.name,
                    "Thickness (mm)": round(lyr.thickness_m * 1000.0, 2),
                    "k (W/(m*K))": round(lyr.conductivity_w_mk, 4),
                    "Density (kg/m3)": round(resolve_layer_rho_cp(lyr.name, lyr.density_kg_m3, lyr.cp_j_kgk)[0], 1),
                    "cp (J/kgK)": round(resolve_layer_rho_cp(lyr.name, lyr.density_kg_m3, lyr.cp_j_kgk)[1], 1),
                }
                for lyr in ins.layers
            ]
        )
        edited_layers = st.data_editor(
            layer_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key=f"ins_layers_ed_{rev}",
            column_config={
                "Layer": st.column_config.TextColumn(required=True),
                "Thickness (mm)": st.column_config.NumberColumn(min_value=0.1, max_value=500.0, format="%.2f"),
                "k (W/(m*K))": st.column_config.NumberColumn(min_value=0.001, max_value=100.0, format="%.4f"),
                "Density (kg/m3)": st.column_config.NumberColumn(min_value=10.0, max_value=5000.0, format="%.1f"),
                "cp (J/kgK)": st.column_config.NumberColumn(min_value=100.0, max_value=5000.0, format="%.1f"),
            },
        )
        new_layers: list[ThermalLayerSpec] = []
        for _, r in edited_layers.iterrows():
            try:
                t_mm = float(r["Thickness (mm)"])
                k_val = float(r["k (W/(m*K))"])
                nm = str(r["Layer"] or "Layer").strip()
                d_r, d_c = resolve_layer_rho_cp(nm)
                rho_v = float(r["Density (kg/m3)"]) if not pd.isna(r.get("Density (kg/m3)")) else d_r
                cp_v = float(r["cp (J/kgK)"]) if not pd.isna(r.get("cp (J/kgK)")) else d_c
                if t_mm > 0 and k_val > 0 and nm:
                    new_layers.append(
                        ThermalLayerSpec(
                            name=nm, thickness_m=t_mm / 1000.0, conductivity_w_mk=k_val,
                            density_kg_m3=max(10.0, rho_v), cp_j_kgk=max(100.0, cp_v),
                        )
                    )
            except (ValueError, TypeError, KeyError) as exc:
                logger.warning("Skipped invalid thermal insulation layer row: %s", exc, exc_info=True)
                continue
        if new_layers and [l.model_dump() for l in new_layers] != [l.model_dump() for l in ins.layers]:
            ins.layers = new_layers
            st.session_state["result_dirty"] = True

        with st.expander(f"Section Ambient Temperature Overrides ({t_disp})", expanded=False):
            st.caption("Leave blank/None to inherit global ambient temperature from Conditions.")
            for si, sec in enumerate(pipe_secs):
                cur_t = sec.ambient_temperature_override_k
                use_ov = st.checkbox(
                    f"Override #{si + 1} {sec.name}",
                    value=(cur_t is not None),
                    key=f"ins_ov_chk_{rev}_{si}",
                )
                if use_ov:
                    init_t = ambient_override_to_display(cur_t, project.conditions.ambient_temperature_k, t_u)
                    val_t = st.number_input(
                        f"{sec.name} Tamb ({t_disp})", value=init_t, step=1.0,
                        key=f"ins_ov_val_{rev}_{si}",
                    )
                    sec.ambient_temperature_override_k = ambient_override_from_display(float(val_t), t_u, True)
                else:
                    sec.ambient_temperature_override_k = ambient_override_from_display(0.0, t_u, False)

    with c_r:
        mat_spec = get_material_grades().get(project.design_basis.material_grade)
        steel_k = float(mat_spec.k_w_mk) if mat_spec is not None else 45.0
        th_res = compute_multilayer_u(ins, pipe_secs[0], steel_conductivity_w_mk=steel_k)
        st.markdown(
            f'<div class="wb-key-strip">'
            f'<div class="wb-key-item"><strong>U_inside (NeqSim):</strong><span>{th_res.u_for_neqsim_w_m2k:.3f} W/(m2*K)</span></div>'
            f'<div class="wb-key-item"><strong>U_outside:</strong><span>{th_res.u_outside_w_m2k:.3f} W/(m2*K)</span></div>'
            f'<div class="wb-key-item"><strong>Coated OD:</strong><span>{th_res.outer_diameter_with_coat_m * 1000:.1f} mm</span></div>'
            f'<div class="wb-key-item"><strong>Active Thermal:</strong><span>{project.conditions.thermal_mode}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if not ins.use_multilayer_u or project.conditions.thermal_mode != "SPECIFIED_U":
            st.info("Enable multilayer U above AND set Thermal Mode = SPECIFIED_U in Conditions to feed this U-value into NeqSim.")
        st.plotly_chart(build_thermal_resistance_figure(th_res, pal), use_container_width=True, key="chart_ins_res", config=get_chart_config("thermal_resistance"))
