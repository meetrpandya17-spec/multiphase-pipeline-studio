"""New engineering workbench views: Black-Oil PVT, Terrain RDP import, Sand Erosion, Scale & Asphaltenes."""

from __future__ import annotations

import csv
import io
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.chart_theme import apply_workbench_layout, get_chart_config
from app.widgets import append_run_log, prop_row, section_header
from core.black_oil import evaluate_black_oil_pvt
from core.deposits import compute_asphaltene_screening, compute_scale_profile, compute_wax_pour_point_margins
from core.erosion import compute_erosion_screening
from core.results import ProjectConfig, SimulationResult
from core.terrain import simplify_terrain_profile, terrain_to_pipe_sections
from core.units import UnitPreferences, pressure_from_si, temperature_from_si
from core.hosted import one_at_a_time

compute_scale_profile = one_at_a_time(compute_scale_profile)
compute_erosion_screening = one_at_a_time(compute_erosion_screening)


def render_black_oil_view(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render empirical Black-Oil PVT screening (Standing, Vasquez-Beggs, Glaso, BR, LGE)."""
    p_u = units.pressure
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    cond = project.conditions

    section_header("Black-Oil PVT Correlations (†)", right_text="No lab composition needed")
    st.caption(
        "Empirical PVT screening when compositional chromatography is unavailable: "
        "Standing (1947), Vasquez & Beggs (1980), Glaso (1980), Beggs & Robinson (1975), and Lee-Gonzalez-Eakin (1966). "
        "Computed outside NeqSim (†)."
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        api = prop_row(
            "Stock-Tank Oil Gravity",
            lambda: st.number_input("API Gravity", min_value=10.0, max_value=70.0, value=35.0, step=1.0, key=f"bo_api_{rev}", label_visibility="collapsed"),
            unit="degAPI", pal=pal,
        )
        gas_sg = prop_row(
            "Gas Specific Gravity (Air=1)",
            lambda: st.number_input("Gas SG", min_value=0.55, max_value=1.50, value=0.75, step=0.02, format="%.2f", key=f"bo_gg_{rev}", label_visibility="collapsed"),
            unit="SG", pal=pal,
        )
    with c2:
        gor = prop_row(
            "Solution Gas-Oil Ratio (GOR)",
            lambda: st.number_input("GOR", min_value=0.0, max_value=1000.0, value=90.0, step=5.0, key=f"bo_gor_{rev}", label_visibility="collapsed"),
            unit="Sm3/Sm3", pal=pal,
        )
        st.caption(
            f"Evaluated at active conditions: "
            f"**{pressure_from_si(cond.inlet_pressure_pa, p_u):.2f} {p_u}**, "
            f"**{temperature_from_si(cond.inlet_temperature_k, t_u):.2f} {t_disp}**."
        )

    res = evaluate_black_oil_pvt(
        api=float(api),
        gas_sg=float(gas_sg),
        gor_sm3_sm3=float(gor),
        temperature_k=cond.inlet_temperature_k,
        pressure_pa=cond.inlet_pressure_pa,
    )
    for w in res.warnings:
        st.warning(w)

    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Oil SG:</strong><span>{res.oil_sg:.4f}</span></div>'
        f'<div class="wb-key-item"><strong>Dead Oil μ:</strong><span>{res.dead_oil_visc_cp:.3f} cP</span></div>'
        f'<div class="wb-key-item"><strong>Live Oil μ:</strong><span>{res.live_oil_visc_cp:.3f} cP</span></div>'
        f'<div class="wb-key-item"><strong>Gas μ (LGE):</strong><span>{res.gas_visc_cp:.4f} cP</span></div>'
        f'<div class="wb-key-item"><strong>c_o (VB):</strong><span>{res.oil_compressibility_1_bar:.3e} 1/bar</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    df = pd.DataFrame(
        [
            {
                "Correlation": r.correlation,
                f"Bubble Point ({p_u})": round(pressure_from_si(r.bubble_point_bar * 1e5, p_u), 2),
                "Oil FVF B_o (m3/Sm3)": round(r.oil_fvf_m3_sm3, 4),
                "R_s (Sm3/Sm3)": round(r.solution_gor_sm3_sm3, 2),
                "Notes": r.notes,
            }
            for r in res.rows
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_terrain_import_view(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render GIS/survey CSV simplification (RDP + mandatory extrema preservation)."""
    del units
    section_header("Terrain Survey Simplification (RDP)", right_text="Preserves low points & peaks")
    st.caption(
        "Simplifies dense `(distance_m, elevation_m)` pipeline survey CSV data into optimal pipe segments using "
        "Ramer-Douglas-Peucker while strictly preserving every terrain low point (liquid sump) and high point."
    )

    c1, c2 = st.columns([1.4, 1.0], gap="medium")
    with c1:
        tol_m = prop_row(
            "Vertical Error Tolerance",
            lambda: st.number_input("Tolerance", min_value=0.1, max_value=50.0, value=2.0, step=0.5, key=f"ter_tol_{rev}", label_visibility="collapsed"),
            unit="m", pal=pal,
        )
        max_segs = prop_row(
            "Max Pipe Segments",
            lambda: st.number_input("Max Segments", min_value=2, max_value=60, value=20, step=1, key=f"ter_maxs_{rev}", label_visibility="collapsed"),
            unit="count", pal=pal,
        )
    with c2:
        preserve_ext = st.checkbox("Always pin local low & high points", value=True, key=f"ter_ext_{rev}")
        uploaded = st.file_uploader("Upload CSV (distance_m, elevation_m)", type=["csv", "txt"], key=f"ter_up_{rev}")

    default_text = st.session_state.get("terrain_csv_text", "")
    if uploaded is not None:
        default_text = uploaded.getvalue().decode("utf-8", errors="replace")
        st.session_state["terrain_csv_text"] = default_text

    if st.button("Load Demo Undulating Survey (201 pts)", key=f"ter_demo_{rev}"):
        rows = ["distance_m,elevation_m"]
        for i in range(201):
            x = i * 25.0
            z = -18.0 * math.sin(2.0 * math.pi * i / 80.0) + 0.008 * x
            rows.append(f"{x:.1f},{z:.3f}")
        default_text = "\n".join(rows)
        st.session_state["terrain_csv_text"] = default_text

    raw_text = st.text_area("Survey CSV Data (distance_m, elevation_m)", value=default_text, height=130, key=f"ter_txt_{rev}")
    st.session_state["terrain_csv_text"] = raw_text

    if not raw_text.strip():
        st.info("Upload a survey CSV, paste `(distance_m, elevation_m)` rows, or click **Load Demo Undulating Survey**.")
        return

    pts: list[tuple[float, float]] = []
    reader = csv.reader(io.StringIO(raw_text.strip()))
    for row in reader:
        if len(row) < 2:
            continue
        try:
            pts.append((float(row[0].strip()), float(row[1].strip())))
        except ValueError:
            continue

    if len(pts) < 2:
        st.error("Need at least 2 valid numeric `(distance_m, elevation_m)` rows.")
        return

    res = simplify_terrain_profile(pts, vertical_tolerance_m=float(tol_m), preserve_extrema=bool(preserve_ext), max_segments=int(max_segs))
    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Raw Points:</strong><span>{res.raw_point_count}</span></div>'
        f'<div class="wb-key-item"><strong>Segments:</strong><span>{res.segment_count} ({res.reduction_pct:.1f}% reduction)</span></div>'
        f'<div class="wb-key-item"><strong>Max Error:</strong><span>{res.max_vertical_error_m:.2f} m</span></div>'
        f'<div class="wb-key-item"><strong>Low Points Kept:</strong><span>{res.preserved_low_points}</span></div>'
        f'<div class="wb-key-item"><strong>Peaks Kept:</strong><span>{res.preserved_high_points}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines", name="Raw survey", line=dict(width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=[p.distance_m for p in res.kept_points], y=[p.elevation_m for p in res.kept_points], mode="lines+markers", name="Simplified segments", line=dict(width=2.0), marker=dict(size=5)))
    apply_workbench_layout(fig, pal=pal, height=320)
    fig.update_xaxes(title_text="Distance, m")
    fig.update_yaxes(title_text="Elevation, m")
    st.plotly_chart(fig, use_container_width=True, config=get_chart_config("terrain_simplified"))

    if st.button("Apply Simplified Segments to Pipeline Layout", type="primary", key=f"ter_apply_{rev}"):
        ref = project.sections[0] if project.sections else None
        od = ref.od_m if (ref and ref.od_m) else 0.2191
        wt = ref.wall_thickness_m if (ref and ref.wall_thickness_m) else 0.00818
        rough = ref.roughness_m if ref else 4.5e-5
        new_secs = terrain_to_pipe_sections(res, od_m=od, wall_thickness_m=wt, roughness_m=rough, n_increments=10)
        project.sections = new_secs
        st.session_state["project_rev"] = rev + 1
        st.session_state["result_dirty"] = True
        append_run_log("Info", "I-040", f"Replaced pipeline layout with {len(new_secs)} RDP terrain segments (max err {res.max_vertical_error_m:.2f} m).")
        st.success(f"Applied {len(new_secs)} simplified pipe segments! Open **Sections & elevation** to inspect.")


def render_erosion_view(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render DNV-RP-O501-style sand erosion & API RP 14E integrity screening."""
    del units
    section_header("Sand Erosion & Integrity Screening (†)", right_text="DNV-RP-O501-style + API RP 14E")
    st.caption(
        "Estimates ductile-steel sand erosion rate (mm/yr) and remaining corrosion/erosion allowance life "
        "along solved sections. Screening check computed outside NeqSim (†)."
    )
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        sand_g_s = prop_row(
            "Sand Production Rate",
            lambda: st.number_input("Sand Rate", min_value=0.0, max_value=500.0, value=0.1, step=0.05, format="%.3f", key=f"ero_rate_{rev}", label_visibility="collapsed"),
            unit="g/s", pal=pal,
        )
        dp_um = prop_row(
            "Mean Sand Particle Diameter",
            lambda: st.number_input("Particle d_p", min_value=10.0, max_value=2000.0, value=200.0, step=25.0, key=f"ero_dp_{rev}", label_visibility="collapsed"),
            unit="um", pal=pal,
        )
    with c2:
        mat_opts = ["Carbon steel", "Stainless 316L", "Duplex 2205"]
        mat = prop_row(
            "Pipe Material",
            lambda: st.selectbox("Material", options=mat_opts, index=0, key=f"ero_mat_{rev}", label_visibility="collapsed"),
            unit="alloy", pal=pal,
        )
        rd = prop_row(
            "Bend Radius Ratio (R/D)",
            lambda: st.number_input("R/D", min_value=1.0, max_value=10.0, value=1.5, step=0.5, key=f"ero_rd_{rev}", label_visibility="collapsed"),
            unit="-", pal=pal,
        )

    res = compute_erosion_screening(
        project, result, sand_rate_g_s=float(sand_g_s), particle_diameter_um=float(dp_um), bend_r_over_d=float(rd), material=str(mat)
    )
    if not res.available:
        st.info(res.unavailable_reason or "Run a pipeline simulation first.")
        return

    for w in res.warnings:
        st.warning(w)

    yrs_txt = f"{res.min_years_to_allowance:.1f} yr" if res.min_years_to_allowance is not None else "n/a"
    api_txt = f"{res.max_api_ratio:.2f}" if res.max_api_ratio is not None else "n/a"
    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Overall Risk:</strong><span>{res.overall_risk}</span></div>'
        f'<div class="wb-key-item"><strong>Peak Erosion:</strong><span>{res.max_erosion_rate_mm_yr:.4f} mm/yr</span></div>'
        f'<div class="wb-key-item"><strong>Max API v/v_e:</strong><span>{api_txt}</span></div>'
        f'<div class="wb-key-item"><strong>Min Life to CA:</strong><span>{yrs_txt}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    df = pd.DataFrame(
        [
            {
                "Section": r.section_name,
                "Type": r.section_type,
                "v_max (m/s)": round(r.v_mix_max_m_s, 2),
                "v_e API (m/s)": round(r.v_erosional_api_m_s, 2) if r.v_erosional_api_m_s is not None else None,
                "API v/v_e": round(r.api_ratio, 3) if r.api_ratio is not None else None,
                "Erosion (mm/yr)": round(r.sand_erosion_rate_mm_yr, 4),
                "Years to CA": round(r.years_to_allowance, 1) if r.years_to_allowance is not None else None,
                "Risk": r.risk_level,
            }
            for r in res.rows
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_deposits_view(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    """Render Mineral Scale (NeqSim), Asphaltene (de Boer + SARA CII), and lab WAT / pour-point margins."""
    del units
    section_header("Mineral Scale Tendency (NeqSim)", right_text="SI = log10(IAP/Ksp)")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        ca = prop_row("Ca2+ Concentration", lambda: st.number_input("Ca2+", min_value=0.0, value=200.0, step=25.0, key=f"sc_ca_{rev}", label_visibility="collapsed"), unit="mg/L", pal=pal)
        hco3 = prop_row("HCO3- Concentration", lambda: st.number_input("HCO3-", min_value=0.0, value=300.0, step=25.0, key=f"sc_hco3_{rev}", label_visibility="collapsed"), unit="mg/L", pal=pal)
        ba = prop_row("Ba2+ Concentration", lambda: st.number_input("Ba2+", min_value=0.0, value=10.0, step=5.0, key=f"sc_ba_{rev}", label_visibility="collapsed"), unit="mg/L", pal=pal)
    with c2:
        so4 = prop_row("SO4^2- Concentration", lambda: st.number_input("SO4", min_value=0.0, value=50.0, step=10.0, key=f"sc_so4_{rev}", label_visibility="collapsed"), unit="mg/L", pal=pal)
        fe = prop_row("Fe2+ Concentration", lambda: st.number_input("Fe2+", min_value=0.0, value=0.0, step=5.0, key=f"sc_fe_{rev}", label_visibility="collapsed"), unit="mg/L", pal=pal)
        ph = prop_row("Produced-Water pH", lambda: st.number_input("pH", min_value=2.0, max_value=12.0, value=6.5, step=0.1, key=f"sc_ph_{rev}", label_visibility="collapsed"), unit="pH", pal=pal)

    if st.button("Compute Scale Profile Along Pipeline", type="primary", key=f"btn_sc_{rev}"):
        with st.spinner("Evaluating NeqSim ScalePredictionCalculator along solved nodes..."):
            st.session_state["last_scale_res"] = compute_scale_profile(
                result, calcium_mg_l=float(ca), bicarbonate_mg_l=float(hco3), barium_mg_l=float(ba),
                sulfate_mg_l=float(so4), iron_mg_l=float(fe), ph=float(ph),
            )

    sc_res = st.session_state.get("last_scale_res")
    if sc_res is not None:
        if not sc_res.available:
            st.info(sc_res.unavailable_reason)
        else:
            for w in sc_res.warnings:
                st.warning(w)
            if not sc_res.scaling_risk_detected:
                st.success("All evaluated minerals are undersaturated (SI <= 0) across the pipeline.")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Distance (m)": round(p.distance_m, 1),
                            "T (degC)": round(p.temperature_c, 2),
                            "P (bar)": round(p.pressure_bar, 2),
                            "CaCO3 SI": round(p.caco3_si, 3) if p.caco3_si is not None else None,
                            "BaSO4 SI": round(p.baso4_si, 3) if p.baso4_si is not None else None,
                            "CaSO4 SI": round(p.caso4_si, 3) if p.caso4_si is not None else None,
                            "SrSO4 SI": round(p.srso4_si, 3) if p.srso4_si is not None else None,
                            "FeCO3 SI": round(p.feco3_si, 3) if p.feco3_si is not None else None,
                        }
                        for p in sc_res.nodes
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    section_header("Asphaltene Stability (de Boer & SARA CII)", right_text="NeqSim + Yen et al. (2001)")
    a1, a2 = st.columns(2, gap="medium")
    with a1:
        p_res = prop_row("Reservoir Pressure", lambda: st.number_input("P_res", min_value=1.0, value=350.0, step=10.0, key=f"asp_pr_{rev}", label_visibility="collapsed"), unit="bar", pal=pal)
        p_sat = prop_row("Bubble / Saturation P", lambda: st.number_input("P_sat", min_value=1.0, value=180.0, step=10.0, key=f"asp_ps_{rev}", label_visibility="collapsed"), unit="bar", pal=pal)
        rho_o = prop_row("In-Situ Oil Density", lambda: st.number_input("rho_oil", min_value=200.0, value=680.0, step=10.0, key=f"asp_rho_{rev}", label_visibility="collapsed"), unit="kg/m3", pal=pal)
        asp_wt = prop_row("Asphaltenes (A)", lambda: st.number_input("Asp", min_value=0.0, max_value=30.0, value=2.0, step=0.5, key=f"asp_a_{rev}", label_visibility="collapsed"), unit="wt%", pal=pal)
    with a2:
        sat_wt = prop_row("Saturates (S)", lambda: st.number_input("Sat", min_value=0.0, max_value=100.0, value=55.0, step=1.0, key=f"asp_s_{rev}", label_visibility="collapsed"), unit="wt%", pal=pal)
        aro_wt = prop_row("Aromatics (Ar)", lambda: st.number_input("Aro", min_value=0.0, max_value=100.0, value=25.0, step=1.0, key=f"asp_ar_{rev}", label_visibility="collapsed"), unit="wt%", pal=pal)
        res_wt = prop_row("Resins (R)", lambda: st.number_input("Res", min_value=0.0, max_value=100.0, value=18.0, step=1.0, key=f"asp_r_{rev}", label_visibility="collapsed"), unit="wt%", pal=pal)

    asp = compute_asphaltene_screening(
        reservoir_pressure_bar=float(p_res),
        saturation_pressure_bar=float(p_sat),
        in_situ_density_kg_m3=float(rho_o),
        asphaltene_wt_pct=float(asp_wt),
        saturates_wt_pct=float(sat_wt),
        aromatics_wt_pct=float(aro_wt),
        resins_wt_pct=float(res_wt),
    )
    if asp.available:
        for w in asp.warnings:
            st.warning(w)
        st.markdown(
            f'<div class="wb-key-strip">'
            f'<div class="wb-key-item"><strong>de Boer Risk:</strong><span>{asp.de_boer_risk}</span></div>'
            f'<div class="wb-key-item"><strong>ΔP_sub:</strong><span>{asp.undersaturation_bar:.1f} bar</span></div>'
            f'<div class="wb-key-item"><strong>SARA CII:</strong><span>{f"{asp.cii:.2f}" if asp.cii is not None else "n/a"}</span></div>'
            f'<div class="wb-key-item"><strong>R/A Ratio:</strong><span>{f"{asp.resin_to_asphaltene:.2f}" if asp.resin_to_asphaltene is not None else "n/a"}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"SARA Stability: **{asp.sara_assessment}**.")

    section_header("Lab Wax Appearance Temperature (WAT) & Pour Point Screen", right_text="User-Entered Lab Data (+)")
    st.caption("WAT and pour point are never guessed from compositional proxies; enter measured lab values to check temperature margins along the solved profile.")
    w1, w2 = st.columns(2, gap="medium")
    with w1:
        use_wat = st.checkbox("Check lab WAT margin", value=project.lab_wat_k is not None, key=f"wax_use_wat_{rev}")
        if use_wat:
            wat_c = prop_row(
                "Lab WAT",
                lambda: st.number_input("Lab WAT C", min_value=-100.0, max_value=150.0, value=float((project.lab_wat_k - 273.15) if project.lab_wat_k is not None else 25.0), step=1.0, key=f"wax_wat_c_{rev}", label_visibility="collapsed"),
                unit="degC", pal=pal,
            )
            project.lab_wat_k = float(wat_c) + 273.15
        else:
            project.lab_wat_k = None
    with w2:
        use_pp = st.checkbox("Check lab pour point margin", value=project.lab_pour_point_k is not None, key=f"wax_use_pp_{rev}")
        if use_pp:
            pp_c = prop_row(
                "Lab Pour Point",
                lambda: st.number_input("Lab PP C", min_value=-100.0, max_value=150.0, value=float((project.lab_pour_point_k - 273.15) if project.lab_pour_point_k is not None else 5.0), step=1.0, key=f"wax_pp_c_{rev}", label_visibility="collapsed"),
                unit="degC", pal=pal,
            )
            project.lab_pour_point_k = float(pp_c) + 273.15
        else:
            project.lab_pour_point_k = None

    wax_res = compute_wax_pour_point_margins(result, lab_wat_k=project.lab_wat_k, lab_pour_point_k=project.lab_pour_point_k)
    if wax_res.available:
        for w in wax_res.warnings:
            st.warning(w)
        if not wax_res.wax_risk and not wax_res.gel_risk:
            st.success(f"Fluid stays above entered lab threshold(s) (coldest node: {wax_res.coldest_node_t_k - 273.15:.2f} degC at {wax_res.coldest_distance_m:.0f} m).")
        w_wat_txt = f"{wax_res.min_wat_margin_k:+.2f} K" if wax_res.min_wat_margin_k is not None else "n/a"
        w_pp_txt = f"{wax_res.min_pour_point_margin_k:+.2f} K" if wax_res.min_pour_point_margin_k is not None else "n/a"
        st.markdown(
            f'<div class="wb-key-strip">'
            f'<div class="wb-key-item"><strong>Coldest Node T:</strong><span>{wax_res.coldest_node_t_k - 273.15:.2f} degC @ {wax_res.coldest_distance_m:.0f} m</span></div>'
            f'<div class="wb-key-item"><strong>Min WAT Margin +:</strong><span>{w_wat_txt}</span></div>'
            f'<div class="wb-key-item"><strong>Min Pour-Point Margin +:</strong><span>{w_pp_txt}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif project.lab_wat_k is not None or project.lab_pour_point_k is not None:
        st.info(wax_res.warnings[0])
