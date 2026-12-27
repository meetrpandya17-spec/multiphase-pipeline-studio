"""Flow Assurance workspace: Hydrates & Inhibitor Dosing (with case envelope), Corrosion, Slugging, Cooldown."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.chart_theme import get_chart_config
from app.charts import (
    build_cooldown_figure,
    build_corrosion_profile_figure,
    build_hydrate_subcooling_profile_figure,
)
from app.widgets import append_run_log, prop_row, section_header
from core.bb_reference import run_all_models_comparison
from core.cases import run_operating_cases
from core.cooldown import compute_all_sections_cooldown
from core.corrosion import compute_corrosion_envelope, compute_corrosion_profile
from core.hydrates import compute_hydrate_analysis, compute_hydrate_envelope
from core.results import ProjectConfig, SimulationResult
from core.slugging import compute_liquid_surge_screening, compute_slugging_and_velocity
from core.hosted import one_at_a_time
from core.units import (
    UnitPreferences,
    pressure_from_si,
    pressure_to_si,
    temp_delta_from_si,
    temperature_from_si,
)

run_operating_cases = one_at_a_time(run_operating_cases)
run_all_models_comparison = one_at_a_time(run_all_models_comparison)
compute_hydrate_analysis = one_at_a_time(compute_hydrate_analysis)
compute_hydrate_envelope = one_at_a_time(compute_hydrate_envelope)
compute_corrosion_profile = one_at_a_time(compute_corrosion_profile)
compute_corrosion_envelope = one_at_a_time(compute_corrosion_envelope)
compute_all_sections_cooldown = one_at_a_time(compute_all_sections_cooldown)


def render_flow_assurance_tab(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    subview: str = "hydrates",
) -> None:
    """Route Flow assurance workbench nodes cleanly with applicability gating."""
    rev = int(st.session_state.get("project_rev", 0))
    if subview == "corrosion":
        _render_corrosion_view(project, result, units, pal, rev)
    elif subview == "slugging":
        _render_slugging_view(project, result, units, pal, rev)
    elif subview == "cooldown":
        _render_cooldown_view(project, result, units, pal, rev)
    else:
        _render_hydrates_view(project, result, units, pal, rev)


def _render_hydrates_view(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    p_u = units.pressure
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    dt_scale = temp_delta_from_si(1.0, t_u)
    dt_u = "degF" if t_u == "F" else "K"

    section_header("Gas Hydrate Equilibrium, Water Dew Point & Inhibitor Dosing", right_text="NeqSim CPA (Mol-Basis Invariant)")

    c_l, c_r = st.columns(2, gap="medium")
    with c_l:
        m_disp = prop_row(
            "Hydrate Design Margin",
            lambda: st.number_input("Margin", min_value=0.0, max_value=30.0, value=float(round(project.hydrate_design_margin_k * dt_scale, 2)), step=0.5, key=f"fa_hmarg_{rev}", label_visibility="collapsed"),
            unit=dt_u, pal=pal,
        )
        project.hydrate_design_margin_k = float(m_disp) / dt_scale

        inh_opts = ["MEG", "methanol", "ethanol", "KHI/AA"]
        inh_sel = prop_row(
            "Inhibitor Type",
            lambda: st.selectbox("Inhibitor", options=inh_opts, index=inh_opts.index(project.inhibitor_type), key=f"fa_inh_{rev}", label_visibility="collapsed"),
            unit="chemical", pal=pal,
        )
        project.inhibitor_type = inh_sel  # type: ignore[assignment]

    with c_r:
        if project.inhibitor_type == "KHI/AA":
            ppm = prop_row(
                "KHI / AA Dosage Target",
                lambda: st.number_input("Dosage", min_value=100.0, max_value=50000.0, value=float(project.khi_dosage_ppm), step=500.0, key=f"fa_khi_{rev}", label_visibility="collapsed"),
                unit="ppm (water)", pal=pal,
            )
            project.khi_dosage_ppm = float(ppm)
        else:
            lean_pct = prop_row(
                "Lean Inhibitor Strength",
                lambda: st.number_input("Lean wt%", min_value=20.0, max_value=100.0, value=float(project.lean_inhibitor_wt_pct), step=5.0, key=f"fa_lean_{rev}", label_visibility="collapsed"),
                unit="wt%", pal=pal,
            )
            project.lean_inhibitor_wt_pct = float(lean_pct)

        bd_default = round(pressure_from_si(min(1_000_000.0, project.conditions.inlet_pressure_pa * 0.5), p_u), 2)
        bd_disp = prop_row(
            "Blowdown Final Pressure",
            lambda: st.number_input("Blowdown P", min_value=1.0, value=float(max(1.0, bd_default)), step=1.0, key=f"fa_bdp_{rev}", label_visibility="collapsed"),
            unit=p_u, pal=pal,
        )
        bd_pa = pressure_to_si(float(bd_disp), p_u)

    b1, b2 = st.columns([1.2, 1.3])
    run_base = b1.button("Compute Hydrate & Inhibitor Dosing", type="primary", use_container_width=True, key=f"btn_fa_hyd_{rev}")
    run_env = b2.button("Evaluate Across All Operating Cases", use_container_width=True, key=f"btn_fa_hyd_env_{rev}")

    if run_base:
        with st.spinner("Evaluating NeqSim CPA hydrate curve, water dew point & partitioning..."):
            cases_env = st.session_state.get("last_cases")
            if cases_env is not None and getattr(cases_env, "rows", None):
                h_env = compute_hydrate_envelope(project, cases_env, base_sim_result=result, blowdown_p_pa=bd_pa)
                st.session_state["last_hydrate_envelope"] = h_env
                hyd = h_env.governing_analysis
            else:
                hyd = compute_hydrate_analysis(project, result, blowdown_p_pa=bd_pa)
                st.session_state["last_hydrate_envelope"] = None
        st.session_state["last_hydrate"] = hyd
        if hyd and hyd.available:
            append_run_log("Info", "I-310", hyd.hydrates_status_message or f"Hydrate check: margin={hyd.min_margin_k:+.1f} K.")
        elif hyd:
            append_run_log("Info", "I-311", f"Hydrate check inactive: {hyd.unavailable_reason}")

    if run_env:
        with st.spinner("Running Operating Cases and evaluating hydrates across every case..."):
            cases_env = run_operating_cases(project)
            st.session_state["last_cases"] = cases_env
            h_env = compute_hydrate_envelope(project, cases_env, base_sim_result=result, blowdown_p_pa=bd_pa)
            st.session_state["last_hydrate_envelope"] = h_env
            st.session_state["last_hydrate"] = h_env.governing_analysis
            append_run_log("Info", "I-312", f"Hydrate envelope evaluated ({len(h_env.case_rows)} cases, governing={h_env.governing_case_name}).")

    cases_env_cached = st.session_state.get("last_cases")
    if cases_env_cached is not None and getattr(cases_env_cached, "warnings", None):
        for cw in cases_env_cached.warnings:
            st.warning(cw)
    h_env = st.session_state.get("last_hydrate_envelope")
    if h_env is not None and len(h_env.case_rows) > 0:
        section_header(f"Operating-Case Hydrate Envelope (Governing: {h_env.governing_case_name})")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Case": r.case_name,
                        "Min T": f"{temperature_from_si(r.min_temp_k, t_u):.1f} {t_disp}" if r.success else "-",
                        "Free Water?": "Yes" if r.hydrates_possible else "No (Dry/Above WDP)",
                        "Water (kg/h)": round(r.water_mass_flow_kg_h, 1),
                        f"WDP Margin ({dt_u})": round(r.min_wdp_margin_k * dt_scale, 1) if r.min_wdp_margin_k is not None else None,
                        f"Hyd Margin ({dt_u})": round(r.min_margin_k * dt_scale, 1) if r.success else None,
                        "Req. wt%": round(r.required_aq_wt_pct, 2),
                        "Lean Inj (kg/h)": round(r.lean_inhibitor_kg_h, 1),
                        "Status": r.status,
                    }
                    for r in h_env.case_rows
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    hyd = st.session_state.get("last_hydrate")
    if hyd is None:
        st.info("Click 'Compute Hydrate & Inhibitor Dosing' above to evaluate water dew point and hydrate margin.")
        return

    if not hyd.available:
        st.info(f"Module Inactive: {hyd.unavailable_reason}")
        return

    for w in hyd.warnings:
        st.warning(w)
    if hyd.salinity_depression_k > 0.0:
        st.info(f"Produced water salinity ({project.fluid.salinity_wt_pct:.2f} wt% NaCl) depresses T_hyd by {hyd.salinity_depression_k * dt_scale:.2f} {dt_u}.")

    if not hyd.hydrates_possible:
        st.success(hyd.hydrates_status_message)
        wdp_txt = f"{temperature_from_si(hyd.worst_wdp_k, t_u):.2f} {t_disp}" if hyd.worst_wdp_k else "N/A"
        wm_txt = f"{hyd.min_wdp_margin_k * dt_scale:+.2f} {dt_u}" if hyd.min_wdp_margin_k is not None else "N/A"
        st.markdown(
            f'<div class="wb-key-strip">'
            f'<div class="wb-key-item"><strong>Hydrate State:</strong><span>Not possible (no free water)</span></div>'
            f'<div class="wb-key-item"><strong>Coldest Fluid T:</strong><span>{temperature_from_si(hyd.worst_node_temp_k, t_u):.2f} {t_disp}</span></div>'
            f'<div class="wb-key-item"><strong>Peak Water Dew Point:</strong><span>{wdp_txt}</span></div>'
            f'<div class="wb-key-item"><strong>Min WDP Margin:</strong><span>{wm_txt}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if hyd.node_risks:
            st.plotly_chart(build_hydrate_subcooling_profile_figure(hyd, units, pal), use_container_width=True, key="chart_fa_hyd_prof", config=get_chart_config("hydrate_subcooling"))
        return

    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Worst Uninhibited T_hyd:</strong><span>{temperature_from_si(hyd.worst_t_hyd_k, t_u):.2f} {t_disp}</span></div>'
        f'<div class="wb-key-item"><strong>Coldest Wetted T:</strong><span>{temperature_from_si(hyd.worst_node_temp_k, t_u):.2f} {t_disp}</span></div>'
        f'<div class="wb-key-item"><strong>Min Hydrate Margin:</strong><span>{hyd.min_margin_k * dt_scale:+.2f} {dt_u}</span></div>'
        f'<div class="wb-key-item"><strong>Max Subcooling:</strong><span>{hyd.max_subcooling_k * dt_scale:+.2f} {dt_u}</span></div>'
        f'<div class="wb-key-item"><strong>Min WDP Margin:</strong><span>{f"{hyd.min_wdp_margin_k * dt_scale:+.1f} {dt_u}" if hyd.min_wdp_margin_k is not None else "Free water"}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if hyd.node_risks:
        st.plotly_chart(build_hydrate_subcooling_profile_figure(hyd, units, pal), use_container_width=True, key="chart_fa_hyd_prof", config=get_chart_config("hydrate_subcooling"))

    if hyd.dosing is not None:
        d = hyd.dosing
        section_header(f"Inhibitor Requirement Summary ({d.inhibitor_type} | Gov. Loss State: {d.governing_loss_state})", right_text="Target T_fluid - Margin")
        dose_rows = [
            {"Quantity": "Required Depression dT", "Value": f"{d.required_depression_k * dt_scale:.2f}", "Unit": dt_u},
            {"Quantity": "Aqueous Water Mass Flow", "Value": f"{d.water_mass_flow_kg_h:,.1f}", "Unit": "kg/h"},
            {"Quantity": "NeqSim CPA Required Aqueous wt%", "Value": f"{d.aqueous_wt_pct_neqsim:.2f}" if d.aqueous_wt_pct_neqsim is not None else "N/A", "Unit": "wt%"},
            {"Quantity": "Hammerschmidt (1934) Cross-Check (+)", "Value": f"{d.aqueous_wt_pct_hammerschmidt:.2f}" if d.aqueous_wt_pct_hammerschmidt is not None else "N/A", "Unit": "wt%"},
            {"Quantity": "Nielsen-Bucklin (1983) Cross-Check (+)", "Value": f"{d.aqueous_wt_pct_nielsen_bucklin:.2f}" if d.aqueous_wt_pct_nielsen_bucklin is not None else "N/A (MeOH only)", "Unit": "wt%"},
            {"Quantity": "Worst-Node Inhibitor Loss (Gas / Oil)", "Value": f"{d.gas_loss_pct_worst:.2f}% gas / {d.oil_loss_pct_worst:.2f}% oil", "Unit": "%"},
            {"Quantity": "Inlet-State Inhibitor Loss (Gas / Oil)", "Value": f"{d.gas_loss_pct_inlet:.2f}% gas / {d.oil_loss_pct_inlet:.2f}% oil", "Unit": "%"},
            {"Quantity": f"Governing Split ({d.governing_loss_state})", "Value": f"{d.gas_loss_pct:.2f}% gas / {d.oil_loss_pct:.2f}% oil", "Unit": "%"},
            {"Quantity": "Total Neat Chemical Injection Rate (+)", "Value": f"{d.neat_inhibitor_kg_h:,.1f}" if d.neat_inhibitor_kg_h is not None else "Unreachable", "Unit": "kg/h"},
            {"Quantity": f"Total Lean Injection Rate ({project.lean_inhibitor_wt_pct:.0f} wt%) (+)", "Value": f"{d.lean_inhibitor_kg_h:,.1f}" if d.lean_inhibitor_kg_h is not None else "Unreachable", "Unit": "kg/h"},
        ]
        st.dataframe(pd.DataFrame(dose_rows), use_container_width=True, hide_index=True)
        if d.unreachable_error:
            st.error(d.unreachable_error)
        if d.validity_warning:
            st.warning(d.validity_warning)
        if d.nielsen_bucklin_note:
            st.caption(d.nielsen_bucklin_note)

    if hyd.blowdown is not None:
        bd = hyd.blowdown
        section_header("Blowdown / Depressurization Bounds (Isenthalpic PHflash & Isentropic PSflash)")
        if bd.at_risk:
            st.warning(bd.note)
        else:
            st.info(bd.note)
    for n in hyd.notes:
        st.caption(n)


def _render_cross_model_spread(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    key_prefix: str,
) -> None:
    """Show Beggs & Brill, Two-Fluid, and Gray side-by-side with >20% divergence warnings."""
    if result is None or not result.success:
        return
    p_u = units.pressure
    all_sig = (project.model_dump_json(), round(result.total_dp_pa, 2))
    section_header("Cross-Model Check (Beggs & Brill vs Two-Fluid vs Gray)", right_text="Flags > 20% spread")
    am_comp = (
        st.session_state.get("last_all_models")
        if st.session_state.get("last_all_models_sig") == all_sig
        else None
    )
    if am_comp is None:
        if st.button("Compare Pipe Models Side-by-Side", key=f"btn_cmp_{key_prefix}"):
            with st.spinner("Comparing PipeBeggsAndBrills, TwoFluidPipe & PipeGray..."):
                st.session_state["last_all_models"] = run_all_models_comparison(project, main_result=result)
                st.session_state["last_all_models_sig"] = all_sig
                st.rerun()
        return

    for dw in am_comp.divergence_warnings:
        st.warning(dw)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Model": r.model_name,
                    "Status": r.status,
                    f"dP ({p_u})": round(pressure_from_si(r.dp_pa, p_u), 3) if r.dp_pa is not None else None,
                    "Max Holdup": round(r.max_holdup, 4) if r.max_holdup is not None else None,
                }
                for r in am_comp.rows
                if r.model_name.startswith(("PipeBeggsAndBrills", "TwoFluidPipe", "PipeGray"))
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


def _render_corrosion_view(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    section_header("CO2 Corrosion & ISO 15156 Sour Service", right_text="NeqSim CO2 fugacity & pH +")

    c_e1, c_e2 = st.columns(2, gap="medium")
    with c_e1:
        inh_eff = prop_row(
            "Inhibitor Efficiency (when active)",
            lambda: st.number_input("Inhibitor Eff %", min_value=0.0, max_value=99.0, value=float(project.corrosion_inhibitor_eff_pct), step=5.0, key=f"fa_corr_eff_{rev}", label_visibility="collapsed"),
            unit="%", pal=pal,
        )
    with c_e2:
        inh_avail = prop_row(
            "Inhibitor Availability (uptime)",
            lambda: st.number_input("Inhibitor Avail %", min_value=0.0, max_value=100.0, value=float(project.corrosion_inhibitor_availability_pct), step=1.0, key=f"fa_corr_avail_{rev}", label_visibility="collapsed"),
            unit="%", pal=pal,
        )
    project.corrosion_inhibitor_eff_pct = float(inh_eff)
    project.corrosion_inhibitor_availability_pct = float(inh_avail)

    cb1, cb2 = st.columns([1.2, 1.3])
    if cb1.button("Evaluate Corrosion & Sour-Service Screen", type="primary", use_container_width=True, key=f"btn_fa_corr_{rev}"):
        with st.spinner("Evaluating NeqSim CO2 fugacities, aqueous pH & de Waard-Lotz-Dugstad 1995..."):
            corr = compute_corrosion_profile(project, result)
        st.session_state["last_corrosion"] = corr
        st.session_state["last_corr_env"] = None
        if corr.available:
            append_run_log("Info", "I-320", f"Corrosion check: max CR={corr.max_cr_inhibited_mm_yr:.2f} mm/yr.")

    if cb2.button("Evaluate Across All Operating Cases", use_container_width=True, key=f"btn_fa_corr_env_{rev}"):
        with st.spinner("Running Operating Cases and evaluating corrosion across every case..."):
            cases_env = run_operating_cases(project)
            st.session_state["last_cases"] = cases_env
            gov_name, corr_gov = compute_corrosion_envelope(project, cases_env, base_sim_result=result)
            st.session_state["last_corrosion"] = corr_gov
            st.session_state["last_corr_env"] = gov_name
            append_run_log("Info", "I-321", f"Corrosion envelope evaluated (governing={gov_name}).")

    if st.session_state.get("last_corr_env"):
        st.info(f"Showing governing corrosion operating case: **{st.session_state['last_corr_env']}**")

    corr = st.session_state.get("last_corrosion")
    if corr is None:
        st.info("Click 'Evaluate Corrosion & Sour-Service Screen' above to analyze CO2/H2S corrosivity.")
        return
    if not corr.available:
        st.info(f"Module Inactive: {corr.unavailable_reason}")
        return

    for w in corr.warnings:
        st.warning(w)
    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Wetted Pipe Length:</strong><span>{corr.wetted_length_pct:.0f}%</span></div>'
        f'<div class="wb-key-item"><strong>Max f_CO2:</strong><span>{corr.max_co2_fugacity_bar:.3f} bar</span></div>'
        f'<div class="wb-key-item"><strong>Min Aqueous pH:</strong><span>{f"{corr.min_ph:.2f}" if corr.min_ph is not None else "N/A"}</span></div>'
        f'<div class="wb-key-item"><strong>Max Uninhibited CR +:</strong><span>{corr.max_cr_uninhibited_mm_yr:.2f} mm/yr</span></div>'
        f'<div class="wb-key-item"><strong>Max Inhibited CR +:</strong><span>{corr.max_cr_inhibited_mm_yr:.2f} mm/yr</span></div>'
        f'<div class="wb-key-item"><strong>Effective CR ({corr.inhibitor_availability_pct:.0f}% avail) +:</strong><span>{corr.max_cr_effective_mm_yr:.2f} mm/yr</span></div>'
        f'<div class="wb-key-item"><strong>{project.design_basis.design_life_years:.0f}-yr Loss vs CA +:</strong><span>{corr.cumulative_loss_mm:.1f} / {corr.design_corrosion_allowance_mm:.1f} mm</span></div>'
        f'<div class="wb-key-item"><strong>ISO 15156 Sour +:</strong><span>{"Required" if corr.sour_service_required else "Sweet (<0.3 kPa)"}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if corr.nodes:
        st.plotly_chart(build_corrosion_profile_figure(corr, units, pal), use_container_width=True, key="chart_fa_corr", config=get_chart_config("corrosion_profile"))
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        f"Dist ({units.length})": round(n.distance_m, 1),
                        f"T ({t_disp})": round(temperature_from_si(n.temperature_k, t_u), 1),
                        "Free Water": "Yes" if n.free_water_present else "No",
                        "f_CO2 (bar)": round(n.co2_fugacity_bar, 3),
                        "p_H2S (kPa)": round(n.h2s_partial_pressure_pa / 1000.0, 3),
                        "pH": round(n.aqueous_ph, 2) if n.aqueous_ph is not None else None,
                        "Vr (mm/yr) +": round(n.v_reaction_mm_yr, 2),
                        "Vm (mm/yr) +": round(n.v_mass_transfer_mm_yr, 2),
                        "Uninh CR (mm/yr) +": round(n.cr_uninhibited_mm_yr, 2),
                        "Inh CR (mm/yr) +": round(n.cr_inhibited_mm_yr, 2),
                    }
                    for n in corr.nodes
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    for n in corr.notes:
        st.caption(n)
    _render_cross_model_spread(project, result, units, key_prefix="corr")


def _render_slugging_view(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    del pal
    section_header("Slugging Screening, Velocity Criteria & Wax Gate", right_text="Computed outside NeqSim (+)")
    sl = compute_slugging_and_velocity(project, result)
    if not sl.available:
        st.info(f"Module Inactive: {sl.unavailable_reason}")
        return

    for w in sl.warnings:
        st.warning(w)
    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Max v/v_e +:</strong><span>{f"{sl.max_erosional_ratio:.2f}" if sl.max_erosional_ratio is not None else "N/A"}</span></div>'
        f'<div class="wb-key-item"><strong>Max rho*v^2 +:</strong><span>{sl.max_rho_v2_pa / 1000.0:.1f} kPa</span></div>'
        f'<div class="wb-key-item"><strong>Hydrodynamic Slug +:</strong><span>{f"L={sl.est_slug_length_m:.1f} m, f={sl.est_slug_frequency_hz:.2f} Hz" if sl.has_intermittent_regime and sl.est_slug_length_m else "Not triggered"}</span></div>'
        f'<div class="wb-key-item"><strong>Pigging Surge +:</strong><span>{sl.pigging_sweep_min_m3:.2f}-{sl.pigging_sweep_max_m3:.2f} m3</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if sl.velocity_rows:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Section": r.section_name,
                        "Type": r.section_type,
                        "v_sg max (m/s)": round(r.v_sg_max_m_s, 2),
                        "v_sl max (m/s)": round(r.v_sl_max_m_s, 2),
                        "v_mix min (m/s)": round(r.v_mix_min_m_s, 2),
                        "v_mix max (m/s)": round(r.v_mix_max_m_s, 2),
                        "v/v_e max": round(r.erosional_ratio_max, 2) if r.erosional_ratio_max is not None else None,
                        "rho*v^2 (kPa)": round(r.rho_v2_max_pa / 1000.0, 1),
                        "Assessment": r.status,
                    }
                    for r in sl.velocity_rows
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    if sl.severe_slug_pairs:
        section_header("Terrain / Riser-Base Severe Slugging Screen (Boe 1981)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Downhill Section": p.upstream_section,
                        "Riser Section": p.riser_section,
                        "Riser dZ (m)": round(p.riser_height_m, 1),
                        "Boe Pi_ss": round(p.boe_pi_ss, 2),
                        "Risk": "Severe Slugging Potential" if p.unstable_severe_slugging else "Stable",
                        "Note": p.note,
                    }
                    for p in sl.severe_slug_pairs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    section_header("Wax Appearance Temperature (WAT)")
    st.info(f"Module Disabled (Unavailable in Current NeqSim Setup): {sl.wax_unavailable_reason}")
    _render_cross_model_spread(project, result, units, key_prefix="slug")
    if sl.service_mode == "Liquid":
        section_header("Liquid-Line Joukowsky Surge Screening (+)", right_text="Single-phase liquid water-hammer screening")
        sc1, sc2 = st.columns(2)
        t_close = sc1.number_input("Valve Closure Time (s)", min_value=0.1, max_value=120.0, value=2.0, step=0.5, key=f"surge_tc_{rev}")
        k_gpa = sc2.number_input("Liquid Bulk Modulus K (GPa)", min_value=0.2, max_value=5.0, value=1.5, step=0.1, key=f"surge_kf_{rev}")
        sg = compute_liquid_surge_screening(project, result, valve_closure_time_s=float(t_close), fluid_bulk_modulus_gpa=float(k_gpa))
        if sg.applicable:
            p_u = units.pressure
            st.markdown(
                f'<div class="wb-key-strip">'
                f'<div class="wb-key-item"><strong>Wave Speed a +:</strong><span>{sg.wave_speed_a_m_s:.0f} m/s</span></div>'
                f'<div class="wb-key-item"><strong>Critical Time 2L/a +:</strong><span>{sg.critical_closure_time_s:.2f} s</span></div>'
                f'<div class="wb-key-item"><strong>Surge dP +:</strong><span>{pressure_from_si(sg.attenuated_dp_pa, p_u):.2f} {p_u}</span></div>'
                f'<div class="wb-key-item"><strong>Est. Peak P +:</strong><span>{pressure_from_si(sg.peak_pressure_pa, p_u):.2f} {p_u}</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.info(sg.note)
    for n in sl.notes:
        st.caption(n)


def _render_cooldown_view(
    project: ProjectConfig,
    result: SimulationResult | None,
    units: UnitPreferences,
    pal: dict[str, str],
    rev: int,
) -> None:
    p_u = units.pressure
    t_u = units.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    section_header("Shut-In Thermal Cooldown & No-Touch Time (Per Section)", right_text="Settle-Out Pressure + Per-Layer Thermal Mass")

    pipe_secs = [
        (i, s) for i, s in enumerate(project.sections) if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")
    ]
    if not pipe_secs:
        st.info("Add a pipe section to compute shut-in cooldown.")
        return

    c1, c2, c3 = st.columns(3)
    def_settle = pressure_from_si(project.shutin_settle_pressure_pa or project.conditions.inlet_pressure_pa, p_u)
    p_settle_disp = c1.number_input(
        f"Shut-In Settle-Out P ({p_u})", min_value=1.0, value=float(round(def_settle, 2)), step=1.0, key=f"cd_pset_{rev}"
    )
    project.shutin_settle_pressure_pa = pressure_to_si(float(p_settle_disp), p_u)

    sec_idx = c2.selectbox(
        "Plot Section Curve",
        options=[i for i, _ in pipe_secs],
        format_func=lambda idx: f"#{idx + 1} - {project.sections[idx].name}",
        key=f"cd_sec_{rev}",
    )
    max_hr = c3.number_input("Simulation Horizon (hours)", min_value=4.0, max_value=240.0, value=48.0, step=4.0, key=f"cd_hr_{rev}")

    hyd = st.session_state.get("last_hydrate")
    all_cd = compute_all_sections_cooldown(
        project, result, hydrate_analysis=hyd,
        shutin_settle_pressure_pa=project.shutin_settle_pressure_pa,
        max_hours=float(max_hr),
    )
    if not all_cd.available or not all_cd.sections:
        st.info(f"Module Inactive: {all_cd.unavailable_reason}")
        return

    cd_plot = next((s for s in all_cd.sections if s.section_index == int(sec_idx)), all_cd.sections[0])
    t_hyd_str = (
        f"{temperature_from_si(all_cd.t_hyd_at_settle_k, t_u):.1f} {t_disp} ({all_cd.t_hydrate_source})"
        if all_cd.t_hyd_at_settle_k is not None
        else f"N/A ({all_cd.t_hydrate_source})"
    )
    sh_nt = f"{all_cd.shortest_no_touch_hours:.2f} h ({all_cd.shortest_no_touch_section_name})" if all_cd.shortest_no_touch_hours is not None else "Remains safe"

    for w in all_cd.warnings:
        st.warning(w)

    st.markdown(
        f'<div class="wb-key-strip">'
        f'<div class="wb-key-item"><strong>Settle-Out P:</strong><span>{p_settle_disp:.2f} {p_u}</span></div>'
        f'<div class="wb-key-item"><strong>T_hyd @ Settle P:</strong><span>{t_hyd_str}</span></div>'
        f'<div class="wb-key-item"><strong>Coldest Section:</strong><span>{all_cd.coldest_section_name}</span></div>'
        f'<div class="wb-key-item"><strong>Shortest No-Touch +:</strong><span>{sh_nt}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Section": s.section_name,
                    f"Start T ({t_disp})": round(temperature_from_si(s.t_start_k, t_u), 2),
                    f"Amb T ({t_disp})": round(temperature_from_si(s.t_ambient_k, t_u), 2),
                    "U_in (W/m2-K)": round(s.u_inside_w_m2k, 2),
                    "Cap C (J/m-K) +": round(s.thermal_capacitance_j_mk, 0),
                    "Tau (h) +": round(s.tau_hours, 2),
                    "No-Touch (h) +": round(s.time_to_margin_hours, 2) if s.time_to_margin_hours is not None else "Safe",
                    "Time to Hyd (h) +": round(s.time_to_hydrate_hours, 2) if s.time_to_hydrate_hours is not None else "Safe",
                }
                for s in all_cd.sections
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.plotly_chart(build_cooldown_figure(cd_plot, units, pal), use_container_width=True, key="chart_fa_cooldown", config=get_chart_config("shutdown_cooldown"))
    for n in cd_plot.notes:
        st.caption(n)
