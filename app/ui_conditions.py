"""Inlet Boundary Conditions, Flow Rate, and Thermal Settings view (Engineering Workbench)."""

from __future__ import annotations

import streamlit as st

from app.widgets import prop_row, render_input_legend, section_header
from core.results import ProjectConfig
from core.units import (
    FLOW_UNITS,
    PRESSURE_UNITS,
    TEMP_UNITS,
    UnitPreferences,
    mmscfd_to_kg_s,
    oilfield_gor_wc_to_rates,
    pressure_from_si,
    pressure_to_si,
    temperature_from_si,
    temperature_to_si,
)

THERMAL_MODE_LABELS = {
    "SPECIFIED_U": "Specified U (ambient loss)",
    "ADIABATIC": "Adiabatic (no wall heat)",
    "ISOTHERMAL": "Isothermal (constant T)",
}


def render_conditions_tab(
    project: ProjectConfig,
    units: UnitPreferences,
    pal: dict[str, str] | None = None,
) -> UnitPreferences:
    """Render Conditions view using dense prop_row layout and return updated UnitPreferences."""
    cond = project.conditions
    rev = int(st.session_state.get("project_rev", 0))

    col_l, col_r = st.columns([1.0, 1.0], gap="medium")

    with col_l:
        section_header("Inlet Stream & Display Units", right_text="Internal solver uses SI (Pa, K, m, kg/s)")

        p_unit = prop_row(
            "Pressure Unit",
            lambda: st.selectbox(
                "Pressure Unit",
                options=list(PRESSURE_UNITS),
                index=list(PRESSURE_UNITS).index(units.pressure),
                key=f"cond_u_p_{rev}",
                label_visibility="collapsed",
            ),
            unit="unit",
            pal=pal,
        )
        t_unit = prop_row(
            "Temperature Unit",
            lambda: st.selectbox(
                "Temperature Unit",
                options=list(TEMP_UNITS),
                index=list(TEMP_UNITS).index(units.temperature),
                key=f"cond_u_t_{rev}",
                label_visibility="collapsed",
            ),
            unit="unit",
            pal=pal,
        )
        f_unit = prop_row(
            "Flow Rate Basis",
            lambda: st.selectbox(
                "Flow Rate Unit",
                options=list(FLOW_UNITS),
                index=list(FLOW_UNITS).index(cond.flow_unit if cond.flow_unit in FLOW_UNITS else "kg/s"),
                key=f"cond_u_f_{rev}",
                label_visibility="collapsed",
            ),
            unit="basis",
            pal=pal,
        )
        if f_unit != cond.flow_unit:
            cond.flow_unit = f_unit  # type: ignore[assignment]
            st.session_state["result_dirty"] = True

        updated_units = UnitPreferences(
            pressure=p_unit,
            temperature=t_unit,
            flow=f_unit,
            length=units.length,
            diameter=units.diameter,
        )

        p_in_disp = pressure_from_si(cond.inlet_pressure_pa, p_unit)
        p_err = "Inlet pressure must be > 0." if cond.inlet_pressure_pa <= 0.0 else ""
        p_in_round = float(round(p_in_disp, 5))
        p_in_new = prop_row(
            "Inlet Pressure",
            lambda: st.number_input(
                "Inlet Pressure",
                min_value=0.0001,
                value=p_in_round,
                step=1.0 if p_unit == "bar" else 0.1,
                format="%.4f",
                key=f"cond_p_in_{rev}_{p_unit}",
                label_visibility="collapsed",
            ),
            unit=p_unit,
            required=True,
            error=p_err,
            help_text="Absolute inlet pressure (> 0 Pa).",
            pal=pal,
        )
        if abs(p_in_new - p_in_round) > 1e-6:
            p_in_si = pressure_to_si(p_in_new, p_unit)
            if abs(p_in_si - cond.inlet_pressure_pa) > 1e-6:
                cond.inlet_pressure_pa = p_in_si
                st.session_state["result_dirty"] = True

        t_in_disp = temperature_from_si(cond.inlet_temperature_k, t_unit)
        t_in_round = float(round(t_in_disp, 3))
        t_in_err = "Inlet temperature must exceed 0 K." if cond.inlet_temperature_k <= 0.0 else ""
        t_in_new = prop_row(
            "Inlet Temperature",
            lambda: st.number_input(
                "Inlet Temperature",
                value=t_in_round,
                step=1.0,
                format="%.2f",
                key=f"cond_t_in_{rev}_{t_unit}",
                label_visibility="collapsed",
            ),
            unit=t_unit,
            required=True,
            error=t_in_err,
            help_text="Fluid temperature entering section 1.",
            pal=pal,
        )
        if abs(t_in_new - t_in_round) > 1e-4:
            t_in_si = temperature_to_si(t_in_new, t_unit)
            if abs(t_in_si - cond.inlet_temperature_k) > 1e-6:
                cond.inlet_temperature_k = t_in_si
                st.session_state["result_dirty"] = True

        f_err = "Flow rate must be strictly positive (> 0)." if cond.flow_value <= 0.0 else ""
        flow_new = prop_row(
            "Total Flow Rate",
            lambda: st.number_input(
                "Total Flow Rate",
                min_value=0.0,
                value=float(cond.flow_value),
                step=1.0,
                format="%.4f",
                key=f"cond_flow_{rev}",
                label_visibility="collapsed",
            ),
            unit=cond.flow_unit,
            required=True,
            error=f_err,
            help_text="Steady-state stream flow rate (> 0).",
            pal=pal,
        )
        if abs(flow_new - cond.flow_value) > 1e-9:
            cond.flow_value = float(flow_new)
            st.session_state["result_dirty"] = True

    with col_r:
        section_header("Heat Transfer & Erosional Screening", right_text="API RP 14E & Thermal Boundary")
        thermal_opts = list(THERMAL_MODE_LABELS.keys())
        t_mode = prop_row(
            "Thermal Mode",
            lambda: st.selectbox(
                "Thermal Mode",
                options=thermal_opts,
                index=thermal_opts.index(cond.thermal_mode),
                format_func=lambda k: THERMAL_MODE_LABELS[k],
                key=f"cond_tmode_{rev}",
                label_visibility="collapsed",
            ),
            unit="mode",
            required=True,
            pal=pal,
        )
        if t_mode != cond.thermal_mode:
            cond.thermal_mode = t_mode  # type: ignore[assignment]
            st.session_state["result_dirty"] = True

        t_amb_disp = temperature_from_si(cond.ambient_temperature_k, t_unit)
        t_amb_new = prop_row(
            "Ambient Temperature",
            lambda: st.number_input(
                "Ambient Temperature",
                value=float(round(t_amb_disp, 3)),
                step=1.0,
                format="%.2f",
                disabled=(cond.thermal_mode != "SPECIFIED_U"),
                key=f"cond_tamb_{rev}_{t_unit}",
                label_visibility="collapsed",
            ),
            unit=t_unit,
            value_kind="user" if cond.thermal_mode == "SPECIFIED_U" else "default",
            help_text="External environment temperature (Specified U only).",
            pal=pal,
        )
        t_amb_round = float(round(temperature_from_si(cond.ambient_temperature_k, t_unit), 3))
        if abs(t_amb_new - t_amb_round) > 1e-4:
            t_amb_si = temperature_to_si(t_amb_new, t_unit)
            if abs(t_amb_si - cond.ambient_temperature_k) > 1e-6:
                cond.ambient_temperature_k = t_amb_si
                st.session_state["result_dirty"] = True

        u_err = "Overall U must be >= 0 W/(m2.K)." if (cond.thermal_mode == "SPECIFIED_U" and cond.u_value_w_m2k < 0.0) else ""
        u_new = prop_row(
            "Overall Heat Transfer U",
            lambda: st.number_input(
                "Overall U",
                min_value=0.0,
                value=float(cond.u_value_w_m2k),
                step=1.0,
                format="%.2f",
                disabled=(cond.thermal_mode != "SPECIFIED_U"),
                key=f"cond_uval_{rev}",
                label_visibility="collapsed",
            ),
            unit="W/(m2.K)",
            value_kind="user" if cond.thermal_mode == "SPECIFIED_U" else "default",
            error=u_err,
            help_text="1-5 buried, 5-25 air, 100-500 seawater.",
            pal=pal,
        )
        if abs(u_new - cond.u_value_w_m2k) > 1e-9:
            cond.u_value_w_m2k = float(u_new)
            st.session_state["result_dirty"] = True

        c_err = "Erosional C-factor must be >= 1.0." if cond.erosional_c_factor < 1.0 else ""
        c_new = prop_row(
            "Erosional C-Factor (API 14E)",
            lambda: st.number_input(
                "Erosional C",
                min_value=1.0,
                value=float(cond.erosional_c_factor),
                step=10.0,
                format="%.1f",
                key=f"cond_cfac_{rev}",
                label_visibility="collapsed",
            ),
            unit="(lb/ft3)^0.5 ft/s",
            required=True,
            error=c_err,
            help_text="Typical continuous service: 100 (carbon steel), 125-150 (CRA).",
            pal=pal,
        )
        if abs(c_new - cond.erosional_c_factor) > 1e-9:
            cond.erosional_c_factor = float(c_new)
            st.session_state["result_dirty"] = True

        fm_new = prop_row(
            "Friction Calibration Multiplier (+)",
            lambda: st.number_input(
                "Friction Multiplier",
                min_value=0.2,
                max_value=5.0,
                value=float(cond.friction_multiplier),
                step=0.05,
                format="%.3f",
                key=f"cond_fmult_{rev}",
                label_visibility="collapsed",
            ),
            unit="factor",
            value_kind="default" if abs(cond.friction_multiplier - 1.0) < 1e-6 else "user",
            help_text="Scales frictional dP outside NeqSim for field tuning (default 1.000).",
            pal=pal,
        )
        if abs(fm_new - cond.friction_multiplier) > 1e-9:
            cond.friction_multiplier = float(fm_new)
            st.session_state["result_dirty"] = True

        ch_new = st.checkbox(
            "Use Chisholm two-phase multiplier for fittings/elbows (E6)",
            value=bool(getattr(cond, "use_chisholm_two_phase_fittings", False)),
            key=f"cond_chisholm_{rev}",
        )
        if ch_new != bool(getattr(cond, "use_chisholm_two_phase_fittings", False)):
            cond.use_chisholm_two_phase_fittings = bool(ch_new)
            st.session_state["result_dirty"] = True

    if pal:
        render_input_legend(pal)

    with st.expander("Oilfield Rate Converter (MMSCFD / STB/d / Water Cut / GOR)"):
        st.caption(
            "Standard conditions: gas **60 °F (15.56 °C), 14.696 psia (1.01325 bar)**; "
            "liquid **1 STB = 42 US gal = 0.158987 m³**; `Sm³/h` uses **15 °C, 1.01325 bar**."
        )
        mode = st.radio(
            "Input style",
            ["Gas rate (MMSCFD)", "Liquid + Water Cut + GOR"],
            horizontal=True,
            key=f"of_mode_{rev}",
        )
        of_c1, of_c2 = st.columns(2, gap="medium")
        if mode == "Gas rate (MMSCFD)":
            q_mmscfd = of_c1.number_input("Gas Rate (MMSCFD)", min_value=0.0, value=30.0, step=5.0, key=f"of_mmscfd_{rev}")
            gas_mw_g = of_c2.number_input("Gas Molar Mass (g/mol)", min_value=2.0, max_value=100.0, value=16.043, step=0.5, key=f"of_gmw_{rev}")
            m_tot = mmscfd_to_kg_s(float(q_mmscfd), float(gas_mw_g) / 1000.0)
            st.info(f"Equivalent total mass flow = **{m_tot:.4f} kg/s** (`{m_tot * 3600.0:,.1f} kg/h`).")
        else:
            q_liq = of_c1.number_input("Total Liquid Rate (STB/d)", min_value=0.0, value=5000.0, step=250.0, key=f"of_qliq_{rev}")
            wc_pct = of_c1.number_input("Water Cut (%)", min_value=0.0, max_value=100.0, value=20.0, step=5.0, key=f"of_wc_{rev}")
            gor = of_c1.number_input("GOR (scf/STB)", min_value=0.0, value=1000.0, step=100.0, key=f"of_gor_{rev}")
            gas_mw_g = of_c2.number_input("Gas Molar Mass (g/mol)", min_value=2.0, max_value=100.0, value=18.0, step=0.5, key=f"of_gmw2_{rev}")
            rho_oil = of_c2.number_input("Stock-Tank Oil Density (kg/m3)", min_value=600.0, max_value=1100.0, value=850.0, step=10.0, key=f"of_rhoo_{rev}")
            rho_wat = of_c2.number_input("Water Density (kg/m3)", min_value=900.0, max_value=1250.0, value=1000.0, step=10.0, key=f"of_rhow_{rev}")
            rates = oilfield_gor_wc_to_rates(
                float(q_liq), float(wc_pct), float(gor), float(gas_mw_g) / 1000.0, float(rho_oil), float(rho_wat)
            )
            m_tot = rates["m_total_kg_s"]
            st.info(
                f"Oil: **{rates['q_oil_stbd']:,.0f} STB/d** ({rates['m_oil_kg_s']:.3f} kg/s) | "
                f"Water: **{rates['q_water_stbd']:,.0f} STB/d** ({rates['m_water_kg_s']:.3f} kg/s) | "
                f"Gas: **{rates['q_gas_mmscfd']:.3f} MMSCFD** ({rates['m_gas_kg_s']:.3f} kg/s) | "
                f"**Total: {m_tot:.4f} kg/s**"
            )
        if m_tot > 0.0 and st.button("Apply Total Rate as kg/s", key=f"btn_of_apply_{rev}"):
            cond.flow_unit = "kg/s"
            cond.flow_value = round(float(m_tot), 5)
            st.session_state["result_dirty"] = True
            st.rerun()
    return updated_units
