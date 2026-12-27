"""Classical hydraulic cross-checks (Weymouth, Panhandle A/B, IGT, Darcy, Lockhart-Martinelli) & 2-K/3-K fittings.

All equations in this module execute outside NeqSim (`computed_outside_neqsim = True`) as
independent analytical / empirical sanity checks and minor-loss models:
- Single-phase gas: Weymouth (1912), Panhandle A, Panhandle B, IGT, Darcy-Colebrook.
- Single-phase liquid: Darcy-Weisbach + iterative Colebrook-White (and Swamee-Jain).
- Wet gas / two-phase: Lockhart-Martinelli (1949) & Chisholm (1967) separated-flow check.
- Fittings K: Crane TP-410 constant K, Hooper (1981) 2-K method, Darby (2001) 3-K method,
  plus Idelchik/Borda-Carnot sudden expansion & contraction losses between pipe diameters.
"""

from __future__ import annotations

import math
from typing import Literal

import jpype
from pydantic import BaseModel, Field

from core.fluids import build_neqsim_fluid
from core.logging_config import get_logger
from core.results import InlineFittingSpec, ProjectConfig, SimulationResult
from core.standards import get_fittings_catalog

logger = get_logger(__name__)

from core.units import G_ACCEL, M_PER_IN, STD_PRES_PA, STD_TEMP_K

GRAVITY = G_ACCEL
STD_P_PA = STD_PRES_PA
STD_T_K = STD_TEMP_K


class CrossCheckItem(BaseModel):
    """One analytical or empirical cross-check comparison row."""

    method: str
    applicability: str
    predicted_dp_pa: float | None = None
    neqsim_dp_pa: float
    diff_pct: float | None = None
    notes: str = ""


class CrossCheckSummary(BaseModel):
    """Collection of classical hydraulic cross-checks against the NeqSim solve."""

    fluid_regime_type: str
    efficiency_factor: float
    items: list[CrossCheckItem] = Field(default_factory=list)
    properties_source: Literal["flash", "default"] = "flash"
    warnings: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def solve_colebrook_friction(reynolds: float, rel_roughness: float) -> float:
    """Solve Darcy friction factor iteratively from Colebrook-White (exact to <1e-8)."""
    if reynolds <= 1e-6:
        return 0.02
    if reynolds < 2300.0:
        return 64.0 / reynolds
    # Initial guess via Swamee-Jain (1976)
    e_over_d = max(0.0, float(rel_roughness))
    denom = math.log10((e_over_d / 3.7) + (5.74 / (reynolds**0.9)))
    f = 0.25 / (denom**2)
    for _ in range(15):
        inv_sqrt_f = -2.0 * math.log10((e_over_d / 3.7) + (2.51 / (reynolds * math.sqrt(max(1e-8, f)))))
        f_next = 1.0 / (inv_sqrt_f**2)
        if abs(f_next - f) < 1e-10:
            return f_next
        f = f_next
    return f


def compute_fitting_k(
    spec: InlineFittingSpec,
    reynolds: float,
    diameter_m: float,
    default_method: str = "Crane",
) -> float:
    """Compute fitting resistance coefficient K using Crane, Hooper 2-K, Darby 3-K, or Custom."""
    method = spec.k_method if spec.k_method != "Crane" else default_method
    if spec.k_method == "Custom" or (spec.k_custom is not None and spec.k_custom > 0.0 and spec.k_method == "Custom"):
        k_single = float(spec.k_custom or 0.5)
        return max(0.0, k_single) * max(1, int(spec.count))

    cat = get_fittings_catalog()
    entry = cat.get(spec.fitting_label)
    if entry is None:
        return 0.5 * max(1, int(spec.count))

    re_eff = max(100.0, float(reynolds))
    d_in = max(0.25, float(diameter_m) / M_PER_IN)

    if method == "Hooper 2-K":
        # K = K1 / Re + K_inf * (1 + 1 / D_inch)
        k_single = (entry.hooper_k1 / re_eff) + entry.hooper_kinf * (1.0 + 1.0 / d_in)
    elif method == "Darby 3-K":
        # K = K1 / Re + Ki * (1 + Kd / D_inch^0.3)
        k_single = (entry.darby_k1 / re_eff) + entry.darby_ki * (1.0 + entry.darby_kd / (d_in**0.3))
    else:
        k_single = entry.k_std

    return max(0.0, k_single) * max(1, int(spec.count))


def compute_chisholm_two_phase_fitting_dp(
    k_single: float,
    mass_flow_kg_s: float,
    area_m2: float,
    rho_g: float | None,
    rho_l: float | None,
    gas_mass_frac_x: float,
    r_over_d: float = 1.0,
    is_bend_90: bool = True,
) -> float:
    """Equation E6: Chisholm two-phase fitting pressure drop [Pa].

    phi^2 = 1 + (rhoL / rhoG - 1) * [B * x * (1 - x) + x^2];
    B = 1 + 2.2 / (K * (2 + R/D)) for 90 deg bends (B = 1.0 otherwise);
    dP = K * G^2 / (2 * rhoL) * phi^2.
    """
    k_val = max(0.0, float(k_single))
    area = max(1e-9, float(area_m2))
    g_flux = float(mass_flow_kg_s) / area
    x = min(1.0, max(0.0, float(gas_mass_frac_x)))
    if k_val <= 0.0 or g_flux <= 0.0:
        return 0.0
    if rho_l is not None and rho_l > 0.0 and rho_g is not None and rho_g > 0.0 and 0.0 < x < 1.0:
        b_ch = (1.0 + 2.2 / (k_val * (2.0 + max(0.5, float(r_over_d))))) if is_bend_90 else 1.0
        phi2 = 1.0 + ((float(rho_l) / float(rho_g)) - 1.0) * (b_ch * x * (1.0 - x) + (x ** 2))
        return k_val * (g_flux ** 2) / (2.0 * float(rho_l)) * phi2
    rho_sp = rho_g if (x >= 0.5 and rho_g and rho_g > 0.0) else (rho_l if (rho_l and rho_l > 0.0) else 1.0)
    return k_val * (g_flux ** 2) / (2.0 * rho_sp)


def compute_diameter_transition_k(d_upstream_m: float, d_downstream_m: float) -> tuple[float, str]:
    """Return (K_on_smaller_velocity_head, label) for sudden contraction or Borda-Carnot expansion."""
    d1 = max(1e-4, float(d_upstream_m))
    d2 = max(1e-4, float(d_downstream_m))
    if abs(d1 - d2) / max(d1, d2) < 0.02:
        return 0.0, ""
    if d2 < d1:
        # Sudden contraction (Idelchik / Crane TP-410 referenced to downstream smaller ID v2)
        beta2 = (d2 / d1) ** 2
        k = 0.5 * (1.0 - beta2)
        return k, f"Sudden contraction ({d1*1000:.0f}->{d2*1000:.0f} mm)"
    else:
        # Borda-Carnot sudden expansion referenced to upstream smaller ID v1:
        # dP = 0.5 * rho * v1^2 * (1 - (A1/A2))^2
        beta2 = (d1 / d2) ** 2
        k = (1.0 - beta2) ** 2
        return k, f"Sudden expansion ({d1*1000:.0f}->{d2*1000:.0f} mm)"


def _gas_equation_dp(
    p1_pa: float,
    t_avg_k: float,
    z_avg: float,
    sg_gas: float,
    q_sm3_d: float,
    d_mm: float,
    length_m: float,
    dz_m: float,
    eff: float,
    rough_m: float,
    mu_pa_s: float,
    m_kg_s: float,
) -> list[tuple[str, float, str]]:
    """Compute outlet P & dP across Weymouth, Panhandle A, Panhandle B, IGT, and Darcy-Colebrook."""
    results: list[tuple[str, float, str]] = []
    l_km = max(1e-6, length_m / 1000.0)
    # GPSA / Mohitpour Metric units with P in kPa, D in mm, L in km, Q in Sm3/day
    p1_kpa = p1_pa / 1000.0
    s_elev = 0.0684 * sg_gas * dz_m / max(100.0, t_avg_k * z_avg)

    def _solve_p2_from_weymouth() -> float:
        # Weymouth metric: Q[Sm3/d] = 3.7435e-3 * E * (Tb/Pb) * D[mm]^2.667 * sqrt((P1^2 - exp(s)*P2^2)/(G*Tf*Z*L_km))
        # Using Tb=288.15 K, Pb=101.325 kPa -> 3.7435e-3 * 2.8438 = 0.010646
        c_wey = 3.7435e-3 * (STD_T_K / (STD_P_PA / 1000.0)) * eff * (d_mm**2.667)
        rhs = (q_sm3_d / max(1e-9, c_wey)) ** 2 * (sg_gas * t_avg_k * z_avg * l_km)
        p2_sq = (p1_kpa**2 - rhs) / math.exp(s_elev)
        if p2_sq <= 10.0:
            return p1_pa
        return (p1_kpa - math.sqrt(p2_sq)) * 1000.0

    def _solve_p2_from_panhandle_a() -> float:
        # Panhandle A metric (GPSA): Q[Sm3/d] = 4.5965e-3 * E * (Tb/Pb)^1.0788 * D[mm]^2.6182 * [(P1^2 - e^s P2^2)/(G^0.8539 * T * Z * L_km)]^0.5394
        c_pa = 4.5965e-3 * ((STD_T_K / (STD_P_PA / 1000.0)) ** 1.0788) * eff * (d_mm**2.6182)
        rhs = (q_sm3_d / max(1e-9, c_pa)) ** (1.0 / 0.5394) * ((sg_gas**0.8539) * t_avg_k * z_avg * l_km)
        p2_sq = (p1_kpa**2 - rhs) / math.exp(s_elev)
        if p2_sq <= 10.0:
            return p1_pa
        return (p1_kpa - math.sqrt(p2_sq)) * 1000.0

    def _solve_p2_from_panhandle_b() -> float:
        # Panhandle B metric: Q[Sm3/d] = 1.002e-2 * E * (Tb/Pb)^1.02 * D[mm]^2.53 * [(P1^2 - e^s P2^2)/(G^0.961 * T * Z * L_km)]^0.51
        c_pb = 1.002e-2 * ((STD_T_K / (STD_P_PA / 1000.0)) ** 1.02) * eff * (d_mm**2.53)
        rhs = (q_sm3_d / max(1e-9, c_pb)) ** (1.0 / 0.51) * ((sg_gas**0.961) * t_avg_k * z_avg * l_km)
        p2_sq = (p1_kpa**2 - rhs) / math.exp(s_elev)
        if p2_sq <= 10.0:
            return p1_pa
        return (p1_kpa - math.sqrt(p2_sq)) * 1000.0

    def _solve_p2_from_igt() -> float:
        # IGT distribution equation (metric approx: C_igt * D^2.667 with mu^0.2 scaling)
        d_m = d_mm / 1000.0
        area = 0.25 * math.pi * (d_m**2)
        re = (4.0 * m_kg_s) / (math.pi * d_m * max(1e-7, mu_pa_s))
        f_igt = 0.193 / (max(1000.0, re) ** 0.2) / max(0.5, eff)
        rho_in = p1_pa * (sg_gas * 28.9647) / (z_avg * 8314.46 * t_avg_k)
        v_in = m_kg_s / max(0.05, rho_in * area)
        return (f_igt * (length_m / d_m) * 0.5 * rho_in * (v_in**2)) + rho_in * GRAVITY * dz_m

    def _solve_darcy_gas() -> float:
        d_m = d_mm / 1000.0
        area = 0.25 * math.pi * (d_m**2)
        re = (4.0 * m_kg_s) / (math.pi * d_m * max(1e-7, mu_pa_s))
        f_d = solve_colebrook_friction(re, rough_m / d_m) / max(0.5, eff)
        rho_in = p1_pa * (sg_gas * 28.9647) / (z_avg * 8314.46 * t_avg_k)
        v_in = m_kg_s / max(0.05, rho_in * area)
        return (f_d * (length_m / d_m) * 0.5 * rho_in * (v_in**2)) + rho_in * GRAVITY * dz_m

    results.append(("Weymouth Equation", _solve_p2_from_weymouth(), f"Conservatively high friction (E={eff:.2f}); small-D field lines."))
    results.append(("Panhandle A Equation", _solve_p2_from_panhandle_a(), f"Smooth/partially turbulent gas (E={eff:.2f})."))
    results.append(("Panhandle B Equation", _solve_p2_from_panhandle_b(), f"Fully turbulent large-diameter transmission gas (E={eff:.2f})."))
    results.append(("IGT Distribution", _solve_p2_from_igt(), f"Smooth distribution gas correlation (E={eff:.2f})."))
    results.append(("Darcy-Colebrook (Isothermal)", _solve_darcy_gas(), f"Rigorous Colebrook friction factor at avg Re, e/D (E={eff:.2f})."))
    return results


def run_hydraulic_crosschecks(
    project: ProjectConfig,
    sim_result: SimulationResult,
) -> CrossCheckSummary:
    """Compare solved NeqSim dP against classical single-phase gas/liquid or wet-gas equations."""
    eff = float(project.conditions.single_phase_efficiency)
    if not sim_result.success or not sim_result.nodes:
        return CrossCheckSummary(fluid_regime_type="Unknown", efficiency_factor=eff)

    nodes = sim_result.nodes
    pipe_secs = [s for s in sim_result.sections if s.length_m > 0]
    if not pipe_secs:
        return CrossCheckSummary(fluid_regime_type="Unknown", efficiency_factor=eff)

    neq_dp = sim_result.total_dp_pa
    tot_len = sum(s.length_m for s in pipe_secs)
    tot_dz = sum(s.elevation_m for s in pipe_secs)
    d_avg = sum(s.diameter_m * s.length_m for s in pipe_secs) / max(1e-6, tot_len)
    # Match first non-fitting section roughness
    first_cfg = next((s for s in project.sections if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")), project.sections[0])
    rough_m = first_cfg.roughness_m
    area = 0.25 * math.pi * (d_avg**2)
    m_kg_s = sim_result.mass_flow_kg_s

    all_single_gas = all(n.n_phases == 1 and n.liquid_holdup <= 1e-4 for n in nodes)
    all_single_liq = all(n.n_phases == 1 and n.liquid_holdup >= 0.999 for n in nodes)

    items: list[CrossCheckItem] = []
    properties_source: Literal["flash", "default"] = "flash"
    cc_warnings: list[str] = []

    if all_single_gas:
        # Obtain Z & MW from NeqSim inlet fluid for accurate SG and Sm3/d conversion
        sg_gas = 0.65
        z_avg = 0.90
        try:
            nf = build_neqsim_fluid(project.fluid, sim_result.inlet_temperature_k, sim_result.inlet_pressure_pa)
            from neqsim.thermo import TPflash

            TPflash(nf)
            nf.initProperties()
            if nf.hasPhaseType("gas"):
                gph = nf.getPhase("gas")
                mw_kg_kmol = float(gph.getMolarMass("kg/mol")) * 1000.0
                sg_gas = max(0.05, mw_kg_kmol / 28.9647)
                z_avg = max(0.2, float(gph.getZ()))
            else:
                properties_source = "default"
                msg = "Inlet TP flash did not yield a gas phase; gas cross-checks use default sg=0.65, Z=0.90."
                logger.warning("%s", msg)
                cc_warnings.append(msg)
        except (jpype.JException, RuntimeError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            properties_source = "default"
            msg = f"Inlet TP flash failed ({exc}); gas cross-checks use default sg=0.65, Z=0.90."
            logger.warning("%s", msg)
            cc_warnings.append(msg)
        t_avg = 0.5 * (nodes[0].temperature_k + nodes[-1].temperature_k)
        mu_avg = sum(n.mu_mix_pa_s for n in nodes) / len(nodes)
        # Actual volumetric -> standard volume flow Sm3/day
        rho_std = (STD_P_PA * (sg_gas * 28.9647)) / (8314.46 * STD_T_K)
        q_sm3_d = (m_kg_s / max(0.01, rho_std)) * 86_400.0
        for name, dp_pred, note in _gas_equation_dp(
            p1_pa=nodes[0].pressure_pa,
            t_avg_k=t_avg,
            z_avg=z_avg,
            sg_gas=sg_gas,
            q_sm3_d=q_sm3_d,
            d_mm=d_avg * 1000.0,
            length_m=tot_len,
            dz_m=tot_dz,
            eff=eff,
            rough_m=rough_m,
            mu_pa_s=mu_avg,
            m_kg_s=m_kg_s,
        ):
            diff = ((dp_pred - neq_dp) / neq_dp * 100.0) if neq_dp > 100.0 else None
            items.append(
                CrossCheckItem(
                    method=name,
                    applicability="Single-phase gas",
                    predicted_dp_pa=dp_pred,
                    neqsim_dp_pa=neq_dp,
                    diff_pct=diff,
                    notes=note,
                )
            )
        regime_lbl = "Single-Phase Gas"

    elif all_single_liq:
        rho_avg = sum(n.rho_mix_kg_m3 for n in nodes) / len(nodes)
        mu_avg = sum(n.mu_mix_pa_s for n in nodes) / len(nodes)
        v_avg = m_kg_s / max(1e-6, rho_avg * area)
        re = (rho_avg * v_avg * d_avg) / max(1e-7, mu_avg)
        f_cole = solve_colebrook_friction(re, rough_m / d_avg)
        dp_darcy = (f_cole * (tot_len / d_avg) * 0.5 * rho_avg * (v_avg**2)) + rho_avg * GRAVITY * tot_dz
        diff = ((dp_darcy - neq_dp) / neq_dp * 100.0) if abs(neq_dp) > 100.0 else None
        items.append(
            CrossCheckItem(
                method="Darcy-Weisbach + Colebrook",
                applicability="Single-phase incompressible liquid",
                predicted_dp_pa=dp_darcy,
                neqsim_dp_pa=neq_dp,
                diff_pct=diff,
                notes=f"Re={re:,.0f}, f_Colebrook={f_cole:.5f}, includes elevation head rho*g*dZ.",
            )
        )
        regime_lbl = "Single-Phase Liquid"

    else:
        # Wet-gas / Multiphase Lockhart-Martinelli (1949) & Chisholm (1967) turbulent-turbulent check
        mid = nodes[len(nodes) // 2]
        rho_g = max(0.5, mid.rho_gas_kg_m3 or mid.rho_mix_kg_m3)
        rho_l = max(100.0, mid.rho_oil_kg_m3 or mid.rho_aq_kg_m3 or 800.0)
        mu_g = max(1e-7, mid.mu_gas_pa_s or mid.mu_mix_pa_s)
        mu_l = max(1e-6, mid.mu_oil_pa_s or mid.mu_aq_pa_s or 5e-4)
        v_sg = max(1e-3, mid.v_sg_m_s)
        v_sl = max(1e-6, mid.v_sl_m_s)
        re_g = (rho_g * v_sg * d_avg) / mu_g
        re_l = (rho_l * v_sl * d_avg) / mu_l
        f_g = solve_colebrook_friction(re_g, rough_m / d_avg)
        f_l = solve_colebrook_friction(re_l, rough_m / d_avg)
        dp_g_len = f_g * 0.5 * rho_g * (v_sg**2) / d_avg
        dp_l_len = f_l * 0.5 * rho_l * (v_sl**2) / d_avg
        x_lm = math.sqrt(max(1e-8, dp_l_len / max(1e-8, dp_g_len)))
        phi_g2 = 1.0 + 20.0 * x_lm + (x_lm**2)
        dp_chisholm = (dp_g_len * phi_g2 * tot_len) + mid.rho_mix_kg_m3 * GRAVITY * tot_dz
        diff = ((dp_chisholm - neq_dp) / neq_dp * 100.0) if abs(neq_dp) > 100.0 else None
        items.append(
            CrossCheckItem(
                method="Lockhart-Martinelli / Chisholm (C=20)",
                applicability="Gas-liquid multiphase sanity band",
                predicted_dp_pa=dp_chisholm,
                neqsim_dp_pa=neq_dp,
                diff_pct=diff,
                notes=f"Midpoint Martinelli parameter X={x_lm:.3f}, two-phase multiplier phi_g^2={phi_g2:.2f}.",
            )
        )
        regime_lbl = "Multiphase Gas-Liquid"

    return CrossCheckSummary(
        fluid_regime_type=regime_lbl,
        efficiency_factor=eff,
        items=items,
        properties_source=properties_source,
        warnings=cc_warnings,
    )


class SinglePointCalibrationResult(BaseModel):
    """Implied friction & U-value calibration multipliers to match 1 measured field point (+)."""

    measured_dp_pa: float
    simulated_dp_pa: float
    implied_friction_multiplier: float | None = None
    measured_outlet_temp_k: float | None = None
    simulated_outlet_temp_k: float
    implied_u_multiplier: float | None = None
    note: str = ""
    computed_outside_neqsim: bool = True


def solve_single_point_calibration(
    project: ProjectConfig,
    sim_result: SimulationResult,
    measured_dp_pa: float,
    measured_outlet_temp_k: float | None = None,
) -> SinglePointCalibrationResult:
    """Compute implied friction multiplier (and U-value ratio if Tout is given) from one field measurement."""
    if not sim_result.success or not sim_result.sections:
        return SinglePointCalibrationResult(
            measured_dp_pa=measured_dp_pa,
            simulated_dp_pa=0.0,
            simulated_outlet_temp_k=project.conditions.inlet_temperature_k,
            note="Run a successful simulation before calibrating against field data.",
        )

    base_f = max(0.1, float(project.conditions.friction_multiplier))
    tot_fric_sim = sum(s.dp_friction_pa for s in sim_result.sections) / base_f
    non_fric = sim_result.total_dp_pa - sum(s.dp_friction_pa for s in sim_result.sections)
    implied_f: float | None = None
    if abs(tot_fric_sim) > 100.0:
        implied_f = max(0.2, min(5.0, (measured_dp_pa - non_fric) / tot_fric_sim))

    implied_u: float | None = None
    u_note = ""
    if measured_outlet_temp_k is not None:
        t_in = sim_result.inlet_temperature_k
        t_amb = project.conditions.ambient_temperature_k
        t_sim = sim_result.outlet_temperature_k
        if abs(t_in - t_amb) > 1.0:
            r_sim = (t_sim - t_amb) / (t_in - t_amb)
            r_meas = (measured_outlet_temp_k - t_amb) / (t_in - t_amb)
            if 0.01 < r_sim < 0.999 and 0.01 < r_meas < 0.999:
                implied_u = max(0.1, min(10.0, math.log(r_meas) / math.log(r_sim)))
            else:
                u_note = " Measured outlet T lies outside monotonic exponential approach to T_amb."

    f_str = f"friction_multiplier={implied_f:.3f}" if implied_f is not None else "friction_multiplier=N/A (friction term near zero)"
    u_str = f", U_multiplier~{implied_u:.3f}" if implied_u is not None else u_note
    return SinglePointCalibrationResult(
        measured_dp_pa=measured_dp_pa,
        simulated_dp_pa=sim_result.total_dp_pa,
        implied_friction_multiplier=implied_f,
        measured_outlet_temp_k=measured_outlet_temp_k,
        simulated_outlet_temp_k=sim_result.outlet_temperature_k,
        implied_u_multiplier=implied_u,
        note=f"To match measured dP={measured_dp_pa/1e5:.3f} bar -> set {f_str}{u_str}.",
    )


class CalibrationPointInput(BaseModel):
    """One measured operating point for multi-point friction calibration."""

    label: str = "Pt"
    flow_value: float = Field(gt=0.0)
    inlet_pressure_pa: float = Field(gt=0.0)
    inlet_temperature_k: float = Field(gt=0.0)
    measured_dp_pa: float = Field(gt=0.0)


class CalibrationPointError(BaseModel):
    """Per-point fit residual reported after solving one shared friction multiplier."""

    label: str
    flow_value: float
    measured_dp_pa: float
    baseline_dp_pa: float
    fitted_dp_pa: float
    error_pa: float
    error_pct: float
    success: bool = True
    note: str = ""


class MultiPointCalibrationResult(BaseModel):
    """Result from fitting one shared friction multiplier across multiple measured points."""

    success: bool
    fitted_friction_multiplier: float | None = None
    rmse_pa: float | None = None
    mape_pct: float | None = None
    points: list[CalibrationPointError] = Field(default_factory=list)
    note: str = ""
    computed_outside_neqsim: bool = True


def solve_multi_point_calibration(
    project: ProjectConfig,
    points: list[CalibrationPointInput],
) -> MultiPointCalibrationResult:
    """Fit one global `friction_multiplier` in [0.2, 5.0] across multiple measured operating points.

    Formula (least-squares fit on friction residual, then verified via full NeqSim reruns):
        k_f* = sum(dp_fric_1_i * (dp_meas_i - dp_nonfric_i)) / sum(dp_fric_1_i^2)
    """
    from core.pipeline import run_pipeline_simulation

    if not points:
        return MultiPointCalibrationResult(success=False, note="Supply at least one measured operating point.")

    base_runs: list[tuple[CalibrationPointInput, float, float, float]] = []
    failed_pts: list[CalibrationPointError] = []
    for pt in points:
        cand = project.model_copy(deep=True)
        cand.conditions.friction_multiplier = 1.0
        cand.conditions.flow_value = float(pt.flow_value)
        cand.conditions.inlet_pressure_pa = float(pt.inlet_pressure_pa)
        cand.conditions.inlet_temperature_k = float(pt.inlet_temperature_k)
        res = run_pipeline_simulation(cand)
        if not res.success or not res.sections:
            failed_pts.append(
                CalibrationPointError(
                    label=pt.label,
                    flow_value=pt.flow_value,
                    measured_dp_pa=pt.measured_dp_pa,
                    baseline_dp_pa=0.0,
                    fitted_dp_pa=0.0,
                    error_pa=0.0,
                    error_pct=0.0,
                    success=False,
                    note=res.error_message or "Forward simulation failed",
                )
            )
            continue
        dp_fric = sum(s.dp_friction_pa for s in res.sections)
        dp_nonfric = res.total_dp_pa - dp_fric
        base_runs.append((pt, res.total_dp_pa, dp_fric, dp_nonfric))

    if not base_runs:
        return MultiPointCalibrationResult(
            success=False,
            points=failed_pts,
            note="All baseline calibration points failed to simulate.",
        )

    denom = sum(df * df for _pt, _dp, df, _nf in base_runs)
    if denom <= 1e-6:
        return MultiPointCalibrationResult(
            success=False,
            points=failed_pts,
            note="Friction contribution is near zero across supplied points; cannot fit friction multiplier.",
        )
    numer = sum(df * (pt.measured_dp_pa - nf) for pt, _dp, df, nf in base_runs)
    k_fit_raw = numer / denom
    k_fit = max(0.2, min(5.0, k_fit_raw))
    clamped_note = " (clamped to [0.2, 5.0])" if abs(k_fit - k_fit_raw) > 1e-9 else ""

    out_pts: list[CalibrationPointError] = list(failed_pts)
    sq_errs: list[float] = []
    pct_errs: list[float] = []
    for pt, dp_base, _df, _nf in base_runs:
        cand = project.model_copy(deep=True)
        cand.conditions.friction_multiplier = float(k_fit)
        cand.conditions.flow_value = float(pt.flow_value)
        cand.conditions.inlet_pressure_pa = float(pt.inlet_pressure_pa)
        cand.conditions.inlet_temperature_k = float(pt.inlet_temperature_k)
        res_fit = run_pipeline_simulation(cand)
        if not res_fit.success:
            out_pts.append(
                CalibrationPointError(
                    label=pt.label,
                    flow_value=pt.flow_value,
                    measured_dp_pa=pt.measured_dp_pa,
                    baseline_dp_pa=dp_base,
                    fitted_dp_pa=0.0,
                    error_pa=0.0,
                    error_pct=0.0,
                    success=False,
                    note=res_fit.error_message or "Fitted run failed",
                )
            )
            continue
        err_pa = res_fit.total_dp_pa - pt.measured_dp_pa
        err_pct = (100.0 * err_pa / pt.measured_dp_pa) if pt.measured_dp_pa > 0.0 else 0.0
        sq_errs.append(err_pa * err_pa)
        pct_errs.append(abs(err_pct))
        out_pts.append(
            CalibrationPointError(
                label=pt.label,
                flow_value=pt.flow_value,
                measured_dp_pa=pt.measured_dp_pa,
                baseline_dp_pa=dp_base,
                fitted_dp_pa=res_fit.total_dp_pa,
                error_pa=err_pa,
                error_pct=err_pct,
                success=True,
            )
        )

    rmse_pa = math.sqrt(sum(sq_errs) / len(sq_errs)) if sq_errs else None
    mape_pct = (sum(pct_errs) / len(pct_errs)) if pct_errs else None
    return MultiPointCalibrationResult(
        success=bool(sq_errs),
        fitted_friction_multiplier=k_fit,
        rmse_pa=rmse_pa,
        mape_pct=mape_pct,
        points=out_pts,
        note=(
            f"Fitted shared friction_multiplier = {k_fit:.3f}{clamped_note} across {len(sq_errs)} point(s)"
            + (f" — RMSE = {rmse_pa/1e5:.3f} bar, MAPE = {mape_pct:.2f}%." if rmse_pa is not None and mape_pct is not None else ".")
        ),
    )
