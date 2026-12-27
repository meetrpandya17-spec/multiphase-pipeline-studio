"""Independent Beggs & Brill (1973) multiphase reference solver (Equation E7).

Uses NeqSim strictly for local thermodynamic & transport phase properties
(rho_G, rho_L, mu_G, mu_L, interfacial tension sigma, and phase volume split)
and computes flow regime, liquid holdup (H0, psi), Colebrook-White no-slip
friction, two-phase friction multiplier (e^S), and pressure gradient entirely in
independent Python per Equation E7. Neither this reference nor NeqSim is tuned
to match the other.
"""

from __future__ import annotations

import math
from typing import Any

import jpype
from pydantic import BaseModel, Field

from core.crosscheck import compute_diameter_transition_k, compute_fitting_k
from core.fluids import build_neqsim_fluid, get_jneqsim
from core.logging_config import get_logger
from core.pipeline import GRAVITY, resolve_section_geometry
from core.results import ProjectConfig, SimulationResult

logger = get_logger(__name__)


class BbReferenceSectionRow(BaseModel):
    """Per-section pressure-drop and holdup output from independent Beggs & Brill (E7)."""

    section_index: int
    section_name: str
    section_type: str
    neqsim_dp_pa: float
    reference_dp_pa: float
    pct_diff: float | None = None
    max_holdup: float = 0.0
    dominant_regime: str = "UNKNOWN"


class BbReferenceResult(BaseModel):
    """Summary comparison between main NeqSim simulation and independent Beggs & Brill (E7)."""

    success: bool = True
    error_message: str | None = None
    neqsim_pipe_model: str = "PipeBeggsAndBrills"
    neqsim_dp_pa: float = 0.0
    reference_dp_pa: float = 0.0
    reference_outlet_pressure_pa: float = 0.0
    pct_diff: float = 0.0
    max_holdup: float = 0.0
    sections: list[BbReferenceSectionRow] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def _colebrook_darcy_f(re: float, rel_roughness: float) -> float:
    """Iterative Colebrook-White Darcy friction factor from Swamee-Jain initial guess."""
    re_val = max(1e-3, float(re))
    if re_val < 2300.0:
        return 64.0 / re_val
    eps_d = max(0.0, float(rel_roughness))
    # Swamee-Jain seed
    denom_sj = math.log10((eps_d / 3.7) + (5.74 / (re_val ** 0.9)))
    f = 0.25 / (denom_sj ** 2)
    for _ in range(12):
        inv_sqrt_f = -2.0 * math.log10((eps_d / 3.7) + (2.51 / (re_val * math.sqrt(max(1e-12, f)))))
        f_next = 1.0 / (inv_sqrt_f ** 2)
        if abs(f_next - f) < 1e-11:
            return f_next
        f = f_next
    return f


def classify_bb_e7_regime(lam: float, fr: float) -> str:
    """Classify Beggs & Brill flow pattern from lambda_L and Froude number N_FR (E7)."""
    if lam <= 1e-9 or lam >= 1.0 - 1e-9:
        return "SINGLE_PHASE"
    fr_v = max(1e-12, float(fr))
    l1 = 316.0 * (lam ** 0.302)
    l2 = 9.252e-4 * (lam ** -2.4684)
    l3 = 0.10 * (lam ** -1.4516)
    l4 = 0.5 * (lam ** -6.738)
    if (lam < 0.01 and fr_v < l1) or (lam >= 0.01 and fr_v < l2):
        return "SEGREGATED"
    if lam >= 0.01 and l2 <= fr_v <= l3:
        return "TRANSITION"
    if (0.01 <= lam < 0.4 and l3 < fr_v <= l1) or (lam >= 0.4 and l3 < fr_v <= l4):
        return "INTERMITTENT"
    return "DISTRIBUTED"


def _bb_e7_inclination_factor(
    regime: str,
    lam: float,
    fr: float,
    n_lv: float,
    angle_deg: float,
) -> float:
    """Inclination correction factor psi = 1 + C * [sin(1.8*th) - 0.333*sin^3(1.8*th)] (E7)."""
    if abs(angle_deg) < 1e-6:
        return 1.0
    if angle_deg > 0.0:
        if regime == "SEGREGATED":
            d, e, f, g = 0.011, -3.768, 3.539, -1.614
        elif regime == "INTERMITTENT":
            d, e, f, g = 2.96, 0.305, -0.4473, 0.0978
        else:
            # Uphill distributed: C = 0
            return 1.0
    else:
        # Downhill (all regimes)
        d, e, f, g = 4.70, -0.3692, 0.1244, -0.5056

    arg = d * (lam ** e) * (max(1e-9, n_lv) ** f) * (max(1e-9, fr) ** g)
    c_val = max(0.0, (1.0 - lam) * math.log(max(1e-30, arg)))
    th_rad = math.radians(angle_deg)
    sin_18 = math.sin(1.8 * th_rad)
    return max(0.0, 1.0 + c_val * (sin_18 - 0.333 * (sin_18 ** 3)))


def compute_bb_e7_step(
    *,
    v_sg: float,
    v_sl: float,
    rho_g: float,
    rho_l: float,
    mu_g: float,
    mu_l: float,
    sigma_n_m: float,
    diameter_m: float,
    roughness_m: float,
    angle_deg: float,
    pressure_pa: float,
) -> dict[str, Any]:
    """Evaluate local Beggs & Brill (E7) regime, holdup, friction factor, and dP/dz [Pa/m]."""
    d_m = max(1e-4, float(diameter_m))
    v_m = max(0.0, float(v_sg) + float(v_sl))
    theta_rad = math.radians(float(angle_deg))
    sin_th = math.sin(theta_rad)

    if v_m <= 1e-9:
        lam = 1.0 if rho_l >= rho_g else 0.0
        rho_s = rho_l if lam > 0.5 else rho_g
        return {
            "regime": "SINGLE_PHASE",
            "holdup": lam,
            "dp_dz_pa_m": rho_s * GRAVITY * sin_th,
            "rho_n": rho_s,
            "rho_s": rho_s,
            "f_tp": 0.0,
        }

    lam = min(1.0, max(0.0, float(v_sl) / v_m))
    if lam <= 1e-9 or lam >= 1.0 - 1e-9:
        is_liq = lam >= 0.5
        rho_sp = rho_l if is_liq else rho_g
        mu_sp = max(1e-8, mu_l if is_liq else mu_g)
        re_sp = rho_sp * v_m * d_m / mu_sp
        f_sp = _colebrook_darcy_f(re_sp, float(roughness_m) / d_m)
        ek_sp = min(0.95, max(0.0, (rho_sp * v_m * v_sg) / max(1e4, float(pressure_pa))))
        dp_dz = ((f_sp * rho_sp * (v_m ** 2) / (2.0 * d_m)) + rho_sp * GRAVITY * sin_th) / (1.0 - ek_sp)
        return {
            "regime": "SINGLE_PHASE",
            "holdup": 1.0 if is_liq else 0.0,
            "dp_dz_pa_m": dp_dz,
            "rho_n": rho_sp,
            "rho_s": rho_sp,
            "f_tp": f_sp,
        }

    fr = max(1e-9, (v_m ** 2) / (GRAVITY * d_m))
    regime = classify_bb_e7_regime(lam, fr)
    n_lv = max(1e-6, v_sl * ((max(1.0, rho_l) / (GRAVITY * max(1e-4, sigma_n_m))) ** 0.25))

    h0_seg = max(lam, 0.98 * (lam ** 0.4846) / (fr ** 0.0868))
    h0_int = max(lam, 0.845 * (lam ** 0.5351) / (fr ** 0.0173))
    h0_dist = max(lam, 1.065 * (lam ** 0.5824) / (fr ** 0.0609))

    if regime == "TRANSITION":
        l2 = 9.252e-4 * (lam ** -2.4684)
        l3 = 0.10 * (lam ** -1.4516)
        a_wt = max(0.0, min(1.0, (l3 - fr) / max(1e-12, l3 - l2)))
        h_seg_i = h0_seg * _bb_e7_inclination_factor("SEGREGATED", lam, fr, n_lv, angle_deg)
        h_int_i = h0_int * _bb_e7_inclination_factor("INTERMITTENT", lam, fr, n_lv, angle_deg)
        holdup = min(1.0, max(lam, a_wt * h_seg_i + (1.0 - a_wt) * h_int_i))
    else:
        h0 = {"SEGREGATED": h0_seg, "INTERMITTENT": h0_int, "DISTRIBUTED": h0_dist}[regime]
        psi = _bb_e7_inclination_factor(regime, lam, fr, n_lv, angle_deg)
        holdup = min(1.0, max(lam, h0 * psi))

    rho_n = rho_l * lam + rho_g * (1.0 - lam)
    mu_n = max(1e-8, mu_l * lam + mu_g * (1.0 - lam))
    re_n = rho_n * v_m * d_m / mu_n
    f_n = _colebrook_darcy_f(re_n, float(roughness_m) / d_m)

    y = lam / max(1e-9, holdup ** 2)
    if 1.0 < y < 1.2:
        s_exp = math.log(2.2 * y - 1.2)
    elif abs(y - 1.0) <= 1e-9:
        s_exp = 0.0
    else:
        ln_y = math.log(max(1e-9, y))
        denom_s = -0.0523 + 3.182 * ln_y - 0.8725 * (ln_y ** 2) + 0.01853 * (ln_y ** 4)
        s_exp = (ln_y / denom_s) if abs(denom_s) > 1e-6 else 0.0
    s_exp = max(-5.0, min(5.0, s_exp))
    f_tp = f_n * math.exp(s_exp)

    rho_s = rho_l * holdup + rho_g * (1.0 - holdup)
    ek = min(0.95, max(0.0, (rho_s * v_m * v_sg) / max(1e4, float(pressure_pa))))
    dp_dz = ((f_tp * rho_n * (v_m ** 2) / (2.0 * d_m)) + rho_s * GRAVITY * sin_th) / (1.0 - ek)

    return {
        "regime": regime,
        "holdup": holdup,
        "dp_dz_pa_m": dp_dz,
        "rho_n": rho_n,
        "rho_s": rho_s,
        "f_tp": f_tp,
    }


def _flash_phase_props(
    work_fluid: Any,
    temp_k: float,
    pres_pa: float,
    cache: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    """Use NeqSim strictly to flash (T, P) and return phase properties & surface tension."""
    key = (int(round(temp_k / 0.05)), int(round(pres_pa / 500.0)))
    if key in cache:
        return cache[key]

    from neqsim.thermo import TPflash

    fl = work_fluid
    fl.setTemperature(float(temp_k), "K")
    fl.setPressure(float(pres_pa) / 100_000.0, "bara")
    TPflash(fl)
    fl.initProperties()

    n_ph = int(fl.getNumberOfPhases())
    rho_mix = float(fl.getDensity("kg/m3"))
    mu_mix = max(1e-8, float(fl.getViscosity("kg/msec")))

    gas_v = 0.0
    liq_v = 0.0
    oil_v = 0.0
    aq_v = 0.0
    liq_mass = 0.0
    rho_g: float | None = None
    mu_g: float | None = None
    rho_oil: float | None = None
    mu_oil: float | None = None
    rho_aq: float | None = None
    mu_aq: float | None = None

    for i in range(n_ph):
        ph = fl.getPhase(i)
        pname = str(ph.getPhaseTypeName()).lower()
        beta = float(ph.getBeta())
        mw = float(ph.getMolarMass("kg/mol"))
        rho = float(ph.getDensity("kg/m3"))
        mu = max(1e-8, float(ph.getViscosity("kg/msec")))
        vol = (beta * mw / rho) if rho > 0.0 else 0.0
        if pname == "gas":
            gas_v += vol
            rho_g, mu_g = rho, mu
        elif pname == "aqueous":
            aq_v += vol
            liq_v += vol
            liq_mass += beta * mw
            rho_aq, mu_aq = rho, mu
        else:
            oil_v += vol
            liq_v += vol
            liq_mass += beta * mw
            rho_oil, mu_oil = rho, mu

    tot_v = max(1e-18, gas_v + liq_v)
    rho_l = (liq_mass / liq_v) if liq_v > 0.0 else (rho_oil or rho_aq or rho_mix)
    if mu_oil is not None and mu_aq is not None and liq_v > 0.0:
        mu_l = (oil_v * mu_oil + aq_v * mu_aq) / liq_v
    else:
        mu_l = mu_oil if mu_oil is not None else (mu_aq if mu_aq is not None else mu_mix)

    sigma = 0.025
    if fl.hasPhaseType("gas") and (fl.hasPhaseType("oil") or fl.hasPhaseType("aqueous")):
        sigs: list[tuple[float, float]] = []
        if fl.hasPhaseType("oil") and oil_v > 0.0:
            try:
                s_go = float(fl.getInterfacialTension("gas", "oil"))
                if math.isfinite(s_go) and s_go > 0.0:
                    sigs.append((oil_v, s_go))
            except (jpype.JException, ValueError, TypeError, ArithmeticError) as exc:
                logger.debug("Optional gas/oil IFT lookup failed: %s", exc, exc_info=True)
        if fl.hasPhaseType("aqueous") and aq_v > 0.0:
            try:
                s_ga = float(fl.getInterfacialTension("gas", "aqueous"))
                if math.isfinite(s_ga) and s_ga > 0.0:
                    sigs.append((aq_v, s_ga))
            except (jpype.JException, ValueError, TypeError, ArithmeticError) as exc:
                logger.debug("Optional gas/aqueous IFT lookup failed: %s", exc, exc_info=True)
        if sigs:
            w_sum = sum(w for w, _ in sigs)
            sigma = sum(w * s for w, s in sigs) / w_sum

    snap = {
        "rho_mix": rho_mix,
        "mu_mix": mu_mix,
        "rho_g": rho_g if rho_g is not None else rho_mix,
        "mu_g": mu_g if mu_g is not None else mu_mix,
        "rho_l": rho_l,
        "mu_l": mu_l,
        "sigma": max(1e-4, sigma),
        "gas_vol_frac": gas_v / tot_v,
        "liq_vol_frac": liq_v / tot_v,
    }
    cache[key] = snap
    return snap


def run_bb_reference(
    project: ProjectConfig,
    main_result: SimulationResult | None = None,
) -> BbReferenceResult:
    """Solve full pipeline independently using Beggs & Brill (E7) with NeqSim phase properties only."""
    try:
        jneqsim = get_jneqsim()
        cond = project.conditions
        base_fluid = build_neqsim_fluid(project.fluid, cond.inlet_temperature_k, cond.inlet_pressure_pa)
        flow_map = {"kg/s": "kg/sec", "kg/h": "kg/hr", "kmol/h": "kmol/hr", "Sm3/h": "Sm3/hr"}
        s_in = jneqsim.process.equipment.stream.Stream("bb_ref_in", base_fluid.clone())
        s_in.setFlowRate(float(cond.flow_value), flow_map.get(cond.flow_unit, "kg/sec"))
        s_in.run()
        m_dot = float(s_in.getFlowRate("kg/sec"))

        work_fluid = base_fluid.clone()
        flash_cache: dict[tuple[int, int], dict[str, Any]] = {}

        p_curr = float(cond.inlet_pressure_pa)
        t_curr = float(cond.inlet_temperature_k)
        sec_rows: list[BbReferenceSectionRow] = []
        max_hl_all = 0.0
        n_secs = len(project.sections)

        for idx, sec in enumerate(project.sections):
            p_sec_start = p_curr
            area = math.pi * (sec.diameter_m ** 2) / 4.0
            sec_nodes = (
                [n for n in main_result.nodes if n.section_index == idx]
                if (main_result is not None and main_result.success)
                else []
            )
            neq_sec_dp = (
                main_result.sections[idx].dp_total_pa
                if (main_result is not None and main_result.success and idx < len(main_result.sections))
                else 0.0
            )

            if sec.section_type in ("Elbow 90 deg", "Generic fitting (K only)"):
                if sec_nodes:
                    t_curr = sec_nodes[-1].temperature_k
                props = _flash_phase_props(work_fluid, t_curr, p_curr, flash_cache)
                rho_m = props["rho_mix"]
                mu_m = props["mu_mix"]
                v_m = (m_dot / (rho_m * area)) if (rho_m > 0.0 and area > 0.0) else 0.0
                re_node = (rho_m * v_m * sec.diameter_m) / max(1e-7, mu_m)
                eff_k = float(sec.k_minor)
                if sec.fitting_label and sec.fitting_label != "Custom K" and cond.fitting_k_method in ("Hooper 2-K", "Darby 3-K"):
                    from core.results import InlineFittingSpec

                    eff_k = compute_fitting_k(
                        InlineFittingSpec(fitting_label=sec.fitting_label, k_method=cond.fitting_k_method),  # type: ignore[arg-type]
                        re_node,
                        sec.diameter_m,
                        default_method=cond.fitting_k_method,
                    )
                dp_fit = max(0.0, eff_k) * 0.5 * rho_m * (v_m ** 2)
                p_curr = max(1_000.0, p_curr - dp_fit)
                hl_fit = sec_rows[-1].max_holdup if sec_rows else props["liq_vol_frac"]
                dp_sec = p_sec_start - p_curr
                pct_d = ((dp_sec - neq_sec_dp) / abs(neq_sec_dp) * 100.0) if abs(neq_sec_dp) > 1e-6 else None
                sec_rows.append(
                    BbReferenceSectionRow(
                        section_index=idx,
                        section_name=sec.name,
                        section_type=sec.section_type,
                        neqsim_dp_pa=neq_sec_dp,
                        reference_dp_pa=dp_sec,
                        pct_diff=round(pct_d, 2) if pct_d is not None else None,
                        max_holdup=hl_fit,
                        dominant_regime="FITTING",
                    )
                )
                continue

            length_m, _, angle_deg = resolve_section_geometry(sec)
            n_sub = max(10, int(sec.n_increments))
            ds = length_m / n_sub
            t_in_sec = sec_nodes[0].temperature_k if sec_nodes else t_curr
            t_out_sec = sec_nodes[-1].temperature_k if sec_nodes else t_curr

            sec_hls: list[float] = []
            sec_regs: list[str] = []
            for k in range(n_sub):
                frac = (k + 0.5) / n_sub
                t_eval = t_curr if cond.thermal_mode == "ISOTHERMAL" else (t_in_sec + frac * (t_out_sec - t_in_sec))
                props = _flash_phase_props(work_fluid, t_eval, max(10_000.0, p_curr), flash_cache)
                q_tot = (m_dot / props["rho_mix"]) if props["rho_mix"] > 0.0 else 0.0
                v_sg = (q_tot * props["gas_vol_frac"]) / area if area > 0.0 else 0.0
                v_sl = (q_tot * props["liq_vol_frac"]) / area if area > 0.0 else 0.0

                step = compute_bb_e7_step(
                    v_sg=v_sg,
                    v_sl=v_sl,
                    rho_g=props["rho_g"],
                    rho_l=props["rho_l"],
                    mu_g=props["mu_g"],
                    mu_l=props["mu_l"],
                    sigma_n_m=props["sigma"],
                    diameter_m=sec.diameter_m,
                    roughness_m=sec.roughness_m,
                    angle_deg=angle_deg,
                    pressure_pa=max(10_000.0, p_curr),
                )
                p_curr = max(1_000.0, p_curr - step["dp_dz_pa_m"] * ds)
                sec_hls.append(float(step["holdup"]))
                sec_regs.append(str(step["regime"]))

            t_curr = t_out_sec
            props_end = _flash_phase_props(work_fluid, t_curr, max(10_000.0, p_curr), flash_cache)
            v_end = (m_dot / (props_end["rho_mix"] * area)) if (props_end["rho_mix"] > 0.0 and area > 0.0) else 0.0
            re_end = (props_end["rho_mix"] * v_end * sec.diameter_m) / max(1e-7, props_end["mu_mix"])
            k_inline = sum(
                compute_fitting_k(fit, re_end, sec.diameter_m, default_method=cond.fitting_k_method)
                for fit in sec.inline_fittings
            )
            k_minor_tot = float(sec.k_minor) + k_inline
            if k_minor_tot > 0.0:
                p_curr = max(1_000.0, p_curr - k_minor_tot * 0.5 * props_end["rho_mix"] * (v_end ** 2))

            # Optional diameter-transition minor loss to match main solver
            if idx + 1 < n_secs:
                nxt = project.sections[idx + 1]
                if nxt.section_type not in ("Elbow 90 deg", "Generic fitting (K only)") and abs(nxt.diameter_m - sec.diameter_m) > 1e-4:
                    k_tr, _ = compute_diameter_transition_k(sec.diameter_m, nxt.diameter_m)
                    if k_tr > 0.0:
                        d_small = min(sec.diameter_m, nxt.diameter_m)
                        a_small = math.pi * (d_small ** 2) / 4.0
                        v_ref_tr = m_dot / max(1e-9, props_end["rho_mix"] * a_small)
                        p_curr = max(1_000.0, p_curr - k_tr * 0.5 * props_end["rho_mix"] * (v_ref_tr ** 2))

            dp_sec = p_sec_start - p_curr
            sec_max_hl = max(sec_hls) if sec_hls else 0.0
            max_hl_all = max(max_hl_all, sec_max_hl)
            dom_reg = max(set(sec_regs), key=sec_regs.count) if sec_regs else "UNKNOWN"
            pct_d = ((dp_sec - neq_sec_dp) / abs(neq_sec_dp) * 100.0) if abs(neq_sec_dp) > 1e-6 else None
            sec_rows.append(
                BbReferenceSectionRow(
                    section_index=idx,
                    section_name=sec.name,
                    section_type=sec.section_type,
                    neqsim_dp_pa=neq_sec_dp,
                    reference_dp_pa=dp_sec,
                    pct_diff=round(pct_d, 2) if pct_d is not None else None,
                    max_holdup=sec_max_hl,
                    dominant_regime=dom_reg,
                )
            )

        ref_dp = float(cond.inlet_pressure_pa) - p_curr
        neq_dp = float(main_result.total_dp_pa) if (main_result is not None and main_result.success) else 0.0
        tot_pct_diff = ((ref_dp - neq_dp) / abs(neq_dp) * 100.0) if abs(neq_dp) > 1e-6 else 0.0
        return BbReferenceResult(
            success=True,
            neqsim_pipe_model=cond.pipe_model,
            neqsim_dp_pa=neq_dp,
            reference_dp_pa=ref_dp,
            reference_outlet_pressure_pa=p_curr,
            pct_diff=round(tot_pct_diff, 2),
            max_holdup=max_hl_all,
            sections=sec_rows,
            notes=[
                "Independent Beggs & Brill (1973, Equation E7) solved in Python with Colebrook-White single-phase friction and NeqSim phase properties only.",
                "Neither NeqSim nor this E7 reference solver is tuned to match the other; differences reflect internal NeqSim closure choices (e.g. friction correlation, slip/property evaluation).",
            ],
        )
    except Exception as exc:
        return BbReferenceResult(success=False, error_message=str(exc))


class AllModelsRow(BaseModel):
    """One row in the peer multi-model comparison table (no model marked as correct)."""

    model_name: str
    status: str
    dp_pa: float | None = None
    t_out_k: float | None = None
    max_holdup: float | None = None
    note: str = ""


class AllModelsComparisonResult(BaseModel):
    """Side-by-side hydraulic comparison across all active pipe models + E7."""

    rows: list[AllModelsRow] = Field(default_factory=list)
    divergence_warnings: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "All models shown are steady-state approximations with differing closures; "
        "none is marked as validated ground truth."
    )


def compute_model_spread_warnings(rows: list[AllModelsRow], threshold_pct: float = 20.0) -> list[str]:
    """Flag when solved NeqSim pipe models disagree by more than `threshold_pct` (max - min) / max."""
    neqsim_rows = [
        r
        for r in rows
        if r.status == "Solved"
        and r.model_name.startswith(("PipeBeggsAndBrills", "TwoFluidPipe", "PipeGray"))
    ]
    if len(neqsim_rows) < 2:
        return []

    warnings: list[str] = []
    dp_vals = [r.dp_pa for r in neqsim_rows if r.dp_pa is not None and r.dp_pa > 0.0]
    if len(dp_vals) >= 2:
        dp_max, dp_min = max(dp_vals), min(dp_vals)
        spread = (dp_max - dp_min) / dp_max * 100.0
        if spread > threshold_pct:
            warnings.append(
                f"Pressure drop differs by {spread:.0f}% across models "
                f"({dp_min/1e5:.3f} to {dp_max/1e5:.3f} bar, > {threshold_pct:.0f}% threshold)."
            )

    hl_vals = [r.max_holdup for r in neqsim_rows if r.max_holdup is not None and r.max_holdup > 1e-4]
    if len(hl_vals) >= 2:
        hl_max, hl_min = max(hl_vals), min(hl_vals)
        spread = (hl_max - hl_min) / hl_max * 100.0
        if spread > threshold_pct:
            warnings.append(
                f"Max liquid holdup differs by {spread:.0f}% across models "
                f"({hl_min:.4f} to {hl_max:.4f}, > {threshold_pct:.0f}% threshold). "
                "Holdup directly affects slugging and wetted-wall corrosion predictions."
            )

    return warnings


def run_all_models_comparison(
    project: ProjectConfig,
    main_result: SimulationResult | None = None,
) -> AllModelsComparisonResult:
    """Run PipeBeggsAndBrills, TwoFluidPipe, PipeGray, and E7 reference concurrently on `project`."""
    from core.concurrency import run_parallel_jvm_tasks
    from core.pipeline import run_pipeline_simulation

    cond = project.conditions
    tasks: list[tuple[str, str, bool]] = []

    def _matches_main(model_name: str, force_iso: bool = False) -> bool:
        return bool(
            main_result is not None
            and main_result.success
            and cond.pipe_model == model_name
            and (not force_iso or cond.thermal_mode == "ISOTHERMAL")
        )

    if not _matches_main("PipeBeggsAndBrills"):
        tasks.append(("bb", "PipeBeggsAndBrills", False))
    if cond.thermal_mode != "ISOTHERMAL" and not _matches_main("TwoFluidPipe"):
        tasks.append(("tf", "TwoFluidPipe", False))
    if not _matches_main("PipeGray", force_iso=True):
        tasks.append(("pg", "PipeGray", True))
    if main_result is not None and main_result.success:
        tasks.append(("e7", "E7", False))

    def _exec_task(item: tuple[str, str, bool]) -> tuple[str, Any]:
        key, model_name, force_iso = item
        if key == "e7":
            return key, run_bb_reference(project, main_result=main_result)
        cand = project.model_copy(deep=True)
        cand.conditions.pipe_model = model_name  # type: ignore[assignment]
        if force_iso:
            cand.conditions.thermal_mode = "ISOTHERMAL"
        return key, run_pipeline_simulation(cand)

    solved: dict[str, Any] = {}
    if _matches_main("PipeBeggsAndBrills"):
        solved["bb"] = main_result
    if cond.thermal_mode != "ISOTHERMAL" and _matches_main("TwoFluidPipe"):
        solved["tf"] = main_result
    if _matches_main("PipeGray", force_iso=True):
        solved["pg"] = main_result

    if tasks:
        raw_out, _ = run_parallel_jvm_tasks(tasks, _exec_task, max_workers=1)
        for res_item in raw_out:
            if res_item is not None:
                k_out, val_out = res_item
                solved[k_out] = val_out

    if "e7" not in solved:
        solved["e7"] = run_bb_reference(project, main_result=main_result or solved.get("bb"))

    rows: list[AllModelsRow] = []

    r_bb: SimulationResult | None = solved.get("bb")
    if r_bb is not None and r_bb.success:
        rows.append(
            AllModelsRow(
                model_name="PipeBeggsAndBrills",
                status="Solved",
                dp_pa=r_bb.total_dp_pa,
                t_out_k=r_bb.outlet_temperature_k,
                max_holdup=r_bb.max_holdup,
                note=f"NeqSim ({cond.thermal_mode})",
            )
        )
    else:
        rows.append(
            AllModelsRow(
                model_name="PipeBeggsAndBrills",
                status="Failed",
                note=(r_bb.error_message if r_bb is not None else None) or "Simulation failed",
            )
        )

    if cond.thermal_mode == "ISOTHERMAL":
        rows.append(
            AllModelsRow(
                model_name="TwoFluidPipe",
                status="Not applicable",
                note="Blocked in ISOTHERMAL mode; TwoFluidPipe requires ADIABATIC or SPECIFIED_U.",
            )
        )
    else:
        r_tf: SimulationResult | None = solved.get("tf")
        if r_tf is not None and r_tf.success:
            rows.append(
                AllModelsRow(
                    model_name="TwoFluidPipe",
                    status="Solved",
                    dp_pa=r_tf.total_dp_pa,
                    t_out_k=r_tf.outlet_temperature_k,
                    max_holdup=r_tf.max_holdup,
                    note=f"NeqSim mechanistic ({cond.thermal_mode})",
                )
            )
        else:
            rows.append(
                AllModelsRow(
                    model_name="TwoFluidPipe",
                    status="Failed",
                    note=(r_tf.error_message if r_tf is not None else None) or "Simulation failed",
                )
            )

    r_pg: SimulationResult | None = solved.get("pg")
    if r_pg is not None and r_pg.success:
        rows.append(
            AllModelsRow(
                model_name="PipeGray (ISOTHERMAL)",
                status="Solved",
                dp_pa=r_pg.total_dp_pa,
                t_out_k=r_pg.outlet_temperature_k,
                max_holdup=r_pg.max_holdup,
                note="NeqSim wet-gas model (isothermal only; thermal U/ambient ignored)",
            )
        )
    else:
        rows.append(
            AllModelsRow(
                model_name="PipeGray (ISOTHERMAL)",
                status="Failed",
                note=(r_pg.error_message if r_pg is not None else None) or "Simulation failed",
            )
        )

    ref_e7: BbReferenceResult = solved["e7"]
    if ref_e7.success:
        rows.append(
            AllModelsRow(
                model_name="Independent Beggs & Brill (E7)",
                status="Solved",
                dp_pa=ref_e7.reference_dp_pa,
                t_out_k=None,
                max_holdup=ref_e7.max_holdup,
                note="Pure-Python E7 hydraulics outside NeqSim (uses solved thermal profile)",
            )
        )
    else:
        rows.append(
            AllModelsRow(
                model_name="Independent Beggs & Brill (E7)",
                status="Failed",
                note=ref_e7.error_message or "E7 evaluation failed",
            )
        )

    return AllModelsComparisonResult(
        rows=rows,
        divergence_warnings=compute_model_spread_warnings(rows, threshold_pct=20.0),
    )
