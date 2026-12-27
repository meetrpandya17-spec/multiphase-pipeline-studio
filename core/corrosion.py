"""CO2 corrosion (de Waard, Lotz & Dugstad 1995 reaction + mass-transfer model) & ISO 15156 sour screen.

Fugacity coefficient of CO2 and aqueous pH are evaluated inside NeqSim CPA/EOS when
available. Corrosion rates follow de Waard, Lotz & Dugstad (1995, NACE Corrosion '95 Paper 128):
    1 / V_corr = 1 / V_r + 1 / V_m
    log10(V_r) = 4.93 - 1119 / T[K] + 0.58 * log10(f_CO2[bar]) - 0.34 * (pH_actual - pH_CO2)
    V_m = 2.45 * (U_liq^0.8 / D_m^0.2) * f_CO2[bar]
plus protective iron-carbonate scale tendency above 60 C (de Waard & Lotz 1993/1995), evaluated
strictly at nodes where a free aqueous phase wets the wall (zero rate where gas stays above dew point).
"""

from __future__ import annotations

import math
from typing import Any

import jpype
from pydantic import BaseModel, Field

from core.fluids import build_neqsim_fluid, convert_fluid_to_mol_basis, get_jneqsim
from core.logging_config import get_logger
from core.results import ComponentSpec, FluidConfig, ProjectConfig, SimulationResult

logger = get_logger(__name__)


class CorrosionNodePoint(BaseModel):
    """CO2 corrosion and H2S partial-pressure evaluation at one axial node."""

    distance_m: float
    temperature_k: float
    pressure_pa: float
    free_water_present: bool = True
    skipped_low_holdup: bool = False
    velocity_m_s: float = 1.0
    co2_fugacity_bar: float
    h2s_partial_pressure_pa: float
    aqueous_ph: float | None = None
    pure_co2_ph: float | None = None
    v_reaction_mm_yr: float = 0.0
    v_mass_transfer_mm_yr: float = 0.0
    cr_uninhibited_mm_yr: float
    cr_inhibited_mm_yr: float


class CorrosionResult(BaseModel):
    """Pipeline internal corrosion & sour-service assessment."""

    available: bool = True
    unavailable_reason: str | None = None
    model_name: str = "de Waard, Lotz & Dugstad (1995)"
    has_co2: bool = False
    has_h2s: bool = False
    wetted_length_pct: float = 0.0
    skipped_low_holdup_nodes: int = 0
    max_co2_fugacity_bar: float = 0.0
    max_h2s_pp_pa: float = 0.0
    min_ph: float | None = None
    max_cr_uninhibited_mm_yr: float = 0.0
    max_cr_inhibited_mm_yr: float = 0.0
    inhibitor_availability_pct: float = 100.0
    max_cr_effective_mm_yr: float = 0.0
    cumulative_loss_mm: float = 0.0
    design_corrosion_allowance_mm: float = 3.0
    exceeds_corrosion_allowance: bool = False
    sour_service_required: bool = False
    nodes: list[CorrosionNodePoint] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def compute_effective_corrosion_rate_mm_yr(
    cr_uninhibited_mm_yr: float,
    inhibitor_eff_frac: float,
    inhibitor_avail_frac: float = 1.0,
) -> float:
    """Return time-weighted annualized corrosion rate accounting for inhibitor availability.

    Formula (computed outside NeqSim):
        CR_eff = f_avail * CR_uninh * (1 - f_eff) + (1 - f_avail) * CR_uninh
               = CR_uninh * (1 - f_avail * f_eff)
    Units: CR in mm/yr, fractions in [0, 1].
    """
    if cr_uninhibited_mm_yr <= 0.0:
        return 0.0
    f_eff = max(0.0, min(0.99, float(inhibitor_eff_frac)))
    f_avail = max(0.0, min(1.0, float(inhibitor_avail_frac)))
    return float(cr_uninhibited_mm_yr) * (1.0 - f_avail * f_eff)


def de_waard_dugstad_1995_mm_yr(
    temp_k: float,
    f_co2_bar: float,
    velocity_m_s: float,
    diameter_m: float,
    ph_actual: float | None = None,
    ph_co2: float | None = None,
) -> tuple[float, float, float]:
    """Return (V_corr, V_reaction, V_mass_transfer) in mm/yr per de Waard, Lotz & Dugstad (1995)."""
    if f_co2_bar <= 1e-9 or temp_k <= 200.0:
        return 0.0, 0.0, 0.0

    ph_diff = 0.0
    if ph_actual is not None and ph_co2 is not None:
        ph_diff = max(-2.0, min(3.5, ph_actual - ph_co2))

    # Reaction-kinetics rate Vr (mm/yr)
    log10_vr = 4.93 - (1119.0 / float(temp_k)) + 0.58 * math.log10(float(f_co2_bar)) - 0.34 * ph_diff
    v_r = 10.0 ** log10_vr

    # Mass-transfer limit Vm (mm/yr)
    u_eff = max(0.05, float(velocity_m_s))
    d_eff = max(0.01, float(diameter_m))
    v_m = 2.45 * ((u_eff**0.8) / (d_eff**0.2)) * float(f_co2_bar)

    v_raw = (v_r * v_m) / max(1e-12, v_r + v_m)

    # Protective FeCO3 scale factor above 60 C (de Waard & Lotz 1993/1995)
    t_c = temp_k - 273.15
    if t_c > 60.0:
        log_scale = (2400.0 / float(temp_k)) - 0.6 * math.log10(max(1e-4, f_co2_bar)) - 6.7
        f_scale = min(1.0, max(0.02, 10.0 ** log_scale))
    else:
        f_scale = 1.0

    return v_raw * f_scale, v_r, v_m


def _calc_pure_co2_ph(
    temp_k: float,
    co2_pp_bar: float,
    base_pure_co2: Any = None,
) -> float | None:
    """Evaluate baseline CO2-saturated pure water pH_CO2 in NeqSim CPA."""
    if co2_pp_bar <= 1e-6:
        return None
    try:
        from neqsim.thermo import TPflash

        p_tot = max(1.0, float(co2_pp_bar))
        if base_pure_co2 is not None:
            fl = base_pure_co2.clone()
            fl.setTemperature(float(temp_k), "K")
            fl.setPressure(p_tot, "bara")
        else:
            cfg = FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[ComponentSpec(name="CO2", amount=20.0), ComponentSpec(name="water", amount=80.0)],
            )
            fl = build_neqsim_fluid(cfg, temp_k, p_tot * 100_000.0)
        TPflash(fl)
        fl.initProperties()
        if fl.hasPhaseType("aqueous"):
            val = float(fl.getpH())
            if math.isfinite(val) and 1.0 <= val <= 9.0:
                return val
        logger.warning("Baseline pure-CO2 water pH evaluation returned no aqueous phase at %.2f K, %.2f bar.", temp_k, co2_pp_bar)
    except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
        logger.warning("Baseline pure-CO2 water pH evaluation failed at %.2f K, %.2f bar: %s", temp_k, co2_pp_bar, exc)
    return None


def compute_corrosion_profile(
    project: ProjectConfig,
    sim_result: SimulationResult | None = None,
) -> CorrosionResult:
    """Assess CO2 corrosion (de Waard-Lotz-Dugstad 1995) & ISO 15156 sour-service on wetted nodes."""
    cond = project.conditions
    if cond.pipe_model == "PipeGray" or (sim_result is not None and sim_result.pipe_model == "PipeGray"):
        return CorrosionResult(
            available=False,
            unavailable_reason="PipeGray runs isothermally in NeqSim and cannot supply valid temperature profiles for CO2 corrosion; re-run with PipeBeggsAndBrills or TwoFluidPipe.",
        )
    try:
        mol_fluid = convert_fluid_to_mol_basis(project.fluid, cond.inlet_temperature_k, cond.inlet_pressure_pa)
    except Exception as exc:
        return CorrosionResult(available=False, unavailable_reason=f"Invalid fluid composition: {exc}")

    comps = {c.name: c.amount for c in mol_fluid.components if c.amount > 0}
    tot_amt = sum(comps.values())
    if tot_amt <= 0:
        return CorrosionResult(available=False, unavailable_reason="Empty fluid composition.")

    y_co2 = comps.get("CO2", 0.0) / tot_amt
    y_h2s = comps.get("H2S", 0.0) / tot_amt
    has_water = comps.get("water", 0.0) > 1e-10
    has_aq_in_sim = bool(sim_result and sim_result.success and any(n.phase_frac_aq > 1e-8 for n in sim_result.nodes))
    has_co2 = y_co2 > 1e-8
    has_h2s = y_h2s > 1e-8

    if not (has_water or has_aq_in_sim):
        return CorrosionResult(
            available=False,
            unavailable_reason="No water present in fluid or pipeline nodes — aqueous CO2/H2S corrosion is inactive.",
        )
    if not (has_co2 or has_h2s):
        return CorrosionResult(
            available=False,
            unavailable_reason="Neither CO2 nor H2S present in composition — sweet/sour acid corrosion is inactive.",
        )

    get_jneqsim()
    from neqsim.thermo import TPflash

    sec_diams = {i: s.diameter_m for i, s in enumerate(project.sections)}
    default_d = next((s.diameter_m for s in project.sections if s.length_m > 0), 0.15)

    sample_nodes = (
        sim_result.nodes
        if (sim_result is not None and sim_result.success and sim_result.nodes)
        else []
    )
    if not sample_nodes:
        class _Dummy:
            distance_m = 0.0
            temperature_k = cond.inlet_temperature_k
            pressure_pa = cond.inlet_pressure_pa
            v_mix_m_s = 1.0
            v_sl_m_s = 1.0
            liquid_holdup = 1.0
            section_index = 0
            phase_frac_aq = 1.0 if has_water else 0.0

        sample_nodes = [_Dummy()]  # type: ignore[list-item]

    picked = list(sample_nodes)

    inh_eff = max(0.0, min(0.99, float(project.corrosion_inhibitor_eff_pct) / 100.0))
    inh_avail = max(0.0, min(1.0, float(project.corrosion_inhibitor_availability_pct) / 100.0))
    out_pts: list[CorrosionNodePoint] = []
    ph_vals: list[float] = []
    pure_ph_cache: dict[tuple[float, float], float | None] = {}
    tp_flash_cache: dict[tuple[int, int], tuple[bool, float, float, float, float | None]] = {}

    base_cpa: Any = None
    try:
        cpa_chk = mol_fluid.model_copy(deep=True)
        cpa_chk.eos = "CPA"
        base_cpa = build_neqsim_fluid(cpa_chk, cond.inlet_temperature_k, cond.inlet_pressure_pa, apply_salinity=True)
    except (jpype.JException, RuntimeError, ValueError, TypeError) as exc:
        logger.warning("Failed to build base CPA fluid for corrosion profile: %s", exc)
        base_cpa = None

    base_pure_co2: Any = None
    if has_co2:
        try:
            pure_cfg = FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[ComponentSpec(name="CO2", amount=20.0), ComponentSpec(name="water", amount=80.0)],
            )
            base_pure_co2 = build_neqsim_fluid(pure_cfg, cond.inlet_temperature_k, cond.inlet_pressure_pa)
        except (jpype.JException, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("Failed to build baseline pure-CO2 water fluid: %s", exc)
            base_pure_co2 = None

    skipped_low_hl_nodes = 0
    for node in picked:
        p_bar = float(node.pressure_pa) / 100_000.0
        t_k = float(node.temperature_k)
        hl_node = float(getattr(node, "liquid_holdup", 1.0))
        v_sl_node = float(getattr(node, "v_sl_m_s", float(getattr(node, "v_mix_m_s", 1.0) or 1.0)))
        d_node = sec_diams.get(getattr(node, "section_index", 0), default_d)
        phi_co2 = 1.0
        y_gas_co2 = y_co2
        y_gas_h2s = y_h2s
        ph_val: float | None = None
        free_water = float(getattr(node, "phase_frac_aq", 0.0)) > 1e-8

        tp_key = (int(round(t_k / 0.05)), int(round(float(node.pressure_pa) / 500.0)))
        if tp_key in tp_flash_cache:
            free_water, phi_co2, y_gas_co2, y_gas_h2s, ph_val = tp_flash_cache[tp_key]
            if ph_val is not None:
                ph_vals.append(ph_val)
        elif base_cpa is not None:
            try:
                fl = base_cpa.clone()
                fl.setTemperature(t_k, "K")
                fl.setPressure(p_bar, "bara")
                TPflash(fl)
                fl.initProperties()
                free_water = bool(fl.hasPhaseType("aqueous"))
                if fl.hasPhaseType("gas"):
                    gph = fl.getPhase("gas")
                    if has_co2:
                        c_co2 = gph.getComponent("CO2")
                        y_gas_co2 = float(c_co2.getx())
                        phi_co2 = max(0.05, float(c_co2.getFugacityCoefficient()))
                    if has_h2s:
                        y_gas_h2s = float(gph.getComponent("H2S").getx())
                if free_water:
                    raw_ph = float(fl.getpH())
                    if math.isfinite(raw_ph) and 0.5 <= raw_ph <= 13.5:
                        ph_val = raw_ph
                        ph_vals.append(raw_ph)
                tp_flash_cache[tp_key] = (free_water, phi_co2, y_gas_co2, y_gas_h2s, ph_val)
            except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
                logger.warning("Node CPA corrosion flash failed at %.1f m: %s", node.distance_m, exc)

        f_co2_bar = y_gas_co2 * p_bar * phi_co2
        p_h2s_pa = y_gas_h2s * float(node.pressure_pa)
        pure_ph: float | None = None
        cr_uninh, v_r, v_m = 0.0, 0.0, 0.0

        skipped_this = False
        if free_water and hl_node < 1e-4:
            skipped_this = True
            skipped_low_hl_nodes += 1
            u_liq = 0.0
        elif hl_node >= 1e-4:
            u_liq = v_sl_node / hl_node
            if free_water and has_co2:
                co2_pp = max(0.01, y_gas_co2 * p_bar)
                ckey = (round(t_k, 0), round(co2_pp, 1))
                if ckey not in pure_ph_cache:
                    pure_ph_cache[ckey] = _calc_pure_co2_ph(t_k, co2_pp, base_pure_co2=base_pure_co2)
                pure_ph = pure_ph_cache[ckey]
                cr_uninh, v_r, v_m = de_waard_dugstad_1995_mm_yr(
                    t_k, f_co2_bar, u_liq, d_node, ph_actual=ph_val, ph_co2=pure_ph
                )
        else:
            u_liq = 0.0

        cr_inh = cr_uninh * (1.0 - inh_eff)
        out_pts.append(
            CorrosionNodePoint(
                distance_m=float(node.distance_m),
                temperature_k=t_k,
                pressure_pa=float(node.pressure_pa),
                free_water_present=free_water,
                skipped_low_holdup=skipped_this,
                velocity_m_s=u_liq,
                co2_fugacity_bar=f_co2_bar,
                h2s_partial_pressure_pa=p_h2s_pa,
                aqueous_ph=ph_val,
                pure_co2_ph=pure_ph,
                v_reaction_mm_yr=v_r,
                v_mass_transfer_mm_yr=v_m,
                cr_uninhibited_mm_yr=cr_uninh,
                cr_inhibited_mm_yr=cr_inh,
            )
        )

    wetted_count = sum(1 for pt in out_pts if pt.free_water_present)
    wetted_pct = (100.0 * wetted_count / len(out_pts)) if out_pts else 0.0

    max_f_co2 = max((p.co2_fugacity_bar for p in out_pts), default=0.0)
    max_p_h2s = max((p.h2s_partial_pressure_pa for p in out_pts), default=0.0)
    max_cr_uninh = max((p.cr_uninhibited_mm_yr for p in out_pts), default=0.0)
    max_cr_inh = max((p.cr_inhibited_mm_yr for p in out_pts), default=0.0)
    max_cr_eff = compute_effective_corrosion_rate_mm_yr(max_cr_uninh, inh_eff, inh_avail)
    life_yr = float(project.design_basis.design_life_years)
    cum_loss_mm = max_cr_eff * life_yr
    ca_mm = float(project.design_basis.corrosion_allowance_m) * 1000.0
    exceeds_ca = cum_loss_mm > ca_mm
    sour_req = bool(wetted_count > 0 and max_p_h2s >= 300.0)

    warnings: list[str] = []
    if wetted_count == 0:
        warnings.append("No free aqueous phase condenses along the pipeline; aqueous CO2/H2S corrosion rate is zero.")
    if skipped_low_hl_nodes > 0:
        warnings.append(
            f"Skipped {skipped_low_hl_nodes} wetted node(s) where liquid holdup H_L < 1e-4 "
            "(insufficient continuous liquid film to evaluate U_L = v_SL / H_L)."
        )
    if exceeds_ca:
        warnings.append(
            f"Projected CO2 metal loss ({cum_loss_mm:.1f} mm over {life_yr:.0f} yr) exceeds corrosion allowance ({ca_mm:.1f} mm). "
            "Apply corrosion inhibitor, increase CA, or select CRA material."
        )
    if sour_req:
        warnings.append(
            f"ISO 15156 / NACE MR0175 sour-service screen triggered: max H2S partial pressure = {max_p_h2s / 1000.0:.2f} kPa (>= 0.3 kPa). "
            "Verify sulfide stress cracking (SSC) hardness limits (<= 22 HRC) and CRA grade."
        )

    notes = [
        "CO2 fugacity coefficient (phi_CO2) and aqueous pH evaluated inside NeqSim (cached across all pipeline nodes).",
        "de Waard, Lotz & Dugstad (1995, NACE Corrosion '95 Paper 128) reaction + mass-transfer rate (1/V = 1/Vr + 1/Vm) and FeCO3 scale factor are evaluated outside NeqSim using actual liquid velocity U_L = v_SL / H_L (Equation E4).",
        "Rate is applied strictly at wetted nodes with H_L >= 1e-4; wetted nodes with H_L < 1e-4 are skipped and reported.",
    ]

    return CorrosionResult(
        available=True,
        has_co2=has_co2,
        has_h2s=has_h2s,
        wetted_length_pct=wetted_pct,
        skipped_low_holdup_nodes=skipped_low_hl_nodes,
        max_co2_fugacity_bar=max_f_co2,
        max_h2s_pp_pa=max_p_h2s,
        min_ph=min(ph_vals) if ph_vals else None,
        max_cr_uninhibited_mm_yr=max_cr_uninh,
        max_cr_inhibited_mm_yr=max_cr_inh,
        inhibitor_availability_pct=inh_avail * 100.0,
        max_cr_effective_mm_yr=max_cr_eff,
        cumulative_loss_mm=cum_loss_mm,
        design_corrosion_allowance_mm=ca_mm,
        exceeds_corrosion_allowance=exceeds_ca,
        sour_service_required=sour_req,
        nodes=out_pts,
        warnings=warnings,
        notes=notes,
    )


def compute_corrosion_envelope(
    project: ProjectConfig,
    cases_envelope,
    base_sim_result: SimulationResult | None = None,
) -> tuple[str, CorrosionResult]:
    """Evaluate corrosion across all solved operating cases and return governing (highest CR) result."""
    from core.cases import build_project_for_case

    if cases_envelope is None or not getattr(cases_envelope, "rows", None):
        return "Base Case", compute_corrosion_profile(project, base_sim_result)

    spec_by_name = {c.name: c for c in project.operating_cases}
    gov_name = "Base Case"
    gov_res: CorrosionResult | None = None
    for crow in cases_envelope.rows:
        if not crow.success or crow.result is None:
            continue
        cs = spec_by_name.get(crow.name)
        c_proj = build_project_for_case(project, cs) if cs is not None else project.model_copy(deep=True)
        res = compute_corrosion_profile(c_proj, crow.result)
        if gov_res is None or res.max_cr_inhibited_mm_yr > gov_res.max_cr_inhibited_mm_yr:
            gov_res = res
            gov_name = crow.name

    return gov_name, (gov_res if gov_res is not None else compute_corrosion_profile(project, base_sim_result))
