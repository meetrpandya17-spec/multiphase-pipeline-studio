"""Mineral scale & asphaltene stability screening using NeqSim 3.30.0 flowassurance classes.

- Mineral Scale (`ScalePredictionCalculator`): computes CaCO3, BaSO4, CaSO4, SrSO4,
  and FeCO3 saturation indices (SI = log10(IAP/Ksp); SI > 0 indicates scaling risk)
  along solved pipeline (P, T) nodes. NaN entries (e.g. Fe2+ = 0) are surfaced as None.
- Asphaltene Screening (`DeBoerAsphalteneScreening` + SARA Colloidal Instability Index):
  evaluates de Boer risk index from reservoir/saturation pressure & in-situ oil density,
  plus Yen et al. (2001) CII = (Saturates + Asphaltenes) / (Resins + Aromatics) and R/A ratio.
- Wax note: explicit disclosure that WAT requires lab wax-fraction characterization.
"""

from __future__ import annotations

import math

import jpype
from pydantic import BaseModel, Field

from core.fluids import get_jneqsim
from core.logging_config import get_logger
from core.results import SimulationResult
from core.units import PA_PER_BAR

logger = get_logger(__name__)


def _finite_or_none(val: float) -> float | None:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


class ScaleNodePoint(BaseModel):
    """Mineral scale saturation indices (SI = log10(IAP/Ksp)) at one pipeline node."""

    distance_m: float
    temperature_c: float
    pressure_bar: float
    caco3_si: float | None = None
    baso4_si: float | None = None
    caso4_si: float | None = None
    srso4_si: float | None = None
    feco3_si: float | None = None
    any_risk: bool = False


class ScaleScreeningResult(BaseModel):
    """Produced-water mineral scale tendency across the pipeline (NeqSim native)."""

    available: bool = True
    unavailable_reason: str | None = None
    max_caco3_si: float | None = None
    max_baso4_si: float | None = None
    max_caso4_si: float | None = None
    max_srso4_si: float | None = None
    max_feco3_si: float | None = None
    scaling_risk_detected: bool = False
    nodes: list[ScaleNodePoint] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class AsphalteneScreeningResult(BaseModel):
    """de Boer pressure-density screening + SARA Colloidal Instability Index (CII)."""

    available: bool = True
    de_boer_risk: str = "Unknown"
    de_boer_risk_index: float = 0.0
    undersaturation_bar: float = 0.0
    cii: float | None = None
    resin_to_asphaltene: float | None = None
    sara_assessment: str = "Not supplied"
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def compute_scale_profile(
    sim_result: SimulationResult | None,
    calcium_mg_l: float = 200.0,
    bicarbonate_mg_l: float = 300.0,
    barium_mg_l: float = 10.0,
    sulfate_mg_l: float = 50.0,
    strontium_mg_l: float = 0.0,
    iron_mg_l: float = 0.0,
    ph: float = 6.5,
    co2_partial_pressure_bar: float = 1.0,
    max_nodes: int = 12,
) -> ScaleScreeningResult:
    """Evaluate mineral scale saturation indices via NeqSim ScalePredictionCalculator."""
    if sim_result is None or not sim_result.success or not sim_result.nodes:
        return ScaleScreeningResult(
            available=False,
            unavailable_reason="Run a pipeline simulation first to evaluate scale along P(x), T(x).",
        )

    all_nodes = sim_result.nodes
    step = max(1, len(all_nodes) // max(2, int(max_nodes)))
    sampled = all_nodes[::step]
    if sampled[-1].distance_m != all_nodes[-1].distance_m:
        sampled.append(all_nodes[-1])

    jneqsim = get_jneqsim()
    pts: list[ScaleNodePoint] = []
    warnings: list[str] = []

    try:
        for nd in sampled:
            sc = jneqsim.pvtsimulation.flowassurance.ScalePredictionCalculator()
            t_c = nd.temperature_k - 273.15
            p_bar = nd.pressure_pa / PA_PER_BAR
            sc.setTemperatureCelsius(float(t_c))
            sc.setPressureBara(float(max(1.0, p_bar)))
            sc.setCO2PartialPressure(float(max(1e-4, co2_partial_pressure_bar)))
            sc.setCalciumConcentration(float(max(0.0, calcium_mg_l)))
            sc.setBicarbonateConcentration(float(max(0.0, bicarbonate_mg_l)))
            sc.setBariumConcentration(float(max(0.0, barium_mg_l)))
            if hasattr(sc, "setSulfateConcentration"):
                sc.setSulfateConcentration(float(max(0.0, sulfate_mg_l)))
            if hasattr(sc, "setStrontiumConcentration"):
                sc.setStrontiumConcentration(float(max(0.0, strontium_mg_l)))
            if iron_mg_l > 0.0:
                sc.setIronConcentration(float(iron_mg_l))
            sc.setPH(float(max(1.0, min(14.0, ph))))
            sc.calculate()

            caco3 = _finite_or_none(sc.getCaCO3SaturationIndex())
            baso4 = _finite_or_none(sc.getBaSO4SaturationIndex())
            caso4 = _finite_or_none(sc.getCaSO4SaturationIndex())
            srso4 = _finite_or_none(sc.getSrSO4SaturationIndex())
            feco3 = _finite_or_none(sc.getFeCO3SaturationIndex()) if iron_mg_l > 0.0 else None
            any_risk = any(v is not None and v > 0.0 for v in (caco3, baso4, caso4, srso4, feco3))
            pts.append(
                ScaleNodePoint(
                    distance_m=nd.distance_m,
                    temperature_c=t_c,
                    pressure_bar=p_bar,
                    caco3_si=caco3,
                    baso4_si=baso4,
                    caso4_si=caso4,
                    srso4_si=srso4,
                    feco3_si=feco3,
                    any_risk=any_risk,
                )
            )
    except (jpype.JException, RuntimeError, ValueError, TypeError) as exc:
        logger.warning("ScalePredictionCalculator failed: %s", exc)
        return ScaleScreeningResult(available=False, unavailable_reason=f"NeqSim scale solver error: {exc}")

    def _max_of(attr: str) -> float | None:
        vals = [getattr(p, attr) for p in pts if getattr(p, attr) is not None]
        return max(vals) if vals else None

    m_ca = _max_of("caco3_si")
    m_ba = _max_of("baso4_si")
    m_cs = _max_of("caso4_si")
    m_sr = _max_of("srso4_si")
    m_fe = _max_of("feco3_si")
    risk = any(p.any_risk for p in pts)
    if m_ba is not None and m_ba > 0.0:
        warnings.append(f"BaSO4 (barite) supersaturated: max SI = {m_ba:.2f} (> 0). Barite is acid-insoluble.")
    if m_ca is not None and m_ca > 0.0:
        warnings.append(f"CaCO3 (calcite) supersaturated: max SI = {m_ca:.2f} (> 0).")
    if m_cs is not None and m_cs > 0.0:
        warnings.append(f"CaSO4 (anhydrite/gypsum) supersaturated: max SI = {m_cs:.2f} (> 0).")
    if m_fe is not None and m_fe > 0.0:
        warnings.append(f"FeCO3 (siderite) supersaturated: max SI = {m_fe:.2f} (> 0).")

    return ScaleScreeningResult(
        available=True,
        max_caco3_si=m_ca,
        max_baso4_si=m_ba,
        max_caso4_si=m_cs,
        max_srso4_si=m_sr,
        max_feco3_si=m_fe,
        scaling_risk_detected=risk,
        nodes=pts,
        warnings=warnings,
        notes=[
            "Evaluated using NeqSim 3.30.0 ScalePredictionCalculator (SI = log10(IAP/Ksp)).",
            "SI > 0 indicates thermodynamic precipitation tendency; SI <= 0 indicates undersaturated water.",
        ],
    )


def compute_asphaltene_screening(
    reservoir_pressure_bar: float,
    saturation_pressure_bar: float,
    in_situ_density_kg_m3: float,
    asphaltene_wt_pct: float = 1.0,
    saturates_wt_pct: float | None = None,
    aromatics_wt_pct: float | None = None,
    resins_wt_pct: float | None = None,
) -> AsphalteneScreeningResult:
    """Evaluate de Boer asphaltene screening (NeqSim) and optional SARA Colloidal Instability Index."""
    jneqsim = get_jneqsim()
    warnings: list[str] = []
    notes = [
        "de Boer screening runs via NeqSim 3.30.0 DeBoerAsphalteneScreening (light undersaturated oils show highest risk).",
        "SARA Colloidal Instability Index (Yen et al. 2001): CII = (S + A) / (R + Ar); CII >= 0.9 flags unstable crude.",
    ]
    try:
        db = jneqsim.pvtsimulation.flowassurance.DeBoerAsphalteneScreening()
        db.setReservoirPressure(float(max(1.0, reservoir_pressure_bar)))
        db.setSaturationPressure(float(max(0.5, saturation_pressure_bar)))
        db.setInSituDensity(float(max(200.0, in_situ_density_kg_m3)))
        db.setAsphalteneContent(float(max(0.0, asphaltene_wt_pct)))
        risk_lbl = str(db.evaluateRisk())
        risk_idx = float(db.calculateRiskIndex())
    except (jpype.JException, RuntimeError, ValueError, TypeError) as exc:
        logger.warning("DeBoerAsphalteneScreening failed: %s", exc)
        return AsphalteneScreeningResult(available=False, warnings=[f"de Boer screening failed: {exc}"])

    undersat = float(reservoir_pressure_bar) - float(saturation_pressure_bar)
    if "SEVERE" in risk_lbl.upper() or "HIGH" in risk_lbl.upper():
        warnings.append(f"de Boer plot indicates {risk_lbl} asphaltene deposition tendency (ΔP_sub = {undersat:.1f} bar).")

    cii: float | None = None
    r_a: float | None = None
    sara_msg = "Not supplied"
    if (
        saturates_wt_pct is not None
        and aromatics_wt_pct is not None
        and resins_wt_pct is not None
    ):
        denom = float(aromatics_wt_pct) + float(resins_wt_pct)
        if denom > 1e-6:
            cii = (float(saturates_wt_pct) + float(asphaltene_wt_pct)) / denom
            r_a = (float(resins_wt_pct) / float(asphaltene_wt_pct)) if asphaltene_wt_pct > 1e-6 else None
            if cii >= 0.9:
                sara_msg = f"Unstable (CII={cii:.2f} >= 0.9)"
                warnings.append(f"SARA CII = {cii:.2f} (>= 0.9): crude oil likely unstable against asphaltene precipitation.")
            elif cii >= 0.7:
                sara_msg = f"Marginal / transition (CII={cii:.2f})"
            else:
                sara_msg = f"Stable (CII={cii:.2f} < 0.7)"

    return AsphalteneScreeningResult(
        available=True,
        de_boer_risk=risk_lbl,
        de_boer_risk_index=risk_idx,
        undersaturation_bar=undersat,
        cii=cii,
        resin_to_asphaltene=r_a,
        sara_assessment=sara_msg,
        warnings=warnings,
        notes=notes,
    )


class WaxMarginResult(BaseModel):
    """Comparison of solved node temperatures against user-entered lab WAT / pour point."""

    available: bool = True
    coldest_node_t_k: float = 0.0
    coldest_distance_m: float = 0.0
    lab_wat_k: float | None = None
    lab_pour_point_k: float | None = None
    min_wat_margin_k: float | None = None
    min_pour_point_margin_k: float | None = None
    wax_risk: bool = False
    gel_risk: bool = False
    warnings: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def compute_wax_pour_point_margins(
    sim_result: SimulationResult | None,
    lab_wat_k: float | None = None,
    lab_pour_point_k: float | None = None,
) -> WaxMarginResult:
    """Screen solved fluid temperatures against lab-measured WAT and pour point (no guessing).

    Formula (computed outside NeqSim):
        margin_WAT = T_fluid_min - T_WAT_lab   [K]
        margin_PP  = T_fluid_min - T_PP_lab    [K]
    Negative margin indicates fluid cools below the lab-measured threshold.
    """
    if sim_result is None or not sim_result.success or not sim_result.nodes:
        return WaxMarginResult(available=False, warnings=["Run a pipeline simulation first to evaluate temperature margins."])
    if lab_wat_k is None and lab_pour_point_k is None:
        return WaxMarginResult(available=False, warnings=["Enter a lab-measured WAT and/or pour point to evaluate margins."])

    coldest = min(sim_result.nodes, key=lambda n: n.temperature_k)
    t_min_k = float(coldest.temperature_k)
    warnings: list[str] = []
    wat_margin: float | None = None
    pp_margin: float | None = None
    wax_risk = False
    gel_risk = False

    if lab_wat_k is not None:
        wat_margin = t_min_k - float(lab_wat_k)
        if wat_margin < 0.0:
            wax_risk = True
            warnings.append(
                f"Coldest fluid T ({t_min_k - 273.15:.2f} °C at {coldest.distance_m:.0f} m) is "
                f"{abs(wat_margin):.2f} K below lab WAT ({lab_wat_k - 273.15:.2f} °C) — wax deposition risk."
            )
    if lab_pour_point_k is not None:
        pp_margin = t_min_k - float(lab_pour_point_k)
        if pp_margin < 0.0:
            gel_risk = True
            warnings.append(
                f"Coldest fluid T ({t_min_k - 273.15:.2f} °C at {coldest.distance_m:.0f} m) is "
                f"{abs(pp_margin):.2f} K below lab pour point ({lab_pour_point_k - 273.15:.2f} °C) — gelling/restart risk."
            )

    return WaxMarginResult(
        available=True,
        coldest_node_t_k=t_min_k,
        coldest_distance_m=float(coldest.distance_m),
        lab_wat_k=lab_wat_k,
        lab_pour_point_k=lab_pour_point_k,
        min_wat_margin_k=wat_margin,
        min_pour_point_margin_k=pp_margin,
        wax_risk=wax_risk,
        gel_risk=gel_risk,
        warnings=warnings,
    )
