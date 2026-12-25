"""Transient shut-in cooldown thermal-capacitance solver (per section, settle-out P, per-layer rho/cp).

All calculations run outside NeqSim (`computed_outside_neqsim = True`) except evaluation of
fluid Cp (NeqSim `getCp`) and hydrate formation temperature at the shut-in settle-out
pressure (`hydrateFormationTemperature()` in CPA).

Lumped analytical energy balance per pipe section:
    C_eff * dT/dt = -UA_eff * (T - T_amb)
    T(t) = T_amb + (T_0 - T_amb) * exp(-t / tau),  tau = C_eff / UA_eff
"""

from __future__ import annotations

import math

import jpype
from pydantic import BaseModel, Field

from core.fluids import convert_fluid_to_mol_basis, get_jneqsim, run_tp_flash
from core.hydrates import HydrateAnalysisResult, _build_hydrate_cpa_fluid, _has_water_and_formers
from core.logging_config import get_logger
from core.results import PipeSectionConfig, ProjectConfig, SimulationResult
from core.standards import get_material_grades
from core.thermal import compute_multilayer_u

logger = get_logger(__name__)

# Sensible thermophysical defaults by insulation/coating keyword (kg/m3, J/(kg*K))
LAYER_THERMAL_DEFAULTS: list[tuple[tuple[str, ...], float, float]] = [
    (("pu", "polyurethane", "foam", "aerogel"), 60.0, 1400.0),
    (("concrete", "weight"), 2400.0, 880.0),
    (("fbe", "epoxy"), 1400.0, 1200.0),
    (("3lpe", "3lpp", "pp", "polypropylene", "hdpe", "pe"), 910.0, 1900.0),
    (("soil", "sand", "clay", "backfill"), 1600.0, 1200.0),
]


def resolve_layer_rho_cp(name: str, rho: float | None = None, cp: float | None = None) -> tuple[float, float]:
    """Return (density_kg_m3, cp_j_kgk), inferring from layer name when legacy defaults apply."""
    if rho is not None and cp is not None and (rho != 900.0 or cp != 1800.0):
        return float(rho), float(cp)
    low = name.strip().lower()
    for keys, d_rho, d_cp in LAYER_THERMAL_DEFAULTS:
        if any(k in low for k in keys):
            return d_rho, d_cp
    return float(rho or 900.0), float(cp or 1800.0)


class CooldownResult(BaseModel):
    """Shut-in pipeline cooldown curve and no-touch / time-to-hydrate summary for one section."""

    available: bool = True
    unavailable_reason: str | None = None
    section_index: int = 0
    section_name: str = ""
    t_start_k: float
    t_ambient_k: float
    settle_out_pressure_pa: float = 5_000_000.0
    t_hydrate_k: float | None = None
    t_hydrate_source: str = "CPA settle-out"
    hydrates_possible: bool = True
    hydrate_margin_k: float = 3.0
    u_inside_w_m2k: float
    thermal_capacitance_j_mk: float
    tau_hours: float
    time_to_margin_hours: float | None = None
    time_to_hydrate_hours: float | None = None
    times_hours: list[float] = Field(default_factory=list)
    temperatures_k: list[float] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


class PipelineCooldownSummary(BaseModel):
    """Multi-section cooldown table identifying coldest and shortest no-touch-time sections."""

    available: bool = True
    unavailable_reason: str | None = None
    settle_out_pressure_pa: float = 5_000_000.0
    t_hyd_at_settle_k: float | None = None
    t_hydrate_source: str = "CPA settle-out"
    coldest_section_name: str = ""
    shortest_no_touch_section_name: str = ""
    shortest_no_touch_hours: float | None = None
    sections: list[CooldownResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def _eval_hydrate_t_with_source(
    project: ProjectConfig,
    p_settle_pa: float,
    hydrate_analysis: HydrateAnalysisResult | None = None,
) -> tuple[float | None, str, str | None]:
    """Compute CPA T_hyd at settle-out P, returning (T_hyd_k, source_label, warning_or_none)."""
    if hydrate_analysis is not None and not hydrate_analysis.hydrates_possible:
        return None, "not applicable (no free water)", None
    if not any(c.amount > 0 for c in project.fluid.components):
        return None, "unavailable (empty fluid)", None
    fail_reason: str | None = None
    try:
        mol_fluid = convert_fluid_to_mol_basis(project.fluid, project.conditions.inlet_temperature_k, p_settle_pa)
        has_w, has_f = _has_water_and_formers(mol_fluid)
        if not (has_w and has_f):
            return None, "not applicable (missing water/formers)", None
        from core.results import ComponentSpec

        curve_cfg = mol_fluid.model_copy(deep=True)
        w_tot = sum(c.amount for c in curve_cfg.components if c.name.lower() == "water")
        if w_tot < 2.0:
            curve_cfg.components = [c for c in curve_cfg.components if c.name.lower() != "water"]
            curve_cfg.components.append(ComponentSpec(name="water", amount=10.0))

        jneqsim = get_jneqsim()
        f_cpa = _build_hydrate_cpa_fluid(curve_cfg, 280.0, p_settle_pa, include_salt=True, hydrate_check=True)
        jneqsim.thermodynamicoperations.ThermodynamicOperations(f_cpa).hydrateFormationTemperature()
        t_h = float(f_cpa.getTemperature("K"))
        if 150.0 <= t_h <= 360.0:
            return t_h, "CPA settle-out", None
        fail_reason = f"out-of-range CPA T_hyd={t_h:.2f} K"
        logger.warning("Cooldown %s at %.0f Pa", fail_reason, p_settle_pa)
    except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
        fail_reason = str(exc)
        logger.warning("Cooldown CPA hydrate temperature failed at %.0f Pa: %s", p_settle_pa, exc)
    if hydrate_analysis is not None and hydrate_analysis.available and hydrate_analysis.worst_t_hyd_k > 0:
        warn = (
            f"CPA settle-out T_hyd calculation failed ({fail_reason}); "
            f"fell back to hydrate analysis worst_t_hyd_k={hydrate_analysis.worst_t_hyd_k:.2f} K."
        )
        return hydrate_analysis.worst_t_hyd_k, "hydrate analysis", warn
    warn = f"CPA settle-out T_hyd calculation failed ({fail_reason}) and no hydrate analysis fallback is available."
    return None, "unavailable", warn


def _eval_hydrate_t_at_settle_pressure(
    project: ProjectConfig,
    p_settle_pa: float,
    hydrate_analysis: HydrateAnalysisResult | None = None,
) -> float | None:
    """Compute CPA T_hyd directly at shut-in settle-out pressure (not steady-state cold node P)."""
    t_hyd, _, _ = _eval_hydrate_t_with_source(project, p_settle_pa, hydrate_analysis)
    return t_hyd


def compute_shutdown_cooldown(
    project: ProjectConfig,
    sim_result: SimulationResult | None = None,
    hydrate_analysis: HydrateAnalysisResult | None = None,
    section_index: int | None = None,
    shutin_settle_pressure_pa: float | None = None,
    max_hours: float = 48.0,
    n_steps: int = 96,
    t_hyd_override_k: float | None = None,
    t_hyd_source_override: str | None = None,
    t_hyd_warning_override: str | None = None,
) -> CooldownResult:
    """Solve lumped radial shut-in cooldown ODE for one pipe section at shut-in settle-out P."""
    p_settle_pa = float(
        shutin_settle_pressure_pa
        if shutin_settle_pressure_pa is not None
        else (project.shutin_settle_pressure_pa or project.conditions.inlet_pressure_pa)
    )
    if project.conditions.pipe_model == "PipeGray" or (sim_result is not None and sim_result.pipe_model == "PipeGray"):
        return CooldownResult(
            available=False,
            unavailable_reason="PipeGray runs isothermally in NeqSim and cannot supply thermal profiles for shut-in cooldown; re-run with PipeBeggsAndBrills or TwoFluidPipe.",
            t_start_k=project.conditions.inlet_temperature_k,
            t_ambient_k=project.conditions.ambient_temperature_k,
            settle_out_pressure_pa=p_settle_pa,
            u_inside_w_m2k=project.conditions.u_value_w_m2k,
            thermal_capacitance_j_mk=0.0,
            tau_hours=0.0,
        )
    pipe_secs: list[tuple[int, PipeSectionConfig]] = [
        (i, s)
        for i, s in enumerate(project.sections)
        if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")
    ]
    if not pipe_secs:
        return CooldownResult(
            available=False,
            unavailable_reason="Add at least one pipe section to compute shut-in thermal cooldown.",
            t_start_k=project.conditions.inlet_temperature_k,
            t_ambient_k=project.conditions.ambient_temperature_k,
            settle_out_pressure_pa=p_settle_pa,
            u_inside_w_m2k=project.conditions.u_value_w_m2k,
            thermal_capacitance_j_mk=0.0,
            tau_hours=0.0,
        )

    chosen_idx, sec = pipe_secs[0]
    if section_index is not None:
        for i, s in pipe_secs:
            if i == section_index:
                chosen_idx, sec = i, s
                break
    elif sim_result is not None and sim_result.success and sim_result.nodes:
        cold_node = min(sim_result.nodes, key=lambda n: n.temperature_k)
        for i, s in pipe_secs:
            if i == cold_node.section_index:
                chosen_idx, sec = i, s
                break

    t_start_k = project.conditions.inlet_temperature_k
    rho_mix = 80.0
    if sim_result is not None and sim_result.success and sim_result.nodes:
        sec_nodes = [n for n in sim_result.nodes if n.section_index == chosen_idx]
        if sec_nodes:
            coldest = min(sec_nodes, key=lambda n: n.temperature_k)
            t_start_k = coldest.temperature_k
            rho_mix = max(1.0, sum(n.rho_mix_kg_m3 for n in sec_nodes) / len(sec_nodes))

    cp_fluid_j_kgk = 2100.0
    cd_warnings: list[str] = []
    if any(c.amount > 0 for c in project.fluid.components):
        try:
            nf, fl = run_tp_flash(project.fluid, t_start_k, p_settle_pa)
            if nf is not None and fl.success:
                cp_val = float(nf.getCp("J/kgK"))
                if math.isfinite(cp_val) and 200.0 <= cp_val <= 15_000.0:
                    cp_fluid_j_kgk = cp_val
                d_val = float(nf.getDensity("kg/m3"))
                if math.isfinite(d_val) and d_val > 0.5:
                    rho_mix = d_val
            else:
                msg = (
                    f"Cooldown section '{sec.name}': fluid TP flash failed "
                    f"({fl.error_message or 'no convergence'}); using fallback Cp={cp_fluid_j_kgk:.0f} J/(kg*K)."
                )
                logger.warning("%s", msg)
                cd_warnings.append(msg)
        except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            msg = (
                f"Cooldown section '{sec.name}': fluid Cp flash failed ({exc}); "
                f"using fallback Cp={cp_fluid_j_kgk:.0f} J/(kg*K)."
            )
            logger.warning("%s", msg)
            cd_warnings.append(msg)

    t_amb_k = (
        float(sec.ambient_temperature_override_k)
        if sec.ambient_temperature_override_k is not None
        else float(project.conditions.ambient_temperature_k)
    )

    mat = get_material_grades().get(project.design_basis.material_grade)
    rho_steel = mat.density_kg_m3 if mat else 7850.0
    cp_steel = mat.cp_j_kgk if mat else 490.0
    steel_k = mat.k_w_mk if mat else 45.0

    id_m = max(1e-4, sec.diameter_m)
    od_m = sec.od_m if sec.od_m is not None else (id_m + 2.0 * sec.wall_thickness_m)
    a_fluid = 0.25 * math.pi * (id_m**2)
    a_steel = 0.25 * math.pi * max(0.0, od_m**2 - id_m**2)
    c_fluid = a_fluid * rho_mix * cp_fluid_j_kgk
    c_steel = a_steel * rho_steel * cp_steel

    # Use per-layer density and cp from ThermalLayerSpec / library defaults
    c_insul = 0.0
    if project.insulation.use_multilayer_u:
        th = compute_multilayer_u(project.insulation, sec, steel_conductivity_w_mk=steel_k)
        u_in = th.u_for_neqsim_w_m2k
        r_cur = 0.5 * od_m
        for lyr in project.insulation.layers:
            if lyr.thickness_m > 0:
                r_next = r_cur + lyr.thickness_m
                a_lay = math.pi * (r_next**2 - r_cur**2)
                l_rho, l_cp = resolve_layer_rho_cp(lyr.name, lyr.density_kg_m3, lyr.cp_j_kgk)
                c_insul += a_lay * l_rho * l_cp * 0.5
                r_cur = r_next
    else:
        u_in = max(0.05, float(project.conditions.u_value_w_m2k))

    c_tot = max(100.0, c_fluid + c_steel + c_insul)
    ua_per_m = max(1e-4, math.pi * id_m * u_in)
    tau_sec = c_tot / ua_per_m
    tau_hr = tau_sec / 3600.0

    hyd_possible = True if hydrate_analysis is None else hydrate_analysis.hydrates_possible
    if t_hyd_override_k is not None or t_hyd_source_override is not None:
        t_hyd_k = t_hyd_override_k
        t_hyd_source = t_hyd_source_override or "override"
        t_hyd_warn = t_hyd_warning_override
    else:
        t_hyd_k, t_hyd_source, t_hyd_warn = _eval_hydrate_t_with_source(project, p_settle_pa, hydrate_analysis)
    if t_hyd_warn:
        cd_warnings.append(t_hyd_warn)
    margin_k = float(project.hydrate_design_margin_k)

    def _solve_time_to(target_k: float | None) -> float | None:
        if target_k is None or not hyd_possible:
            return None
        if t_start_k <= target_k:
            return 0.0
        if t_amb_k >= target_k:
            return None
        ratio = (target_k - t_amb_k) / max(1e-6, t_start_k - t_amb_k)
        if ratio <= 0.0:
            return None
        return -tau_hr * math.log(ratio)

    t_to_hyd = _solve_time_to(t_hyd_k)
    t_to_margin = _solve_time_to((t_hyd_k + margin_k) if t_hyd_k is not None else None)

    n_pts = max(12, int(n_steps))
    h_span = max(float(max_hours), (t_to_hyd * 1.25) if (t_to_hyd and t_to_hyd < 240.0) else float(max_hours))
    times_hr = [h_span * i / n_pts for i in range(n_pts + 1)]
    temps_k = [
        t_amb_k + (t_start_k - t_amb_k) * math.exp(-t_h / max(1e-9, tau_hr))
        for t_h in times_hr
    ]

    notes = [
        f"Lumped thermal capacitance C={c_tot:,.0f} J/(m*K) (fluid={c_fluid:,.0f}, steel={c_steel:,.0f}, coating/insul={c_insul:,.0f}) and UA={ua_per_m:.2f} W/(m*K) -> tau={tau_hr:.2f} h.",
        f"Hydrate target evaluated at shut-in settle-out pressure P_settle = {p_settle_pa / 1e5:.2f} bar.",
        "Assumes stagnant fluid without natural convection stratification (computed outside NeqSim).",
    ]
    if not hyd_possible:
        notes.append("Hydrates not possible (no free water); cooldown tracks purely thermal decay.")
    elif t_hyd_k is not None and t_amb_k >= t_hyd_k:
        notes.append("Ambient temperature is at or above T_hyd(P_settle); pipe remains hydrate-free.")

    return CooldownResult(
        available=True,
        section_index=chosen_idx,
        section_name=sec.name,
        t_start_k=t_start_k,
        t_ambient_k=t_amb_k,
        settle_out_pressure_pa=p_settle_pa,
        t_hydrate_k=t_hyd_k,
        t_hydrate_source=t_hyd_source,
        hydrates_possible=hyd_possible,
        hydrate_margin_k=margin_k,
        u_inside_w_m2k=u_in,
        thermal_capacitance_j_mk=c_tot,
        tau_hours=tau_hr,
        time_to_margin_hours=t_to_margin,
        time_to_hydrate_hours=t_to_hyd,
        times_hours=times_hr,
        temperatures_k=temps_k,
        notes=notes,
        warnings=cd_warnings,
    )


def compute_all_sections_cooldown(
    project: ProjectConfig,
    sim_result: SimulationResult | None = None,
    hydrate_analysis: HydrateAnalysisResult | None = None,
    shutin_settle_pressure_pa: float | None = None,
    max_hours: float = 48.0,
) -> PipelineCooldownSummary:
    """Evaluate shut-in cooldown for EVERY pipe section and flag coldest & shortest no-touch section."""
    p_settle_pa = float(
        shutin_settle_pressure_pa
        if shutin_settle_pressure_pa is not None
        else (project.shutin_settle_pressure_pa or project.conditions.inlet_pressure_pa)
    )
    if project.conditions.pipe_model == "PipeGray" or (sim_result is not None and sim_result.pipe_model == "PipeGray"):
        return PipelineCooldownSummary(
            available=False,
            unavailable_reason="PipeGray runs isothermally in NeqSim and cannot supply thermal profiles for shut-in cooldown; re-run with PipeBeggsAndBrills or TwoFluidPipe.",
            settle_out_pressure_pa=p_settle_pa,
        )
    pipe_secs = [
        (i, s)
        for i, s in enumerate(project.sections)
        if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")
    ]
    if not pipe_secs:
        return PipelineCooldownSummary(
            available=False,
            unavailable_reason="Add at least one pipe section to compute shut-in thermal cooldown.",
            settle_out_pressure_pa=p_settle_pa,
        )

    t_hyd_settle, t_hyd_source, t_hyd_warn = _eval_hydrate_t_with_source(project, p_settle_pa, hydrate_analysis)
    sec_results: list[CooldownResult] = []
    for idx, _ in pipe_secs:
        sec_results.append(
            compute_shutdown_cooldown(
                project,
                sim_result=sim_result,
                hydrate_analysis=hydrate_analysis,
                section_index=idx,
                shutin_settle_pressure_pa=p_settle_pa,
                max_hours=max_hours,
                t_hyd_override_k=t_hyd_settle,
                t_hyd_source_override=t_hyd_source,
                t_hyd_warning_override=t_hyd_warn,
            )
        )

    coldest = min(sec_results, key=lambda r: r.t_start_k)
    finite_nt = [r for r in sec_results if r.time_to_margin_hours is not None]
    shortest = min(finite_nt, key=lambda r: r.time_to_margin_hours or 1e9) if finite_nt else coldest
    agg_warnings: list[str] = []
    for sr in sec_results:
        for w in sr.warnings:
            if w not in agg_warnings:
                agg_warnings.append(w)

    return PipelineCooldownSummary(
        available=True,
        settle_out_pressure_pa=p_settle_pa,
        t_hyd_at_settle_k=t_hyd_settle,
        t_hydrate_source=t_hyd_source,
        coldest_section_name=coldest.section_name,
        shortest_no_touch_section_name=shortest.section_name,
        shortest_no_touch_hours=shortest.time_to_margin_hours,
        sections=sec_results,
        warnings=agg_warnings,
    )
