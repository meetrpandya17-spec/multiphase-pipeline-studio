"""Consolidated Engineering Design Check Summary across hydraulics, flow assurance & mechanical integrity."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from core.cases import OperatingCasesEnvelope, build_project_for_case, run_operating_cases
from core.cooldown import PipelineCooldownSummary, compute_all_sections_cooldown
from core.corrosion import CorrosionResult, compute_corrosion_envelope, compute_corrosion_profile
from core.fluids import convert_fluid_to_mol_basis
from core.hydrates import HydrateAnalysisResult, HydrateEnvelopeResult, compute_hydrate_analysis, compute_hydrate_envelope
from core.inventory import compute_liquid_inventory
from core.mechanical import MechanicalDesignResult, calculate_mechanical_design
from core.results import ProjectConfig, SimulationResult
from core.slugging import SluggingAndVelocityResult, compute_slugging_and_velocity
from core.units import UnitPreferences, pressure_from_si, temp_delta_from_si, temperature_from_si


class DesignCheckRow(BaseModel):
    """Single engineering acceptance criterion with value, limit, margin, status & governing case."""

    criterion_id: str
    criterion: str
    category: Literal["Hydraulics", "Flow Assurance", "Mechanical", "Integrity"]
    value_display: str
    limit_display: str
    margin_display: str
    status: Literal["PASS", "WARN", "FAIL", "INFO"]
    governing_case: str = "Base Case"
    target_nav: str = "res_summary"
    target_page_label: str = "Summary"
    explanation: str = ""


class DesignCheckSummary(BaseModel):
    """Consolidated single-screen Design Check Summary across all pipeline disciplines."""

    project_name: str
    evaluated_cases: list[str] = Field(default_factory=list)
    overall_status: Literal["PASS", "WARN", "FAIL"] = "PASS"
    n_pass: int = 0
    n_warn: int = 0
    n_fail: int = 0
    n_info: int = 0
    rows: list[DesignCheckRow] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def evaluate_design_check_summary(
    project: ProjectConfig,
    sim_result: SimulationResult,
    units: UnitPreferences | None = None,
    *,
    cases_env: OperatingCasesEnvelope | None = None,
    hydrate_env: HydrateEnvelopeResult | None = None,
    hydrate_res: HydrateAnalysisResult | None = None,
    corr_res: CorrosionResult | None = None,
    cooldown_res: PipelineCooldownSummary | None = None,
    slug_res: SluggingAndVelocityResult | None = None,
    mech_res: MechanicalDesignResult | None = None,
    run_all_operating_cases: bool = False,
) -> DesignCheckSummary:
    """Evaluate all hydraulic, flow assurance & mechanical design checks for worst governing case."""
    u = units or UnitPreferences()
    p_u = u.pressure
    t_u = u.temperature
    t_disp = f"deg{t_u}" if t_u in ("C", "F") else t_u
    dt_scale = temp_delta_from_si(1.0, t_u)
    dt_u = "degF" if t_u == "F" else "K"

    db = project.design_basis
    vc = db.velocity_criteria

    if run_all_operating_cases and cases_env is None and project.operating_cases:
        cases_env = run_operating_cases(project)

    # Collect available hydraulic runs: Base Case + any successful Operating Cases
    case_runs: list[tuple[str, ProjectConfig, SimulationResult]] = [("Base Case", project, sim_result)]
    if cases_env is not None:
        for row in cases_env.rows:
            if row.success and row.result is not None and row.result.success:
                try:
                    c_proj = build_project_for_case(
                        project,
                        next(c for c in project.operating_cases if c.name == row.name),
                    )
                except StopIteration:
                    c_proj = project
                case_runs.append((row.name, c_proj, row.result))

    evaluated_cases = [name for name, _, _ in case_runs]

    # --- Hydraulics & Inventory across cases ---
    worst_dp_case, _, worst_dp_res = max(case_runs, key=lambda item: item[2].total_dp_pa)
    worst_pout_case, _, worst_pout_res = min(case_runs, key=lambda item: item[2].outlet_pressure_pa)
    worst_tout_case, _, worst_tout_res = min(case_runs, key=lambda item: item[2].outlet_temperature_k)

    # Compute per-case slugging & inventory (fast pure Python on solved profiles)
    case_slugs: list[tuple[str, SluggingAndVelocityResult]] = []
    case_invs: list[tuple[str, float, float, float]] = []
    for c_name, c_proj, c_res in case_runs:
        sl = slug_res if (c_name == "Base Case" and slug_res is not None) else compute_slugging_and_velocity(c_proj, c_res)
        case_slugs.append((c_name, sl))
        inv = compute_liquid_inventory(c_res)
        req_sc = max(inv.total_liquid_volume_m3, inv.pigging_sweep_max_m3)
        case_invs.append((c_name, inv.total_liquid_volume_m3, c_res.max_holdup, req_sc))

    # --- Mechanical ---
    mech = mech_res or calculate_mechanical_design(project, sim_result, compute_line_pack=True)

    # --- Hydrate & Inhibitor ---
    h_env = hydrate_env
    if cases_env is not None and h_env is None and cases_env.rows:
        h_env = compute_hydrate_envelope(project, cases_env, base_sim_result=sim_result)

    if h_env is not None and h_env.governing_analysis is not None:
        hyd = h_env.governing_analysis
        hyd_case = h_env.governing_case_name
        inh_case = h_env.governing_case_name
    else:
        hyd = hydrate_res or compute_hydrate_analysis(project, sim_result)
        hyd_case = "Base Case"
        inh_case = "Base Case"

    # --- Corrosion ---
    if cases_env is not None and cases_env.rows and corr_res is None:
        corr_case, corr = compute_corrosion_envelope(project, cases_env, base_sim_result=sim_result)
    else:
        corr = corr_res or compute_corrosion_profile(project, sim_result)
        corr_case = "Base Case"

    # --- Cooldown ---
    cd = cooldown_res or compute_all_sections_cooldown(
        project,
        sim_result,
        hydrate_analysis=hyd,
        shutin_settle_pressure_pa=project.shutin_settle_pressure_pa,
    )

    rows: list[DesignCheckRow] = []

    # DC-01: Total Pressure Drop
    dp_val = worst_dp_res.total_dp_pa
    dp_lim = db.max_allowed_dp_pa
    dp_margin = dp_lim - dp_val
    dp_st: Literal["PASS", "WARN", "FAIL"] = (
        "FAIL" if dp_val > dp_lim else ("WARN" if dp_val > 0.90 * dp_lim else "PASS")
    )
    rows.append(
        DesignCheckRow(
            criterion_id="DC-01",
            criterion="Total Pressure Drop",
            category="Hydraulics",
            value_display=f"{pressure_from_si(dp_val, p_u):.2f} {p_u}",
            limit_display=f"<= {pressure_from_si(dp_lim, p_u):.2f} {p_u}",
            margin_display=f"{pressure_from_si(dp_margin, p_u):+.2f} {p_u}",
            status=dp_st,
            governing_case=worst_dp_case,
            target_nav="res_profiles",
            target_page_label="Results -> Profiles",
            explanation="Total frictional + gravity + acceleration + fitting drop across all sections.",
        )
    )

    # DC-02: Minimum Outlet Pressure
    pout_val = worst_pout_res.outlet_pressure_pa
    pout_lim = db.min_outlet_pressure_pa
    pout_margin = pout_val - pout_lim
    pout_st: Literal["PASS", "WARN", "FAIL"] = (
        "FAIL" if pout_val < pout_lim else ("WARN" if pout_margin < 0.05 * pout_lim else "PASS")
    )
    rows.append(
        DesignCheckRow(
            criterion_id="DC-02",
            criterion="Minimum Arrival Pressure",
            category="Hydraulics",
            value_display=f"{pressure_from_si(pout_val, p_u):.2f} {p_u}",
            limit_display=f">= {pressure_from_si(pout_lim, p_u):.2f} {p_u}",
            margin_display=f"{pressure_from_si(pout_margin, p_u):+.2f} {p_u}",
            status=pout_st,
            governing_case=worst_pout_case,
            target_nav="res_profiles",
            target_page_label="Results -> Profiles",
            explanation="Pipeline outlet pressure must satisfy downstream receiving spec.",
        )
    )

    # DC-03 & DC-04 & DC-05: Service Velocities & Erosional Ratio
    best_vmax = -1.0
    best_vmax_case = "Base Case"
    best_vmax_lim = vc.multiphase_max_m_s
    best_rhov2 = 0.0
    best_vmin = 1e9
    best_vmin_case = "Base Case"
    best_vmin_lim = vc.multiphase_min_m_s
    best_er: float | None = None
    best_er_case = "Base Case"

    for c_name, sl in case_slugs:
        if sl.service_mode == "Gas":
            lim_hi, lim_lo = vc.gas_max_m_s, vc.gas_min_m_s
        elif sl.service_mode == "Liquid":
            lim_hi, lim_lo = vc.liquid_max_m_s, vc.liquid_min_m_s
        else:
            lim_hi, lim_lo = vc.multiphase_max_m_s, vc.multiphase_min_m_s

        c_vmax = max((r.v_mix_max_m_s for r in sl.velocity_rows), default=0.0)
        c_vmin = min((r.v_mix_min_m_s for r in sl.velocity_rows), default=0.0)
        if c_vmax - lim_hi > best_vmax - best_vmax_lim or best_vmax < 0.0:
            best_vmax, best_vmax_case, best_vmax_lim, best_rhov2 = c_vmax, c_name, lim_hi, sl.max_rho_v2_pa
        if c_vmin < best_vmin:
            best_vmin, best_vmin_case, best_vmin_lim = c_vmin, c_name, lim_lo
        if sl.max_erosional_ratio is not None and (best_er is None or sl.max_erosional_ratio > best_er):
            best_er, best_er_case = sl.max_erosional_ratio, c_name

    vmax_st: Literal["PASS", "WARN", "FAIL"] = (
        "FAIL"
        if (best_vmax > best_vmax_lim or best_rhov2 > vc.max_rho_v2_pa)
        else ("WARN" if (best_vmax > 0.90 * best_vmax_lim or best_rhov2 > 0.85 * vc.max_rho_v2_pa) else "PASS")
    )
    rows.append(
        DesignCheckRow(
            criterion_id="DC-03",
            criterion="Maximum Service Velocity & rho*v^2",
            category="Hydraulics",
            value_display=f"{best_vmax:.2f} m/s ({best_rhov2 / 1000:.1f} kPa)",
            limit_display=f"<= {best_vmax_lim:.1f} m/s ({vc.max_rho_v2_pa / 1000:.0f} kPa)",
            margin_display=f"{best_vmax_lim - best_vmax:+.2f} m/s",
            status=vmax_st,
            governing_case=best_vmax_case,
            target_nav="fa_slugging",
            target_page_label="Flow assurance -> Slugging & velocity",
            explanation="Screened against editable service velocity table & momentum FIV limit.",
        )
    )

    vmin_margin = best_vmin - best_vmin_lim
    vmin_st: Literal["PASS", "WARN", "FAIL"] = (
        "FAIL" if (best_vmin_lim > 0.0 and best_vmin < best_vmin_lim) else (
            "WARN" if (best_vmin_lim > 0.0 and best_vmin < 1.1 * best_vmin_lim) else "PASS"
        )
    )
    rows.append(
        DesignCheckRow(
            criterion_id="DC-04",
            criterion="Minimum Sweeping Velocity",
            category="Hydraulics",
            value_display=f"{best_vmin:.2f} m/s",
            limit_display=f">= {best_vmin_lim:.2f} m/s",
            margin_display=f"{vmin_margin:+.2f} m/s",
            status=vmin_st,
            governing_case=best_vmin_case,
            target_nav="fa_slugging",
            target_page_label="Flow assurance -> Slugging & velocity",
            explanation="Turndown liquid/solids sweeping capability across pipe sections.",
        )
    )

    er_val = best_er or 0.0
    er_lim = vc.max_erosional_ratio
    er_st: Literal["PASS", "WARN", "FAIL"] = (
        "FAIL" if er_val > er_lim else ("WARN" if er_val > 0.85 * er_lim else "PASS")
    )
    rows.append(
        DesignCheckRow(
            criterion_id="DC-05",
            criterion="API RP 14E Erosional Ratio (v/v_e)",
            category="Hydraulics",
            value_display=f"{er_val:.3f}" if best_er is not None else "N/A",
            limit_display=f"<= {er_lim:.2f}",
            margin_display=f"{er_lim - er_val:+.3f}" if best_er is not None else "-",
            status=er_st,
            governing_case=best_er_case,
            target_nav="fa_slugging",
            target_page_label="Flow assurance -> Slugging & velocity",
            explanation="Evaluates v_mix / (1.22 * C / sqrt(rho_m)) against Design Basis ratio limit.",
        )
    )

    # DC-06: Liquid Holdup / Inventory vs Slug Catcher
    inv_case, inv_vol, inv_hl, inv_req_sc = max(case_invs, key=lambda x: x[3])
    sc_lim = db.slug_catcher_capacity_m3
    sc_margin = sc_lim - inv_req_sc
    sc_st: Literal["PASS", "WARN", "FAIL"] = (
        "FAIL" if inv_req_sc > sc_lim else ("WARN" if inv_req_sc > 0.85 * sc_lim else "PASS")
    )
    rows.append(
        DesignCheckRow(
            criterion_id="DC-06",
            criterion="Liquid Inventory + Pigging vs Slug Catcher",
            category="Flow Assurance",
            value_display=f"{inv_req_sc:.2f} m3 (HL_max={inv_hl:.3f})",
            limit_display=f"<= {sc_lim:.1f} m3",
            margin_display=f"{sc_margin:+.2f} m3",
            status=sc_st,
            governing_case=inv_case,
            target_nav="res_inventory",
            target_page_label="Results -> Liquid inventory",
            explanation="Max of integrated steady liquid volume & estimated pigging sweep-out vs slug catcher.",
        )
    )

    # DC-07: Hydrate Margin & Free-Water Gate
    if not hyd.available:
        is_pg = bool(hyd.unavailable_reason and "pipegray" in hyd.unavailable_reason.lower())
        hyd_val_s = "Unavailable (PipeGray isothermal)" if is_pg else "Inactive (dry/no formers)"
        hyd_lim_s = f">= {project.hydrate_design_margin_k * dt_scale:.1f} {dt_u}"
        hyd_mar_s = "N/A"
        hyd_st: Literal["PASS", "WARN", "FAIL", "INFO"] = "WARN" if is_pg else "PASS"
    elif not hyd.hydrates_possible:
        wdp_m = hyd.min_wdp_margin_k
        hyd_val_s = f"No free water (WDP {wdp_m * dt_scale:+.1f} {dt_u})" if wdp_m is not None else "No free water"
        hyd_lim_s = f"Margin >= {project.hydrate_design_margin_k * dt_scale:.1f} {dt_u}"
        hyd_mar_s = f"{wdp_m * dt_scale:+.1f} {dt_u} to WDP" if wdp_m is not None else "Dry"
        hyd_st = "PASS"
    else:
        h_m = hyd.min_margin_k
        h_lim = project.hydrate_design_margin_k
        h_diff = h_m - h_lim
        hyd_val_s = f"{h_m * dt_scale:+.2f} {dt_u}"
        hyd_lim_s = f">= {h_lim * dt_scale:.1f} {dt_u}"
        hyd_mar_s = f"{h_diff * dt_scale:+.2f} {dt_u}"
        hyd_st = "FAIL" if h_diff < 0.0 else ("WARN" if h_diff < 2.0 else "PASS")
    rows.append(
        DesignCheckRow(
            criterion_id="DC-07",
            criterion="Hydrate Subcooling Margin",
            category="Flow Assurance",
            value_display=hyd_val_s,
            limit_display=hyd_lim_s,
            margin_display=hyd_mar_s,
            status=hyd_st,
            governing_case=hyd_case,
            target_nav="fa_hydrates",
            target_page_label="Flow assurance -> Hydrates & inhibitor",
            explanation="NeqSim CPA hydrate equilibrium gated on free aqueous water & water dew point.",
        )
    )

    # DC-08: Inhibitor Rate vs Capacity
    inh_lim = db.inhibitor_capacity_kg_h
    if hyd.available and hyd.hydrates_possible and hyd.dosing and hyd.dosing.unreachable_error:
        inh_val_s = "Unreachable (lean purity too low)"
        inh_mar_s = "-"
        inh_st: Literal["PASS", "WARN", "FAIL"] = "FAIL"
    else:
        inh_rate = float(hyd.dosing.lean_inhibitor_kg_h or 0.0) if (hyd.available and hyd.hydrates_possible and hyd.dosing) else 0.0
        inh_margin = inh_lim - inh_rate
        inh_val_s = f"{inh_rate:,.1f} kg/h" if inh_rate > 0.0 else "0.0 kg/h (Not req.)"
        inh_mar_s = f"{inh_margin:+,.1f} kg/h"
        inh_st = "FAIL" if inh_rate > inh_lim else ("WARN" if inh_rate > 0.85 * inh_lim else "PASS")
    rows.append(
        DesignCheckRow(
            criterion_id="DC-08",
            criterion=f"Inhibitor Injection ({project.inhibitor_type})",
            category="Flow Assurance",
            value_display=inh_val_s,
            limit_display=f"<= {inh_lim:,.0f} kg/h",
            margin_display=inh_mar_s,
            status=inh_st,
            governing_case=inh_case,
            target_nav="fa_hydrates",
            target_page_label="Flow assurance -> Hydrates & inhibitor",
            explanation="Equation E1 CPA aqueous dosing + governing gas/oil partitioning loss rate.",
        )
    )

    # DC-09: Arrival Temperature vs Minimum
    tout_val = worst_tout_res.outlet_temperature_k
    tout_lim = db.min_arrival_temp_k
    tout_margin = tout_val - tout_lim
    tout_st: Literal["PASS", "WARN", "FAIL"] = (
        "FAIL" if tout_val < tout_lim else ("WARN" if tout_margin < 2.0 else "PASS")
    )
    rows.append(
        DesignCheckRow(
            criterion_id="DC-09",
            criterion="Minimum Arrival Temperature",
            category="Flow Assurance",
            value_display=f"{temperature_from_si(tout_val, t_u):.2f} {t_disp}",
            limit_display=f">= {temperature_from_si(tout_lim, t_u):.2f} {t_disp}",
            margin_display=f"{tout_margin * dt_scale:+.2f} {dt_u}",
            status=tout_st,
            governing_case=worst_tout_case,
            target_nav="res_profiles",
            target_page_label="Results -> Profiles",
            explanation="Thermal heat loss + JT expansion vs downstream process minimum temperature.",
        )
    )

    # DC-10: Cooldown No-Touch Time vs Required
    req_nt = db.required_no_touch_hours
    nt_st: Literal["PASS", "WARN", "FAIL", "INFO"]
    if not cd.available:
        nt_val_s, nt_mar_s, nt_st = "N/A (Inactive)", "-", "PASS"
    elif cd.shortest_no_touch_hours is None:
        nt_val_s, nt_mar_s, nt_st = "Safe (Stays above margin)", "Infinite", "PASS"
    else:
        nt_val = float(cd.shortest_no_touch_hours)
        nt_margin = nt_val - req_nt
        nt_val_s = f"{nt_val:.2f} h ({cd.shortest_no_touch_section_name})"
        nt_mar_s = f"{nt_margin:+.2f} h"
        nt_st = "FAIL" if nt_val < req_nt else ("WARN" if nt_margin < 2.0 else "PASS")
    rows.append(
        DesignCheckRow(
            criterion_id="DC-10",
            criterion="Cooldown No-Touch Time",
            category="Flow Assurance",
            value_display=nt_val_s,
            limit_display=f">= {req_nt:.1f} h",
            margin_display=nt_mar_s,
            status=nt_st,
            governing_case="Shut-In Settle P",
            target_nav="fa_cooldown",
            target_page_label="Flow assurance -> Cooldown & shutdown",
            explanation="Shortest section lumped-capacitance cooldown to settle-out T_hyd + margin.",
        )
    )

    # DC-11: Wall Utilisation (% SMYS & Wall Thickness)
    if mech.sections:
        gov_wall_row = max(
            mech.sections,
            key=lambda r: (0 if r.passes_wall_check else 1000.0) + (r.nominal_required_wall_m - r.current_wall_m) * 1000.0,
        )
        max_smys = max(r.pct_smys_design for r in mech.sections)
        allow_smys = min((r.design_factor_f * r.temp_derating_t * 100.0 for r in mech.sections), default=72.0)
        wall_all_ok = all(r.passes_wall_check for r in mech.sections)
        wall_mar_mm = (gov_wall_row.current_wall_m - gov_wall_row.nominal_required_wall_m) * 1000.0
        wall_val_s = f"{max_smys:.1f}% SMYS (WT {gov_wall_row.current_wall_m * 1000:.2f} mm)"
        wall_lim_s = f"<= {allow_smys:.1f}% (Req {gov_wall_row.nominal_required_wall_m * 1000:.2f} mm)"
        wall_mar_s = f"{wall_mar_mm:+.2f} mm WT"
        wall_st: Literal["PASS", "WARN", "FAIL", "INFO"] = (
            "FAIL" if not wall_all_ok else ("WARN" if wall_mar_mm < 0.5 else "PASS")
        )
    else:
        wall_val_s, wall_lim_s, wall_mar_s, wall_st = "N/A", "-", "-", "INFO"
    rows.append(
        DesignCheckRow(
            criterion_id="DC-11",
            criterion="Wall Utilisation (% SMYS & Min WT)",
            category="Mechanical",
            value_display=wall_val_s,
            limit_display=wall_lim_s,
            margin_display=wall_mar_s,
            status=wall_st,
            governing_case=f"Section: {gov_wall_row.section_name}" if mech.sections else "Design Basis",
            target_nav="res_mechanical",
            target_page_label="Results -> Mechanical design",
            explanation="Barlow hoop stress & nominal required thickness across all sections & overrides.",
        )
    )

    # DC-12: MAOP vs Design Pressure
    if mech.sections:
        worst_maop_row = min(mech.sections, key=lambda r: r.maop_pa - r.design_pressure_pa)
        maop_mar = worst_maop_row.maop_pa - worst_maop_row.design_pressure_pa
        maop_val_s = f"{pressure_from_si(worst_maop_row.maop_pa, p_u):.2f} {p_u} ({worst_maop_row.section_name})"
        maop_lim_s = f">= {pressure_from_si(worst_maop_row.design_pressure_pa, p_u):.2f} {p_u}"
        maop_mar_s = f"{pressure_from_si(maop_mar, p_u):+.2f} {p_u}"
        maop_st: Literal["PASS", "WARN", "FAIL", "INFO"] = (
            "FAIL" if maop_mar < -1.0 else ("WARN" if maop_mar < 0.05 * worst_maop_row.design_pressure_pa else "PASS")
        )
    else:
        maop_val_s, maop_lim_s, maop_mar_s, maop_st = "N/A", "-", "-", "INFO"
    rows.append(
        DesignCheckRow(
            criterion_id="DC-12",
            criterion="MAOP vs Design Pressure",
            category="Mechanical",
            value_display=maop_val_s,
            limit_display=maop_lim_s,
            margin_display=maop_mar_s,
            status=maop_st,
            governing_case="Design Basis / Overrides",
            target_nav="res_mechanical",
            target_page_label="Results -> Mechanical design",
            explanation="Corroded-wall Maximum Allowable Operating Pressure vs section Design P.",
        )
    )

    # DC-13: Hydrotest Hoop Stress (% SMYS)
    if mech.sections:
        worst_ht_row = max(mech.sections, key=lambda r: r.pct_smys_hydrotest)
        ht_lim = db.hydrotest_max_pct_smys
        ht_mar = ht_lim - worst_ht_row.pct_smys_hydrotest
        ht_st: Literal["PASS", "WARN", "FAIL", "INFO"] = (
            "FAIL" if not worst_ht_row.passes_hydrotest_check else ("WARN" if ht_mar < 3.0 else "PASS")
        )
        ht_val_s = f"{worst_ht_row.pct_smys_hydrotest:.1f}% SMYS ({pressure_from_si(worst_ht_row.hydrotest_pressure_pa, p_u):.1f} {p_u})"
        ht_lim_s = f"<= {ht_lim:.1f}% SMYS"
        ht_mar_s = f"{ht_mar:+.1f}% SMYS"
    else:
        ht_val_s, ht_lim_s, ht_mar_s, ht_st = "N/A", "-", "-", "INFO"
    rows.append(
        DesignCheckRow(
            criterion_id="DC-13",
            criterion="Hydrotest Stress (% SMYS)",
            category="Mechanical",
            value_display=ht_val_s,
            limit_display=ht_lim_s,
            margin_display=ht_mar_s,
            status=ht_st,
            governing_case="Design Basis",
            target_nav="res_mechanical",
            target_page_label="Results -> Mechanical design",
            explanation="Nominal-wall hydrotest hoop stress vs yielding cap (default 90% SMYS).",
        )
    )

    # DC-14: Corrosion Loss vs Allowance
    c_st: Literal["PASS", "WARN", "FAIL", "INFO"]
    if not corr.available:
        reason_lbl = "Inactive (no CO2/H2S)" if (not corr.has_co2 and not corr.has_h2s) else "Inactive (no free water)"
        c_val_s, c_lim_s, c_mar_s, c_st = reason_lbl, f"<= {db.corrosion_allowance_m*1000:.1f} mm", "N/A", "PASS"
    else:
        min_ca_mm = min(
            ((s.corrosion_allowance_override_m if s.corrosion_allowance_override_m is not None else db.corrosion_allowance_m) * 1000.0 for s in project.sections),
            default=db.corrosion_allowance_m * 1000.0,
        )
        c_loss = corr.cumulative_loss_mm
        c_mar = min_ca_mm - c_loss
        c_val_s = f"{c_loss:.2f} mm ({corr.wetted_length_pct:.0f}% wetted)"
        c_lim_s = f"<= {min_ca_mm:.1f} mm CA"
        c_mar_s = f"{c_mar:+.2f} mm"
        c_st = "FAIL" if c_loss > min_ca_mm else ("WARN" if c_loss > 0.80 * min_ca_mm else "PASS")
    rows.append(
        DesignCheckRow(
            criterion_id="DC-14",
            criterion=f"Inhibited CO2 Corrosion Loss ({db.design_life_years:.0f} yr)",
            category="Integrity",
            value_display=c_val_s,
            limit_display=c_lim_s,
            margin_display=c_mar_s,
            status=c_st,
            governing_case=corr_case,
            target_nav="fa_corrosion",
            target_page_label="Flow assurance -> Corrosion",
            explanation="de Waard-Lotz-Dugstad (1995) rate at wetted nodes integrated over design life.",
        )
    )

    # DC-15: ISO 15156 / NACE MR0175 Sour Service Flag
    max_h2s_kpa = (corr.max_h2s_pp_pa / 1000.0) if corr.available else 0.0
    if not corr.available:
        # Still check H2S partial pressure directly on a canonical mol basis (even without free water).
        has_h2s_comp = any(c.name.upper() == "H2S" and c.amount > 0.0 for c in project.fluid.components)
        if has_h2s_comp:
            if project.fluid.basis == "mol%":
                mol_comps = project.fluid.components
            else:
                try:
                    mol_comps = convert_fluid_to_mol_basis(
                        project.fluid,
                        project.conditions.inlet_temperature_k,
                        project.conditions.inlet_pressure_pa,
                    ).components
                except (ValueError, RuntimeError):
                    mol_comps = []
            y_h2s = sum(c.amount for c in mol_comps if c.name.upper() == "H2S")
            tot_a = sum(c.amount for c in mol_comps) or 100.0
            if y_h2s > 0.0:
                max_h2s_kpa = (y_h2s / tot_a) * (project.conditions.inlet_pressure_pa / 1000.0)
    sour = max_h2s_kpa >= 0.30
    rows.append(
        DesignCheckRow(
            criterion_id="DC-15",
            criterion="ISO 15156 / NACE MR0175 Sour Service",
            category="Integrity",
            value_display=f"p_H2S = {max_h2s_kpa:.3f} kPa ({'Sour' if sour else 'Sweet'})",
            limit_display="< 0.300 kPa (Sweet threshold)",
            margin_display=f"{0.300 - max_h2s_kpa:+.3f} kPa",
            status="WARN" if sour else "PASS",
            governing_case=corr_case,
            target_nav="fa_corrosion",
            target_page_label="Flow assurance -> Corrosion",
            explanation="Partial pressure >= 0.3 kPa requires sour-qualified metallurgy per ISO 15156.",
        )
    )

    # DC-16: Max Operating & Shut-In Pressure vs Design Pressure and MAOP (Bug #1 fix)
    all_case_pressures: list[tuple[str, float]] = []
    for c_name, _, c_res in case_runs:
        max_p_node = max((n.pressure_pa for n in c_res.nodes), default=c_res.inlet_pressure_pa)
        all_case_pressures.append((c_name, max(max_p_node, c_res.inlet_pressure_pa)))
    if project.shutin_settle_pressure_pa is not None and project.shutin_settle_pressure_pa > 0.0:
        all_case_pressures.append(("Shut-in Settle-out", float(project.shutin_settle_pressure_pa)))
    gov_p_case, max_op_p_pa = max(all_case_pressures, key=lambda x: x[1])
    min_maop_pa = min((r.maop_pa for r in mech.sections), default=db.design_pressure_pa)
    p_lim_pa = min(db.design_pressure_pa, min_maop_pa)
    p_mar_pa = p_lim_pa - max_op_p_pa
    p_op_st: Literal["PASS", "WARN", "FAIL", "INFO"] = (
        "FAIL" if max_op_p_pa > p_lim_pa + 1.0 else ("WARN" if p_mar_pa < 0.05 * p_lim_pa else "PASS")
    )
    rows.append(
        DesignCheckRow(
            criterion_id="DC-16",
            criterion="Max Operating / Shut-In Pressure vs Design P & MAOP",
            category="Mechanical",
            value_display=f"{pressure_from_si(max_op_p_pa, p_u):.2f} {p_u}",
            limit_display=f"<= {pressure_from_si(p_lim_pa, p_u):.2f} {p_u}",
            margin_display=f"{pressure_from_si(p_mar_pa, p_u):+.2f} {p_u}",
            status=p_op_st,
            governing_case=gov_p_case,
            target_nav="res_mechanical",
            target_page_label="Results -> Mechanical design",
            explanation="Checks peak node/inlet pressure across all cases (plus shut-in settle-out P) against min(Design P, MAOP).",
        )
    )

    # DC-17: Operating Temperature Envelope vs Design T & Material Min T (Bug #1 fix)
    from core.standards import get_material_grades

    grades = get_material_grades()
    mat_min_c = grades[db.material_grade].min_temp_c if db.material_grade in grades else -29.0
    mat_min_k = mat_min_c + 273.15
    max_op_t_k = max(
        (max((n.temperature_k for n in c_res.nodes), default=c_res.inlet_temperature_k) for _, _, c_res in case_runs),
        default=project.conditions.inlet_temperature_k,
    )
    min_op_t_k = min(
        (min((n.temperature_k for n in c_res.nodes), default=c_res.outlet_temperature_k) for _, _, c_res in case_runs),
        default=project.conditions.inlet_temperature_k,
    )
    if hyd.blowdown is not None:
        min_op_t_k = min(min_op_t_k, hyd.blowdown.blowdown_temperature_k)
        if hyd.blowdown.isentropic_temperature_k is not None:
            min_op_t_k = min(min_op_t_k, hyd.blowdown.isentropic_temperature_k)
    t_high_fail = max_op_t_k > db.design_temperature_k + 0.05
    t_low_fail = min_op_t_k < mat_min_k - 0.05
    t_env_st: Literal["PASS", "WARN", "FAIL", "INFO"] = "FAIL" if (t_high_fail or t_low_fail) else "PASS"
    t_mar_k = min(db.design_temperature_k - max_op_t_k, min_op_t_k - mat_min_k)
    rows.append(
        DesignCheckRow(
            criterion_id="DC-17",
            criterion="Operating / Blowdown Temperature vs Material & Design Limits",
            category="Mechanical",
            value_display=(
                f"{temperature_from_si(min_op_t_k, t_u):.1f} to {temperature_from_si(max_op_t_k, t_u):.1f} {t_disp}"
            ),
            limit_display=(
                f"{temperature_from_si(mat_min_k, t_u):.1f} to {temperature_from_si(db.design_temperature_k, t_u):.1f} {t_disp}"
            ),
            margin_display=f"{t_mar_k * dt_scale:+.1f} {dt_u}",
            status=t_env_st,
            governing_case="All cases + blowdown" if hyd.blowdown is not None else "All cases",
            target_nav="res_mechanical",
            target_page_label="Results -> Mechanical design",
            explanation="Checks peak node temperature <= Design T and minimum node/blowdown temperature >= material MDMT.",
        )
    )

    n_pass = sum(1 for r in rows if r.status == "PASS")
    n_warn = sum(1 for r in rows if r.status == "WARN")
    n_fail = sum(1 for r in rows if r.status == "FAIL")
    n_info = sum(1 for r in rows if r.status == "INFO")
    overall: Literal["PASS", "WARN", "FAIL"] = "FAIL" if n_fail > 0 else ("WARN" if n_warn > 0 else "PASS")

    return DesignCheckSummary(
        project_name=project.project_name,
        evaluated_cases=evaluated_cases,
        overall_status=overall,
        n_pass=n_pass,
        n_warn=n_warn,
        n_fail=n_fail,
        n_info=n_info,
        rows=rows,
        notes=[
            "All acceptance limits come from Project -> Design Basis & editable Service Velocity Criteria.",
            "Hydraulics, inventory & slugging screen every solved operating case; flow assurance & mechanical report governing checks.",
        ],
    )
