"""Export helpers for CSV, Excel (multi-sheet workbook), and standalone HTML reports."""

from __future__ import annotations

import html
import importlib.metadata
import io
import platform
import sys
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pandas as pd

from core.design_check import DesignCheckSummary, evaluate_design_check_summary
from core.fluids import EOS_CATALOG
from core.mechanical import calculate_mechanical_design
from core.pipeline import resolve_section_geometry
from core.results import ProjectConfig, SimulationResult
from core.units import (
    UnitPreferences,
    length_from_si,
    pressure_from_si,
    temperature_from_si,
)

if TYPE_CHECKING:
    from core.cases import OperatingCasesEnvelope
    from core.corrosion import CorrosionResult
    from core.hydrates import HydrateAnalysisResult
    from core.sizing import SizingStudyResult


def sections_to_dataframe(
    result: SimulationResult, units: UnitPreferences
) -> pd.DataFrame:
    """Build a display-ready DataFrame of per-section results in user units."""
    p_u = units.pressure
    t_u = units.temperature
    l_u = units.length
    d_u = units.diameter
    rows = []
    for s in result.sections:
        rows.append(
            {
                "Section #": s.index + 1,
                "Name": s.name,
                "Type": s.section_type,
                f"Length ({l_u})": round(length_from_si(s.length_m, l_u), 4),
                f"Elevation ({l_u})": round(length_from_si(s.elevation_m, l_u), 4),
                f"Diameter ({d_u})": round(length_from_si(s.diameter_m, d_u), 4),
                "dP Total (bar)": round(pressure_from_si(s.dp_total_pa, "bar"), 5),
                "% of Total dP": round(s.dp_pct, 2),
                "dP Friction † (bar)": round(
                    pressure_from_si(s.dp_friction_pa, "bar"), 5
                ),
                "dP Gravity † (bar)": round(
                    pressure_from_si(s.dp_gravity_pa, "bar"), 5
                ),
                "dP Accel † (bar)": round(
                    pressure_from_si(s.dp_accel_pa, "bar"), 5
                ),
                "dP Fitting † (bar)": round(
                    pressure_from_si(s.dp_fitting_pa, "bar"), 5
                ),
                f"Inlet P ({p_u})": round(pressure_from_si(s.p_in_pa, p_u), 4),
                f"Outlet P ({p_u})": round(pressure_from_si(s.p_out_pa, p_u), 4),
                f"Inlet T ({t_u})": round(temperature_from_si(s.t_in_k, t_u), 2),
                f"Outlet T ({t_u})": round(temperature_from_si(s.t_out_k, t_u), 2),
                "Avg Holdup": round(s.avg_holdup, 4),
                "Max Holdup": round(s.max_holdup, 4),
                "Dominant Flow Regime": s.dominant_regime,
                "Max v_mix (m/s)": round(s.v_mix_max_m_s, 3),
                "Max v_sg (m/s)": round(s.v_sg_max_m_s, 3),
                "Max v_sl (m/s)": round(s.v_sl_max_m_s, 3),
                "Erosional Velocity (m/s)": (
                    round(s.v_erosional_m_s, 3) if s.v_erosional_m_s is not None else None
                ),
                "Erosional Ratio (v_mix/v_e)": (
                    round(s.erosional_ratio, 3) if s.erosional_ratio is not None else None
                ),
            }
        )
    return pd.DataFrame(rows)


def nodes_to_dataframe(
    result: SimulationResult, units: UnitPreferences
) -> pd.DataFrame:
    """Build a display-ready DataFrame of node-by-node pipeline profiles."""
    p_u = units.pressure
    t_u = units.temperature
    l_u = units.length
    rows = []
    for n in result.nodes:
        rows.append(
            {
                f"Distance ({l_u})": round(length_from_si(n.distance_m, l_u), 4),
                f"Elevation ({l_u})": round(length_from_si(n.elevation_m, l_u), 4),
                "Section #": n.section_index + 1,
                "Section": n.section_name,
                "Type": n.section_type,
                f"Pressure ({p_u})": round(pressure_from_si(n.pressure_pa, p_u), 4),
                f"Temperature ({t_u})": round(temperature_from_si(n.temperature_k, t_u), 2),
                "Liquid Holdup": round(n.liquid_holdup, 5),
                "Flow Regime": n.flow_regime,
                "v_mix (m/s)": round(n.v_mix_m_s, 4),
                "v_sg (m/s)": round(n.v_sg_m_s, 4),
                "v_sl (m/s)": round(n.v_sl_m_s, 4),
                "Mix Density (kg/m3)": round(n.rho_mix_kg_m3, 3),
                "Mix Viscosity (Pa*s)": n.mu_mix_pa_s,
                "Phases": n.n_phases,
                "Gas Mole Frac": round(n.phase_frac_gas, 5),
                "Oil Mole Frac": round(n.phase_frac_oil, 5),
                "Aqueous Mole Frac": round(n.phase_frac_aq, 5),
                "Holdup Source": (
                    (n.holdup_note or "computed outside NeqSim")
                    if n.holdup_computed_outside_neqsim
                    else "NeqSim"
                ),
                "Velocity Source": (
                    "computed outside NeqSim"
                    if n.velocities_computed_outside_neqsim
                    else "NeqSim"
                ),
            }
        )
    return pd.DataFrame(rows)


def export_sections_csv(result: SimulationResult, units: UnitPreferences) -> bytes:
    """Return UTF-8 CSV bytes of the section summary table."""
    df = sections_to_dataframe(result, units)
    return df.to_csv(index=False).encode("utf-8")


def export_profiles_csv(result: SimulationResult, units: UnitPreferences) -> bytes:
    """Return UTF-8 CSV bytes of the full node profile table."""
    df = nodes_to_dataframe(result, units)
    return df.to_csv(index=False).encode("utf-8")


def design_check_to_dataframe(dc: DesignCheckSummary) -> pd.DataFrame:
    """Convert DesignCheckSummary rows into a report/Excel DataFrame."""
    return pd.DataFrame(
        [
            {
                "ID": r.criterion_id,
                "Criterion": r.criterion,
                "Category": r.category,
                "Value": r.value_display,
                "Limit": r.limit_display,
                "Margin": r.margin_display,
                "Status": r.status,
                "Governing Case": r.governing_case,
                "Explained In": r.target_page_label,
                "Notes": r.explanation,
            }
            for r in dc.rows
        ]
    )


def export_excel_bytes(
    project: ProjectConfig,
    result: SimulationResult,
    units: UnitPreferences,
    hydrate_res: HydrateAnalysisResult | None = None,
    corr_res: CorrosionResult | None = None,
    sizing_res: SizingStudyResult | None = None,
    cases_res: OperatingCasesEnvelope | None = None,
    design_check_res: DesignCheckSummary | None = None,
) -> bytes:
    """Export multi-sheet workbook starting with Design Check Summary as sheet 1."""
    buf = io.BytesIO()
    p_u = units.pressure
    t_u = units.temperature

    comp_rows = [
        {"Component / Cut": c.name, f"Amount ({project.fluid.basis})": c.amount, "Type": "Pure component"}
        for c in project.fluid.components
    ]
    for tc in project.fluid.characterization.tbp_cuts:
        comp_rows.append(
            {
                "Component / Cut": tc.name,
                f"Amount ({project.fluid.basis})": tc.amount,
                "Type": f"TBP (MW={tc.molar_mass_kg_mol*1000:.1f} g/mol, SG={tc.specific_gravity:.3f})",
            }
        )
    if project.fluid.characterization.plus_fraction:
        pf = project.fluid.characterization.plus_fraction
        comp_rows.append(
            {
                "Component / Cut": pf.name,
                f"Amount ({project.fluid.basis})": pf.amount,
                "Type": f"Plus ({project.fluid.characterization.plus_model}, MW={pf.molar_mass_kg_mol*1000:.1f}, SG={pf.specific_gravity:.3f})",
            }
        )
    comp_df = pd.DataFrame(comp_rows)

    cond = project.conditions
    db = project.design_basis
    inputs_df = pd.DataFrame(
        [
            {"Parameter": "Project Name", "Value": project.project_name},
            {"Parameter": "Design Code / Grade", "Value": f"{db.design_code} / {db.material_grade}"},
            {"Parameter": "Design Life (yr)", "Value": db.design_life_years},
            {"Parameter": f"Design Pressure ({p_u})", "Value": round(pressure_from_si(db.design_pressure_pa, p_u), 3)},
            {"Parameter": "Corrosion Allowance (mm)", "Value": round(db.corrosion_allowance_m * 1000.0, 2)},
            {"Parameter": "EoS / Pipe Model", "Value": f"{project.fluid.eos} / {cond.pipe_model}"},
            {"Parameter": "Fitting K Method / Efficiency", "Value": f"{cond.fitting_k_method} / E={cond.single_phase_efficiency:.2f}"},
            {"Parameter": f"Inlet Pressure ({p_u})", "Value": round(pressure_from_si(cond.inlet_pressure_pa, p_u), 4)},
            {"Parameter": f"Inlet Temperature ({t_u})", "Value": round(temperature_from_si(cond.inlet_temperature_k, t_u), 2)},
            {"Parameter": f"Flow Rate ({cond.flow_unit})", "Value": cond.flow_value},
            {"Parameter": f"Ambient Temperature ({t_u})", "Value": round(temperature_from_si(cond.ambient_temperature_k, t_u), 2)},
            {"Parameter": "Thermal Mode", "Value": cond.thermal_mode},
            {"Parameter": "U-value (W/m2-K)", "Value": cond.u_value_w_m2k},
            {"Parameter": "Total Pressure Drop (bar)", "Value": round(pressure_from_si(result.total_dp_pa, "bar"), 4)},
            {"Parameter": f"Outlet Pressure ({p_u})", "Value": round(pressure_from_si(result.outlet_pressure_pa, p_u), 4)},
            {"Parameter": f"Outlet Temperature ({t_u})", "Value": round(temperature_from_si(result.outlet_temperature_k, t_u), 2)},
            {"Parameter": "Max Liquid Holdup", "Value": round(result.max_holdup, 4)},
            {"Parameter": "Dominant Flow Regime", "Value": result.dominant_flow_regime},
        ]
    )

    sec_df = sections_to_dataframe(result, units)
    prof_df = nodes_to_dataframe(result, units)

    mech = calculate_mechanical_design(project, result)
    dc = design_check_res or evaluate_design_check_summary(
        project,
        result,
        units,
        cases_env=cases_res,
        hydrate_res=hydrate_res,
        corr_res=corr_res,
        mech_res=mech,
    )
    dc_df = design_check_to_dataframe(dc)
    mech_df = pd.DataFrame(
        [
            {"Parameter": "Design Code", "Value": mech.design_code, "Unit": "-"},
            {"Parameter": "Material Grade (SMYS)", "Value": f"{mech.material_grade} ({mech.smys_mpa:.1f} MPa)", "Unit": "MPa"},
            {"Parameter": "Reference OD / Installed WT", "Value": f"{mech.od_m*1000:.2f} / {mech.current_wall_m*1000:.2f}", "Unit": "mm"},
            {"Parameter": "Pressure Containment Wall", "Value": round(mech.pressure_wall_m * 1000.0, 3), "Unit": "mm"},
            {"Parameter": "Required Nominal Wall", "Value": round(mech.nominal_required_wall_m * 1000.0, 3), "Unit": "mm"},
            {"Parameter": "Design Hoop Stress (% SMYS)", "Value": f"{mech.hoop_stress_mpa:.1f} ({mech.pct_smys_design:.1f}%)", "Unit": "% SMYS"},
            {"Parameter": f"MAOP ({p_u})", "Value": round(pressure_from_si(mech.maop_pa, p_u), 3), "Unit": p_u},
            {"Parameter": f"Hydrotest P ({p_u})", "Value": f"{pressure_from_si(mech.hydrotest_pressure_pa, p_u):.2f} ({mech.pct_smys_hydrotest:.1f}% SMYS)", "Unit": p_u},
            {"Parameter": "Total Steel Mass (tonnes)", "Value": round(mech.total_steel_mass_kg / 1000.0, 3), "Unit": "t"},
            {"Parameter": "Internal / Water Fill Volume", "Value": round(mech.total_internal_volume_m3, 3), "Unit": "m3"},
            {"Parameter": "Gas Line Pack (Sm3)", "Value": round(mech.gas_line_pack_sm3, 1), "Unit": "Sm3"},
        ]
    )

    warn_rows = [
        {"Level": w.level.upper(), "Category": w.category, "Message": w.message}
        for w in result.warnings
    ]
    for note in _full_outside_neqsim_list(result):
        warn_rows.append(
            {"Level": "INFO", "Category": "Computed Outside NeqSim", "Message": note}
        )
    warn_df = pd.DataFrame(warn_rows)

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        dc_df.to_excel(writer, sheet_name="Design Check Summary", index=False)
        inputs_df.to_excel(writer, sheet_name="Inputs", index=False)
        comp_df.to_excel(writer, sheet_name="Fluid & Flash", index=False)
        sec_df.to_excel(writer, sheet_name="Sections", index=False)
        prof_df.to_excel(writer, sheet_name="Profiles", index=False)
        mech_df.to_excel(writer, sheet_name="Mechanical Design", index=False)

        if hydrate_res is not None and hydrate_res.available:
            d = hydrate_res.dosing
            hyd_rows = [
                {"Metric": "Worst T_hyd (C)", "Value": round(hydrate_res.worst_t_hyd_k - 273.15, 2)},
                {"Metric": "Max Subcooling (K)", "Value": round(hydrate_res.max_subcooling_k, 2)},
                {"Metric": "Salinity Depression (K)", "Value": round(hydrate_res.salinity_depression_k, 2)},
                {"Metric": "Inhibitor Type", "Value": d.inhibitor_type if d else "N/A"},
                {"Metric": "NeqSim CPA Req (wt%)", "Value": round(d.aqueous_wt_pct_neqsim, 2) if (d and d.aqueous_wt_pct_neqsim is not None) else None},
                {"Metric": "Hammerschmidt Req (wt%)", "Value": round(d.aqueous_wt_pct_hammerschmidt, 2) if (d and d.aqueous_wt_pct_hammerschmidt is not None) else None},
                {"Metric": "Lean Injection (kg/h)", "Value": round(d.lean_inhibitor_kg_h, 2) if (d and d.lean_inhibitor_kg_h is not None) else (0.0 if d is None else None)},
            ]
            pd.DataFrame(hyd_rows).to_excel(writer, sheet_name="Hydrate & Inhibitor", index=False)

        if corr_res is not None and corr_res.available:
            corr_rows = [
                {"Metric": "Max f_CO2 (bar)", "Value": round(corr_res.max_co2_fugacity_bar, 4)},
                {"Metric": "Max Uninhibited CR (mm/yr)", "Value": round(corr_res.max_cr_uninhibited_mm_yr, 3)},
                {"Metric": "Max Inhibited CR (mm/yr)", "Value": round(corr_res.max_cr_inhibited_mm_yr, 3)},
                {"Metric": "Design-Life Loss (mm)", "Value": round(corr_res.cumulative_loss_mm, 2)},
                {"Metric": "ISO 15156 Sour Service", "Value": "Required" if corr_res.sour_service_required else "No"},
            ]
            pd.DataFrame(corr_rows).to_excel(writer, sheet_name="Corrosion Screen", index=False)

        if sizing_res is not None and sizing_res.candidates:
            s_rows = [
                {
                    "NPS": c.nps,
                    "Schedule": c.schedule,
                    "OD (mm)": round(c.od_mm, 1),
                    "WT (mm)": round(c.wall_mm, 2),
                    "ID (mm)": round(c.id_mm, 1),
                    "Steel (t)": round(c.steel_mass_kg / 1000.0, 2),
                    f"dP ({p_u})": round(pressure_from_si(c.dp_pa, p_u), 3) if c.dp_pa is not None else None,
                    "Max v/v_e": round(c.erosional_ratio, 2) if c.erosional_ratio is not None else None,
                    "Pass": c.passes_all,
                    "Recommended": c.recommended,
                }
                for c in sizing_res.candidates
            ]
            pd.DataFrame(s_rows).to_excel(writer, sheet_name="Sizing Candidates", index=False)

        if cases_res is not None and cases_res.rows:
            c_rows = [
                {
                    "Case": r.name,
                    "Flow": f"{r.flow_value} {r.flow_unit}",
                    "Success": r.success,
                    f"dP ({p_u})": round(pressure_from_si(r.dp_pa, p_u), 3),
                    f"Out P ({p_u})": round(pressure_from_si(r.outlet_pressure_pa, p_u), 3),
                    "Min T (C)": round(r.min_node_temp_k - 273.15, 2),
                    "Max HL": round(r.max_holdup, 4),
                    "Water (kg/s)": round(r.water_mass_flow_kg_s, 4),
                }
                for r in cases_res.rows
            ]
            pd.DataFrame(c_rows).to_excel(writer, sheet_name="Operating Cases", index=False)

        warn_df.to_excel(writer, sheet_name="Assumptions & Standards", index=False)

    return buf.getvalue()


def get_runtime_metadata(eos_key: str) -> dict[str, str]:
    """Return Python, NeqSim, JPype versions and exact NeqSim EoS class / mixing rule."""
    def _pkg_ver(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    meta = EOS_CATALOG.get(eos_key)
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "neqsim_version": _pkg_ver("neqsim"),
        "jpype_version": _pkg_ver("jpype1"),
        "eos_key": eos_key,
        "eos_label": meta.label if meta else eos_key,
        "eos_class": meta.class_name if meta else "unknown",
        "mixing_rule": str(meta.mixing_rule) if meta else "unknown",
    }


def pipe_inputs_to_dataframe(project: ProjectConfig, units: UnitPreferences) -> pd.DataFrame:
    """Echo every user-configured pipe section input parameter."""
    l_u = units.length
    d_u = units.diameter
    rows = []
    for idx, s in enumerate(project.sections, start=1):
        length_m, elev_m, ang_deg = resolve_section_geometry(s)
        rows.append(
            {
                "#": idx,
                "Section": s.name,
                "Type": s.section_type,
                f"Length ({l_u})": round(length_from_si(length_m, l_u), 3),
                f"Elev Δz ({l_u})": round(length_from_si(elev_m, l_u), 3),
                "Angle (deg)": round(ang_deg, 2),
                f"ID ({d_u})": round(length_from_si(s.diameter_m, d_u), 3),
                "Wall (mm)": round(s.wall_thickness_m * 1000.0, 2),
                "Roughness (mm)": round(s.roughness_m * 1000.0, 4),
                "Increments": s.n_increments,
                "Minor K": s.k_minor,
            }
        )
    return pd.DataFrame(rows)


def _standard_assumptions(project: ProjectConfig) -> list[str]:
    return [
        "Steady-state 1D multiphase pipe flow; transient slugging, pigging surges, and startup/blowdown are excluded.",
        "Local thermodynamic equilibrium (TP flash in NeqSim) assumed across discretized axial nodes.",
        f"Erosional velocity check uses API RP 14E empirical C-factor = {project.conditions.erosional_c_factor:g}.",
        "Empirical 1D correlations lose accuracy on steep inclinations (> 15 deg), vertical risers, and diameters < 25 mm or > 900 mm.",
    ]


def _full_outside_neqsim_list(result: SimulationResult) -> list[str]:
    base = list(result.outside_neqsim_notes)
    studio_extras = [
        "Zero-length elbows/fittings and inline section fittings use Crane TP-410 / Hooper 2-K / Darby 3-K and sudden diameter steps use Idelchik / Borda-Carnot K applied via NeqSim ThrottlingValve.",
        "ASME B31.8 / B31.3 / B31.4 mechanical wall thickness, MAOP, % SMYS, hydrotest stress, steel mass, and multilayer cylindrical U-value are computed outside NeqSim.",
        "Section pressure-drop decomposition (friction, gravity, acceleration) is derived outside NeqSim from solved spatial profiles.",
        "Liquid inventory (sum(H_L * A * dL)), pigging sweep-out scoping band, Beggs-Brill flow-pattern map, Hammerschmidt cross-check, shut-in cooldown ODE, and de Waard-Milliams corrosion rate are computed outside NeqSim.",
        "Classical hydraulic cross-checks (Weymouth, Panhandle A/B, IGT, Colebrook Darcy, Lockhart-Martinelli/Chisholm) and Monte Carlo quantiles are computed outside NeqSim.",
    ]
    seen = set(base)
    for item in studio_extras:
        if item not in seen:
            base.append(item)
            seen.add(item)
    return base


def export_html_report(
    project: ProjectConfig,
    result: SimulationResult,
    units: UnitPreferences,
    chart_html_snippets: list[tuple[str, str]] | None = None,
    verification_rows: list | None = None,
    hydrate_res: HydrateAnalysisResult | None = None,
    corr_res: CorrosionResult | None = None,
    design_check_res: DesignCheckSummary | None = None,
) -> bytes:
    """Generate a self-contained HTML engineering report starting with Design Check Summary."""
    p_u = units.pressure
    t_u = units.temperature
    l_u = units.length
    cond = project.conditions
    db = project.design_basis
    rt = get_runtime_metadata(result.eos)
    mech = calculate_mechanical_design(project, result)
    dc = design_check_res or evaluate_design_check_summary(
        project,
        result,
        units,
        hydrate_res=hydrate_res,
        corr_res=corr_res,
        mech_res=mech,
    )
    dc_html = design_check_to_dataframe(dc).to_html(index=False, classes="data-table", border=0)

    pipe_in_html = pipe_inputs_to_dataframe(project, units).to_html(
        index=False, classes="data-table", border=0
    )
    sec_html = sections_to_dataframe(result, units).to_html(
        index=False, classes="data-table", border=0
    )
    comp_html = pd.DataFrame(
        [
            {"Component": c.name, f"Amount ({project.fluid.basis})": c.amount}
            for c in project.fluid.components
        ]
    ).to_html(index=False, classes="data-table", border=0)

    warn_items = "".join(
        f"<li class='warn-{html.escape(w.level)}'><strong>[{html.escape(w.level.upper())}] "
        f"{html.escape(w.category)}:</strong> {html.escape(w.message)}</li>"
        for w in result.warnings
    )
    outside_items = "".join(
        f"<li>{html.escape(note)}</li>" for note in _full_outside_neqsim_list(result)
    )
    assumption_items = "".join(
        f"<li>{html.escape(a)}</li>" for a in _standard_assumptions(project)
    )

    charts_block = ""
    if chart_html_snippets:
        for title, snippet in chart_html_snippets:
            charts_block += f"<section class='card chart-card'><h3>{html.escape(title)}</h3>{snippet}</section>"

    verif_block = "<div class='card'><h2>Verification Suite (B1–B7)</h2><p>Verification suite was not executed in this session prior to export. Run <em>Verify &rarr; Run Benchmarks</em> to embed live results.</p></div>"
    if verification_rows:
        v_df = pd.DataFrame(
            [
                {
                    "Check": r.check_id,
                    "Benchmark": r.name,
                    "Status": "PASS" if r.passed else "FAIL",
                    "Our Value": r.our_value,
                    "Reference Value": r.reference_value,
                    "% Diff": f"{r.pct_diff:.3f}%" if r.pct_diff is not None else "N/A",
                    "Tolerance": r.tolerance_note,
                    "Details": r.details,
                }
                for r in verification_rows
            ]
        )
        verif_html = v_df.to_html(index=False, classes="data-table", border=0)
        verif_block = f"<div class='card'><h2>Verification Suite (B1–B7)</h2>{verif_html}</div>"

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(project.project_name)} — Multiphase Pipeline Studio Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 28px auto; max-width: 1180px; color: #1e293b; background: #f8fafc; line-height: 1.5; }}
  h1, h2, h3 {{ color: #0f172a; }}
  .meta {{ color: #475569; font-size: 0.92rem; margin-bottom: 14px; }}
  .env-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px 16px; font-size: 0.88rem; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; margin-bottom: 18px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 18px 0; }}
  .kpi {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; }}
  .kpi-label {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; }}
  .kpi-val {{ font-size: 1.35rem; font-weight: 700; color: #0f172a; margin-top: 4px; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
  .data-table {{ border-collapse: collapse; width: 100%; font-size: 0.84rem; overflow-x: auto; display: block; }}
  .data-table th, .data-table td {{ border: 1px solid #e2e8f0; padding: 5px 8px; text-align: left; }}
  .data-table th {{ background: #f1f5f9; font-weight: 600; }}
  .warn-error {{ color: #b91c1c; }}
  .warn-warning {{ color: #b45309; }}
  .warn-ok {{ color: #15803d; }}
  .disclaimer {{ background: #fffbeb; border-left: 4px solid #d97706; padding: 12px 16px; border-radius: 6px; margin-bottom: 18px; }}
  .print-btn {{ background: #0072B2; color: #fff; border: none; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; float: right; }}
  @media print {{
    body {{ background: #ffffff; margin: 0; max-width: none; }}
    .print-btn {{ display: none; }}
    .card {{ break-inside: avoid; box-shadow: none; }}
  }}
</style>
</head>
<body>
  <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
  <h1>Multiphase Pipeline Studio — Reproducible Engineering Report</h1>
  <div class="meta">Project: <strong>{html.escape(project.project_name)}</strong> | Generated: <strong>{ts}</strong></div>

  <div class="env-grid">
    <div><strong>Pipe Correlation:</strong> {html.escape(result.pipe_model)}</div>
    <div><strong>EoS &amp; Mixing Rule:</strong> {html.escape(rt["eos_label"])} (<code>{html.escape(rt["eos_class"])}</code>, rule=<code>{html.escape(rt["mixing_rule"])}</code>)</div>
    <div><strong>NeqSim Version:</strong> {html.escape(rt["neqsim_version"])} (JPype {html.escape(rt["jpype_version"])})</div>
    <div><strong>Python / OS:</strong> {html.escape(rt["python_version"])} ({html.escape(rt["platform"])})</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Total dP</div><div class="kpi-val">{pressure_from_si(result.total_dp_pa, "bar"):.3f} bar</div></div>
    <div class="kpi"><div class="kpi-label">Outlet P</div><div class="kpi-val">{pressure_from_si(result.outlet_pressure_pa, p_u):.3f} {html.escape(p_u)}</div></div>
    <div class="kpi"><div class="kpi-label">Outlet T</div><div class="kpi-val">{temperature_from_si(result.outlet_temperature_k, t_u):.2f} {html.escape(t_u)}</div></div>
    <div class="kpi"><div class="kpi-label">Max Holdup</div><div class="kpi-val">{result.max_holdup:.4f} @ {length_from_si(result.max_holdup_distance_m, l_u):.1f} {html.escape(l_u)}</div></div>
    <div class="kpi"><div class="kpi-label">Dominant Regime</div><div class="kpi-val">{html.escape(result.dominant_flow_regime)}</div></div>
  </div>

  <div class="card">
    <h2>Design Check Summary (Overall: {html.escape(dc.overall_status)} &mdash; {dc.n_pass} PASS / {dc.n_warn} WARN / {dc.n_fail} FAIL)</h2>
    {dc_html}
  </div>

  <div class="card">
    <h2>Design Basis &amp; Mechanical Integrity (&dagger;)</h2>
    <p><strong>Design Code:</strong> {html.escape(mech.design_code)} ({html.escape(mech.location_class)}) |
       <strong>Material:</strong> {html.escape(mech.material_grade)} (SMYS {mech.smys_mpa:.1f} MPa) |
       <strong>Design P / T:</strong> {pressure_from_si(db.design_pressure_pa, p_u):.2f} {html.escape(p_u)} / {temperature_from_si(db.design_temperature_k, t_u):.1f} {html.escape(t_u)} |
       <strong>Required Nom. WT:</strong> {mech.nominal_required_wall_m * 1000:.2f} mm vs Installed {mech.current_wall_m * 1000:.2f} mm |
       <strong>MAOP:</strong> {pressure_from_si(mech.maop_pa, p_u):.2f} {html.escape(p_u)} ({mech.pct_smys_design:.1f}% SMYS) |
       <strong>Hydrotest:</strong> {pressure_from_si(mech.hydrotest_pressure_pa, p_u):.2f} {html.escape(p_u)} ({mech.pct_smys_hydrotest:.1f}% SMYS) |
       <strong>Steel Mass:</strong> {mech.total_steel_mass_kg / 1000:.2f} t |
       <strong>Line Pack:</strong> {mech.gas_line_pack_sm3:,.0f} Sm3</p>
  </div>

  <div class="card">
    <h2>Input Operating Conditions, Fluid &amp; Pipe Geometry</h2>
    <p>Inlet P: <strong>{pressure_from_si(cond.inlet_pressure_pa, p_u):.3f} {html.escape(p_u)}</strong> |
       Inlet T: <strong>{temperature_from_si(cond.inlet_temperature_k, t_u):.2f} {html.escape(t_u)}</strong> |
       Flow: <strong>{cond.flow_value} {html.escape(cond.flow_unit)}</strong> ({result.mass_flow_kg_s:.4f} kg/s) |
       Thermal: <strong>{html.escape(cond.thermal_mode)}</strong> (T_amb={temperature_from_si(cond.ambient_temperature_k, t_u):.2f} {html.escape(t_u)}, U={cond.u_value_w_m2k} W/m2-K, API C={cond.erosional_c_factor})</p>
    <h3>Fluid Composition</h3>
    {comp_html}
    <h3>Pipe Sections Input</h3>
    {pipe_in_html}
  </div>

  <div class="card">
    <h2>Section Results</h2>
    {sec_html}
    <p style="font-size:0.84rem;color:#475569;margin-top:8px;">&dagger; Computed outside NeqSim from solved profiles and fitting K-factor equations.</p>
  </div>

  <div class="card">
    <h2>Standards, Methods Used &amp; Computed Outside NeqSim (&dagger;)</h2>
    <ul>
      <li><strong>Thermodynamics &amp; Hydrates:</strong> NeqSim <code>{html.escape(rt["eos_class"])}</code>; hydrate equilibrium &amp; MEG/MeOH/EtOH suppression via NeqSim CPA (<code>SystemSrkCPAstatoil</code>); Hammerschmidt (1934) &amp; Nielsen-Bucklin (1983) cross-checks (&dagger;).</li>
      <li><strong>Multiphase Hydraulics:</strong> NeqSim <code>{html.escape(result.pipe_model)}</code>; section dP decomposition &amp; liquid inventory (&dagger;).</li>
      <li><strong>Fittings &amp; Mechanical:</strong> {html.escape(cond.fitting_k_method)} minor-loss model (Crane TP-410 / Hooper 2-K / Darby 3-K) &amp; {html.escape(mech.design_code)} wall design / API 5L / ASME B36.10M catalogs (&dagger;).</li>
      <li><strong>Flow Assurance Screening:</strong> API RP 14E (C={cond.erosional_c_factor}), de Waard, Lotz &amp; Dugstad (1995) CO2 corrosion + ISO 15156 p_H2S sour screen, B&oslash;e (1981) severe slugging, lumped cooldown ODE (&dagger;).</li>
    </ul>
    <h3>Model Assumptions &amp; Limits</h3>
    <ul>{assumption_items}</ul>
    <h3>Validation &amp; Engineering Warnings</h3>
    <ul>{warn_items or "<li>None</li>"}</ul>
    <h3>Quantities Computed Outside NeqSim (&dagger;)</h3>
    <ul>{outside_items}</ul>
  </div>

  <div class="disclaimer">
    <strong>Engineering Disclaimer:</strong> Beggs-Brill and related 1D correlations are steady-state empirical models. Accuracy drops for steep inclinations (&gt; 15 deg), vertical risers, and very small/large diameters. Verify critical designs with a rigorous multiphase simulator.
  </div>

  {verif_block}
  {charts_block}
</body>
</html>
"""
    return doc.encode("utf-8")


def _pdf_escape(text: str) -> str:
    ascii_safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return ascii_safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _SimplePdfBuilder:
    """Minimal dependency-free multi-page PDF 1.4 text & table report generator."""

    def __init__(self) -> None:
        self.pages: list[list[str]] = [[]]
        self.y = 752.0
        self.margin_x = 42.0
        self.bottom_y = 48.0

    def _new_page(self) -> None:
        self.pages.append([])
        self.y = 752.0

    def add_heading(self, text: str, size: int = 13) -> None:
        if self.y < self.bottom_y + 30:
            self._new_page()
        self.y -= 6.0
        self.pages[-1].append(
            f"BT /F2 {size} Tf {self.margin_x:.1f} {self.y:.1f} Td ({_pdf_escape(text)}) Tj ET"
        )
        self.y -= (size + 5.0)

    def add_line(self, text: str, size: int = 9, bold: bool = False, indent: float = 0.0) -> None:
        max_chars = max(40, int((595.0 - 2 * self.margin_x - indent) / (size * 0.52)))
        words = text.split(" ")
        line = ""
        wrapped: list[str] = []
        for w in words:
            if not line:
                line = w
            elif len(line) + 1 + len(w) <= max_chars:
                line += " " + w
            else:
                wrapped.append(line)
                line = w
        if line:
            wrapped.append(line)
        if not wrapped:
            wrapped = [""]
        font = "/F2" if bold else "/F1"
        for ln in wrapped:
            if self.y < self.bottom_y:
                self._new_page()
            self.pages[-1].append(
                f"BT {font} {size} Tf {self.margin_x + indent:.1f} {self.y:.1f} Td ({_pdf_escape(ln)}) Tj ET"
            )
            self.y -= (size + 3.5)

    def build_bytes(self) -> bytes:
        # Objects: 1=Catalog, 2=Pages, 3=Font1 Helvetica, 4=Font2 Helvetica-Bold, then pairs of (Page, Content)
        objs: list[bytes] = []
        n_pages = len(self.pages)
        page_obj_ids = [5 + 2 * i for i in range(n_pages)]
        kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

        objs.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
        objs.append(f"2 0 obj << /Type /Pages /Kids [{kids_str}] /Count {n_pages} >> endobj\n".encode("latin-1"))
        objs.append(b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
        objs.append(b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n")

        for i, cmds in enumerate(self.pages):
            pid = 5 + 2 * i
            cid = pid + 1
            stream_data = ("\n".join(cmds) + "\n").encode("latin-1")
            objs.append(
                f"{pid} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 792] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {cid} 0 R >> endobj\n".encode("latin-1")
            )
            objs.append(
                f"{cid} 0 obj << /Length {len(stream_data)} >> stream\n".encode("latin-1")
                + stream_data
                + b"endstream endobj\n"
            )

        out = bytearray(b"%PDF-1.4\n")
        offsets: list[int] = [0]
        for obj in objs:
            offsets.append(len(out))
            out.extend(obj)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n".encode("latin-1"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        out.extend(
            f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
        )
        return bytes(out)


def export_pdf_report(
    project: ProjectConfig,
    result: SimulationResult,
    units: UnitPreferences,
    verification_rows: list | None = None,
    design_check_res: DesignCheckSummary | None = None,
) -> bytes:
    """Generate a dependency-free multi-page PDF summary report with Design Check Summary first."""
    p_u = units.pressure
    t_u = units.temperature
    l_u = units.length
    cond = project.conditions
    rt = get_runtime_metadata(result.eos)
    mech = calculate_mechanical_design(project, result)
    dc = design_check_res or evaluate_design_check_summary(project, result, units, mech_res=mech)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    pdf = _SimplePdfBuilder()
    pdf.add_heading("Multiphase Pipeline Studio - Engineering Report", size=15)
    pdf.add_line(f"Project: {project.project_name}   |   Generated: {ts}", size=9, bold=True)
    pdf.add_line(
        f"Engine: NeqSim {rt['neqsim_version']} (JPype {rt['jpype_version']}) | Python {rt['python_version']}",
        size=9,
    )
    pdf.add_line(
        f"Correlation: {result.pipe_model} | EoS: {rt['eos_label']} ({rt['eos_class']}, mixingRule={rt['mixing_rule']})",
        size=9,
    )

    pdf.add_heading(f"Design Check Summary (Overall: {dc.overall_status} - {dc.n_pass} PASS / {dc.n_warn} WARN / {dc.n_fail} FAIL)", size=12)
    for r in dc.rows:
        pdf.add_line(
            f"{r.criterion_id} [{r.status}] {r.criterion}: val={r.value_display} | lim={r.limit_display} | mar={r.margin_display} ({r.governing_case})",
            size=7,
            indent=4.0,
        )

    pdf.add_line(
        f"Design Basis (+): {mech.design_code}, {mech.material_grade} (SMYS={mech.smys_mpa:.1f} MPa), "
        f"Req WT={mech.nominal_required_wall_m*1000:.2f} mm, MAOP={pressure_from_si(mech.maop_pa, p_u):.2f} {p_u}, "
        f"Steel={mech.total_steel_mass_kg/1000:.2f} t",
        size=9,
    )

    pdf.add_heading("Key Results", size=12)
    pdf.add_line(
        f"Total dP: {pressure_from_si(result.total_dp_pa, p_u):.3f} {p_u} | "
        f"Outlet P: {pressure_from_si(result.outlet_pressure_pa, p_u):.3f} {p_u} | "
        f"Outlet T: {temperature_from_si(result.outlet_temperature_k, t_u):.2f} {t_u}",
        size=9,
    )
    pdf.add_line(
        f"Max Holdup: {result.max_holdup:.4f} at {length_from_si(result.max_holdup_distance_m, l_u):.1f} {l_u} | "
        f"Dominant Regime: {result.dominant_flow_regime} | Mass Flow: {result.mass_flow_kg_s:.4f} kg/s",
        size=9,
    )

    pdf.add_heading("Operating Conditions & Fluid", size=12)
    pdf.add_line(
        f"Pin = {pressure_from_si(cond.inlet_pressure_pa, p_u):.3f} {p_u}, "
        f"Tin = {temperature_from_si(cond.inlet_temperature_k, t_u):.2f} {t_u}, "
        f"Flow = {cond.flow_value} {cond.flow_unit}, Thermal = {cond.thermal_mode} "
        f"(Tamb = {temperature_from_si(cond.ambient_temperature_k, t_u):.2f} {t_u}, U = {cond.u_value_w_m2k} W/m2-K)",
        size=9,
    )
    comp_txt = ", ".join(f"{c.name}={c.amount:g}" for c in project.fluid.components if c.amount > 0)
    pdf.add_line(f"Components ({project.fluid.basis}): {comp_txt}", size=9)

    pdf.add_heading("Section Inputs & Hydraulic Summary", size=12)
    for s in result.sections:
        pdf.add_line(
            f"#{s.index + 1} {s.name} ({s.section_type}): L={length_from_si(s.length_m, l_u):.1f} {l_u}, "
            f"ID={s.diameter_m * 1000:.1f} mm, dP={pressure_from_si(s.dp_total_pa, p_u):.3f} {p_u}, "
            f"AvgHL={s.avg_holdup:.3f}, Regime={s.dominant_regime}",
            size=8,
            indent=6.0,
        )

    if verification_rows:
        pdf.add_heading("Verification Suite (B1-B7)", size=12)
        for r in verification_rows:
            st_lbl = "PASS" if r.passed else "FAIL"
            diff_lbl = f"{r.pct_diff:.3f}%" if r.pct_diff is not None else "N/A"
            pdf.add_line(
                f"{r.check_id} [{st_lbl}] {r.name}: ours={r.our_value} vs ref={r.reference_value} ({diff_lbl})",
                size=8,
                indent=6.0,
            )

    pdf.add_heading("Assumptions & Computed Outside NeqSim", size=12)
    for a in _standard_assumptions(project):
        pdf.add_line(f"- {a}", size=8, indent=6.0)
    for note in _full_outside_neqsim_list(result):
        pdf.add_line(f"* [Outside NeqSim] {note}", size=8, indent=6.0)

    pdf.add_line(
        "Note: Interactive Plotly charts are embedded in the offline HTML Report (with Print-to-PDF support).",
        size=8,
        bold=True,
    )
    return pdf.build_bytes()
