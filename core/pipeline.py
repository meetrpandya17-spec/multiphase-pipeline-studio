"""Multiphase pipeline section modeling, elevation CSV import, and chained solver."""

from __future__ import annotations

import csv
import io
import math
import traceback
from collections import Counter
from typing import Any

import jpype

from core.checks import append_post_run_warnings, has_blocking_errors, validate_project
from core.crosscheck import (
    compute_chisholm_two_phase_fitting_dp,
    compute_diameter_transition_k,
    compute_fitting_k,
)
from core.fluids import build_neqsim_fluid, get_jneqsim
from core.hosted import is_hosted_env
from core.logging_config import get_logger
from core.results import (
    InlineFittingSpec,
    InsulationConfig,
    NodeProfilePoint,
    PipeSectionConfig,
    ProjectConfig,
    SectionResult,
    SimulationResult,
    ValidationIssue,
)
from core.standards import get_material_grades
from core.thermal import compute_gnielinski_internal_h, compute_multilayer_u
from core.units import G_ACCEL, pressure_from_si

logger = get_logger(__name__)

GRAVITY = G_ACCEL

# Outlet pressure at which these NeqSim models silently stop instead of failing
SOLVER_FLOOR_PA = {"TwoFluidPipe": 100_000.0, "PipeGray": 10_000.0}
HOSTED_TWO_FLUID_MAX_CELLS = 50

# Standard minor-loss coefficients K (dimensionless, velocity-head basis)
TYPICAL_FITTING_K: dict[str, float] = {
    "90 deg standard elbow (R/D = 1.0)": 0.75,
    "90 deg long-radius elbow (R/D = 1.5)": 0.45,
    "45 deg standard elbow": 0.35,
    "Tee, through flow": 0.40,
    "Tee, branch flow": 1.20,
    "Gate valve, fully open": 0.17,
    "Ball valve, fully open": 0.06,
    "Globe valve, fully open": 6.00,
    "Swing check valve": 2.00,
    "Sharp-edged pipe entrance": 0.50,
    "Sudden pipe exit": 1.00,
    "Custom K": 0.50,
}

_FLOW_UNIT_TO_NEQSIM = {
    "kg/s": "kg/sec",
    "kg/h": "kg/hr",
    "kmol/h": "kmol/hr",
    "Sm3/h": "Sm3/hr",
}


class PipelineSimulationError(RuntimeError):
    """Raised when a fatal simulation failure occurs before or during execution."""


def compute_api_rp_14e_erosional_velocity(c_factor: float, rho_kg_m3: float) -> float | None:
    """Equation E3: API RP 14E erosional velocity v_e [m/s] = 1.22 * C / sqrt(rho [kg/m3])."""
    c_val = float(c_factor)
    rho_val = float(rho_kg_m3)
    if c_val <= 0.0 or rho_val <= 0.0:
        return None
    return 1.22 * c_val / math.sqrt(rho_val)


def resolve_section_geometry(sec: PipeSectionConfig) -> tuple[float, float, float]:
    """Return consistent (length_m, elevation_m, angle_deg) for a section."""
    stype = sec.section_type
    if stype in ("Elbow 90 deg", "Generic fitting (K only)"):
        return 0.0, 0.0, 0.0
    length = float(sec.length_m)
    if stype == "Horizontal":
        return length, 0.0, 0.0
    if stype == "Vertical up":
        return length, length, 90.0
    if stype == "Vertical down":
        return length, -length, -90.0
    # Inclined
    elev = float(sec.elevation_m)
    if abs(elev) > length and length > 0.0:
        elev = math.copysign(length, elev)
    angle = math.degrees(math.asin(max(-1.0, min(1.0, elev / length)))) if length > 0 else float(sec.angle_deg)
    return length, elev, angle


def parse_elevation_profile_csv(
    csv_text: str,
    default_diameter_m: float = 0.15,
    default_wall_thickness_m: float = 0.008,
    default_roughness_m: float = 4.5e-5,
    increments_per_section: int = 10,
) -> list[PipeSectionConfig]:
    """Parse a CSV of (distance_m, elevation_m) points into chained PipeSectionConfig items."""
    reader = csv.reader(io.StringIO(csv_text.strip()))
    points: list[tuple[float, float]] = []
    for row in reader:
        if not row or len(row) < 2:
            continue
        c0, c1 = row[0].strip(), row[1].strip()
        try:
            d = float(c0)
            z = float(c1)
        except ValueError:
            # Skip header row
            continue
        points.append((d, z))

    if len(points) < 2:
        raise ValueError(
            "CSV must contain at least 2 numeric (distance, elevation) rows."
        )

    sections: list[PipeSectionConfig] = []
    for idx in range(len(points) - 1):
        d0, z0 = points[idx]
        d1, z1 = points[idx + 1]
        dx = d1 - d0
        dz = z1 - z0
        if dx < 0:
            raise ValueError(
                f"Distance must be non-decreasing (row {idx + 1}: {d0} -> {d1})."
            )
        length = math.hypot(dx, dz)
        if length <= 1e-9:
            continue
        angle = math.degrees(math.atan2(dz, dx)) if dx > 0 else (90.0 if dz >= 0 else -90.0)
        if abs(dz) <= 1e-6:
            stype = "Horizontal"
        elif abs(angle - 90.0) < 0.1:
            stype = "Vertical up"
        elif abs(angle + 90.0) < 0.1:
            stype = "Vertical down"
        else:
            stype = "Inclined"

        sections.append(
            PipeSectionConfig(
                name=f"Profile Seg {len(sections) + 1}",
                section_type=stype,  # type: ignore[arg-type]
                length_m=round(length, 4),
                diameter_m=default_diameter_m,
                wall_thickness_m=default_wall_thickness_m,
                roughness_m=default_roughness_m,
                angle_deg=round(angle, 3),
                elevation_m=round(dz, 4),
                n_increments=max(1, int(increments_per_section)),
            )
        )

    if not sections:
        raise ValueError("No non-zero-length pipe segments found in CSV.")
    return sections


def run_pipeline_simulation(project: ProjectConfig) -> SimulationResult:
    """Execute chained multiphase pipeline simulation across all ordered sections."""
    cond = project.conditions
    issues = validate_project(project)
    if has_blocking_errors(issues):
        err_msgs = "; ".join(i.message for i in issues if i.level == "error")
        return SimulationResult(
            success=False,
            pipe_model=cond.pipe_model,
            eos=project.fluid.eos,
            error_message=f"Input validation failed: {err_msgs}",
            warnings=issues,
        )

    try:
        jneqsim = get_jneqsim()
        from neqsim.thermo import TPflash

        Stream = jneqsim.process.equipment.stream.Stream

        inlet_fluid = build_neqsim_fluid(
            project.fluid,
            cond.inlet_temperature_k,
            cond.inlet_pressure_pa,
        )
        TPflash(inlet_fluid)
        inlet_fluid.initProperties()

        neqsim_flow_unit = _FLOW_UNIT_TO_NEQSIM.get(cond.flow_unit)
        if neqsim_flow_unit is None:
            raise PipelineSimulationError(f"Unsupported flow unit: {cond.flow_unit!r}")

        current_stream = Stream("inlet", inlet_fluid)
        current_stream.setFlowRate(float(cond.flow_value), neqsim_flow_unit)
        current_stream.run()

        mass_flow_kg_s = float(current_stream.getFlowRate("kg/sec"))
        inlet_p_pa = float(current_stream.getPressure("bara")) * 100_000.0
        inlet_t_k = float(current_stream.getTemperature("K"))

        all_nodes: list[NodeProfilePoint] = []
        section_results: list[SectionResult] = []
        outside_notes: list[str] = [
            "Per-section dP decomposition (friction / gravity / acceleration) is computed outside NeqSim from NeqSim's solved profiles and total section pressure drop.",
            "Elbow and fitting pressure drops (dP_fitting = K * 0.5 * rho_mix * v_mix^2) are computed outside NeqSim and applied as isenthalpic drops via NeqSim ThrottlingValve.",
        ]
        if cond.pipe_model != "PipeBeggsAndBrills":
            outside_notes.append(
                f"{cond.pipe_model} is run via N chained sub-segments; superficial velocities and API RP 14E erosional velocities are computed outside NeqSim from node flashes and cross-sectional area."
            )

        mat_spec = get_material_grades().get(project.design_basis.material_grade)
        steel_k_w_mk = float(mat_spec.k_w_mk) if mat_spec is not None else 45.0
        if cond.thermal_mode == "SPECIFIED_U" and project.insulation.use_multilayer_u:
            outside_notes.append(
                "Multilayer radial U-value (pipe wall, coating, insulation, burial/subsea/wind film) is computed outside NeqSim and passed to PipeBeggsAndBrills SPECIFIED_U."
            )

        cum_distance_m = 0.0
        cum_elevation_m = 0.0
        prev_pipe_diameter_m: float | None = None
        single_phase_flags: set[str] = set()
        ThrottlingValve = jneqsim.process.equipment.valve.ThrottlingValve
        node_flash_cache: dict[tuple[int, int], dict[str, Any]] = {}
        node_work_state: dict[str, Any] = {}

        for idx, sec in enumerate(project.sections):
            is_fitting = sec.section_type in ("Elbow 90 deg", "Generic fitting (K only)")
            if is_fitting:
                upstream_pipe_nodes = [n for n in all_nodes if n.flow_regime != "FITTING"]
                upstream_holdup = (
                    upstream_pipe_nodes[-1].liquid_holdup if upstream_pipe_nodes else None
                )
                sec_res, fitting_nodes, current_stream = _run_fitting_section(
                    idx=idx,
                    sec=sec,
                    inlet_stream=current_stream,
                    mass_flow_kg_s=mass_flow_kg_s,
                    cum_distance_m=cum_distance_m,
                    cum_elevation_m=cum_elevation_m,
                    erosional_c=cond.erosional_c_factor,
                    upstream_holdup=upstream_holdup,
                    fitting_k_method=cond.fitting_k_method,
                    use_chisholm=bool(getattr(cond, "use_chisholm_two_phase_fittings", False)),
                    flash_cache=node_flash_cache,
                    work_state=node_work_state,
                )
                section_results.append(sec_res)
                all_nodes.extend(fitting_nodes)
            else:
                # Apply sudden expansion / contraction transition loss if consecutive pipe IDs differ
                if prev_pipe_diameter_m is not None:
                    k_tr, lbl_tr = compute_diameter_transition_k(prev_pipe_diameter_m, sec.diameter_m)
                    if k_tr > 1e-6:
                        p_tr_in_bar = float(current_stream.getPressure("bara"))
                        t_tr_in_k = float(current_stream.getTemperature("K"))
                        tr_snap = _flash_node_fluid(
                            current_stream.getFluid(),
                            t_tr_in_k,
                            p_tr_in_bar * 1e5,
                            flash_cache=node_flash_cache,
                            work_state=node_work_state,
                        )
                        d_small = min(prev_pipe_diameter_m, sec.diameter_m)
                        a_small = math.pi * (d_small ** 2) / 4.0
                        v_small = mass_flow_kg_s / max(1e-9, tr_snap["rho_mix"] * a_small)
                        dp_tr_bar = (k_tr * 0.5 * tr_snap["rho_mix"] * (v_small ** 2)) / 100_000.0
                        if dp_tr_bar > 1e-6 and p_tr_in_bar - dp_tr_bar > 0.02:
                            tr_valve = ThrottlingValve(f"dim_trans_{idx}", current_stream)
                            tr_valve.setOutletPressure(p_tr_in_bar - dp_tr_bar, "bara")
                            tr_valve.run()
                            current_stream = tr_valve.getOutletStream()
                            p_tr_out_pa = float(current_stream.getPressure("bara")) * 100_000.0
                            t_tr_out_k = float(current_stream.getTemperature("K"))
                            dp_tr_pa = (p_tr_in_bar * 1e5) - p_tr_out_pa
                            tr_msg = (
                                f"{lbl_tr} upstream of '{sec.name}': K={k_tr:.3f}, dP={dp_tr_bar:.4f} bar "
                                "(Borda-Carnot/Idelchik outside NeqSim)."
                            )
                            outside_notes.append(tr_msg)
                            section_results.append(
                                SectionResult(
                                    index=idx,
                                    name=f"Transition -> {sec.name}",
                                    section_type="Diameter Transition",
                                    length_m=0.0,
                                    elevation_m=0.0,
                                    diameter_m=d_small,
                                    dp_total_pa=dp_tr_pa,
                                    dp_pct=0.0,
                                    dp_friction_pa=0.0,
                                    dp_gravity_pa=0.0,
                                    dp_accel_pa=0.0,
                                    dp_fitting_pa=dp_tr_pa,
                                    p_in_pa=p_tr_in_bar * 1e5,
                                    p_out_pa=p_tr_out_pa,
                                    t_in_k=t_tr_in_k,
                                    t_out_k=t_tr_out_k,
                                    max_holdup=0.0,
                                    avg_holdup=0.0,
                                    dominant_regime="FITTING",
                                    v_mix_max_m_s=v_small,
                                    v_sg_max_m_s=0.0,
                                    v_sl_max_m_s=0.0,
                                    notes=[tr_msg],
                                )
                            )
                prev_pipe_diameter_m = sec.diameter_m

                sec_res, pipe_nodes, current_stream, dz, dl = _run_pipe_section(
                    idx=idx,
                    sec=sec,
                    inlet_stream=current_stream,
                    mass_flow_kg_s=mass_flow_kg_s,
                    cum_distance_m=cum_distance_m,
                    cum_elevation_m=cum_elevation_m,
                    cond=cond,
                    insulation=project.insulation,
                    steel_k_w_mk=steel_k_w_mk,
                    flash_cache=node_flash_cache,
                    work_state=node_work_state,
                    warnings_out=issues,
                )
                cum_distance_m += dl
                cum_elevation_m += dz
                section_results.append(sec_res)
                # Avoid duplicate boundary node at exact same distance unless first section
                if all_nodes and pipe_nodes:
                    all_nodes.extend(pipe_nodes[1:])
                else:
                    all_nodes.extend(pipe_nodes)

            for n in all_nodes:
                if n.n_phases == 1:
                    if n.liquid_holdup <= 1e-6:
                        single_phase_flags.add("gas")
                    elif n.liquid_holdup >= 1.0 - 1e-6:
                        single_phase_flags.add("liquid")

        outlet_p_pa = float(current_stream.getPressure("bara")) * 100_000.0
        outlet_t_k = float(current_stream.getTemperature("K"))
        total_dp_pa = inlet_p_pa - outlet_p_pa

        # Compute % of total dP per section safely
        for sr in section_results:
            sr.dp_pct = (
                (sr.dp_total_pa / total_dp_pa * 100.0)
                if abs(total_dp_pa) > 1e-6
                else 0.0
            )

        # KPI summaries (compute max liquid holdup from pipe nodes only; fittings have zero length)
        if all_nodes:
            pipe_nodes = [n for n in all_nodes if n.flow_regime != "FITTING"]
            hl_candidates = pipe_nodes if pipe_nodes else all_nodes
            max_hl_node = max(hl_candidates, key=lambda n: n.liquid_holdup)
            max_holdup = max_hl_node.liquid_holdup
            max_holdup_dist = max_hl_node.distance_m
            regimes = [
                n.flow_regime
                for n in all_nodes
                if n.flow_regime not in ("FITTING", "UNKNOWN", "")
            ]
            dominant_regime = (
                Counter(regimes).most_common(1)[0][0]
                if regimes
                else (section_results[0].dominant_regime if section_results else "N/A")
            )
        else:
            max_holdup = 0.0
            max_holdup_dist = 0.0
            dominant_regime = "N/A"

        ratios = [
            sr.erosional_ratio
            for sr in section_results
            if sr.erosional_ratio is not None
        ]
        max_erosional_ratio = max(ratios) if ratios else None
        mach_vals = [n.mach_number for n in all_nodes if n.mach_number is not None]
        max_mach_number = max(mach_vals) if mach_vals else None

        single_phase_msg = None
        if all_nodes and all(n.n_phases == 1 for n in all_nodes):
            if single_phase_flags == {"gas"}:
                single_phase_msg = "Single-phase gas flow throughout pipeline (liquid holdup = 0.0)."
            elif single_phase_flags == {"liquid"}:
                single_phase_msg = "Single-phase liquid flow throughout pipeline (liquid holdup = 1.0)."
            else:
                single_phase_msg = "Single-phase flow detected across pipeline nodes."

        result = SimulationResult(
            success=True,
            pipe_model=cond.pipe_model,
            eos=project.fluid.eos,
            inlet_pressure_pa=inlet_p_pa,
            outlet_pressure_pa=outlet_p_pa,
            total_dp_pa=total_dp_pa,
            inlet_temperature_k=inlet_t_k,
            outlet_temperature_k=outlet_t_k,
            total_length_m=cum_distance_m,
            total_elevation_m=cum_elevation_m,
            mass_flow_kg_s=mass_flow_kg_s,
            max_holdup=max_holdup,
            max_holdup_distance_m=max_holdup_dist,
            dominant_flow_regime=dominant_regime,
            max_erosional_ratio=max_erosional_ratio,
            max_mach_number=max_mach_number,
            single_phase_message=single_phase_msg,
            sections=section_results,
            nodes=all_nodes,
            warnings=issues,
            outside_neqsim_notes=outside_notes,
        )
        result.warnings.extend(append_post_run_warnings(result))
        return result

    except Exception as exc:
        tb = traceback.format_exc()
        logger.exception("Pipeline simulation failed: %s", exc)
        return SimulationResult(
            success=False,
            pipe_model=cond.pipe_model,
            eos=project.fluid.eos,
            error_message=(
                "Line cannot deliver this rate: pressure falls to zero before the outlet. "
                "Reduce rate or length, or raise inlet pressure or diameter."
                if "Non-positive pipeline pressure" in str(exc) or "Outlet pressure is negative" in str(exc)
                else str(exc)
            ),
            error_details=tb,
            warnings=issues,
        )


def _run_fitting_section(
    idx: int,
    sec: PipeSectionConfig,
    inlet_stream: Any,
    mass_flow_kg_s: float,
    cum_distance_m: float,
    cum_elevation_m: float,
    erosional_c: float,
    upstream_holdup: float | None = None,
    fitting_k_method: str = "Crane",
    use_chisholm: bool = False,
    flash_cache: dict[tuple[int, int], dict[str, Any]] | None = None,
    work_state: dict[str, Any] | None = None,
) -> tuple[SectionResult, list[NodeProfilePoint], Any]:
    """Compute dP_fitting = K * 0.5 * rho_mix * v_mix^2 outside NeqSim and apply via ThrottlingValve."""
    jneqsim = get_jneqsim()
    ThrottlingValve = jneqsim.process.equipment.valve.ThrottlingValve

    p_in_bara = float(inlet_stream.getPressure("bara"))
    p_in_pa = p_in_bara * 100_000.0
    t_in_k = float(inlet_stream.getTemperature("K"))

    inlet_snap = _flash_node_fluid(
        inlet_stream.getFluid(), t_in_k, p_in_pa, flash_cache=flash_cache, work_state=work_state
    )
    rho_mix = inlet_snap["rho_mix"] if inlet_snap["rho_mix"] > 0 else 1.0
    mu_mix = max(1e-7, inlet_snap["mu_mix"])
    area = math.pi * (sec.diameter_m ** 2) / 4.0
    v_mix = mass_flow_kg_s / (rho_mix * area) if area > 0 else 0.0
    re_node = (rho_mix * v_mix * sec.diameter_m) / mu_mix

    eff_k = float(sec.k_minor)
    if sec.fitting_label and sec.fitting_label != "Custom K" and fitting_k_method in ("Hooper 2-K", "Darby 3-K"):
        eff_k = compute_fitting_k(
            InlineFittingSpec(fitting_label=sec.fitting_label, k_method=fitting_k_method),  # type: ignore[arg-type]
            re_node,
            sec.diameter_m,
            default_method=fitting_k_method,
        )

    is_bend_90 = (sec.section_type == "Elbow 90 deg") or ("90 deg" in (sec.fitting_label or "").lower())
    r_over_d = 1.5 if "1.5" in (sec.fitting_label or "") else 1.0
    g_mf = float(inlet_snap.get("gas_mass_frac", 0.0))
    if use_chisholm and inlet_snap.get("n_phases", 1) >= 2 and 0.0 < g_mf < 1.0:
        dp_fit_pa = compute_chisholm_two_phase_fitting_dp(
            eff_k,
            mass_flow_kg_s,
            area,
            inlet_snap.get("rho_gas"),
            inlet_snap.get("rho_liq"),
            g_mf,
            r_over_d=r_over_d,
            is_bend_90=is_bend_90,
        )
    else:
        dp_fit_pa = max(0.0, eff_k) * 0.5 * rho_mix * (v_mix ** 2)
    dp_fit_bar = dp_fit_pa / 100_000.0
    p_out_bara = p_in_bara - dp_fit_bar
    if p_out_bara <= 0.01:
        raise PipelineSimulationError(
            f"Pressure dropped to {p_out_bara:.4f} bara (<= 0.01 bara) across fitting "
            f"{sec.name!r} (dP_fitting = {dp_fit_bar:.3f} bar). Increase inlet pressure or diameter."
        )

    if dp_fit_bar > 1e-7:
        valve = ThrottlingValve(f"fitting_{idx}", inlet_stream)
        valve.setOutletPressure(p_out_bara, "bara")
        valve.run()
        out_stream = valve.getOutletStream()
    else:
        out_stream = inlet_stream

    p_out_pa = float(out_stream.getPressure("bara")) * 100_000.0
    t_out_k = float(out_stream.getTemperature("K"))
    out_snap = _flash_node_fluid(
        out_stream.getFluid(), t_out_k, p_out_pa, flash_cache=flash_cache, work_state=work_state
    )
    rho_out_mix = out_snap["rho_mix"] if out_snap["rho_mix"] > 0 else rho_mix
    v_mix_out = mass_flow_kg_s / (rho_out_mix * area) if area > 0 else 0.0

    v_e = compute_api_rp_14e_erosional_velocity(erosional_c, rho_out_mix)
    er = (v_mix_out / v_e) if (v_e and v_e > 0) else None

    if upstream_holdup is not None:
        holdup = max(0.0, min(1.0, float(upstream_holdup)))
        holdup_note = "carried from upstream pipe (computed outside NeqSim)"
        fit_notes = [
            f"Fitting K={sec.k_minor:.3g}: dP_fitting={dp_fit_bar:.4f} bar (computed outside NeqSim, applied via isenthalpic ThrottlingValve). Holdup carried from upstream pipe node."
        ]
    else:
        holdup = _infer_holdup_from_flash(out_snap)
        holdup_note = "no-slip estimate (computed outside NeqSim)"
        fit_notes = [
            f"Fitting K={sec.k_minor:.3g}: dP_fitting={dp_fit_bar:.4f} bar (computed outside NeqSim, applied via isenthalpic ThrottlingValve). Holdup is a no-slip estimate (Q_liq / (Q_liq + Q_gas), computed outside NeqSim)."
        ]

    node = NodeProfilePoint(
        distance_m=cum_distance_m,
        elevation_m=cum_elevation_m,
        section_index=idx,
        section_name=sec.name,
        section_type=sec.section_type,
        pressure_pa=p_out_pa,
        temperature_k=t_out_k,
        liquid_holdup=holdup,
        holdup_computed_outside_neqsim=True,
        holdup_note=holdup_note,
        flow_regime="FITTING",
        v_mix_m_s=v_mix_out,
        v_sg_m_s=out_snap["v_sg_est"](mass_flow_kg_s, area),
        v_sl_m_s=out_snap["v_sl_est"](mass_flow_kg_s, area),
        velocities_computed_outside_neqsim=True,
        rho_mix_kg_m3=out_snap["rho_mix"],
        mu_mix_pa_s=out_snap["mu_mix"],
        n_phases=out_snap["n_phases"],
        phase_frac_gas=out_snap["frac_gas"],
        phase_frac_oil=out_snap["frac_oil"],
        phase_frac_aq=out_snap["frac_aq"],
        rho_gas_kg_m3=out_snap["rho_gas"],
        rho_oil_kg_m3=out_snap["rho_oil"],
        rho_aq_kg_m3=out_snap["rho_aq"],
        mu_gas_pa_s=out_snap["mu_gas"],
        mu_oil_pa_s=out_snap["mu_oil"],
        mu_aq_pa_s=out_snap["mu_aq"],
        phase_comp_x=out_snap["comp_x"],
        flash_warning=out_snap["warning"],
    )

    sec_res = SectionResult(
        index=idx,
        name=sec.name,
        section_type=sec.section_type,
        length_m=0.0,
        elevation_m=0.0,
        diameter_m=sec.diameter_m,
        dp_total_pa=p_in_pa - p_out_pa,
        dp_pct=0.0,
        dp_friction_pa=0.0,
        dp_gravity_pa=0.0,
        dp_accel_pa=0.0,
        dp_fitting_pa=p_in_pa - p_out_pa,
        dp_decomp_computed_outside_neqsim=True,
        p_in_pa=p_in_pa,
        p_out_pa=p_out_pa,
        t_in_k=t_in_k,
        t_out_k=t_out_k,
        avg_holdup=holdup,
        max_holdup=holdup,
        dominant_regime="FITTING",
        v_mix_max_m_s=max(v_mix, v_mix_out),
        v_sg_max_m_s=node.v_sg_m_s,
        v_sl_max_m_s=node.v_sl_m_s,
        v_erosional_m_s=v_e,
        erosional_ratio=er,
        erosional_computed_outside_neqsim=True,
        notes=fit_notes,
    )
    return sec_res, [node], out_stream


def _resolve_gnielinski_internal_h(
    idx: int,
    sec: PipeSectionConfig,
    inlet_stream: Any,
    insulation: InsulationConfig | None,
    mass_flow_kg_s: float,
    area: float,
    warnings_out: list[ValidationIssue] | None,
) -> float | None:
    """Compute Gnielinski internal heat-transfer coefficient or warn and return None."""
    if not getattr(insulation, "use_gnielinski_internal_h", False):
        return None
    try:
        in_fl = inlet_stream.getFluid()
        rho_in = max(0.05, float(in_fl.getDensity("kg/m3")))
        mu_in = max(1e-7, float(in_fl.getViscosity("kg/msec")))
        cp_in = max(100.0, float(in_fl.getCp("J/kgK")))
        k_in = max(1e-3, float(in_fl.getThermalConductivity("W/mK")))
        v_in = (mass_flow_kg_s / (rho_in * area)) if area > 0.0 else 0.0
        return compute_gnielinski_internal_h(
            (rho_in * v_in * sec.diameter_m) / mu_in,
            (cp_in * mu_in) / k_in,
            k_in,
            sec.diameter_m,
        )
    except (ZeroDivisionError, ValueError, OverflowError) as exc:
        msg = (
            f"Section {idx + 1} ({sec.name}): Gnielinski internal heat-transfer calculation failed "
            f"({exc}); using default internal film coefficient."
        )
        logger.warning("%s", msg)
        if warnings_out is not None:
            warnings_out.append(ValidationIssue(level="warning", category="Thermal", message=msg))
        return None


def _run_pipe_section(
    idx: int,
    sec: PipeSectionConfig,
    inlet_stream: Any,
    mass_flow_kg_s: float,
    cum_distance_m: float,
    cum_elevation_m: float,
    cond: Any,
    insulation: InsulationConfig | None = None,
    steel_k_w_mk: float = 45.0,
    flash_cache: dict[tuple[int, int], dict[str, Any]] | None = None,
    work_state: dict[str, Any] | None = None,
    warnings_out: list[ValidationIssue] | None = None,
) -> tuple[SectionResult, list[NodeProfilePoint], Any, float, float]:
    """Run one straight/inclined/vertical pipe section using the chosen NeqSim correlation."""
    jneqsim = get_jneqsim()
    ThrottlingValve = jneqsim.process.equipment.valve.ThrottlingValve

    length_m, elev_m, angle_deg = resolve_section_geometry(sec)
    n_inc = max(1, int(sec.n_increments))
    if cond.adaptive_increments and length_m > 0.0:
        n_adapt = max(12, int(round(length_m / 25.0)) + (10 if abs(angle_deg) > 10.0 else 0))
        n_inc = max(n_inc, min(60, n_adapt))
    area = math.pi * (sec.diameter_m ** 2) / 4.0

    p_in_pa = float(inlet_stream.getPressure("bara")) * 100_000.0
    t_in_k = float(inlet_stream.getTemperature("K"))
    notes: list[str] = []

    if cond.pipe_model == "TwoFluidPipe" and is_hosted_env() and n_inc > HOSTED_TWO_FLUID_MAX_CELLS:
        n_inc = HOSTED_TWO_FLUID_MAX_CELLS
        notes.append(f"Hosted server: Two-Fluid cells capped at {HOSTED_TWO_FLUID_MAX_CELLS}.")

    if cond.pipe_model == "PipeBeggsAndBrills":
        PipeCls = jneqsim.process.equipment.pipeline.PipeBeggsAndBrills
        pipe = PipeCls(f"sec_{idx}_{sec.name}", inlet_stream)
        pipe.setDiameter(float(sec.diameter_m))
        pipe.setLength(float(length_m))
        pipe.setElevation(float(elev_m))
        pipe.setAngle(float(angle_deg))
        pipe.setThickness(float(sec.wall_thickness_m))
        pipe.setPipeWallRoughness(float(sec.roughness_m))
        pipe.setNumberOfIncrements(n_inc)

        mode_enum = PipeCls.HeatTransferMode
        if cond.thermal_mode == "ADIABATIC":
            pipe.setHeatTransferMode(mode_enum.ADIABATIC)
            pipe.setIncludeJouleThomsonEffect(True)
        elif cond.thermal_mode == "ISOTHERMAL":
            pipe.setHeatTransferMode(mode_enum.ISOTHERMAL)
        else:
            pipe.setHeatTransferMode(mode_enum.SPECIFIED_U)
            eff_amb_k = (
                float(sec.ambient_temperature_override_k)
                if sec.ambient_temperature_override_k is not None
                else float(cond.ambient_temperature_k)
            )
            eff_u = float(cond.u_value_w_m2k)
            if insulation is not None and insulation.use_multilayer_u:
                h_in_ov = _resolve_gnielinski_internal_h(
                    idx, sec, inlet_stream, insulation, mass_flow_kg_s, area, warnings_out
                )
                th = compute_multilayer_u(
                    insulation, sec, steel_conductivity_w_mk=steel_k_w_mk, internal_h_override_w_m2k=h_in_ov
                )
                eff_u = float(th.u_for_neqsim_w_m2k)
                notes.append(
                    f"Multilayer radial U={eff_u:.2f} W/(m2*K) (inside-area basis"
                    + (f", Gnielinski h_in={h_in_ov:.1f}" if h_in_ov is not None else "")
                    + f") and Tamb={eff_amb_k - 273.15:.1f} C applied."
                )
            elif sec.ambient_temperature_override_k is not None:
                notes.append(f"Section ambient temperature override Tamb={eff_amb_k - 273.15:.1f} C applied.")
            pipe.setConstantSurfaceTemperature(eff_amb_k - 273.15, "C")
            pipe.setHeatTransferCoefficient(eff_u)
            pipe.setIncludeJouleThomsonEffect(True)

        pipe.run()
        out_stream = pipe.getOutletStream()

        raw_len = [float(x) for x in pipe.getLengthProfile()]
        n_pts = len(raw_len)
        if n_pts == 0:
            raise PipelineSimulationError(
                f"Section {sec.name!r}: NeqSim returned an empty length profile."
            )

        raw_elev = [float(x) for x in pipe.getElevationProfile()]
        raw_p_pa = [float(x) * 100_000.0 for x in pipe.getPressureProfile()]

        raw_t_all = [float(x) for x in pipe.getTemperatureProfile()]
        if cond.thermal_mode == "ISOTHERMAL" and len(raw_t_all) == 1 and n_pts > 1:
            raw_t_k = [raw_t_all[0]] * n_pts
        else:
            raw_t_k = raw_t_all

        raw_hl = _trim_trailing_duplicate([float(x) for x in pipe.getLiquidHoldupProfile()], n_pts)
        raw_reg = [str(x) for x in pipe.getFlowRegimeProfileList()]
        raw_vsl = [float(x) for x in pipe.getLiquidSuperficialVelocityProfile()]
        raw_vsg = [float(x) for x in pipe.getGasSuperficialVelocityProfile()]
        raw_vmix = [float(x) for x in pipe.getMixtureSuperficialVelocityProfile()]
        raw_rhom = _trim_trailing_duplicate([float(x) for x in pipe.getMixtureDensityProfile()], n_pts)
        # Verified at runtime: PipeBeggsAndBrills.getMixtureViscosityProfile() returns cP (mPa*s)
        raw_mum = _trim_trailing_duplicate([float(x) * 1e-3 for x in pipe.getMixtureViscosityProfile()], n_pts)

        _validate_profile_lengths(
            sec.name,
            n_pts,
            {
                "elevation": raw_elev,
                "pressure": raw_p_pa,
                "temperature": raw_t_k,
                "liquid_holdup": raw_hl,
                "flow_regime": raw_reg,
                "liquid_superficial_velocity": raw_vsl,
                "gas_superficial_velocity": raw_vsg,
                "mixture_superficial_velocity": raw_vmix,
                "mixture_density": raw_rhom,
                "mixture_viscosity": raw_mum,
            },
        )
        base_fl_bb = inlet_stream.getFluid()
        raw_rho_grav = [
            _compute_slip_density(
                _flash_node_fluid(
                    base_fl_bb,
                    raw_t_k[j],
                    raw_p_pa[j],
                    flash_cache=flash_cache,
                    work_state=work_state,
                ),
                raw_hl[j],
            )
            for j in range(n_pts)
        ]

        dp_neqsim_pa = float(pipe.getPressureDrop()) * 100_000.0
        rho_ref = raw_rhom[-1] if raw_rhom else 0.0
        v_erosional = compute_api_rp_14e_erosional_velocity(cond.erosional_c_factor, rho_ref)
        erosional_outside = True
        hl_outside = False
        vel_outside = False
    elif cond.pipe_model == "TwoFluidPipe":
        PipeCls = jneqsim.process.equipment.pipeline.TwoFluidPipe
        pipe = PipeCls(f"sec_{idx}_{sec.name}", inlet_stream)
        pipe.setDiameter(float(sec.diameter_m))
        pipe.setLength(float(length_m))
        pipe.setElevation(float(elev_m))
        pipe.setAngle(float(angle_deg))
        pipe.setRoughness(float(sec.roughness_m))
        pipe.setNumberOfSections(n_inc)
        face_elevs = [float(elev_m) * (k / n_inc) for k in range(n_inc + 1)]
        pipe.setCellFaceElevationProfile(jpype.JDouble[:](face_elevs))
        pipe.setCalculateSteadyState(True)
        pipe.setEnableJouleThomson(True)

        eff_amb_k = (
            float(sec.ambient_temperature_override_k)
            if sec.ambient_temperature_override_k is not None
            else float(cond.ambient_temperature_k)
        )
        if cond.thermal_mode == "ADIABATIC":
            pipe.setAdiabatic(True)
        elif cond.thermal_mode == "ISOTHERMAL":
            pipe.setHeatTransferCoefficient(0.0)
            pipe.setAdiabatic(True)
        else:
            eff_u = float(cond.u_value_w_m2k)
            if insulation is not None and insulation.use_multilayer_u:
                h_in_ov = _resolve_gnielinski_internal_h(
                    idx, sec, inlet_stream, insulation, mass_flow_kg_s, area, warnings_out
                )
                eff_u = float(
                    compute_multilayer_u(
                        insulation, sec, steel_conductivity_w_mk=steel_k_w_mk, internal_h_override_w_m2k=h_in_ov
                    ).u_for_neqsim_w_m2k
                )
            pipe.setAdiabatic(False)
            pipe.setAmbientTemperature(eff_amb_k)
            pipe.setSurfaceTemperature(eff_amb_k, "K")
            pipe.setHeatTransferCoefficient(eff_u)

        pipe.run()
        out_stream = pipe.getOutletStream()
        p_out_tf_pa = float(out_stream.getPressure("bara")) * 100_000.0
        t_out_tf_k = float(out_stream.getTemperature("K"))
        dp_neqsim_pa = p_in_pa - p_out_tf_pa

        cell_pos = [float(x) for x in pipe.getPositionProfile()]
        raw_cell_elev = list(pipe.getElevationProfile() or [])
        cell_elev = (
            [float(x) for x in raw_cell_elev]
            if len(raw_cell_elev) == len(cell_pos)
            else [elev_m * (xp / max(1e-6, length_m)) for xp in cell_pos]
        )
        cell_p_pa = [float(x) for x in pipe.getPressureProfile()]
        cell_t_k = [t_in_k for _ in cell_pos] if cond.thermal_mode == "ISOTHERMAL" else [float(x) for x in pipe.getTemperatureProfile()]
        cell_hl = [max(0.0, min(1.0, float(x))) for x in pipe.getLiquidHoldupProfile()]
        raw_cell_reg = list(pipe.getFlowRegimeProfile() or [])
        cell_reg = [str(x) for x in raw_cell_reg] if len(raw_cell_reg) == len(cell_pos) else ["SINGLE_PHASE"] * len(cell_pos)

        # Build continuous boundary-to-boundary spatial profile [0.0, cell centers..., L]
        in_snap = _flash_node_fluid(inlet_stream.getFluid(), t_in_k, p_in_pa, flash_cache=flash_cache, work_state=work_state)
        out_snap = _flash_node_fluid(out_stream.getFluid(), t_out_tf_k, p_out_tf_pa, flash_cache=flash_cache, work_state=work_state)
        hl_in0 = cell_hl[0] if cell_hl else _infer_holdup_from_flash(in_snap)
        hl_out0 = cell_hl[-1] if cell_hl else _infer_holdup_from_flash(out_snap)
        reg_in0 = cell_reg[0] if cell_reg else "SINGLE_PHASE"
        reg_out0 = cell_reg[-1] if cell_reg else "SINGLE_PHASE"

        raw_len = [0.0] + cell_pos + [length_m]
        raw_elev = [0.0] + cell_elev + [elev_m]
        raw_p_pa = [p_in_pa] + cell_p_pa + [p_out_tf_pa]
        raw_t_k = [t_in_k] + cell_t_k + [t_out_tf_k]
        raw_hl = [hl_in0] + cell_hl + [hl_out0]
        raw_reg = [reg_in0] + cell_reg + [reg_out0]

        raw_rhom, raw_mum, raw_vsl, raw_vsg, raw_vmix, raw_rho_grav = [], [], [], [], [], []
        base_fl = inlet_stream.getFluid()
        for j in range(len(raw_len)):
            sn = _flash_node_fluid(base_fl, raw_t_k[j], raw_p_pa[j], flash_cache=flash_cache, work_state=work_state)
            raw_rhom.append(sn["rho_mix"])
            raw_mum.append(sn["mu_mix"])
            raw_rho_grav.append(_compute_slip_density(sn, raw_hl[j]))
            vsl_j = sn["v_sl_est"](mass_flow_kg_s, area)
            vsg_j = sn["v_sg_est"](mass_flow_kg_s, area)
            raw_vsl.append(vsl_j)
            raw_vsg.append(vsg_j)
            raw_vmix.append(vsl_j + vsg_j)

        rho_ref = raw_rhom[-1] if raw_rhom else 0.0
        v_erosional = compute_api_rp_14e_erosional_velocity(cond.erosional_c_factor, rho_ref)
        erosional_outside = True
        hl_outside = False
        vel_outside = True
        notes.append(f"TwoFluidPipe (mechanistic two-fluid model, {len(cell_pos)} sections) solved in NeqSim.")
    elif cond.pipe_model == "PipeGray":
        # PipeGray: sub-segment into n_inc chained segments
        PipeCls = getattr(jneqsim.process.equipment.pipeline, cond.pipe_model)
        eff_amb_k = (
            float(sec.ambient_temperature_override_k)
            if sec.ambient_temperature_override_k is not None
            else float(cond.ambient_temperature_k)
        )
        eff_u = (
            float(compute_multilayer_u(insulation, sec, steel_conductivity_w_mk=steel_k_w_mk).u_for_neqsim_w_m2k)
            if (insulation is not None and insulation.use_multilayer_u)
            else float(cond.u_value_w_m2k)
        )
        notes.append(f"PipeGray solved across {n_inc} chained NeqSim sub-segments (velocities computed outside NeqSim).")
        dl_seg = length_m / n_inc
        dz_seg = elev_m / n_inc
        raw_len = [0.0]
        raw_elev = [0.0]
        raw_p_pa = [p_in_pa]
        raw_t_k = [t_in_k]
        raw_hl = []
        raw_reg = []
        raw_vsl = []
        raw_vsg = []
        raw_vmix = []
        raw_rhom = []
        raw_mum = []
        raw_rho_grav = []

        sub_stream = inlet_stream
        inlet_snap = _flash_node_fluid(sub_stream.getFluid(), t_in_k, p_in_pa, flash_cache=flash_cache, work_state=work_state)
        raw_rhom.append(inlet_snap["rho_mix"])
        raw_mum.append(inlet_snap["mu_mix"])
        raw_vsl.append(inlet_snap["v_sl_est"](mass_flow_kg_s, area))
        raw_vsg.append(inlet_snap["v_sg_est"](mass_flow_kg_s, area))
        raw_vmix.append(raw_vsl[-1] + raw_vsg[-1])

        dp_neqsim_pa = 0.0
        for k in range(n_inc):
            sub_pipe = PipeCls(f"sec_{idx}_sub_{k}", sub_stream)
            sub_pipe.setDiameter(float(sec.diameter_m))
            sub_pipe.setLength(float(dl_seg))
            sub_pipe.setElevation(float(dz_seg))
            sub_pipe.setPipeWallRoughness(float(sec.roughness_m))
            if hasattr(sub_pipe, "setNumberOfIncrements"):
                sub_pipe.setNumberOfIncrements(1)
            if cond.pipe_model == "PipeGray":
                if cond.thermal_mode == "ADIABATIC":
                    sub_pipe.setAdiabatic(True)
                elif cond.thermal_mode == "SPECIFIED_U":
                    sub_pipe.setAdiabatic(False)
                    sub_pipe.setAmbientTemperature(eff_amb_k)
                    sub_pipe.setHeatTransferCoefficient(eff_u)
            sub_pipe.run()

            sub_out = sub_pipe.getOutletStream()
            sub_p_pa = float(sub_out.getPressure("bara")) * 100_000.0
            sub_t_k = float(sub_out.getTemperature("K"))
            dp_neqsim_pa += float(sub_pipe.getPressureDrop()) * 100_000.0

            hl_val = max(0.0, min(1.0, _safe_float(sub_pipe.getLiquidHoldup(), _infer_holdup_from_flash(inlet_snap))))
            reg_val = str(sub_pipe.getFlowRegime())
            if k == 0:
                raw_hl.append(hl_val)
                raw_reg.append(reg_val)
                raw_rho_grav.append(_compute_slip_density(inlet_snap, hl_val))

            raw_len.append((k + 1) * dl_seg)
            raw_elev.append((k + 1) * dz_seg)
            raw_p_pa.append(sub_p_pa)
            raw_t_k.append(sub_t_k)
            raw_hl.append(hl_val)
            raw_reg.append(reg_val)

            snap_k = _flash_node_fluid(sub_out.getFluid(), sub_t_k, sub_p_pa, flash_cache=flash_cache, work_state=work_state)
            raw_rhom.append(snap_k["rho_mix"])
            raw_mum.append(snap_k["mu_mix"])
            raw_rho_grav.append(_compute_slip_density(snap_k, hl_val))
            v_sl_k = snap_k["v_sl_est"](mass_flow_kg_s, area)
            v_sg_k = snap_k["v_sg_est"](mass_flow_kg_s, area)
            raw_vsl.append(v_sl_k)
            raw_vsg.append(v_sg_k)
            raw_vmix.append(v_sl_k + v_sg_k)
            sub_stream = sub_out

        out_stream = sub_stream
        rho_out_ref = raw_rhom[-1] if raw_rhom else 0.0
        v_erosional = compute_api_rp_14e_erosional_velocity(cond.erosional_c_factor, rho_out_ref)
        erosional_outside = True
        hl_outside = False
        vel_outside = True
    else:
        raise PipelineSimulationError(f"Unsupported pipe model {cond.pipe_model!r}.")

    # Verify outlet pressure validity
    p_out_pipe_pa = float(out_stream.getPressure("bara")) * 100_000.0
    if p_out_pipe_pa <= 1_000.0:
        raise PipelineSimulationError(
            f"Outlet pressure in section {sec.name!r} fell to {p_out_pipe_pa/1e5:.4f} bar. "
            "Increase inlet pressure, enlarge diameter, or reduce flow rate/length."
        )

    floor_pa = SOLVER_FLOOR_PA.get(cond.pipe_model)
    if floor_pa is not None and p_out_pipe_pa <= floor_pa * 1.001:
        raise PipelineSimulationError(
            f"Line cannot deliver this rate: section {sec.name!r} reached the solver pressure floor "
            f"({floor_pa / 1e5:.1f} bara). Reduce rate or length, or raise inlet pressure or diameter."
        )

    # Optional minor loss K + inline section fittings (computed outside NeqSim)
    rho_end = raw_rhom[-1] if raw_rhom else 1.0
    mu_end = raw_mum[-1] if raw_mum else 1.8e-5
    v_end = raw_vmix[-1] if raw_vmix else 0.0
    re_end = (rho_end * v_end * sec.diameter_m) / max(1e-7, mu_end)
    k_inline = sum(
        compute_fitting_k(fit, re_end, sec.diameter_m, default_method=cond.fitting_k_method)
        for fit in sec.inline_fittings
    )
    k_total_minor = float(sec.k_minor) + k_inline
    dp_fitting_pa = 0.0
    if k_total_minor > 0.0:
        if getattr(cond, "use_chisholm_two_phase_fittings", False):
            end_snap = _flash_node_fluid(
                out_stream.getFluid(), float(raw_t_k[-1]), float(raw_p_pa[-1]), flash_cache=flash_cache, work_state=work_state
            )
            g_mf_end = float(end_snap.get("gas_mass_frac", 0.0))
            if end_snap.get("n_phases", 1) >= 2 and 0.0 < g_mf_end < 1.0:
                has_90 = any("90 deg" in (fit.fitting_label or "").lower() for fit in sec.inline_fittings)
                dp_fitting_pa = compute_chisholm_two_phase_fitting_dp(
                    k_total_minor,
                    mass_flow_kg_s,
                    area,
                    end_snap.get("rho_gas"),
                    end_snap.get("rho_liq"),
                    g_mf_end,
                    is_bend_90=has_90,
                )
            else:
                dp_fitting_pa = k_total_minor * 0.5 * rho_end * (v_end ** 2)
        else:
            dp_fitting_pa = k_total_minor * 0.5 * rho_end * (v_end ** 2)
        p_after_fit_bar = (p_out_pipe_pa - dp_fitting_pa) / 100_000.0
        if p_after_fit_bar <= 0.01:
            raise PipelineSimulationError(
                f"Pressure dropped below 0.01 bara across minor-loss K={k_total_minor:.2f} at outlet of {sec.name!r}."
            )
        valve = ThrottlingValve(f"sec_{idx}_minor_k", out_stream)
        valve.setOutletPressure(p_after_fit_bar, "bara")
        valve.run()
        out_stream = valve.getOutletStream()
        p_out_final_pa = float(out_stream.getPressure("bara")) * 100_000.0
        t_out_final_k = float(out_stream.getTemperature("K"))
        raw_p_pa[-1] = p_out_final_pa
        raw_t_k[-1] = t_out_final_k
        notes.append(
            f"Section minor + inline fittings K={k_total_minor:.3g} ({cond.fitting_k_method}): dP_fitting={dp_fitting_pa/1e5:.4f} bar (computed outside NeqSim)."
        )

    p_out_pa = float(out_stream.getPressure("bara")) * 100_000.0
    t_out_k = float(out_stream.getTemperature("K"))

    # dP decomposition (computed outside NeqSim from solved profiles; uses slip density for gravity)
    dp_gravity_pa = 0.0
    for j in range(len(raw_elev) - 1):
        rho_avg = 0.5 * (raw_rho_grav[j] + raw_rho_grav[j + 1])
        dz_j = raw_elev[j + 1] - raw_elev[j]
        dp_gravity_pa += rho_avg * GRAVITY * dz_j
    mass_flux = mass_flow_kg_s / area if area > 0 else 0.0
    dp_accel_pa = mass_flux * (raw_vmix[-1] - raw_vmix[0]) if len(raw_vmix) >= 2 else 0.0
    dp_friction_pa = dp_neqsim_pa - dp_gravity_pa - dp_accel_pa

    # B4: Optional empirical friction calibration multiplier (identity = 1.0 leaves NeqSim exact)
    f_mult = float(getattr(cond, "friction_multiplier", 1.0))
    if abs(f_mult - 1.0) > 1e-6:
        dp_fric_cal = dp_friction_pa * f_mult
        delta_cal = dp_fric_cal - dp_friction_pa
        dp_friction_pa = dp_fric_cal
        tot_sec_len = max(1e-6, raw_len[-1] if raw_len else length_m)
        for j in range(len(raw_p_pa)):
            frac_s = (raw_len[j] / tot_sec_len) if j < len(raw_len) else 1.0
            raw_p_pa[j] = max(5_000.0, raw_p_pa[j] - delta_cal * frac_s)
        p_out_cal_bar = max(0.05, (p_out_pa - delta_cal) / 100_000.0)
        cal_valve = ThrottlingValve(f"sec_{idx}_cal", out_stream)
        cal_valve.setOutletPressure(p_out_cal_bar, "bara")
        cal_valve.run()
        out_stream = cal_valve.getOutletStream()
        p_out_pa = float(out_stream.getPressure("bara")) * 100_000.0
        t_out_k = float(out_stream.getTemperature("K"))
        raw_p_pa[-1] = p_out_pa
        notes.append(f"Applied empirical friction calibration multiplier = {f_mult:.3f} (computed outside NeqSim).")

    if dp_friction_pa < -1e-3:
        notes.append(
            f"Warning: negative friction residual ({dp_friction_pa/1e5:.4f} bar) because slip gravity dP exceeds NeqSim total dP."
        )

    # Flash cloned fluid at each spatial node to populate phase fractions, densities, viscosities, and composition
    base_fluid = inlet_stream.getFluid()
    nodes: list[NodeProfilePoint] = []
    for j in range(len(raw_len)):
        snap = _flash_node_fluid(base_fluid, raw_t_k[j], raw_p_pa[j], flash_cache=flash_cache, work_state=work_state)
        hl_j = raw_hl[j] if j < len(raw_hl) else 0.0
        reg_j = raw_reg[j] if j < len(raw_reg) else "UNKNOWN"
        # Single-phase sanity clamp
        if snap["n_phases"] == 1:
            reg_j = "SINGLE_PHASE"
            hl_j = _infer_holdup_from_flash(snap)

        v_mix_j = raw_vmix[j] if j < len(raw_vmix) else 0.0
        a_sound_j: float | None = snap.get("sound_speed_m_s")
        mach_j = (
            (abs(v_mix_j) / a_sound_j)
            if (a_sound_j is not None and a_sound_j > 0.0 and math.isfinite(a_sound_j))
            else None
        )

        nodes.append(
            NodeProfilePoint(
                distance_m=cum_distance_m + raw_len[j],
                elevation_m=cum_elevation_m + raw_elev[j],
                section_index=idx,
                section_name=sec.name,
                section_type=sec.section_type,
                pressure_pa=raw_p_pa[j],
                temperature_k=raw_t_k[j],
                liquid_holdup=max(0.0, min(1.0, hl_j)),
                holdup_computed_outside_neqsim=hl_outside,
                flow_regime=reg_j,
                v_mix_m_s=v_mix_j,
                v_sg_m_s=raw_vsg[j] if j < len(raw_vsg) else 0.0,
                v_sl_m_s=raw_vsl[j] if j < len(raw_vsl) else 0.0,
                velocities_computed_outside_neqsim=vel_outside,
                rho_mix_kg_m3=raw_rhom[j] if j < len(raw_rhom) else snap["rho_mix"],
                mu_mix_pa_s=raw_mum[j] if j < len(raw_mum) else snap["mu_mix"],
                n_phases=snap["n_phases"],
                phase_frac_gas=snap["frac_gas"],
                phase_frac_oil=snap["frac_oil"],
                phase_frac_aq=snap["frac_aq"],
                rho_gas_kg_m3=snap["rho_gas"],
                rho_oil_kg_m3=snap["rho_oil"],
                rho_aq_kg_m3=snap["rho_aq"],
                mu_gas_pa_s=snap["mu_gas"],
                mu_oil_pa_s=snap["mu_oil"],
                mu_aq_pa_s=snap["mu_aq"],
                phase_comp_x=snap["comp_x"],
                sound_speed_m_s=a_sound_j,
                mach_number=mach_j,
                flash_warning=snap["warning"],
            )
        )

    if any(n.mach_number is not None and n.mach_number >= 1.0 for n in nodes):
        raise PipelineSimulationError(
            f"Line cannot deliver this rate: flow reaches sonic velocity (Mach >= 1) in section {sec.name!r}."
        )

    hls = [n.liquid_holdup for n in nodes]
    regs = [n.flow_regime for n in nodes if n.flow_regime]
    dom_reg = Counter(regs).most_common(1)[0][0] if regs else "UNKNOWN"
    v_mix_max = max((n.v_mix_m_s for n in nodes), default=0.0)
    v_sg_max = max((n.v_sg_m_s for n in nodes), default=0.0)
    v_sl_max = max((n.v_sl_m_s for n in nodes), default=0.0)
    erosional_ratio = (v_mix_max / v_erosional) if (v_erosional and v_erosional > 0) else None

    sec_res = SectionResult(
        index=idx,
        name=sec.name,
        section_type=sec.section_type,
        length_m=length_m,
        elevation_m=elev_m,
        diameter_m=sec.diameter_m,
        dp_total_pa=p_in_pa - p_out_pa,
        dp_pct=0.0,
        dp_friction_pa=dp_friction_pa,
        dp_gravity_pa=dp_gravity_pa,
        dp_accel_pa=dp_accel_pa,
        dp_fitting_pa=dp_fitting_pa,
        dp_decomp_computed_outside_neqsim=True,
        p_in_pa=p_in_pa,
        p_out_pa=p_out_pa,
        t_in_k=t_in_k,
        t_out_k=t_out_k,
        avg_holdup=sum(hls) / len(hls) if hls else 0.0,
        max_holdup=max(hls) if hls else 0.0,
        dominant_regime=dom_reg,
        v_mix_max_m_s=v_mix_max,
        v_sg_max_m_s=v_sg_max,
        v_sl_max_m_s=v_sl_max,
        v_erosional_m_s=v_erosional,
        erosional_ratio=erosional_ratio,
        erosional_computed_outside_neqsim=erosional_outside,
        notes=notes,
    )
    return sec_res, nodes, out_stream, elev_m, length_m


def _flash_node_fluid(
    base_fluid: Any,
    temp_k: float,
    pres_pa: float,
    flash_cache: dict[tuple[int, int], dict[str, Any]] | None = None,
    work_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run TPflash using rounded (0.05 K, 500 Pa) node cache + reusable worker fluid object."""
    cache_key: tuple[int, int] | None = None
    if flash_cache is not None:
        cache_key = (int(round(float(temp_k) * 20.0)), int(round(float(pres_pa) / 500.0)))
        cached = flash_cache.get(cache_key)
        if cached is not None:
            return cached

    try:
        get_jneqsim()
        from neqsim.thermo import TPflash

        if work_state is not None:
            fc = work_state.get("fluid")
            if fc is None:
                fc = base_fluid.clone()
                work_state["fluid"] = fc
        else:
            fc = base_fluid.clone()
        try:
            fc.setTemperature(float(temp_k))
            fc.setPressure(pressure_from_si(pres_pa, "bara"))
            TPflash(fc)
            fc.initProperties()
        except Exception:
            # Clean fallback to fresh clone if reused state ever failed to converge
            fc = base_fluid.clone()
            if work_state is not None:
                work_state["fluid"] = fc
            fc.setTemperature(float(temp_k))
            fc.setPressure(pressure_from_si(pres_pa, "bara"))
            TPflash(fc)
            fc.initProperties()

        n_ph = int(fc.getNumberOfPhases())
        comp_names = [str(n) for n in fc.getComponentNames()]
        frac_gas = 0.0
        frac_oil = 0.0
        frac_aq = 0.0
        rho_gas = rho_oil = rho_aq = None
        mu_gas = mu_oil = mu_aq = None
        comp_x: dict[str, dict[str, float]] = {}

        # Volume fractions per phase for estimating superficial velocities when needed
        total_vol_per_mol = 0.0
        gas_vol_per_mol = 0.0
        liq_vol_per_mol = 0.0
        gas_mass_per_mol = 0.0
        liq_mass_per_mol = 0.0
        oil_vol_per_mol = 0.0
        aq_vol_per_mol = 0.0

        for i in range(n_ph):
            ph = fc.getPhase(i)
            pname = str(ph.getPhaseTypeName()).lower()
            beta = _safe_float(ph.getBeta(), 0.0)
            rho = _safe_float(ph.getDensity("kg/m3"), 0.0)
            mu = _safe_float(ph.getViscosity("kg/msec"), 0.0)
            m_ph = _safe_float(ph.getMolarMass("kg/mol"), 0.0)
            mass_ph = beta * m_ph
            vol = (mass_ph / rho) if rho > 0 else 0.0
            total_vol_per_mol += vol

            cx: dict[str, float] = {}
            for cname in comp_names:
                try:
                    cx[cname] = _safe_float(ph.getComponent(cname).getx(), 0.0)
                except (jpype.JException, AttributeError, TypeError, ValueError):
                    cx[cname] = 0.0
            comp_x[pname] = cx

            if pname == "gas":
                frac_gas += beta
                rho_gas = rho
                mu_gas = mu
                gas_vol_per_mol += vol
                gas_mass_per_mol += mass_ph
            elif pname == "aqueous":
                frac_aq += beta
                rho_aq = rho
                mu_aq = mu
                liq_vol_per_mol += vol
                liq_mass_per_mol += mass_ph
                aq_vol_per_mol += vol
            else:
                # Treat other condensed phase as liquid
                frac_oil += beta
                rho_oil = rho
                mu_oil = mu
                liq_vol_per_mol += vol
                liq_mass_per_mol += mass_ph
                oil_vol_per_mol += vol

        rho_mix = _safe_float(fc.getDensity("kg/m3"), 0.0)
        mu_mix = _safe_float(fc.getViscosity("kg/msec"), 0.0)
        sound_speed_m_s: float | None = None
        try:
            a_raw = _safe_float(fc.getSoundSpeed("m/s"), 0.0)
            if math.isfinite(a_raw) and a_raw > 0.0:
                sound_speed_m_s = a_raw
        except (jpype.JException, AttributeError, TypeError, ValueError, OverflowError):
            logger.debug("Sound speed unavailable at T=%.2f K, P=%.1f Pa", temp_k, pres_pa, exc_info=True)
        no_slip_liq_vol_frac = (
            liq_vol_per_mol / total_vol_per_mol if total_vol_per_mol > 0 else 0.0
        )
        tot_mass_per_mol = gas_mass_per_mol + liq_mass_per_mol
        gas_mass_frac = (gas_mass_per_mol / tot_mass_per_mol) if tot_mass_per_mol > 0 else (1.0 if frac_gas > 0.5 else 0.0)

        rho_liq = (liq_mass_per_mol / liq_vol_per_mol) if liq_vol_per_mol > 0 else (rho_oil or rho_aq)
        mu_liq: float | None
        if mu_oil is not None and mu_aq is not None and liq_vol_per_mol > 0:
            mu_liq = (oil_vol_per_mol * mu_oil + aq_vol_per_mol * mu_aq) / liq_vol_per_mol
        else:
            mu_liq = mu_oil if mu_oil is not None else mu_aq

        def _v_sg(m_dot: float, area_m2: float) -> float:
            if area_m2 <= 0 or rho_mix <= 0 or total_vol_per_mol <= 0:
                return 0.0
            q_tot = m_dot / rho_mix
            return (q_tot * (gas_vol_per_mol / total_vol_per_mol)) / area_m2

        def _v_sl(m_dot: float, area_m2: float) -> float:
            if area_m2 <= 0 or rho_mix <= 0 or total_vol_per_mol <= 0:
                return 0.0
            q_tot = m_dot / rho_mix
            return (q_tot * (liq_vol_per_mol / total_vol_per_mol)) / area_m2

        res_snap = {
            "n_phases": n_ph,
            "frac_gas": frac_gas,
            "frac_oil": frac_oil,
            "frac_aq": frac_aq,
            "rho_gas": rho_gas,
            "rho_oil": rho_oil,
            "rho_aq": rho_aq,
            "rho_liq": rho_liq,
            "mu_gas": mu_gas,
            "mu_oil": mu_oil,
            "mu_aq": mu_aq,
            "mu_liq": mu_liq,
            "rho_mix": rho_mix,
            "mu_mix": mu_mix,
            "gas_mass_frac": max(0.0, min(1.0, gas_mass_frac)),
            "no_slip_liq_vol_frac": max(0.0, min(1.0, no_slip_liq_vol_frac)),
            "comp_x": comp_x,
            "sound_speed_m_s": sound_speed_m_s,
            "v_sg_est": _v_sg,
            "v_sl_est": _v_sl,
            "warning": None,
        }
        if flash_cache is not None and cache_key is not None:
            flash_cache[cache_key] = res_snap
        return res_snap
    except Exception as exc:
        logger.error("Node flash failed at T=%.2f K, P=%.1f Pa: %s", temp_k, pres_pa, exc)
        raise PipelineSimulationError(
            f"Node TP flash failed at T={float(temp_k):.2f} K, "
            f"P={float(pres_pa):.1f} Pa ({float(pres_pa) / 1e5:.3f} bar): {exc}"
        ) from exc


def _trim_trailing_duplicate(values: list[float], n_pts: int) -> list[float]:
    """NeqSim PipeBeggsAndBrills appends a duplicate final value (N+2) to some profiles; trim N+2 -> N+1."""
    if len(values) == n_pts + 1:
        return values[:n_pts]
    return values


def _validate_profile_lengths(
    section_name: str, expected_len: int, profiles: dict[str, list[Any]]
) -> None:
    """Ensure every extracted NeqSim profile has length == expected_len, else raise a descriptive error."""
    for pname, arr in profiles.items():
        if len(arr) != expected_len:
            raise PipelineSimulationError(
                f"Section {section_name!r}: profile {pname!r} returned {len(arr)} points, expected {expected_len}."
            )


def _compute_slip_density(snap: dict[str, Any], holdup: float) -> float:
    """Compute slip mixture density rho_L * H_L + rho_G * (1 - H_L) from flashed phase densities."""
    hl = max(0.0, min(1.0, float(holdup)))
    rho_l = snap.get("rho_liq")
    rho_g = snap.get("rho_gas")
    if rho_l is not None and rho_g is not None:
        return rho_l * hl + rho_g * (1.0 - hl)
    if rho_l is not None:
        return rho_l
    if rho_g is not None:
        return rho_g
    return float(snap.get("rho_mix", 1.0))


def _infer_holdup_from_flash(snap: dict[str, Any]) -> float:
    """Return 0.0 for gas-only, 1.0 for liquid-only, or no-slip liquid volume fraction Q_liq/(Q_liq+Q_gas)."""
    if snap["n_phases"] == 1:
        if snap["frac_gas"] > 0.5:
            return 0.0
        return 1.0
    return max(0.0, min(1.0, float(snap.get("no_slip_liq_vol_frac", 0.0))))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError, jpype.JException):
        return default
