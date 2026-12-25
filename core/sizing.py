"""Coupled mechanical + hydraulic pipe sizing study and 2D (Diameter x Flow) heatmap solver.

Each candidate OD selects the thinnest standard wall meeting the design code (ASME B31.3/B31.8/B31.4),
derives ID = OD - 2*WT, and solves NeqSim multiphase hydraulics in parallel via `core.concurrency`.
"""

from __future__ import annotations

import math
from typing import Callable, Literal

from pydantic import BaseModel, Field

from core.concurrency import run_parallel_jvm_tasks
from core.mechanical import calculate_mechanical_design, select_standard_wall_for_od
from core.pipeline import run_pipeline_simulation
from core.results import ProjectConfig, SimulationResult
from core.standards import PipeCatalogEntry, get_pipe_catalog


class SizingConstraintSpec(BaseModel):
    """Design constraints evaluated across candidate pipe sizes."""

    max_dp_pa: float = Field(default=1_500_000.0, gt=0.0)
    max_erosional_ratio: float = Field(default=1.0, gt=0.0)
    max_velocity_m_s: float = Field(default=25.0, gt=0.0)
    min_velocity_m_s: float = Field(default=0.0, ge=0.0)
    max_holdup: float = Field(default=1.0, gt=0.0, le=1.0)
    min_arrival_temp_k: float | None = None
    selection_criterion: Literal["smallest_id", "lowest_steel_mass", "lowest_cost"] = "smallest_id"
    steel_cost_usd_per_kg: float = Field(default=3.5, ge=0.0)
    inhibitor_cost_usd_per_m3: float = Field(default=2500.0, ge=0.0)
    annual_inhibitor_m3_per_yr: float = Field(default=0.0, ge=0.0)
    project_life_years: float = Field(default=20.0, gt=0.0)


class SizingStudyCandidate(BaseModel):
    """Coupled mechanical + hydraulic evaluation for one nominal pipe size."""

    nps: str
    schedule: str
    standard: str
    od_mm: float
    wall_mm: float
    id_mm: float
    od_m: float
    wall_m: float
    id_m: float
    required_nom_wall_mm: float
    steel_mass_kg: float
    est_cost_usd: float = 0.0
    success: bool
    dp_pa: float | None = None
    outlet_p_pa: float | None = None
    outlet_t_k: float | None = None
    max_holdup: float | None = None
    v_mix_min_m_s: float | None = None
    v_mix_max_m_s: float | None = None
    erosional_ratio: float | None = None
    passes_wall: bool = False
    passes_dp: bool = False
    passes_erosional: bool = False
    passes_vmax: bool = False
    passes_vmin: bool = False
    passes_holdup: bool = False
    passes_temp: bool = True
    passes_all: bool = False
    recommended: bool = False
    error_message: str | None = None


class SizingStudyResult(BaseModel):
    """Full coupled sizing study summary across standard pipe sizes."""

    constraints: SizingConstraintSpec
    target_section_index: int | None = None
    target_section_label: str = "All sections"
    full_sweep: bool = False
    evaluated_count: int = 0
    total_catalog_count: int = 0
    recommended_label: str | None = None
    recommended_od_m: float | None = None
    recommended_wall_m: float | None = None
    recommended_id_m: float | None = None
    recommended_steel_mass_kg: float | None = None
    cancelled: bool = False
    candidates: list[SizingStudyCandidate] = Field(default_factory=list)


class HeatmapResult(BaseModel):
    """2D Diameter x Flow Rate matrix of total dP and max erosional ratio."""

    nps_labels: list[str] = Field(default_factory=list)
    od_m_list: list[float] = Field(default_factory=list)
    flow_values: list[float] = Field(default_factory=list)
    flow_unit: str = "kg/s"
    dp_pa_grid: list[list[float | None]] = Field(default_factory=list)
    erosional_grid: list[list[float | None]] = Field(default_factory=list)
    design_flow_value: float = 0.0
    design_od_m: float = 0.0
    cancelled: bool = False


def run_coupled_sizing_study(
    project: ProjectConfig,
    constraints: SizingConstraintSpec,
    max_workers: int = 4,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    target_section_index: int | None = None,
    full_sweep: bool = False,
) -> SizingStudyResult:
    """Evaluate distinct nominal diameters using mechanical wall selection + NeqSim hydraulics.

    By default (`full_sweep=False`), uses monotonicity of dP(D) and velocity(D) to bisect on OD
    to locate the transition boundary in O(log N) runs plus +/- 2..3 neighboring sizes, cutting run count ~2-3x.
    """
    catalog = get_pipe_catalog(project.design_basis.schedule_standard)
    # Distinct ODs sorted ascending
    by_od: dict[float, list] = {}
    for entry in catalog:
        by_od.setdefault(entry.od_mm, []).append(entry)

    if target_section_index is not None and not (0 <= target_section_index < len(project.sections)):
        raise ValueError(f"target_section_index {target_section_index} out of range for {len(project.sections)} sections.")

    target_indices = (
        [target_section_index]
        if target_section_index is not None
        else [
            i
            for i, s in enumerate(project.sections)
            if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")
        ]
    )
    target_label = (
        f"Section {target_section_index + 1}: {project.sections[target_section_index].name}"
        if target_section_index is not None
        else "All sections"
    )

    _SizingJob = tuple[ProjectConfig, float, tuple[PipeCatalogEntry, bool]]
    jobs: list[_SizingJob] = []
    for od_mm in sorted(by_od.keys()):
        od_m = od_mm / 1000.0
        probe_proj = project.model_copy(deep=True)
        wt_init = min(by_od[od_mm], key=lambda x: x.wall_m).wall_m
        for idx in target_indices:
            probe_proj.sections[idx].apply_od_wt(od_m, wt_init, by_od[od_mm][0].nps, by_od[od_mm][0].schedule)
        mech = calculate_mechanical_design(
            probe_proj,
            reference_section_index=target_section_index or 0,
            compute_line_pack=False,
        )
        if target_section_index is not None:
            sec_rows = [r for r in mech.sections if r.section_index == target_section_index]
            req_wt = sec_rows[0].nominal_required_wall_m if sec_rows else mech.nominal_required_wall_m
        else:
            req_wt = max((r.nominal_required_wall_m for r in mech.sections), default=mech.nominal_required_wall_m)

        chosen = select_standard_wall_for_od(od_m, req_wt, project.design_basis.schedule_standard)
        passes_wall = chosen is not None
        if chosen is None:
            chosen = max(by_od[od_mm], key=lambda x: x.wall_m)

        run_proj = project.model_copy(deep=True)
        apply_indices = [target_section_index] if target_section_index is not None else list(range(len(run_proj.sections)))
        for idx in apply_indices:
            run_proj.sections[idx].apply_od_wt(chosen.od_m, chosen.wall_m, chosen.nps, chosen.schedule)
        jobs.append((run_proj, req_wt, (chosen, passes_wall)))

    def _worker(job: _SizingJob) -> SimulationResult:
        return run_pipeline_simulation(job[0])

    def _quick_passes(res: SimulationResult | None, passes_wall: bool) -> bool:
        if res is None or not res.success or not passes_wall:
            return False
        pipe_nodes = [n for n in res.nodes if n.flow_regime != "FITTING"] or res.nodes
        vmin = min((n.v_mix_m_s for n in pipe_nodes), default=0.0)
        vmax = max((n.v_mix_m_s for n in pipe_nodes), default=0.0)
        er = res.max_erosional_ratio
        return (
            res.total_dp_pa <= constraints.max_dp_pa
            and (er is None or er <= constraints.max_erosional_ratio)
            and vmax <= constraints.max_velocity_m_s
            and vmin >= constraints.min_velocity_m_s
            and res.max_holdup <= constraints.max_holdup
            and (constraints.min_arrival_temp_k is None or res.outlet_temperature_k >= constraints.min_arrival_temp_k)
        )

    total_catalog_count = len(jobs)
    cancelled = False
    eval_items: list[tuple[_SizingJob, SimulationResult | None]]
    force_full = full_sweep or total_catalog_count <= 8 or float(constraints.min_velocity_m_s) > 0.0
    if force_full:
        raw_results, cancelled = run_parallel_jvm_tasks(
            jobs, _worker, max_workers=max_workers, progress_cb=progress_cb, cancel_check=cancel_check
        )
        eval_items = list(zip(jobs, raw_results))
    else:
        # Bisect on monotonically increasing OD to locate threshold size in ~ceil(log2(N)) runs
        cached_res: dict[int, SimulationResult] = {}
        est_total_runs = max(6, int(math.ceil(math.log2(max(2, total_catalog_count)))) + 5)

        def _eval_idx(j_idx: int) -> SimulationResult:
            if j_idx not in cached_res:
                if cancel_check and cancel_check():
                    raise InterruptedError()
                cached_res[j_idx] = _worker(jobs[j_idx])
                if progress_cb:
                    progress_cb(min(est_total_runs, len(cached_res)), est_total_runs)
            return cached_res[j_idx]

        lo, hi = 0, total_catalog_count - 1
        star_idx: int | None = None
        try:
            while lo <= hi:
                mid = (lo + hi) // 2
                res_m = _eval_idx(mid)
                _, pw_m = jobs[mid][2]
                if _quick_passes(res_m, pw_m):
                    star_idx = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
        except InterruptedError:
            cancelled = True

        center = star_idx if star_idx is not None else min(total_catalog_count - 1, lo)
        neighbor_indices = [
            j_idx
            for j_idx in range(max(0, center - 2), min(total_catalog_count, center + 4))
            if j_idx not in cached_res
        ]
        if neighbor_indices and not cancelled:
            n_res, n_can = run_parallel_jvm_tasks(
                [jobs[j_idx] for j_idx in neighbor_indices],
                _worker,
                max_workers=max_workers,
                cancel_check=cancel_check,
            )
            for j_idx, r_val in zip(neighbor_indices, n_res):
                if r_val is not None:
                    cached_res[j_idx] = r_val
            cancelled = cancelled or n_can
        if progress_cb:
            progress_cb(len(cached_res), len(cached_res))

        eval_items = [(jobs[j_idx], cached_res[j_idx]) for j_idx in sorted(cached_res.keys())]

    candidates: list[SizingStudyCandidate] = []
    for (run_proj, req_wt, meta), res in eval_items:
        chosen, passes_wall = meta
        tot_steel = 0.0
        for idx in target_indices:
            s = run_proj.sections[idx]
            if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)"):
                a_st = 0.25 * math.pi * max(0.0, chosen.od_m**2 - chosen.id_m**2)
                tot_steel += a_st * s.length_m * 7850.0
        est_cost = (
            tot_steel * constraints.steel_cost_usd_per_kg
            + constraints.annual_inhibitor_m3_per_yr * constraints.inhibitor_cost_usd_per_m3 * constraints.project_life_years
        )

        if res is None or not res.success:
            candidates.append(
                SizingStudyCandidate(
                    nps=chosen.nps,
                    schedule=chosen.schedule,
                    standard=chosen.standard,
                    od_mm=chosen.od_mm,
                    wall_mm=chosen.wall_mm,
                    id_mm=round(chosen.id_mm, 2),
                    od_m=chosen.od_m,
                    wall_m=chosen.wall_m,
                    id_m=chosen.id_m,
                    required_nom_wall_mm=round(req_wt * 1000.0, 2),
                    steel_mass_kg=round(tot_steel, 1),
                    est_cost_usd=round(est_cost, 0),
                    success=False,
                    passes_wall=passes_wall,
                    error_message=res.error_message if res else "Cancelled",
                )
            )
            continue

        pipe_nodes = [n for n in res.nodes if n.flow_regime != "FITTING"] or res.nodes
        vmin = min((n.v_mix_m_s for n in pipe_nodes), default=0.0)
        vmax = max((n.v_mix_m_s for n in pipe_nodes), default=0.0)
        er = res.max_erosional_ratio

        p_dp = res.total_dp_pa <= constraints.max_dp_pa
        p_er = True if er is None else (er <= constraints.max_erosional_ratio)
        p_vmax = vmax <= constraints.max_velocity_m_s
        p_vmin = vmin >= constraints.min_velocity_m_s
        p_hl = res.max_holdup <= constraints.max_holdup
        p_t = True if constraints.min_arrival_temp_k is None else (res.outlet_temperature_k >= constraints.min_arrival_temp_k)
        p_all = passes_wall and p_dp and p_er and p_vmax and p_vmin and p_hl and p_t

        candidates.append(
            SizingStudyCandidate(
                nps=chosen.nps,
                schedule=chosen.schedule,
                standard=chosen.standard,
                od_mm=chosen.od_mm,
                wall_mm=chosen.wall_mm,
                id_mm=round(chosen.id_mm, 2),
                od_m=chosen.od_m,
                wall_m=chosen.wall_m,
                id_m=chosen.id_m,
                required_nom_wall_mm=round(req_wt * 1000.0, 2),
                steel_mass_kg=round(tot_steel, 1),
                est_cost_usd=round(est_cost, 0),
                success=True,
                dp_pa=res.total_dp_pa,
                outlet_p_pa=res.outlet_pressure_pa,
                outlet_t_k=res.outlet_temperature_k,
                max_holdup=res.max_holdup,
                v_mix_min_m_s=vmin,
                v_mix_max_m_s=vmax,
                erosional_ratio=er,
                passes_wall=passes_wall,
                passes_dp=p_dp,
                passes_erosional=p_er,
                passes_vmax=p_vmax,
                passes_vmin=p_vmin,
                passes_holdup=p_hl,
                passes_temp=p_t,
                passes_all=p_all,
            )
        )

    passing = [c for c in candidates if c.passes_all]
    rec_lbl = rec_od = rec_wt = rec_id = rec_mass = None
    if passing:
        if constraints.selection_criterion == "lowest_steel_mass":
            best = min(passing, key=lambda c: c.steel_mass_kg)
        elif constraints.selection_criterion == "lowest_cost":
            best = min(passing, key=lambda c: c.est_cost_usd)
        else:
            best = min(passing, key=lambda c: c.id_m)
        best.recommended = True
        rec_lbl = f"NPS {best.nps} ({best.schedule})" if best.standard != "ISO DN" else f"{best.nps} ({best.schedule})"
        rec_od = best.od_m
        rec_wt = best.wall_m
        rec_id = best.id_m
        rec_mass = best.steel_mass_kg

    return SizingStudyResult(
        constraints=constraints,
        target_section_index=target_section_index,
        target_section_label=target_label,
        full_sweep=full_sweep,
        evaluated_count=len(candidates),
        total_catalog_count=total_catalog_count,
        recommended_label=rec_lbl,
        recommended_od_m=rec_od,
        recommended_wall_m=rec_wt,
        recommended_id_m=rec_id,
        recommended_steel_mass_kg=rec_mass,
        cancelled=cancelled,
        candidates=candidates,
    )


def run_diameter_flow_heatmap(
    project: ProjectConfig,
    flow_factors: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5),
    n_sizes: int = 6,
    max_workers: int = 4,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> HeatmapResult:
    """Compute a 2D (Diameter x Flow) matrix of dP and erosional ratio around design OD."""
    catalog = get_pipe_catalog(project.design_basis.schedule_standard)
    by_od: dict[float, list] = {}
    for entry in catalog:
        by_od.setdefault(entry.od_mm, []).append(entry)
    ods_sorted = sorted(by_od.keys())
    pipe_secs = [s for s in project.sections if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")]
    base_od_mm = ((pipe_secs[0].od_m or (pipe_secs[0].diameter_m + 2 * pipe_secs[0].wall_thickness_m)) * 1000.0) if pipe_secs else 219.1
    closest_idx = min(range(len(ods_sorted)), key=lambda i: abs(ods_sorted[i] - base_od_mm))
    lo_i = max(0, closest_idx - n_sizes // 2)
    hi_i = min(len(ods_sorted), lo_i + n_sizes)
    lo_i = max(0, hi_i - n_sizes)
    sel_ods = ods_sorted[lo_i:hi_i]

    picked_entries = []
    for od_mm in sel_ods:
        std_match = [e for e in by_od[od_mm] if "STD" in e.schedule]
        picked_entries.append(std_match[0] if std_match else by_od[od_mm][len(by_od[od_mm]) // 2])

    flows = [round(project.conditions.flow_value * f, 4) for f in flow_factors]
    jobs: list[tuple[int, int, ProjectConfig]] = []
    for i, sp in enumerate(picked_entries):
        for j, q in enumerate(flows):
            c = project.model_copy(deep=True)
            c.conditions.flow_value = max(1e-6, q)
            for s in c.sections:
                s.apply_od_wt(sp.od_m, sp.wall_m, sp.nps, sp.schedule)
            jobs.append((i, j, c))

    res_list, cancelled = run_parallel_jvm_tasks(
        jobs, lambda item: run_pipeline_simulation(item[2]), max_workers=max_workers, progress_cb=progress_cb, cancel_check=cancel_check
    )
    dp_grid: list[list[float | None]] = [[None for _ in flows] for _ in picked_entries]
    er_grid: list[list[float | None]] = [[None for _ in flows] for _ in picked_entries]
    for (i, j, _), res in zip(jobs, res_list):
        if res is not None and res.success:
            dp_grid[i][j] = res.total_dp_pa
            er_grid[i][j] = res.max_erosional_ratio

    return HeatmapResult(
        nps_labels=[e.label for e in picked_entries],
        od_m_list=[e.od_m for e in picked_entries],
        flow_values=flows,
        flow_unit=project.conditions.flow_unit,
        dp_pa_grid=dp_grid,
        erosional_grid=er_grid,
        design_flow_value=project.conditions.flow_value,
        design_od_m=base_od_mm / 1000.0,
        cancelled=cancelled,
    )
