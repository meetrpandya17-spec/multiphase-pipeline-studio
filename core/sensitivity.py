"""Parametric sensitivity analysis (Tornado & sweeps) and standard NPS/Schedule diameter sizing solver."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import jpype
from pydantic import BaseModel, Field

from core.fluids import get_jneqsim
from core.pipeline import run_pipeline_simulation
from core.results import ProjectConfig, SimulationResult


@dataclass(frozen=True)
class PipeScheduleSpec:
    """ASME B36.10M / API 5L nominal pipe size and wall specification."""

    nps: str
    schedule: str
    od_mm: float
    wall_mm: float

    @property
    def id_mm(self) -> float:
        return self.od_mm - 2.0 * self.wall_mm

    @property
    def id_m(self) -> float:
        return self.id_mm / 1000.0

    @property
    def wall_m(self) -> float:
        return self.wall_mm / 1000.0

    @property
    def label(self) -> str:
        return f'NPS {self.nps} ({self.schedule})'


# Standard ASME B36.10M pipe sizes (Sch 40/STD and Sch 80/XS)
STANDARD_NPS_PIPES: list[PipeScheduleSpec] = [
    PipeScheduleSpec("2", "Sch 40 (STD)", 60.3, 3.91),
    PipeScheduleSpec("2", "Sch 80 (XS)", 60.3, 5.54),
    PipeScheduleSpec("3", "Sch 40 (STD)", 88.9, 5.49),
    PipeScheduleSpec("3", "Sch 80 (XS)", 88.9, 7.62),
    PipeScheduleSpec("4", "Sch 40 (STD)", 114.3, 6.02),
    PipeScheduleSpec("4", "Sch 80 (XS)", 114.3, 8.56),
    PipeScheduleSpec("6", "Sch 40 (STD)", 168.3, 7.11),
    PipeScheduleSpec("6", "Sch 80 (XS)", 168.3, 10.97),
    PipeScheduleSpec("8", "Sch 40 (STD)", 219.1, 8.18),
    PipeScheduleSpec("8", "Sch 80 (XS)", 219.1, 12.70),
    PipeScheduleSpec("10", "Sch 40 (STD)", 273.1, 9.27),
    PipeScheduleSpec("10", "Sch 80 (XS)", 273.1, 12.70),
    PipeScheduleSpec("12", "Sch 40 (STD)", 323.9, 9.53),
    PipeScheduleSpec("12", "Sch 80 (XS)", 323.9, 12.70),
    PipeScheduleSpec("14", "Sch 30 (STD)", 355.6, 9.53),
    PipeScheduleSpec("14", "Sch 80 (XS)", 355.6, 12.70),
    PipeScheduleSpec("16", "Sch 30 (STD)", 406.4, 9.53),
    PipeScheduleSpec("16", "Sch 80 (XS)", 406.4, 12.70),
    PipeScheduleSpec("18", "STD", 457.0, 9.53),
    PipeScheduleSpec("18", "XS", 457.0, 12.70),
    PipeScheduleSpec("20", "Sch 20 (STD)", 508.0, 9.53),
    PipeScheduleSpec("20", "XS", 508.0, 12.70),
    PipeScheduleSpec("24", "Sch 20 (STD)", 610.0, 9.53),
    PipeScheduleSpec("24", "XS", 610.0, 12.70),
]


class TornadoParameterResult(BaseModel):
    """Tornado bar result for one perturbed input parameter."""

    parameter: str
    available: bool = True
    note: str = ""
    base_dp_pa: float
    low_dp_pa: float | None = None
    high_dp_pa: float | None = None
    low_delta_pa: float = 0.0
    high_delta_pa: float = 0.0
    swing_pa: float = 0.0
    low_holdup: float | None = None
    high_holdup: float | None = None
    low_error: str | None = None
    high_error: str | None = None


class TornadoResult(BaseModel):
    """Full +/- perturbation Tornado analysis."""

    delta_frac: float = 0.20
    base_dp_pa: float = 0.0
    base_max_holdup: float = 0.0
    base_success: bool = True
    base_error: str | None = None
    bars: list[TornadoParameterResult] = Field(default_factory=list)


class SweepPoint(BaseModel):
    """Single operating point in a 1D parametric sweep."""

    factor: float
    x_value: float
    success: bool
    dp_pa: float | None = None
    outlet_p_pa: float | None = None
    outlet_t_k: float | None = None
    max_holdup: float | None = None
    v_mix_max_m_s: float | None = None
    max_erosional_ratio: float | None = None
    error_message: str | None = None


class SweepResult(BaseModel):
    """1D parametric sweep over flow or diameter."""

    parameter: str
    points: list[SweepPoint] = Field(default_factory=list)


class SizingCandidateRow(BaseModel):
    """Evaluation of one standard NPS/Schedule candidate against hydraulic constraints."""

    nps: str
    schedule: str
    od_mm: float
    wall_mm: float
    id_mm: float
    id_m: float
    wall_m: float
    success: bool
    dp_pa: float | None = None
    outlet_p_pa: float | None = None
    outlet_t_k: float | None = None
    max_holdup: float | None = None
    v_mix_max_m_s: float | None = None
    erosional_ratio: float | None = None
    passes_dp: bool = False
    passes_erosional: bool = False
    passes_velocity: bool = False
    passes_all: bool = False
    recommended: bool = False
    error_message: str | None = None


class SizingResult(BaseModel):
    """Standard NPS sizing table and recommended smallest passing diameter."""

    schedule_filter: str
    max_dp_pa: float
    max_erosional_ratio: float
    max_velocity_m_s: float
    recommended_label: str | None = None
    recommended_id_m: float | None = None
    recommended_wall_m: float | None = None
    candidates: list[SizingCandidateRow] = Field(default_factory=list)


def _run_one_threadsafe(proj: ProjectConfig) -> SimulationResult:
    """Ensure JVM thread is attached and cleanly detached after running NeqSim simulation."""
    get_jneqsim()
    attached_here = False
    if not jpype.java.lang.Thread.isAttached():
        jpype.java.lang.Thread.attach()
        attached_here = True
    try:
        return run_pipeline_simulation(proj)
    finally:
        if attached_here and jpype.java.lang.Thread.isAttached():
            jpype.java.lang.Thread.detach()


def _run_batch(cases: list[ProjectConfig], max_workers: int = 1) -> list[SimulationResult]:
    """Execute independent simulations in parallel using ThreadPoolExecutor with safe JVM attach."""
    if not cases:
        return []
    get_jneqsim()
    if len(cases) == 1 or max_workers <= 1:
        return [_run_one_threadsafe(c) for c in cases]
    workers = min(max_workers, len(cases))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_run_one_threadsafe, cases))


def _scale_flow(p: ProjectConfig, f: float) -> ProjectConfig:
    c = p.model_copy(deep=True)
    c.conditions.flow_value = max(1e-6, c.conditions.flow_value * f)
    return c


def _scale_diameter(p: ProjectConfig, f: float) -> ProjectConfig:
    c = p.model_copy(deep=True)
    for sec in c.sections:
        sec.diameter_m = max(0.01, sec.diameter_m * f)
    return c


def _scale_roughness(p: ProjectConfig, f: float) -> ProjectConfig:
    c = p.model_copy(deep=True)
    for sec in c.sections:
        sec.roughness_m = max(0.0, sec.roughness_m * f)
    return c


def _scale_pressure(p: ProjectConfig, f: float) -> ProjectConfig:
    c = p.model_copy(deep=True)
    c.conditions.inlet_pressure_pa = max(10_000.0, c.conditions.inlet_pressure_pa * f)
    return c


def _scale_temperature(p: ProjectConfig, f: float) -> ProjectConfig:
    c = p.model_copy(deep=True)
    c.conditions.inlet_temperature_k = max(100.0, c.conditions.inlet_temperature_k * f)
    return c


def _scale_water(p: ProjectConfig, f: float) -> ProjectConfig:
    c = p.model_copy(deep=True)
    for comp in c.fluid.components:
        if comp.name.strip().lower() == "water" and comp.amount > 0.0:
            comp.amount = max(1e-6, comp.amount * f)
    return c


def run_tornado_sensitivity(
    project: ProjectConfig,
    delta_frac: float = 0.20,
    max_workers: int = 1,
) -> TornadoResult:
    """Perturb 6 parameters by +/- delta_frac around baseline and rank by pressure-drop swing."""
    base_res = _run_one_threadsafe(project)
    if not base_res.success:
        return TornadoResult(
            delta_frac=delta_frac,
            base_success=False,
            base_error=base_res.error_message,
        )

    base_dp = base_res.total_dp_pa
    lo_f = max(0.05, 1.0 - delta_frac)
    hi_f = 1.0 + delta_frac

    has_roughness = any(s.roughness_m > 0.0 for s in project.sections)
    has_water = any(c.name.strip().lower() == "water" and c.amount > 0.0 for c in project.fluid.components)

    specs: list[tuple[str, bool, str, Callable[[ProjectConfig, float], ProjectConfig]]] = [
        ("Flow rate", True, "", _scale_flow),
        ("Pipe diameter", True, "", _scale_diameter),
        ("Wall roughness", has_roughness, "" if has_roughness else "Base roughness is 0 m.", _scale_roughness),
        ("Inlet pressure", True, "", _scale_pressure),
        ("Inlet temperature", True, "", _scale_temperature),
        ("Water fraction", has_water, "" if has_water else "No active water component in fluid.", _scale_water),
    ]

    jobs: list[ProjectConfig] = []
    job_keys: list[tuple[str, str]] = []
    for name, avail, _, fn in specs:
        if not avail:
            continue
        jobs.append(fn(project, lo_f))
        job_keys.append((name, "low"))
        jobs.append(fn(project, hi_f))
        job_keys.append((name, "high"))

    results = _run_batch(jobs, max_workers=max_workers)
    out_map: dict[tuple[str, str], SimulationResult] = {
        k: r for k, r in zip(job_keys, results)
    }

    bars: list[TornadoParameterResult] = []
    for name, avail, note, _ in specs:
        if not avail:
            bars.append(
                TornadoParameterResult(
                    parameter=name,
                    available=False,
                    note=note,
                    base_dp_pa=base_dp,
                )
            )
            continue
        r_lo = out_map[(name, "low")]
        r_hi = out_map[(name, "high")]
        lo_dp = r_lo.total_dp_pa if r_lo.success else None
        hi_dp = r_hi.total_dp_pa if r_hi.success else None
        lo_delta = (lo_dp - base_dp) if lo_dp is not None else 0.0
        hi_delta = (hi_dp - base_dp) if hi_dp is not None else 0.0
        swing = (
            abs(hi_dp - lo_dp)
            if (lo_dp is not None and hi_dp is not None)
            else max(abs(lo_delta), abs(hi_delta))
        )
        bars.append(
            TornadoParameterResult(
                parameter=name,
                available=True,
                base_dp_pa=base_dp,
                low_dp_pa=lo_dp,
                high_dp_pa=hi_dp,
                low_delta_pa=lo_delta,
                high_delta_pa=hi_delta,
                swing_pa=swing,
                low_holdup=r_lo.max_holdup if r_lo.success else None,
                high_holdup=r_hi.max_holdup if r_hi.success else None,
                low_error=None if r_lo.success else r_lo.error_message,
                high_error=None if r_hi.success else r_hi.error_message,
            )
        )

    # Sort descending by swing (unavailable at the bottom)
    bars.sort(key=lambda b: (b.available, b.swing_pa), reverse=True)
    return TornadoResult(
        delta_frac=delta_frac,
        base_dp_pa=base_dp,
        base_max_holdup=base_res.max_holdup,
        base_success=True,
        bars=bars,
    )


def run_flow_sweep(
    project: ProjectConfig,
    factors: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5),
    max_workers: int = 1,
) -> SweepResult:
    """Run parametric sweep of flow rate factors around baseline."""
    cases = [_scale_flow(project, f) for f in factors]
    results = _run_batch(cases, max_workers=max_workers)
    pts: list[SweepPoint] = []
    for f, case, res in zip(factors, cases, results):
        vmax = max((s.v_mix_max_m_s for s in res.sections), default=0.0) if res.success else None
        pts.append(
            SweepPoint(
                factor=f,
                x_value=case.conditions.flow_value,
                success=res.success,
                dp_pa=res.total_dp_pa if res.success else None,
                outlet_p_pa=res.outlet_pressure_pa if res.success else None,
                outlet_t_k=res.outlet_temperature_k if res.success else None,
                max_holdup=res.max_holdup if res.success else None,
                v_mix_max_m_s=vmax,
                max_erosional_ratio=res.max_erosional_ratio if res.success else None,
                error_message=None if res.success else res.error_message,
            )
        )
    return SweepResult(parameter="Flow rate", points=pts)


def run_diameter_sweep(
    project: ProjectConfig,
    factors: tuple[float, ...] = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6),
    max_workers: int = 1,
) -> SweepResult:
    """Run parametric sweep of pipe diameter scale factors around baseline."""
    base_d = next((s.diameter_m for s in project.sections if s.length_m > 0), 0.15)
    cases = [_scale_diameter(project, f) for f in factors]
    results = _run_batch(cases, max_workers=max_workers)
    pts: list[SweepPoint] = []
    for f, res in zip(factors, results):
        vmax = max((s.v_mix_max_m_s for s in res.sections), default=0.0) if res.success else None
        pts.append(
            SweepPoint(
                factor=f,
                x_value=base_d * f,
                success=res.success,
                dp_pa=res.total_dp_pa if res.success else None,
                outlet_p_pa=res.outlet_pressure_pa if res.success else None,
                outlet_t_k=res.outlet_temperature_k if res.success else None,
                max_holdup=res.max_holdup if res.success else None,
                v_mix_max_m_s=vmax,
                max_erosional_ratio=res.max_erosional_ratio if res.success else None,
                error_message=None if res.success else res.error_message,
            )
        )
    return SweepResult(parameter="Diameter", points=pts)


def solve_pipe_diameter(
    project: ProjectConfig,
    max_dp_pa: float,
    max_erosional_ratio: float = 1.0,
    max_velocity_m_s: float = 25.0,
    schedule_filter: str = "STD",
    max_workers: int = 1,
) -> SizingResult:
    """Evaluate all standard ASME NPS/Schedule candidates against hydraulic limits."""
    filt = schedule_filter.strip().upper()
    if filt == "STD":
        specs = [p for p in STANDARD_NPS_PIPES if "STD" in p.schedule]
    elif filt == "XS":
        specs = [p for p in STANDARD_NPS_PIPES if "XS" in p.schedule]
    else:
        specs = list(STANDARD_NPS_PIPES)

    cases: list[ProjectConfig] = []
    for sp in specs:
        c = project.model_copy(deep=True)
        for sec in c.sections:
            sec.diameter_m = sp.id_m
            sec.wall_thickness_m = sp.wall_m
        cases.append(c)

    results = _run_batch(cases, max_workers=max_workers)
    rows: list[SizingCandidateRow] = []
    for sp, res in zip(specs, results):
        if not res.success:
            rows.append(
                SizingCandidateRow(
                    nps=sp.nps,
                    schedule=sp.schedule,
                    od_mm=sp.od_mm,
                    wall_mm=sp.wall_mm,
                    id_mm=round(sp.id_mm, 2),
                    id_m=sp.id_m,
                    wall_m=sp.wall_m,
                    success=False,
                    error_message=res.error_message,
                )
            )
            continue

        vmax = max((s.v_mix_max_m_s for s in res.sections), default=0.0)
        er = res.max_erosional_ratio
        p_dp = res.total_dp_pa <= max_dp_pa
        p_er = True if er is None else (er <= max_erosional_ratio)
        p_v = vmax <= max_velocity_m_s
        p_all = p_dp and p_er and p_v

        rows.append(
            SizingCandidateRow(
                nps=sp.nps,
                schedule=sp.schedule,
                od_mm=sp.od_mm,
                wall_mm=sp.wall_mm,
                id_mm=round(sp.id_mm, 2),
                id_m=sp.id_m,
                wall_m=sp.wall_m,
                success=True,
                dp_pa=res.total_dp_pa,
                max_holdup=res.max_holdup,
                v_mix_max_m_s=vmax,
                erosional_ratio=er,
                passes_dp=p_dp,
                passes_erosional=p_er,
                passes_velocity=p_v,
                passes_all=p_all,
            )
        )

    passing = [r for r in rows if r.passes_all]
    rec_label: str | None = None
    rec_id: float | None = None
    rec_wall: float | None = None
    if passing:
        best = min(passing, key=lambda r: r.id_m)
        best.recommended = True
        rec_label = f"NPS {best.nps} ({best.schedule})"
        rec_id = best.id_m
        rec_wall = best.wall_m

    return SizingResult(
        schedule_filter=schedule_filter,
        max_dp_pa=max_dp_pa,
        max_erosional_ratio=max_erosional_ratio,
        max_velocity_m_s=max_velocity_m_s,
        recommended_label=rec_label,
        recommended_id_m=rec_id,
        recommended_wall_m=rec_wall,
        candidates=rows,
    )
