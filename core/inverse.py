"""Inverse hydraulic solvers: required inlet pressure and maximum rate for a target arrival pressure.

Uses bounded bisection over `core.pipeline.run_pipeline_simulation` (monotonic for steady 1D pipe flow)
so every converged answer is verified directly by the forward solver. Computed outside NeqSim (+).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from core.pipeline import run_pipeline_simulation
from core.results import ProjectConfig, SimulationResult


class InverseSolveResult(BaseModel):
    """Result from solving inlet pressure or maximum rate for a target outlet pressure."""

    success: bool
    mode: Literal["inlet_pressure", "max_rate"]
    target_outlet_pressure_pa: float
    solved_inlet_pressure_pa: float | None = None
    solved_flow_value: float | None = None
    flow_unit: str = "kg/s"
    verified_outlet_pressure_pa: float | None = None
    outlet_error_pa: float | None = None
    iterations: int = 0
    error_message: str | None = None
    computed_outside_neqsim: bool = True


def _eval_with_inlet_p(project: ProjectConfig, p_in_pa: float) -> SimulationResult:
    cand = project.model_copy(deep=True)
    cand.conditions.inlet_pressure_pa = float(p_in_pa)
    return run_pipeline_simulation(cand)


def _eval_with_flow(project: ProjectConfig, flow_val: float) -> SimulationResult:
    cand = project.model_copy(deep=True)
    cand.conditions.flow_value = float(flow_val)
    return run_pipeline_simulation(cand)


def solve_inlet_pressure_for_target_outlet(
    project: ProjectConfig,
    target_outlet_pressure_pa: float,
    p_min_pa: float | None = None,
    p_max_pa: float = 300e5,
    tol_pa: float = 5_000.0,
    max_iter: int = 30,
) -> InverseSolveResult:
    """Find the inlet pressure [Pa] that delivers `target_outlet_pressure_pa` [Pa].

    Uses bracketing + bisection over `run_pipeline_simulation` until `|p_out - target| <= tol_pa`.
    """
    target = float(target_outlet_pressure_pa)
    if target <= 100_000.0:
        return InverseSolveResult(
            success=False,
            mode="inlet_pressure",
            target_outlet_pressure_pa=target,
            flow_unit=project.conditions.flow_unit,
            error_message=f"Target arrival pressure ({target / 1e5:.2f} bara) must be above 1.0 bara.",
        )
    if target >= p_max_pa:
        return InverseSolveResult(
            success=False,
            mode="inlet_pressure",
            target_outlet_pressure_pa=target,
            flow_unit=project.conditions.flow_unit,
            error_message=(
                f"Impossible target: arrival pressure ({target / 1e5:.2f} bar) exceeds the "
                f"maximum search inlet pressure ({p_max_pa / 1e5:.1f} bar)."
            ),
        )

    lo = float(p_min_pa) if p_min_pa is not None else max(target, 1.05e5)
    hi = min(p_max_pa, max(target * 1.15, float(project.conditions.inlet_pressure_pa)))
    iters = 0

    # Expand upper bracket until forward solve succeeds with p_out >= target
    r_hi = _eval_with_inlet_p(project, hi)
    iters += 1
    while (not r_hi.success or r_hi.outlet_pressure_pa < target) and hi < p_max_pa and iters < 12:
        lo = hi
        hi = min(p_max_pa, hi * 1.5)
        r_hi = _eval_with_inlet_p(project, hi)
        iters += 1

    if not r_hi.success or r_hi.outlet_pressure_pa < target:
        return InverseSolveResult(
            success=False,
            mode="inlet_pressure",
            target_outlet_pressure_pa=target,
            flow_unit=project.conditions.flow_unit,
            iterations=iters,
            error_message=(
                f"Impossible target: even at {p_max_pa / 1e5:.1f} bar inlet pressure, the line "
                f"cannot deliver {target / 1e5:.2f} bar at this rate."
            ),
        )

    best_p = hi
    best_r = r_hi
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        r_mid = _eval_with_inlet_p(project, mid)
        iters += 1
        if not r_mid.success or r_mid.outlet_pressure_pa < target:
            lo = mid
            continue
        err = r_mid.outlet_pressure_pa - target
        if best_r.outlet_pressure_pa - target > err:
            best_p = mid
            best_r = r_mid
        hi = mid
        if abs(err) <= tol_pa or (hi - lo) <= 500.0:
            best_p = mid
            best_r = r_mid
            break

    return InverseSolveResult(
        success=True,
        mode="inlet_pressure",
        target_outlet_pressure_pa=target,
        solved_inlet_pressure_pa=best_p,
        solved_flow_value=float(project.conditions.flow_value),
        flow_unit=project.conditions.flow_unit,
        verified_outlet_pressure_pa=best_r.outlet_pressure_pa,
        outlet_error_pa=best_r.outlet_pressure_pa - target,
        iterations=iters,
    )


def solve_max_rate_for_target_outlet(
    project: ProjectConfig,
    target_outlet_pressure_pa: float,
    flow_min: float | None = None,
    flow_max: float | None = None,
    tol_pa: float = 5_000.0,
    max_iter: int = 30,
) -> InverseSolveResult:
    """Find the maximum flow rate (in `project.conditions.flow_unit`) keeping outlet P >= target."""
    target = float(target_outlet_pressure_pa)
    p_in = float(project.conditions.inlet_pressure_pa)
    f_unit = project.conditions.flow_unit
    f_nom = max(1e-3, float(project.conditions.flow_value))
    lo = float(flow_min) if flow_min is not None else max(1e-3, f_nom * 0.02)
    f_cap = float(flow_max) if flow_max is not None else f_nom * 20.0
    iters = 0

    r_lo = _eval_with_flow(project, lo)
    iters += 1
    if not r_lo.success or r_lo.outlet_pressure_pa < target:
        return InverseSolveResult(
            success=False,
            mode="max_rate",
            target_outlet_pressure_pa=target,
            solved_inlet_pressure_pa=p_in,
            flow_unit=f_unit,
            iterations=iters,
            error_message=(
                f"Impossible target: even at minimum rate ({lo:.3g} {f_unit}), outlet pressure "
                f"cannot reach {target / 1e5:.2f} bar from {p_in / 1e5:.2f} bar inlet."
            ),
        )

    hi = min(f_cap, max(lo * 1.5, f_nom))
    r_hi = _eval_with_flow(project, hi)
    iters += 1
    while r_hi.success and r_hi.outlet_pressure_pa >= target and hi < f_cap and iters < 12:
        lo = hi
        r_lo = r_hi
        hi = min(f_cap, hi * 1.8)
        r_hi = _eval_with_flow(project, hi)
        iters += 1

    if r_hi.success and r_hi.outlet_pressure_pa >= target:
        return InverseSolveResult(
            success=False,
            mode="max_rate",
            target_outlet_pressure_pa=target,
            solved_inlet_pressure_pa=p_in,
            flow_unit=f_unit,
            iterations=iters,
            error_message=(
                f"Maximum rate exceeds search cap ({f_cap:.3g} {f_unit}); outlet pressure is still "
                f"{r_hi.outlet_pressure_pa / 1e5:.2f} bar (>= {target / 1e5:.2f} bar)."
            ),
        )

    best_f = lo
    best_r = r_lo
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        r_mid = _eval_with_flow(project, mid)
        iters += 1
        if r_mid.success and r_mid.outlet_pressure_pa >= target:
            lo = mid
            best_f = mid
            best_r = r_mid
            if (r_mid.outlet_pressure_pa - target) <= tol_pa:
                break
        else:
            hi = mid
        if (hi - lo) / max(1e-6, hi) <= 0.002:
            break

    return InverseSolveResult(
        success=True,
        mode="max_rate",
        target_outlet_pressure_pa=target,
        solved_inlet_pressure_pa=p_in,
        solved_flow_value=best_f,
        flow_unit=f_unit,
        verified_outlet_pressure_pa=best_r.outlet_pressure_pa,
        outlet_error_pa=best_r.outlet_pressure_pa - target,
        iterations=iters,
    )
