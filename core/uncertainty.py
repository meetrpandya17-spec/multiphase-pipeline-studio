"""Monte Carlo uncertainty propagation (N <= 200) over roughness, flow, U-value, and inlet T."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import random
from typing import Callable, Literal

import jpype
from pydantic import BaseModel, Field

from core.fluids import get_jneqsim
from core.pipeline import run_pipeline_simulation
from core.results import ProjectConfig, SimulationResult


class UncertaintySpec(BaseModel):
    """Input uncertainty bounds for Monte Carlo simulation."""

    n_samples: int = Field(default=30, ge=2, le=200)
    distribution: Literal["uniform", "normal"] = "uniform"
    roughness_rel_pct: float = Field(default=20.0, ge=0.0, le=90.0)
    flow_rel_pct: float = Field(default=10.0, ge=0.0, le=80.0)
    u_value_rel_pct: float = Field(default=20.0, ge=0.0, le=90.0)
    inlet_t_abs_k: float = Field(default=3.0, ge=0.0, le=50.0)
    holdup_mult_rel_pct: float = Field(default=0.0, ge=0.0, le=50.0)  # deprecated no-op; quantiles come from real solver runs
    seed: int = 42


class UncertaintyResult(BaseModel):
    """P10/P50/P90 pressure bands and quantiles for dP, outlet P, arrival T & max holdup."""

    n_requested: int
    n_completed: int
    n_succeeded: int
    n_failed: int = 0
    cancelled: bool = False
    distances_m: list[float] = Field(default_factory=list)
    p10_pressure_pa: list[float] = Field(default_factory=list)
    p50_pressure_pa: list[float] = Field(default_factory=list)
    p90_pressure_pa: list[float] = Field(default_factory=list)
    dp_samples_pa: list[float] = Field(default_factory=list)
    dp_p10_pa: float = 0.0
    dp_p50_pa: float = 0.0
    dp_p90_pa: float = 0.0
    dp_mean_pa: float = 0.0
    dp_std_pa: float = 0.0
    outlet_p_p10_pa: float = 0.0
    outlet_p_p50_pa: float = 0.0
    outlet_p_p90_pa: float = 0.0
    outlet_t_p10_k: float = 0.0
    outlet_t_p50_k: float = 0.0
    outlet_t_p90_k: float = 0.0
    holdup_p10: float = 0.0
    holdup_p50: float = 0.0
    holdup_p90: float = 0.0
    computed_outside_neqsim: bool = True


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile q in [0, 1] on a pre-sorted non-empty list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _inv_norm_cdf(u: float) -> float:
    """Acklam-free binary search inverse normal CDF accurate to ~1e-8 for u in (0, 1)."""
    u = max(1e-6, min(1.0 - 1e-6, u))
    lo, hi = -5.5, 5.5
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < u:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_lhs_draws(n_samples: int, n_dims: int, seed: int = 42) -> list[list[float]]:
    """Generate stratified Latin Hypercube uniform draws in (0, 1)^n_dims."""
    rng = random.Random(seed)
    cols: list[list[float]] = []
    for _ in range(n_dims):
        col = [(i + rng.random()) / n_samples for i in range(n_samples)]
        rng.shuffle(col)
        cols.append(col)
    return [[cols[d][i] for d in range(n_dims)] for i in range(n_samples)]


def _map_draw_to_signed_unit(u: float, distribution: str) -> float:
    """Map u in (0,1) to [-1, +1] (uniform) or approx [-1, +1] clipped normal (3-sigma = 1)."""
    if distribution == "normal":
        return max(-1.5, min(1.5, _inv_norm_cdf(u) / 2.0))
    return 2.0 * u - 1.0


def _run_one_threadsafe(proj: ProjectConfig) -> SimulationResult:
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


def _interp_pressure(nodes_dist: list[float], nodes_p: list[float], target_d: float) -> float:
    if not nodes_dist:
        return 0.0
    if target_d <= nodes_dist[0]:
        return nodes_p[0]
    if target_d >= nodes_dist[-1]:
        return nodes_p[-1]
    for i in range(len(nodes_dist) - 1):
        d1, d2 = nodes_dist[i], nodes_dist[i + 1]
        if d1 <= target_d <= d2:
            if d2 <= d1 + 1e-12:
                return nodes_p[i]
            f = (target_d - d1) / (d2 - d1)
            return nodes_p[i] * (1.0 - f) + nodes_p[i + 1] * f
    return nodes_p[-1]


def run_monte_carlo_uncertainty(
    project: ProjectConfig,
    spec: UncertaintySpec,
    max_workers: int = 1,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> UncertaintyResult:
    """Propagate input uncertainty through NeqSim pipeline solver and summarize P10/P50/P90."""
    n = min(max(spec.n_samples, 2), 200)
    draws = generate_lhs_draws(n, 4, seed=spec.seed)
    get_jneqsim()

    cases: list[ProjectConfig] = []
    for u_r, u_f, u_u, u_t in draws:
        sr = _map_draw_to_signed_unit(u_r, spec.distribution)
        sf = _map_draw_to_signed_unit(u_f, spec.distribution)
        su = _map_draw_to_signed_unit(u_u, spec.distribution)
        st_k = _map_draw_to_signed_unit(u_t, spec.distribution)

        c = project.model_copy(deep=True)
        for sec in c.sections:
            sec.roughness_m = max(0.0, sec.roughness_m * max(0.05, 1.0 + sr * (spec.roughness_rel_pct / 100.0)))
        c.conditions.flow_value = max(1e-6, c.conditions.flow_value * max(0.05, 1.0 + sf * (spec.flow_rel_pct / 100.0)))
        c.conditions.u_value_w_m2k = max(0.0, c.conditions.u_value_w_m2k * max(0.05, 1.0 + su * (spec.u_value_rel_pct / 100.0)))
        c.conditions.inlet_temperature_k = max(100.0, c.conditions.inlet_temperature_k + st_k * spec.inlet_t_abs_k)
        cases.append(c)

    completed_runs: list[SimulationResult] = []
    cancelled = False
    batch_size = max(1, max_workers)

    if batch_size <= 1:
        for case in cases:
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            completed_runs.append(_run_one_threadsafe(case))
            if progress_cb is not None:
                progress_cb(len(completed_runs), n)
    else:
        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            for start in range(0, len(cases), batch_size):
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    break
                chunk = cases[start : start + batch_size]
                chunk_res = list(executor.map(_run_one_threadsafe, chunk))
                completed_runs.extend(chunk_res)
                if progress_cb is not None:
                    progress_cb(len(completed_runs), n)

    ok_runs = [r for r in completed_runs if r.success and r.nodes]
    failed_count = len(completed_runs) - len(ok_runs)

    if not ok_runs:
        return UncertaintyResult(
            n_requested=n,
            n_completed=len(completed_runs),
            n_succeeded=0,
            n_failed=failed_count,
            cancelled=cancelled,
        )

    ref_dists = [nd.distance_m for nd in ok_runs[0].nodes]
    profiles_p: list[list[float]] = []
    for r in ok_runs:
        r_d = [nd.distance_m for nd in r.nodes]
        r_p = [nd.pressure_pa for nd in r.nodes]
        if len(r_d) == len(ref_dists) and all(abs(a - b) < 1e-6 for a, b in zip(r_d, ref_dists)):
            profiles_p.append(r_p)
        else:
            profiles_p.append([_interp_pressure(r_d, r_p, d) for d in ref_dists])

    p10_band: list[float] = []
    p50_band: list[float] = []
    p90_band: list[float] = []
    for j in range(len(ref_dists)):
        col = sorted(prof[j] for prof in profiles_p)
        p10_band.append(_percentile(col, 0.10))
        p50_band.append(_percentile(col, 0.50))
        p90_band.append(_percentile(col, 0.90))

    dps = [r.total_dp_pa for r in ok_runs]
    dps_sorted = sorted(dps)
    mean_dp = sum(dps) / len(dps)
    var_dp = sum((x - mean_dp) ** 2 for x in dps) / len(dps)

    out_ps = sorted(r.outlet_pressure_pa for r in ok_runs)
    out_ts = sorted(r.outlet_temperature_k for r in ok_runs)
    hls = sorted(min(1.0, max(0.0, r.max_holdup)) for r in ok_runs)

    return UncertaintyResult(
        n_requested=n,
        n_completed=len(completed_runs),
        n_succeeded=len(ok_runs),
        n_failed=failed_count,
        cancelled=cancelled,
        distances_m=ref_dists,
        p10_pressure_pa=p10_band,
        p50_pressure_pa=p50_band,
        p90_pressure_pa=p90_band,
        dp_samples_pa=dps,
        dp_p10_pa=_percentile(dps_sorted, 0.10),
        dp_p50_pa=_percentile(dps_sorted, 0.50),
        dp_p90_pa=_percentile(dps_sorted, 0.90),
        dp_mean_pa=mean_dp,
        dp_std_pa=math.sqrt(var_dp),
        outlet_p_p10_pa=_percentile(out_ps, 0.10),
        outlet_p_p50_pa=_percentile(out_ps, 0.50),
        outlet_p_p90_pa=_percentile(out_ps, 0.90),
        outlet_t_p10_k=_percentile(out_ts, 0.10),
        outlet_t_p50_k=_percentile(out_ts, 0.50),
        outlet_t_p90_k=_percentile(out_ts, 0.90),
        holdup_p10=_percentile(hls, 0.10),
        holdup_p50=_percentile(hls, 0.50),
        holdup_p90=_percentile(hls, 0.90),
        computed_outside_neqsim=True,
    )
