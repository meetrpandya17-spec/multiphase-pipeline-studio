"""Measured-data CSV ingestion, profile interpolation, error metrics (RMSE/MAPE/bias), and parity."""

from __future__ import annotations

import csv
import io
import math

from pydantic import BaseModel, Field

from core.results import SimulationResult
from core.units import length_to_si, pressure_to_si, temperature_to_si


class MeasuredDataPoint(BaseModel):
    """Single measured station along the pipeline in SI units."""

    distance_m: float
    pressure_pa: float | None = None
    temperature_k: float | None = None
    liquid_holdup: float | None = None


class MeasuredDataset(BaseModel):
    """Parsed measured stations."""

    points: list[MeasuredDataPoint] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ErrorMetricSummary(BaseModel):
    """Accuracy statistics comparing simulated predictions against measured points."""

    quantity: str
    count: int
    rmse: float
    mape_pct: float | None
    bias: float


class MeasuredComparisonPoint(BaseModel):
    """Paired simulated and measured value at one station distance (SI)."""

    distance_m: float
    sim_pressure_pa: float
    meas_pressure_pa: float | None = None
    sim_temperature_k: float
    meas_temperature_k: float | None = None
    sim_holdup: float
    meas_holdup: float | None = None


class MeasuredComparisonResult(BaseModel):
    """Paired profiles and error metrics for P, T, and optional holdup."""

    points: list[MeasuredComparisonPoint] = Field(default_factory=list)
    metrics: dict[str, ErrorMetricSummary] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def _detect_col(headers: list[str], prefixes: tuple[str, ...]) -> int | None:
    norm = [h.strip().lower().replace(" ", "_") for h in headers]
    for idx, col in enumerate(norm):
        base = col.split("(")[0].rstrip("_")
        if base in prefixes or any(base.startswith(p + "_") for p in prefixes):
            return idx
    return None


def _unit_from_header(header: str, default_unit: str, allowed: tuple[str, ...]) -> str:
    low = header.strip().lower().replace("(", "_").replace(")", "").replace(" ", "_")
    parts = [p for p in low.split("_") if p]
    for tok in reversed(parts):
        if tok in allowed:
            if tok == "c":
                return "C"
            if tok == "k":
                return "K"
            if tok == "f":
                return "F"
            if tok == "pa":
                return "Pa"
            if tok == "kpa":
                return "kPa"
            if tok == "mpa":
                return "MPa"
            if tok in ("bar", "bara"):
                return "bar"
            if tok in ("psi", "psia"):
                return "psi"
            if tok in ("m", "km", "ft"):
                return tok
    return default_unit


def _parse_opt_float(val: str) -> float | None:
    s = val.strip()
    if not s or s.lower() in ("nan", "na", "none", "-"):
        return None
    f = float(s)
    return f if math.isfinite(f) else None


def parse_measured_csv(
    csv_text: str,
    length_unit: str = "m",
    pressure_unit: str = "bar",
    temp_unit: str = "C",
) -> MeasuredDataset:
    """Parse CSV text with columns distance, P, T, and optional holdup into SI units."""
    reader = csv.reader(io.StringIO(csv_text.strip()))
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if len(rows) < 2:
        raise ValueError("CSV must contain a header row and at least one data row.")

    headers = rows[0]
    i_d = _detect_col(headers, ("distance", "dist", "x"))
    i_p = _detect_col(headers, ("p", "pressure", "press"))
    i_t = _detect_col(headers, ("t", "temp", "temperature"))
    i_hl = _detect_col(headers, ("holdup", "hl", "h_l", "liquid_holdup"))

    if i_d is None:
        raise ValueError("Missing required 'distance' column in CSV.")
    if i_p is None and i_t is None and i_hl is None:
        raise ValueError("CSV must contain at least one of 'P', 'T', or 'holdup' columns.")

    d_u = _unit_from_header(headers[i_d], length_unit, ("m", "km", "ft"))
    p_u = _unit_from_header(headers[i_p], pressure_unit, ("pa", "kpa", "mpa", "bar", "bara", "psi", "psia")) if i_p is not None else pressure_unit
    t_u = _unit_from_header(headers[i_t], temp_unit, ("c", "k", "f")) if i_t is not None else temp_unit

    pts: list[MeasuredDataPoint] = []
    warns: list[str] = []
    for r_idx, row in enumerate(rows[1:], start=2):
        if len(row) <= i_d:
            continue
        d_raw = _parse_opt_float(row[i_d])
        if d_raw is None:
            warns.append(f"Skipped row {r_idx}: missing distance value.")
            continue
        p_raw = _parse_opt_float(row[i_p]) if (i_p is not None and len(row) > i_p) else None
        t_raw = _parse_opt_float(row[i_t]) if (i_t is not None and len(row) > i_t) else None
        hl_raw = _parse_opt_float(row[i_hl]) if (i_hl is not None and len(row) > i_hl) else None

        pts.append(
            MeasuredDataPoint(
                distance_m=length_to_si(d_raw, d_u),
                pressure_pa=pressure_to_si(p_raw, p_u) if p_raw is not None else None,
                temperature_k=temperature_to_si(t_raw, t_u) if t_raw is not None else None,
                liquid_holdup=hl_raw,
            )
        )

    pts.sort(key=lambda pt: pt.distance_m)
    if not pts:
        raise ValueError("No valid data rows found in CSV.")
    return MeasuredDataset(points=pts, warnings=warns)


def _interp_1d(xs: list[float], ys: list[float], x_target: float) -> float:
    if not xs:
        return 0.0
    if x_target <= xs[0]:
        return ys[0]
    if x_target >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        x1, x2 = xs[i], xs[i + 1]
        if x1 <= x_target <= x2:
            if x2 <= x1 + 1e-12:
                return ys[i]
            f = (x_target - x1) / (x2 - x1)
            return ys[i] * (1.0 - f) + ys[i + 1] * f
    return ys[-1]


def _compute_metrics(quantity: str, pairs: list[tuple[float, float]]) -> ErrorMetricSummary | None:
    """Compute RMSE, MAPE (%), and Bias = mean(sim - meas)."""
    if not pairs:
        return None
    errs = [sim - meas for sim, meas in pairs]
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    bias = sum(errs) / len(errs)
    rel = [abs(sim - meas) / abs(meas) * 100.0 for sim, meas in pairs if abs(meas) > 1e-9]
    mape = sum(rel) / len(rel) if rel else None
    return ErrorMetricSummary(
        quantity=quantity,
        count=len(pairs),
        rmse=rmse,
        mape_pct=mape,
        bias=bias,
    )


def compare_measured_to_simulation(
    dataset: MeasuredDataset,
    result: SimulationResult,
) -> MeasuredComparisonResult:
    """Interpolate solved profiles at measured distances and compute RMSE, MAPE, and bias."""
    if not result.success or not result.nodes:
        raise ValueError("Cannot compare measured data without a successful pipeline simulation.")

    nd_d = [n.distance_m for n in result.nodes]
    nd_p = [n.pressure_pa for n in result.nodes]
    nd_t = [n.temperature_k for n in result.nodes]
    nd_hl = [n.liquid_holdup for n in result.nodes]

    warns = list(dataset.warnings)
    max_d = nd_d[-1]
    out_of_range = sum(1 for pt in dataset.points if pt.distance_m < -1e-6 or pt.distance_m > max_d + 1e-6)
    if out_of_range:
        warns.append(
            f"{out_of_range} measured station(s) lie outside pipeline length [0, {max_d:.1f} m] and were clamped to endpoint values."
        )

    paired: list[MeasuredComparisonPoint] = []
    p_pairs: list[tuple[float, float]] = []
    t_pairs: list[tuple[float, float]] = []
    hl_pairs: list[tuple[float, float]] = []

    for pt in dataset.points:
        sp = _interp_1d(nd_d, nd_p, pt.distance_m)
        st_k = _interp_1d(nd_d, nd_t, pt.distance_m)
        shl = _interp_1d(nd_d, nd_hl, pt.distance_m)
        paired.append(
            MeasuredComparisonPoint(
                distance_m=pt.distance_m,
                sim_pressure_pa=sp,
                meas_pressure_pa=pt.pressure_pa,
                sim_temperature_k=st_k,
                meas_temperature_k=pt.temperature_k,
                sim_holdup=shl,
                meas_holdup=pt.liquid_holdup,
            )
        )
        if pt.pressure_pa is not None:
            p_pairs.append((sp, pt.pressure_pa))
        if pt.temperature_k is not None:
            t_pairs.append((st_k, pt.temperature_k))
        if pt.liquid_holdup is not None:
            hl_pairs.append((shl, pt.liquid_holdup))

    metrics: dict[str, ErrorMetricSummary] = {}
    for key, pairs in (("pressure", p_pairs), ("temperature", t_pairs), ("holdup", hl_pairs)):
        m = _compute_metrics(key, pairs)
        if m is not None:
            metrics[key] = m

    return MeasuredComparisonResult(
        points=paired,
        metrics=metrics,
        warnings=warns,
        computed_outside_neqsim=True,
    )
