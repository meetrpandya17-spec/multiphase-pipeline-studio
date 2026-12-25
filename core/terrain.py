"""GIS & terrain elevation survey simplification preserving critical low/high points.

Uses Ramer-Douglas-Peucker (RDP, 1973) polyline simplification augmented with
mandatory pinning of strict local elevation minima (liquid/water accumulation sumps)
and local elevation maxima (high points / gas pockets), preventing terrain-slugging
or low-point holdup traps from being smoothed away during discretization.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.results import PipeSectionConfig


class TerrainPoint(BaseModel):
    """Single survey station along cumulative pipeline distance."""

    distance_m: float
    elevation_m: float


class TerrainSimplificationResult(BaseModel):
    """Simplified elevation profile and conversion quality metrics."""

    raw_point_count: int
    kept_point_count: int
    segment_count: int
    reduction_pct: float
    max_vertical_error_m: float
    preserved_low_points: int
    preserved_high_points: int
    kept_points: list[TerrainPoint] = Field(default_factory=list)
    low_point_distances_m: list[float] = Field(default_factory=list)
    high_point_distances_m: list[float] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _vertical_error_m(p: TerrainPoint, a: TerrainPoint, b: TerrainPoint) -> float:
    """Vertical deviation |z_p - z_interp(x_p)| between point p and chord a-b."""
    dx = b.distance_m - a.distance_m
    if abs(dx) < 1e-12:
        return abs(p.elevation_m - a.elevation_m)
    t = (p.distance_m - a.distance_m) / dx
    z_line = a.elevation_m + t * (b.elevation_m - a.elevation_m)
    return abs(p.elevation_m - z_line)


def _rdp_indices(points: list[TerrainPoint], start: int, end: int, tol_m: float, keep: set[int]) -> None:
    """Recursive Ramer-Douglas-Peucker using vertical error tolerance (m)."""
    if end <= start + 1:
        return
    best_idx = -1
    best_err = -1.0
    a, b = points[start], points[end]
    for i in range(start + 1, end):
        err = _vertical_error_m(points[i], a, b)
        if err > best_err:
            best_err = err
            best_idx = i
    if best_err > tol_m and best_idx != -1:
        keep.add(best_idx)
        _rdp_indices(points, start, best_idx, tol_m, keep)
        _rdp_indices(points, best_idx, end, tol_m, keep)


def simplify_terrain_profile(
    points: list[tuple[float, float]] | list[TerrainPoint],
    vertical_tolerance_m: float = 2.0,
    preserve_extrema: bool = True,
    max_segments: int = 40,
) -> TerrainSimplificationResult:
    """Simplify raw (distance_m, elevation_m) survey points while preserving low/high points."""
    cleaned: list[TerrainPoint] = []
    for pt in points:
        tp = pt if isinstance(pt, TerrainPoint) else TerrainPoint(distance_m=float(pt[0]), elevation_m=float(pt[1]))
        if math.isfinite(tp.distance_m) and math.isfinite(tp.elevation_m):
            cleaned.append(tp)

    cleaned.sort(key=lambda p: p.distance_m)
    # Deduplicate identical cumulative distances keeping last station
    dedup: list[TerrainPoint] = []
    for tp in cleaned:
        if dedup and abs(tp.distance_m - dedup[-1].distance_m) < 1e-9:
            dedup[-1] = tp
        else:
            dedup.append(tp)

    n = len(dedup)
    if n < 2:
        raise ValueError("Terrain simplification requires at least 2 distinct survey stations.")

    tol = max(0.0, float(vertical_tolerance_m))
    keep: set[int] = {0, n - 1}
    low_idxs: list[int] = []
    high_idxs: list[int] = []

    if preserve_extrema and n >= 3:
        for i in range(1, n - 1):
            zl, zc, zr = dedup[i - 1].elevation_m, dedup[i].elevation_m, dedup[i + 1].elevation_m
            if zc < zl and zc <= zr:
                low_idxs.append(i)
                keep.add(i)
            elif zc > zl and zc >= zr:
                high_idxs.append(i)
                keep.add(i)

    # Run RDP inside each anchored interval so pinned extrema remain intact
    anchors = sorted(keep)
    for a_i, b_i in zip(anchors[:-1], anchors[1:]):
        _rdp_indices(dedup, a_i, b_i, tol, keep)

    # Cap total segment count if requested by increasing tolerance progressively
    if max_segments >= 2 and (len(keep) - 1) > max_segments:
        ext_set = set(anchors)
        eff_tol = max(tol, 0.5)
        for _ in range(12):
            eff_tol *= 1.8
            trial = set(ext_set)
            for a_i, b_i in zip(anchors[:-1], anchors[1:]):
                _rdp_indices(dedup, a_i, b_i, eff_tol, trial)
            keep = trial
            if (len(keep) - 1) <= max_segments:
                break

    kept_sorted = sorted(keep)
    kept_pts = [dedup[i] for i in kept_sorted]

    # Measure true maximum vertical deviation against simplified polyline
    max_err = 0.0
    for s_idx in range(len(kept_sorted) - 1):
        i0, i1 = kept_sorted[s_idx], kept_sorted[s_idx + 1]
        for j in range(i0 + 1, i1):
            err = _vertical_error_m(dedup[j], dedup[i0], dedup[i1])
            if err > max_err:
                max_err = err

    seg_count = max(1, len(kept_pts) - 1)
    red_pct = 100.0 * (1.0 - (len(kept_pts) / n)) if n > 0 else 0.0
    notes = [
        f"Simplified {n} raw survey points into {seg_count} segments ({red_pct:.1f}% reduction).",
        f"Max vertical error: {max_err:.2f} m (tolerance target: {tol:.2f} m).",
    ]
    if preserve_extrema:
        notes.append(f"Preserved {len(low_idxs)} terrain low point(s) and {len(high_idxs)} high point(s).")

    return TerrainSimplificationResult(
        raw_point_count=n,
        kept_point_count=len(kept_pts),
        segment_count=seg_count,
        reduction_pct=red_pct,
        max_vertical_error_m=max_err,
        preserved_low_points=len(low_idxs),
        preserved_high_points=len(high_idxs),
        kept_points=kept_pts,
        low_point_distances_m=[dedup[i].distance_m for i in low_idxs],
        high_point_distances_m=[dedup[i].distance_m for i in high_idxs],
        notes=notes,
    )


def terrain_to_pipe_sections(
    result: TerrainSimplificationResult,
    od_m: float = 0.2191,
    wall_thickness_m: float = 0.00818,
    roughness_m: float = 4.5e-5,
    n_increments: int = 10,
) -> list[PipeSectionConfig]:
    """Convert simplified terrain stations into PipeSectionConfig segments (SI geometry)."""
    id_m = max(0.01, float(od_m) - 2.0 * float(wall_thickness_m))
    sections: list[PipeSectionConfig] = []
    pts = result.kept_points
    for idx, (a, b) in enumerate(zip(pts[:-1], pts[1:]), start=1):
        dx = b.distance_m - a.distance_m
        dz = b.elevation_m - a.elevation_m
        seg_len = math.hypot(dx, dz)
        if seg_len < 1e-3:
            continue
        ang_deg = math.degrees(math.asin(max(-1.0, min(1.0, dz / seg_len))))
        if abs(ang_deg) < 0.1:
            sec_type = "Horizontal"
            ang_deg = 0.0
            dz = 0.0
        elif ang_deg > 89.5:
            sec_type = "Vertical up"
            ang_deg = 90.0
        elif ang_deg < -89.5:
            sec_type = "Vertical down"
            ang_deg = -90.0
        else:
            sec_type = "Inclined"
        sections.append(
            PipeSectionConfig(
                name=f"Terrain Seg {idx}",
                section_type=sec_type,  # type: ignore[arg-type]
                length_m=round(seg_len, 3),
                diameter_m=id_m,
                od_m=float(od_m),
                wall_thickness_m=float(wall_thickness_m),
                angle_deg=round(ang_deg, 2),
                elevation_m=round(dz, 3),
                roughness_m=float(roughness_m),
                n_increments=max(1, int(n_increments)),
            )
        )
    return sections
