"""Unit tests for core/terrain.py RDP survey simplification & extrema preservation."""

from __future__ import annotations

import math

import pytest

from core.terrain import simplify_terrain_profile, terrain_to_pipe_sections


def test_simplify_terrain_preserves_low_and_high_points() -> None:
    """A 201-point undulating survey must shrink drastically while keeping every low/high point."""
    raw = [(float(i * 10), 20.0 * math.sin(2.0 * math.pi * i / 100.0)) for i in range(201)]
    res = simplify_terrain_profile(raw, vertical_tolerance_m=1.5, preserve_extrema=True, max_segments=30)

    assert res.raw_point_count == 201
    assert res.segment_count < 25
    assert res.reduction_pct > 85.0
    assert res.max_vertical_error_m <= 1.5 + 1e-6
    # Two peaks (x=250, 1250) and two troughs (x=750, 1750)
    kept_x = {round(p.distance_m, 1) for p in res.kept_points}
    assert {250.0, 750.0, 1250.0, 1750.0}.issubset(kept_x)
    assert res.preserved_low_points == 2
    assert res.preserved_high_points == 2


def test_terrain_to_pipe_sections_preserves_total_elevation() -> None:
    """Converted pipe sections must match end-to-end elevation change within rounding."""
    raw = [(0.0, 0.0), (500.0, 0.0), (1000.0, -40.0), (1500.0, 10.0)]
    res = simplify_terrain_profile(raw, vertical_tolerance_m=0.5, preserve_extrema=True)
    secs = terrain_to_pipe_sections(res, od_m=0.2191, wall_thickness_m=0.00818)
    assert len(secs) == 3
    total_dz = sum(s.elevation_m for s in secs)
    assert total_dz == pytest.approx(10.0, abs=0.05)
    assert secs[0].section_type == "Horizontal"
    assert secs[1].section_type == "Inclined" and secs[1].angle_deg < 0.0
    assert secs[2].section_type == "Inclined" and secs[2].angle_deg > 0.0


def test_simplify_terrain_rejects_single_point() -> None:
    """Less than 2 distinct stations raises ValueError."""
    with pytest.raises(ValueError, match="at least 2"):
        simplify_terrain_profile([(0.0, 5.0), (0.0, 5.0)])
