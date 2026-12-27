"""Unit tests for Feature 3: Beggs-Brill Flow-Pattern Map."""

from __future__ import annotations

from app.charts import build_flow_pattern_map_figure
from app.style import get_theme_palette
from core.flow_map import (
    beggs_brill_l1,
    beggs_brill_l2,
    beggs_brill_l3,
    beggs_brill_l4,
    classify_beggs_brill_point,
    compute_flow_map_boundaries,
    extract_section_flow_map_points,
)
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)


def test_beggs_brill_region_classification_canonical_points() -> None:
    assert classify_beggs_brill_point(0.05, 0.05) == "SEGREGATED"
    assert classify_beggs_brill_point(0.05, 3.0) == "TRANSITION"
    assert classify_beggs_brill_point(0.1074, 23.923) == "INTERMITTENT"
    assert classify_beggs_brill_point(0.10, 500.0) == "DISTRIBUTED"
    assert beggs_brill_l1(0.1) > beggs_brill_l3(0.1) > beggs_brill_l2(0.1)
    assert beggs_brill_l4(0.5) > beggs_brill_l3(0.5)


def test_flow_map_boundaries_shape() -> None:
    b = compute_flow_map_boundaries(n_pts=40)
    assert set(b.keys()) == {"L1", "L2", "L3", "L4"}
    for name, (xs, ys) in b.items():
        assert len(xs) == len(ys) and len(xs) >= 20
        assert all(x > 0 and y > 0 for x, y in zip(xs, ys))


def test_flow_map_extracts_sections_skips_fittings_and_renders() -> None:
    proj = ProjectConfig(
        project_name="Flow Map Test",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=80.0),
                ComponentSpec(name="n-pentane", amount=10.0),
                ComponentSpec(name="water", amount=10.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=320.15,
            flow_value=8.0,
            flow_unit="kg/s",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Horizontal Feed",
                section_type="Horizontal",
                length_m=300.0,
                diameter_m=0.15,
                n_increments=10,
            ),
            PipeSectionConfig(
                name="Bend",
                section_type="Elbow 90 deg",
                length_m=0.0,
                diameter_m=0.15,
                k_minor=0.75,
            ),
            PipeSectionConfig(
                name="Uphill Riser",
                section_type="Inclined",
                length_m=500.0,
                angle_deg=11.0,
                diameter_m=0.15,
                n_increments=15,
            ),
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success
    analysis = extract_section_flow_map_points(res)
    # Zero-length elbow is excluded; 2 pipe sections plotted
    assert len(analysis.points) == 2
    assert analysis.points[0].section_name == "Horizontal Feed"
    assert analysis.points[1].section_name == "Uphill Riser"
    for pt in analysis.points:
        assert pt.froude > 0
        assert 0.0 <= pt.lambda_l <= 1.0
        assert pt.nearest_boundary in {"L1", "L2", "L3", "L4"}

    fig = build_flow_pattern_map_figure(res, get_theme_palette(False))
    assert len(fig.data) >= 5  # 4 boundary curves + at least 1 section point
