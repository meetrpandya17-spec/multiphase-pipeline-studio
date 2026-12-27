"""Unit tests for Feature 5: Sensitivity & NPS Diameter Sizing Solver."""

from __future__ import annotations

from app.charts import build_sweep_figure, build_tornado_figure
from app.style import get_theme_palette
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)
from core.sensitivity import (
    run_diameter_sweep,
    run_flow_sweep,
    run_tornado_sensitivity,
    solve_pipe_diameter,
)
from core.units import UnitPreferences


def _sample_project(with_water: bool = True) -> ProjectConfig:
    comps = [
        ComponentSpec(name="methane", amount=85.0),
        ComponentSpec(name="n-pentane", amount=5.0),
    ]
    if with_water:
        comps.append(ComponentSpec(name="water", amount=10.0))
    return ProjectConfig(
        project_name="Sensitivity Test",
        fluid=FluidConfig(eos="CPA" if with_water else "PR", basis="mol%", components=comps),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=315.0,
            flow_value=8.0,
            flow_unit="kg/s",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Mainline",
                section_type="Horizontal",
                length_m=1000.0,
                diameter_m=0.15,
                roughness_m=4.5e-5,
                n_increments=8,
            )
        ],
    )


def test_tornado_sensitivity_physical_trends_and_chart() -> None:
    proj = _sample_project(with_water=True)
    tor = run_tornado_sensitivity(proj, delta_frac=0.20)
    assert tor.base_success
    assert len(tor.bars) == 6
    by_name = {b.parameter: b for b in tor.bars}
    assert by_name["Water fraction"].available is True
    assert (by_name["Flow rate"].high_dp_pa or 0) > (by_name["Flow rate"].low_dp_pa or 0)
    assert (by_name["Pipe diameter"].low_dp_pa or 0) > (by_name["Pipe diameter"].high_dp_pa or 0)

    # Sorted descending by swing among available bars
    swings = [b.swing_pa for b in tor.bars if b.available]
    assert swings == sorted(swings, reverse=True)

    fig = build_tornado_figure(tor, UnitPreferences(), get_theme_palette(False))
    assert len(fig.data) == 2

    # Dry gas marks Water fraction unavailable without crashing
    tor_dry = run_tornado_sensitivity(_sample_project(with_water=False), delta_frac=0.20)
    assert next(b for b in tor_dry.bars if b.parameter == "Water fraction").available is False


def test_flow_and_diameter_sweeps() -> None:
    proj = _sample_project(with_water=False)
    fs = run_flow_sweep(proj, factors=(0.6, 1.0, 1.4))
    ds = run_diameter_sweep(proj, factors=(0.7, 1.0, 1.3))
    assert all(pt.success for pt in fs.points)
    assert all(pt.success for pt in ds.points)
    # Increasing flow raises dP; increasing diameter lowers dP
    f_dps = [pt.dp_pa or 0.0 for pt in fs.points]
    d_dps = [pt.dp_pa or 0.0 for pt in ds.points]
    assert f_dps[0] < f_dps[1] < f_dps[2]
    assert d_dps[0] > d_dps[1] > d_dps[2]

    fig_f = build_sweep_figure(
        fs, "Flow (kg/s)", [p.x_value for p in fs.points], UnitPreferences(), get_theme_palette(False)
    )
    assert len(fig_f.data) >= 2


def test_sizing_solver_shows_all_candidates_and_picks_smallest_passing() -> None:
    proj = _sample_project(with_water=False)
    res = solve_pipe_diameter(
        proj,
        max_dp_pa=100_000.0,  # 1 bar limit over 1 km
        max_erosional_ratio=1.0,
        max_velocity_m_s=20.0,
        schedule_filter="STD",
    )
    assert len(res.candidates) == 12  # NPS 2 through 24 STD
    assert any(not c.passes_all for c in res.candidates)  # Small diameters fail
    passing = [c for c in res.candidates if c.passes_all]
    assert len(passing) >= 1
    rec = [c for c in res.candidates if c.recommended]
    assert len(rec) == 1
    assert rec[0].id_m == min(c.id_m for c in passing)
    assert res.recommended_id_m == rec[0].id_m
