"""Unit tests for Feature 7: Scenario Manager."""

from __future__ import annotations

from app.charts import build_scenario_overlay_figure
from app.style import get_theme_palette
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)
from core.scenarios import (
    build_scenario_deltas,
    make_saved_scenario,
    summarize_input_diff,
)
from core.units import UnitPreferences


def _base_proj() -> ProjectConfig:
    return ProjectConfig(
        project_name="Base Line",
        fluid=FluidConfig(
            eos="PR",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=90.0),
                ComponentSpec(name="n-pentane", amount=10.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=310.0,
            flow_value=6.0,
            flow_unit="kg/s",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Main",
                section_type="Horizontal",
                length_m=1000.0,
                diameter_m=0.15,
                n_increments=8,
            )
        ],
    )


def test_scenario_manager_diff_deltas_and_overlay() -> None:
    p1 = _base_proj()
    r1 = run_pipeline_simulation(p1)
    assert r1.success

    p2 = p1.model_copy(deep=True)
    p2.conditions.flow_value = 9.0
    p2.sections[0].diameter_m = 0.20
    r2 = run_pipeline_simulation(p2)
    assert r2.success

    s1 = make_saved_scenario("Case A (Base)", p1, r1)
    s2 = make_saved_scenario("Case B (High Flow, Bigger ID)", p2, r2)

    diff_txt = summarize_input_diff(p1, p2, UnitPreferences())
    assert "Flow:" in diff_txt
    assert "ID:" in diff_txt

    deltas = build_scenario_deltas([s1, s2], baseline_name="Case A (Base)", units=UnitPreferences())
    assert len(deltas) == 2
    assert deltas[0].is_baseline is True
    assert deltas[0].delta_dp_pa == 0.0
    assert deltas[1].is_baseline is False
    assert abs(deltas[1].delta_dp_pa - (r2.total_dp_pa - r1.total_dp_pa)) < 1e-6

    fig = build_scenario_overlay_figure([s1, s2], UnitPreferences(), get_theme_palette(False))
    assert len(fig.data) == 6  # 2 scenarios * 3 subplots (P, T, HL)
