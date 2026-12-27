"""Parametrised edge-case matrix verifying finite results or clear validation errors."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from core.checks import has_blocking_errors, validate_project
from core.pipeline import PipelineSimulationError, run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)


def _edge_project(
    *,
    components: list[ComponentSpec] | None = None,
    p_in_pa: float = 5_000_000.0,
    t_in_k: float = 310.0,
    flow_kg_s: float = 2.0,
    sections: list[PipeSectionConfig] | None = None,
    allow_construct: bool = False,
) -> ProjectConfig:
    fluid = FluidConfig(
        eos="PR",
        basis="mol%",
        components=components or [ComponentSpec(name="methane", amount=100.0)],
    )
    if allow_construct:
        cond = OperatingConditions.model_construct(
            inlet_pressure_pa=p_in_pa,
            inlet_temperature_k=t_in_k,
            flow_value=flow_kg_s,
            flow_unit="kg/s",
            pipe_model="PipeBeggsAndBrills",
            thermal_mode="ADIABATIC",
            ambient_temperature_k=288.15,
            u_value_w_m2k=15.0,
            erosional_c_factor=100.0,
            single_phase_efficiency=1.0,
            friction_multiplier=1.0,
            fitting_k_method="Crane",
            use_chisholm_two_phase_fittings=False,
            adaptive_increments=False,
        )
        return ProjectConfig.model_construct(
            project_name="Edge Case Construct",
            fluid=fluid,
            conditions=cond,
            sections=sections if sections is not None else [PipeSectionConfig(name="Main", length_m=200.0, diameter_m=0.20, n_increments=5)],
        )
    return ProjectConfig(
        project_name="Edge Case",
        fluid=fluid,
        conditions=OperatingConditions(
            inlet_pressure_pa=p_in_pa,
            inlet_temperature_k=t_in_k,
            flow_value=flow_kg_s,
            flow_unit="kg/s",
            thermal_mode="ADIABATIC",
        ),
        sections=sections if sections is not None else [PipeSectionConfig(name="Main", length_m=200.0, diameter_m=0.20, n_increments=5)],
    )


def _assert_clean_result_or_clear_error(proj: ProjectConfig) -> None:
    issues = validate_project(proj)
    res = run_pipeline_simulation(proj)
    if has_blocking_errors(issues):
        assert res.success is False
        assert res.error_message and len(res.error_message.strip()) > 10
        assert "Traceback" not in res.error_message
        return
    if res.success:
        assert math.isfinite(res.total_dp_pa)
        assert math.isfinite(res.outlet_pressure_pa) and res.outlet_pressure_pa > 0.0
        assert math.isfinite(res.outlet_temperature_k) and res.outlet_temperature_k > 0.0
        assert 0.0 <= res.max_holdup <= 1.0
        assert all(math.isfinite(n.pressure_pa) and math.isfinite(n.temperature_k) for n in res.nodes)
    else:
        assert res.error_message and len(res.error_message.strip()) > 10


def _build_case(case_id: str) -> ProjectConfig:
    if case_id == "zero_flow":
        return _edge_project(flow_kg_s=0.0, allow_construct=True)
    if case_id == "negative_flow":
        return _edge_project(flow_kg_s=-3.0, allow_construct=True)
    if case_id == "diameter_le_zero":
        sec = PipeSectionConfig.model_construct(name="ZeroD", section_type="Horizontal", length_m=100.0, diameter_m=0.0, roughness_m=4.5e-5, wall_thickness_m=0.005, n_increments=5)
        return _edge_project(sections=[sec], allow_construct=True)
    if case_id == "wall_ge_radius":
        sec = PipeSectionConfig.model_construct(name="ThickWall", section_type="Horizontal", length_m=100.0, diameter_m=-0.02, od_m=0.10, wall_thickness_m=0.06, roughness_m=4.5e-5, n_increments=5)
        return _edge_project(sections=[sec], allow_construct=True)
    if case_id == "length_zero":
        sec = PipeSectionConfig.model_construct(name="ZeroL", section_type="Horizontal", length_m=0.0, diameter_m=0.20, roughness_m=4.5e-5, wall_thickness_m=0.008, n_increments=5)
        return _edge_project(sections=[sec], allow_construct=True)
    if case_id == "single_component":
        return _edge_project(components=[ComponentSpec(name="methane", amount=100.0)])
    if case_id == "pure_water":
        return _edge_project(
            components=[ComponentSpec(name="water", amount=100.0)],
            p_in_pa=1_000_000.0,
            t_in_k=315.0,
            flow_kg_s=10.0,
        )
    if case_id == "high_t_gas":
        return _edge_project(
            components=[ComponentSpec(name="methane", amount=90.0), ComponentSpec(name="nitrogen", amount=10.0)],
            p_in_pa=4_000_000.0,
            t_in_k=550.0,
            flow_kg_s=5.0,
        )
    if case_id == "low_inlet_p":
        return _edge_project(
            components=[ComponentSpec(name="methane", amount=100.0)],
            p_in_pa=80_000.0,
            t_in_k=300.0,
            flow_kg_s=0.5,
        )
    if case_id == "one_increment":
        sec = PipeSectionConfig(name="OneInc", length_m=200.0, diameter_m=0.20, n_increments=1)
        return _edge_project(sections=[sec])
    if case_id == "five_hundred_increments":
        sec = PipeSectionConfig(name="FineInc", length_m=500.0, diameter_m=0.20, n_increments=500)
        return _edge_project(sections=[sec])
    if case_id == "empty_sections":
        return _edge_project(sections=[], allow_construct=True)
    if case_id == "nan_input":
        return _edge_project(p_in_pa=float("nan"), allow_construct=True)
    if case_id == "extreme_roughness":
        sec = PipeSectionConfig(name="VeryRough", length_m=200.0, diameter_m=0.20, roughness_m=0.05, n_increments=5)
        return _edge_project(sections=[sec], p_in_pa=5_000_000.0, flow_kg_s=2.0)
    raise AssertionError(f"Unknown case_id {case_id}")


@pytest.mark.parametrize(
    ("case_id", "expect_blocking"),
    [
        ("zero_flow", True),
        ("negative_flow", True),
        ("diameter_le_zero", True),
        ("wall_ge_radius", True),
        ("length_zero", True),
        ("single_component", False),
        ("pure_water", False),
        ("high_t_gas", False),
        ("low_inlet_p", False),
        ("one_increment", False),
        ("five_hundred_increments", False),
        ("empty_sections", True),
        ("nan_input", True),
        ("extreme_roughness", False),
    ],
)
def test_edge_case_matrix(case_id: str, expect_blocking: bool) -> None:
    """Every edge case either returns a finite SimulationResult or yields a clear validation/solver error."""
    try:
        proj = _build_case(case_id)
    except (ValueError, ValidationError, PipelineSimulationError) as exc:
        assert expect_blocking
        assert len(str(exc).strip()) > 10
        return

    issues = validate_project(proj)
    if expect_blocking:
        assert has_blocking_errors(issues), f"{case_id} should have failed validation cleanly, got: {issues}"
    _assert_clean_result_or_clear_error(proj)
