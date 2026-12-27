"""Integration tests for single-phase sanity, fittings, exports, and all presets end-to-end."""

import pytest

from core.export import (
    export_excel_bytes,
    export_html_report,
    export_profiles_csv,
    export_sections_csv,
)
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)
from core.units import UnitPreferences
from tests.fixtures import make_test_projects


def test_single_phase_gas_sanity() -> None:
    proj = ProjectConfig(
        project_name="Single-Phase Methane",
        fluid=FluidConfig(
            eos="SRK",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=100.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=4_000_000.0,  # 40 bar
            inlet_temperature_k=300.15,
            flow_value=5.0,
            flow_unit="kg/s",
            ambient_temperature_k=288.15,
            u_value_w_m2k=10.0,
            thermal_mode="SPECIFIED_U",
        ),
        sections=[
            PipeSectionConfig(
                name="Gas Line",
                section_type="Horizontal",
                length_m=500.0,
                diameter_m=0.15,
                n_increments=10,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success, res.error_message
    assert res.total_dp_pa > 0.0
    assert res.max_holdup == pytest.approx(0.0, abs=1e-6)
    assert res.single_phase_message is not None
    assert "gas" in res.single_phase_message.lower()


def test_single_phase_liquid_sanity() -> None:
    proj = ProjectConfig(
        project_name="Single-Phase Water",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="water", amount=100.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=1_500_000.0,  # 15 bar
            inlet_temperature_k=298.15,
            flow_value=10.0,
            flow_unit="kg/s",
            thermal_mode="ADIABATIC",
        ),
        sections=[
            PipeSectionConfig(
                name="Water Line",
                section_type="Horizontal",
                length_m=200.0,
                diameter_m=0.15,
                n_increments=10,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success, res.error_message
    assert res.total_dp_pa > 0.0
    assert res.max_holdup == pytest.approx(1.0, abs=1e-6)
    assert res.single_phase_message is not None
    assert "liquid" in res.single_phase_message.lower()


@pytest.mark.parametrize("case_name", list(make_test_projects().keys()))
def test_case_end_to_end(case_name: str) -> None:
    cases = make_test_projects()
    proj = cases[case_name]
    res = run_pipeline_simulation(proj)
    assert res.success, f"{case_name} failed: {res.error_message}\n{res.error_details}"
    assert res.outlet_pressure_pa < res.inlet_pressure_pa
    assert res.outlet_pressure_pa > 0.0
    assert res.total_dp_pa > 0.0
    assert 0.0 <= res.max_holdup <= 1.0
    assert len(res.sections) == len(proj.sections)
    assert len(res.nodes) >= len(proj.sections)

    # Verify exports work for every solved preset
    units = UnitPreferences()
    assert len(export_sections_csv(res, units)) > 50
    assert len(export_profiles_csv(res, units)) > 100
    assert len(export_excel_bytes(proj, res, units)) > 1000
    assert b"Multiphase Pipeline Studio" in export_html_report(proj, res, units)


@pytest.mark.parametrize("model_name", ["TwoFluidPipe", "PipeGray"])
def test_alternative_pipe_models(model_name: str) -> None:
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"].model_copy(deep=True)
    proj.conditions.pipe_model = model_name  # type: ignore[assignment]
    if model_name == "PipeGray":
        proj.conditions.thermal_mode = "ISOTHERMAL"
    res = run_pipeline_simulation(proj)
    assert res.success, f"{model_name} failed: {res.error_message}"
    assert res.total_dp_pa > 0.0
    assert len(res.nodes) > 0

