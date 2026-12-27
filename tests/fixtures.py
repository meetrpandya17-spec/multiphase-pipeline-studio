"""Explicit code-constructed test project fixtures (no application presets)."""

from __future__ import annotations

from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)


def make_test_projects() -> dict[str, ProjectConfig]:
    """Construct representative engineering test cases directly in code for tests."""
    return {
        "Air-Water (Two-Phase)": ProjectConfig(
            project_name="Air-Water Two-Phase Test",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[
                    ComponentSpec(name="nitrogen", amount=71.1),
                    ComponentSpec(name="oxygen", amount=18.9),
                    ComponentSpec(name="water", amount=10.0),
                ],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=1_000_000.0,
                inlet_temperature_k=298.15,
                flow_value=1.0,
                flow_unit="kg/s",
                ambient_temperature_k=293.15,
                u_value_w_m2k=15.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Horizontal Run", section_type="Horizontal", length_m=150.0, diameter_m=0.10, roughness_m=4.5e-5, n_increments=20),
                PipeSectionConfig(name="90 deg Elbow", section_type="Elbow 90 deg", length_m=0.0, diameter_m=0.10, k_minor=0.75, fitting_label="90 deg standard elbow (R/D = 1.0)", n_increments=1),
                PipeSectionConfig(name="Vertical Riser", section_type="Vertical up", length_m=15.0, diameter_m=0.10, angle_deg=90.0, elevation_m=15.0, roughness_m=4.5e-5, n_increments=15),
            ],
        ),
        "CO2-Water (Dense/Gas + Aqueous)": ProjectConfig(
            project_name="CO2-Water Pipeline",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[ComponentSpec(name="CO2", amount=92.0), ComponentSpec(name="water", amount=8.0)],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=6_000_000.0,
                inlet_temperature_k=313.15,
                flow_value=15.0,
                flow_unit="kg/s",
                ambient_temperature_k=283.15,
                u_value_w_m2k=12.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Downhill Slope", section_type="Inclined", length_m=800.0, diameter_m=0.15, angle_deg=-2.5, elevation_m=-34.9, roughness_m=4.5e-5, n_increments=20),
                PipeSectionConfig(name="Uphill Climb", section_type="Inclined", length_m=600.0, diameter_m=0.15, angle_deg=4.0, elevation_m=41.85, roughness_m=4.5e-5, n_increments=20),
            ],
        ),
        "Light Hydrocarbon Mix (C1-C2-C3-nC5)": ProjectConfig(
            project_name="Light Hydrocarbon Condensate Line",
            fluid=FluidConfig(
                eos="PR",
                basis="mol%",
                components=[
                    ComponentSpec(name="methane", amount=78.0),
                    ComponentSpec(name="ethane", amount=10.0),
                    ComponentSpec(name="propane", amount=7.0),
                    ComponentSpec(name="n-pentane", amount=5.0),
                ],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=5_000_000.0,
                inlet_temperature_k=313.15,
                flow_value=12.0,
                flow_unit="kg/s",
                ambient_temperature_k=280.15,
                u_value_w_m2k=18.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Feed Header", section_type="Horizontal", length_m=500.0, diameter_m=0.15, roughness_m=4.5e-5, n_increments=20),
                PipeSectionConfig(name="90 deg Bend", section_type="Elbow 90 deg", length_m=0.0, diameter_m=0.15, k_minor=0.75, fitting_label="90 deg standard elbow (R/D = 1.0)", n_increments=1),
                PipeSectionConfig(name="Inclined Tie-in", section_type="Inclined", length_m=400.0, diameter_m=0.15, angle_deg=3.0, elevation_m=20.93, roughness_m=4.5e-5, n_increments=20),
            ],
        ),
        "Wet Gas (Hydrocarbons + Water)": ProjectConfig(
            project_name="Wet Gas Gathering Trunkline",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[
                    ComponentSpec(name="methane", amount=80.0),
                    ComponentSpec(name="ethane", amount=8.0),
                    ComponentSpec(name="propane", amount=4.0),
                    ComponentSpec(name="n-pentane", amount=3.0),
                    ComponentSpec(name="water", amount=5.0),
                ],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=6_500_000.0,
                inlet_temperature_k=323.15,
                flow_value=20.0,
                flow_unit="kg/s",
                ambient_temperature_k=285.15,
                u_value_w_m2k=14.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Subsea Trunk", section_type="Horizontal", length_m=1500.0, diameter_m=0.20, roughness_m=4.5e-5, n_increments=25),
                PipeSectionConfig(name="Riser Elbow", section_type="Elbow 90 deg", length_m=0.0, diameter_m=0.20, k_minor=0.75, fitting_label="90 deg standard elbow (R/D = 1.0)", n_increments=1),
                PipeSectionConfig(name="Riser Segment", section_type="Vertical up", length_m=80.0, diameter_m=0.20, angle_deg=90.0, elevation_m=80.0, roughness_m=4.5e-5, n_increments=20),
            ],
        ),
        "Hydrogen-Water (Two-Phase)": ProjectConfig(
            project_name="Hydrogen-Water Line",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[ComponentSpec(name="hydrogen", amount=90.0), ComponentSpec(name="water", amount=10.0)],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=3_000_000.0,
                inlet_temperature_k=303.15,
                flow_value=1.5,
                flow_unit="kg/s",
                ambient_temperature_k=293.15,
                u_value_w_m2k=20.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Horizontal Transfer", section_type="Horizontal", length_m=300.0, diameter_m=0.10, roughness_m=3.0e-5, n_increments=20),
                PipeSectionConfig(name="Valve / Fitting", section_type="Generic fitting (K only)", length_m=0.0, diameter_m=0.10, k_minor=1.5, fitting_label="Full-open ball/gate fitting", n_increments=1),
                PipeSectionConfig(name="Inclined Return", section_type="Inclined", length_m=150.0, diameter_m=0.10, angle_deg=5.0, elevation_m=13.07, roughness_m=3.0e-5, n_increments=15),
            ],
        ),
    }
