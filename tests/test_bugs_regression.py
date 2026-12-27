"""Regression tests for bugs A1-A5 (written failing first, then fixed)."""

import math
import pytest

from core.fluids import build_neqsim_fluid, get_jneqsim
from core.pipeline import run_pipeline_simulation
from tests.fixtures import make_test_projects
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)


def test_a1_elbow_holdup_carries_upstream_and_not_mole_fraction() -> None:
    """A1: Elbow/fitting must carry upstream holdup (not flash mole fraction), and max_holdup uses pipe nodes."""
    proj = make_test_projects()["Air-Water (Two-Phase)"].model_copy(deep=True)
    # Set riser to horizontal so elbow would stick out if wrongly using mole fraction ~0.097
    proj.sections[2] = PipeSectionConfig(
        name="Downstream Horizontal",
        section_type="Horizontal",
        length_m=150.0,
        diameter_m=0.10,
        roughness_m=4.5e-5,
        n_increments=15,
    )
    res = run_pipeline_simulation(proj)
    assert res.success, res.error_message

    pipe_nodes = [n for n in res.nodes if n.flow_regime != "FITTING"]
    fitting_nodes = [n for n in res.nodes if n.flow_regime == "FITTING"]
    assert len(fitting_nodes) == 1
    assert len(pipe_nodes) > 0

    elbow_node = fitting_nodes[0]
    # Upstream node is the last node of Section 0
    sec0_nodes = [n for n in res.nodes if n.section_index == 0]
    upstream_hl = sec0_nodes[-1].liquid_holdup

    assert elbow_node.liquid_holdup == pytest.approx(upstream_hl, rel=1e-6)
    assert elbow_node.liquid_holdup < 0.05  # definitely not ~0.097 mole fraction
    assert res.max_holdup == pytest.approx(max(n.liquid_holdup for n in pipe_nodes), rel=1e-9)


def test_a1_first_section_fitting_uses_noslip_volume_fraction_and_label() -> None:
    """A1: If a fitting has no upstream pipe node, flash-only estimate uses no-slip volume fraction and labels it."""
    proj = ProjectConfig(
        project_name="Fitting First",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="nitrogen", amount=72.0),
                ComponentSpec(name="oxygen", amount=18.0),
                ComponentSpec(name="water", amount=10.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=1_000_000.0,
            inlet_temperature_k=298.15,
            flow_value=1.0,
            flow_unit="kg/s",
        ),
        sections=[
            PipeSectionConfig(
                name="Inlet Valve",
                section_type="Generic fitting (K only)",
                length_m=0.0,
                diameter_m=0.10,
                k_minor=1.0,
                n_increments=1,
            ),
            PipeSectionConfig(
                name="Downstream",
                section_type="Horizontal",
                length_m=100.0,
                diameter_m=0.10,
                n_increments=10,
            ),
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success, res.error_message
    fit_node = res.nodes[0]
    assert fit_node.flow_regime == "FITTING"
    # No-slip volume fraction for 10 mol% water at 10 bar is ~0.0008, nowhere near 0.10 mole fraction
    assert fit_node.liquid_holdup < 0.01
    assert any("no-slip estimate" in note.lower() for note in res.sections[0].notes)


def test_a2_isothermal_mode_does_not_crash() -> None:
    """A2: All 3 thermal modes must succeed across all test cases without profile-length crashes."""
    for preset_name, base_proj in make_test_projects().items():
        for mode in ("SPECIFIED_U", "ADIABATIC", "ISOTHERMAL"):
            proj = base_proj.model_copy(deep=True)
            proj.conditions.thermal_mode = mode  # type: ignore[assignment]
            res = run_pipeline_simulation(proj)
            assert res.success, f"{preset_name} ({mode}) failed: {res.error_message}"
            assert len(res.nodes) > 0
            if mode == "ISOTHERMAL":
                for n in res.nodes:
                    # Fittings apply small isenthalpic JT drop, pipe nodes stay at inlet T
                    assert n.temperature_k == pytest.approx(proj.conditions.inlet_temperature_k, abs=1.0)


def test_a2_profile_length_guard_raises_clear_error() -> None:
    """A2: Profile length guard raises a clear PipelineSimulationError naming the offending profile."""
    from core.pipeline import PipelineSimulationError, _validate_profile_lengths

    with pytest.raises(PipelineSimulationError, match="temperature"):
        _validate_profile_lengths(
            "TestSec",
            5,
            {"pressure": [1, 2, 3, 4, 5], "temperature": [300.0]},
        )


def test_a4_non_beggs_brill_uses_slip_gravity_density() -> None:
    """A4: Non-Beggs-Brill gravity term must use slip density rho_L*HL + rho_G*(1-HL)."""
    length = 500.0
    angle = 11.0
    elev = length * math.sin(math.radians(angle))
    proj = ProjectConfig(
        project_name="A3_A4_Repro",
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
            pipe_model="TwoFluidPipe",
        ),
        sections=[
            PipeSectionConfig(
                name="Uphill",
                section_type="Inclined",
                length_m=length,
                diameter_m=0.15,
                angle_deg=angle,
                elevation_m=elev,
                n_increments=20,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success, res.error_message
    sec = res.sections[0]
    noslip_grav = (sum(n.rho_mix_kg_m3 for n in res.nodes) / len(res.nodes)) * 9.80665 * elev
    # Slip density rho_L*H_L + rho_G*(1-H_L) must exceed no-slip rho_mix gravity on uphill two-phase flow
    assert sec.dp_gravity_pa > noslip_grav + 5_000.0


def test_a5_mass_basis_readback() -> None:
    """A5: Verify addComponent(name, amount, 'kg/sec') produces exact component mass fractions."""
    from neqsim.thermo import TPflash

    get_jneqsim()
    cfg = FluidConfig(
        eos="CPA",
        basis="mass%",
        components=[
            ComponentSpec(name="methane", amount=30.0),
            ComponentSpec(name="n-pentane", amount=50.0),
            ComponentSpec(name="water", amount=20.0),
        ],
    )
    f = build_neqsim_fluid(cfg, 300.0, 2_000_000.0)
    TPflash(f)
    f.initProperties()

    tot_m = sum(float(f.getComponent(i).getz()) * float(f.getComponent(i).getMolarMass()) for i in range(3))
    w_ch4 = float(f.getComponent("methane").getz()) * float(f.getComponent("methane").getMolarMass()) / tot_m
    w_c5 = float(f.getComponent("n-pentane").getz()) * float(f.getComponent("n-pentane").getMolarMass()) / tot_m
    w_h2o = float(f.getComponent("water").getz()) * float(f.getComponent("water").getMolarMass()) / tot_m

    assert w_ch4 == pytest.approx(0.30, rel=1e-4)
    assert w_c5 == pytest.approx(0.50, rel=1e-4)
    assert w_h2o == pytest.approx(0.20, rel=1e-4)
