"""Unit tests for Feature 4: Liquid Inventory & Accumulation."""

from __future__ import annotations

import math

from core.inventory import compute_liquid_inventory
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    NodeProfilePoint,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
    SectionResult,
    SimulationResult,
)


def _node(
    dist: float,
    elev: float,
    sec_idx: int,
    hl: float,
    rho_oil: float = 750.0,
) -> NodeProfilePoint:
    return NodeProfilePoint(
        distance_m=dist,
        elevation_m=elev,
        section_index=sec_idx,
        section_name=f"Sec {sec_idx + 1}",
        section_type="Inclined",
        pressure_pa=4_000_000.0,
        temperature_k=300.0,
        liquid_holdup=hl,
        flow_regime="INTERMITTENT",
        v_mix_m_s=4.0,
        v_sg_m_s=3.0,
        v_sl_m_s=1.0,
        rho_mix_kg_m3=200.0,
        mu_mix_pa_s=2e-5,
        n_phases=2,
        phase_frac_gas=0.8,
        phase_frac_oil=0.2,
        phase_frac_aq=0.0,
        rho_oil_kg_m3=rho_oil,
    )


def _sec(idx: int, name: str, stype: str, length: float, d: float, elev: float, avg_hl: float, max_hl: float) -> SectionResult:
    return SectionResult(
        index=idx,
        name=name,
        section_type=stype,
        length_m=length,
        elevation_m=elev,
        diameter_m=d,
        dp_total_pa=10000.0,
        dp_pct=50.0,
        dp_friction_pa=5000.0,
        dp_gravity_pa=5000.0,
        dp_accel_pa=0.0,
        dp_fitting_pa=0.0,
        p_in_pa=4_010_000.0,
        p_out_pa=4_000_000.0,
        t_in_k=300.0,
        t_out_k=300.0,
        avg_holdup=avg_hl,
        max_holdup=max_hl,
        dominant_regime="INTERMITTENT",
        v_mix_max_m_s=4.0,
        v_sg_max_m_s=3.0,
        v_sl_max_m_s=1.0,
    )


def test_inventory_analytical_integral_and_low_point_warning() -> None:
    d = 0.2
    area = math.pi * d * d / 4.0
    # Downhill 100 m (HL=0.10), elbow (0 m), Uphill 100 m (HL=0.40) -> valley at d=100, z=-10
    nodes = [
        _node(0.0, 0.0, 0, 0.10, rho_oil=800.0),
        _node(100.0, -10.0, 0, 0.10, rho_oil=800.0),
        _node(100.0, -10.0, 1, 0.10, rho_oil=800.0),  # fitting
        _node(150.0, -5.0, 2, 0.40, rho_oil=800.0),
        _node(200.0, 0.0, 2, 0.40, rho_oil=800.0),
    ]
    res = SimulationResult(
        success=True,
        pipe_model="PipeBeggsAndBrills",
        eos="PR",
        sections=[
            _sec(0, "Downhill", "Inclined", 100.0, d, -10.0, 0.10, 0.10),
            _sec(1, "Valley Elbow", "Elbow 90 deg", 0.0, d, 0.0, 0.10, 0.10),
            _sec(2, "Uphill Riser", "Inclined", 100.0, d, 10.0, 0.40, 0.40),
        ],
        nodes=nodes,
    )
    inv = compute_liquid_inventory(res)
    # Sec 0: 0.10 * area * 100
    # Sec 2: 0.5*(0.10+0.40)*area*50 + 0.40*area*50 = 12.5*area + 20*area = 32.5*area
    expected_v0 = 0.10 * area * 100.0
    expected_v2 = (0.25 * 50.0 + 0.40 * 50.0) * area
    assert abs(inv.sections[0].liquid_volume_m3 - expected_v0) < 1e-6
    assert inv.sections[1].liquid_volume_m3 == 0.0  # fitting has 0 volume
    assert abs(inv.sections[2].liquid_volume_m3 - expected_v2) < 1e-6
    assert abs(inv.total_liquid_volume_m3 - (expected_v0 + expected_v2)) < 1e-6
    assert abs(inv.total_liquid_mass_kg - inv.total_liquid_volume_m3 * 800.0) < 1e-3
    assert inv.sections[2].low_point_or_uphill_risk is True
    assert 100.0 in inv.low_point_distances_m
    assert any("low point" in w.lower() for w in inv.warnings)
    assert "ESTIMATE ONLY" in inv.pigging_sweep_note
    assert inv.pigging_sweep_min_m3 < inv.total_liquid_volume_m3 < inv.pigging_sweep_max_m3


def test_inventory_neqsim_end_to_end() -> None:
    proj = ProjectConfig(
        project_name="Inventory E2E",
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
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=310.0,
            flow_value=6.0,
            flow_unit="kg/s",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Downslope",
                section_type="Inclined",
                length_m=300.0,
                angle_deg=-5.0,
                diameter_m=0.15,
                n_increments=8,
            ),
            PipeSectionConfig(
                name="Upslope",
                section_type="Inclined",
                length_m=400.0,
                angle_deg=10.0,
                diameter_m=0.15,
                n_increments=10,
            ),
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success
    inv = compute_liquid_inventory(res)
    assert inv.total_pipe_volume_m3 > 0
    assert inv.total_liquid_volume_m3 > 0
    assert inv.total_liquid_mass_kg > 0
    assert abs(sum(s.liquid_volume_m3 for s in inv.sections) - inv.total_liquid_volume_m3) < 1e-9
