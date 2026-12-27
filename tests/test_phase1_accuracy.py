"""Phase 1 accuracy-fix regression tests (B1, B6, B2, B3, and failed node flash handling)."""

from __future__ import annotations

import math

import pytest

from core.checks import has_blocking_errors, validate_project
from core.cooldown import compute_all_sections_cooldown, compute_shutdown_cooldown
from core.corrosion import compute_corrosion_profile
from core.hydrates import compute_hydrate_analysis
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)


def test_b1_twofluidpipe_vertical_water_dp() -> None:
    """B1: TwoFluidPipe uses setCellFaceElevationProfile (n+1 faces) for vertical gravity head."""
    def _run_vertical(elev_m: float, angle_deg: float, s_type: str):
        proj = ProjectConfig(
            project_name=f"B1 Water {s_type}",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[ComponentSpec(name="water", amount=100.0)],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=5_000_000.0,
                inlet_temperature_k=298.15,
                flow_value=30.0,
                flow_unit="kg/s",
                thermal_mode="ADIABATIC",
                pipe_model="TwoFluidPipe",
            ),
            sections=[
                PipeSectionConfig(
                    name="Vertical Pipe",
                    section_type=s_type,  # type: ignore[arg-type]
                    length_m=100.0,
                    diameter_m=0.15,
                    wall_thickness_m=0.008,
                    roughness_m=4.5e-5,
                    elevation_m=elev_m,
                    angle_deg=angle_deg,
                    n_increments=20,
                )
            ],
        )
        return run_pipeline_simulation(proj)

    res_up = _run_vertical(100.0, 90.0, "Vertical up")
    assert res_up.success, res_up.error_message
    dp_up_bar = res_up.total_dp_pa / 1e5
    assert 9.99 * 0.98 <= dp_up_bar <= 9.99 * 1.02, f"Upward dP {dp_up_bar:.4f} bar outside 9.99 +/- 2%"

    res_dn = _run_vertical(-100.0, -90.0, "Vertical down")
    assert res_dn.success, res_dn.error_message
    dp_dn_bar = res_dn.total_dp_pa / 1e5
    assert -9.67 * 1.02 <= dp_dn_bar <= -9.67 * 0.98, f"Downward dP {dp_dn_bar:.4f} bar outside -9.67 +/- 2%"


def test_b6_twofluidpipe_isothermal_blocked() -> None:
    """B6: TwoFluidPipe + ISOTHERMAL must produce a blocking validation error."""
    proj = ProjectConfig(
        project_name="B6 TwoFluidPipe Isothermal",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=323.15,
            flow_value=5.0,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
            pipe_model="TwoFluidPipe",
        ),
        sections=[PipeSectionConfig(name="Line 1", length_m=500.0, diameter_m=0.18, wall_thickness_m=0.008, n_increments=10)],
    )
    issues = validate_project(proj)
    assert has_blocking_errors(issues)
    assert any(i.level == "error" and "twofluidpipe" in i.message.lower() and "isothermal" in i.message.lower() for i in issues)


def test_b2_pipegray_restricted_to_isothermal_and_fa_refuses() -> None:
    """B2: PipeGray allows only ISOTHERMAL; hydrate, cooldown & corrosion refuse PipeGray results."""
    base = ProjectConfig(
        project_name="B2 PipeGray",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=85.0),
                ComponentSpec(name="CO2", amount=5.0),
                ComponentSpec(name="water", amount=10.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=323.15,
            flow_value=6.0,
            flow_unit="kg/s",
            ambient_temperature_k=275.15,
            u_value_w_m2k=25.0,
            thermal_mode="SPECIFIED_U",
            pipe_model="PipeGray",
        ),
        sections=[PipeSectionConfig(name="Line 1", length_m=500.0, diameter_m=0.18, wall_thickness_m=0.008, n_increments=8)],
    )
    assert has_blocking_errors(validate_project(base))

    p_adiab = base.model_copy(deep=True)
    p_adiab.conditions.thermal_mode = "ADIABATIC"
    assert has_blocking_errors(validate_project(p_adiab))

    p_iso = base.model_copy(deep=True)
    p_iso.conditions.thermal_mode = "ISOTHERMAL"
    assert not has_blocking_errors(validate_project(p_iso))
    res_pg = run_pipeline_simulation(p_iso)
    assert res_pg.success

    hyd = compute_hydrate_analysis(p_iso, res_pg)
    assert hyd.available is False
    assert hyd.unavailable_reason and "pipegray" in hyd.unavailable_reason.lower()

    corr = compute_corrosion_profile(p_iso, res_pg)
    assert corr.available is False
    assert corr.unavailable_reason and "pipegray" in corr.unavailable_reason.lower()

    cd1 = compute_shutdown_cooldown(p_iso, res_pg)
    assert cd1.available is False
    assert cd1.unavailable_reason and "pipegray" in cd1.unavailable_reason.lower()

    cd2 = compute_all_sections_cooldown(p_iso, res_pg)
    assert cd2.available is False
    assert cd2.unavailable_reason and "pipegray" in cd2.unavailable_reason.lower()


def test_b3_lean_inhibitor_e1_and_unreachable_error() -> None:
    """B3: Equation E1 lean inhibitor dosing exact check (w=0.5, y=0.8, mw=1000, k=1 -> 1666.7) & unreachable error."""
    from core.hydrates import compute_lean_inhibitor_mass_rate

    m_lean, m_neat = compute_lean_inhibitor_mass_rate(0.50, 0.80, 1000.0, 1.0)
    assert math.isclose(m_lean, 10000.0 / 6.0, rel_tol=1e-6)  # 1666.67 kg/h
    assert math.isclose(m_neat, 0.80 * m_lean, rel_tol=1e-6)

    with pytest.raises(ValueError, match="unreachable"):
        compute_lean_inhibitor_mass_rate(0.50, 0.40, 1000.0, 1.0)

    # Full pipeline check: MEG 80 wt% on deeply subcooled CH4 + water line
    proj = ProjectConfig(
        project_name="B3 Lean MEG E1",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=90.0), ComponentSpec(name="water", amount=10.0)],
        ),
        conditions=OperatingConditions(inlet_pressure_pa=8_000_000.0, inlet_temperature_k=275.15, flow_value=5.0, flow_unit="kg/s"),
        sections=[PipeSectionConfig(name="Line 1", length_m=500.0, diameter_m=0.20, wall_thickness_m=0.008, n_increments=8)],
        hydrate_design_margin_k=3.0,
        inhibitor_type="MEG",
        lean_inhibitor_wt_pct=80.0,
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    hyd = compute_hydrate_analysis(proj, sim)
    assert hyd.available and hyd.dosing is not None and hyd.dosing.aqueous_wt_pct_neqsim is not None
    w = hyd.dosing.aqueous_wt_pct_neqsim / 100.0
    k = 1.0 - (hyd.dosing.gas_loss_pct + hyd.dosing.oil_loss_pct) / 100.0
    y = 0.80
    expected_lean = (w * hyd.dosing.water_mass_flow_kg_h) / (k * y * (1.0 - w) - w * (1.0 - y))
    assert math.isclose(hyd.dosing.lean_inhibitor_kg_h or 0.0, expected_lean, rel_tol=1e-3)

    # Unreachable lean purity (e.g. 20 wt% lean MEG when > 20 wt% aqueous is needed) must error cleanly, not fake a rate
    proj_unreach = proj.model_copy(deep=True)
    proj_unreach.lean_inhibitor_wt_pct = 20.0
    hyd_u = compute_hydrate_analysis(proj_unreach, sim)
    assert hyd_u.dosing is not None
    assert hyd_u.dosing.lean_inhibitor_kg_h is None
    assert hyd_u.dosing.unreachable_error and "unreachable" in hyd_u.dosing.unreachable_error.lower()


def test_flash_node_fluid_no_silent_rho_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed node TPflash must fail the run loudly with node T and P instead of returning rho=1.0."""
    from core.pipeline import PipelineSimulationError, _flash_node_fluid
    import neqsim.thermo as nth

    class _BrokenFluid:
        def clone(self):
            raise RuntimeError("synthetic flash crash")

    with pytest.raises(PipelineSimulationError) as exc_info:
        _flash_node_fluid(_BrokenFluid(), 310.15, 4_500_000.0)
    err_txt = str(exc_info.value)
    assert "310.15" in err_txt
    assert "4500000" in err_txt or "45.0" in err_txt

    # End-to-end simulation must also return success=False with T & P when a node flash fails
    calls = {"n": 0}
    orig_tp = nth.TPflash

    def _fail_on_node(fl):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("node flash boom")
        return orig_tp(fl)

    monkeypatch.setattr(nth, "TPflash", _fail_on_node)
    proj = ProjectConfig(
        project_name="Failed Node Flash",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(inlet_pressure_pa=5_000_000.0, inlet_temperature_k=300.0, flow_value=5.0, flow_unit="kg/s"),
        sections=[PipeSectionConfig(name="Line 1", length_m=200.0, diameter_m=0.15, wall_thickness_m=0.008, n_increments=4)],
    )
    res = run_pipeline_simulation(proj)
    assert res.success is False
    assert res.error_message is not None
    assert "T=" in res.error_message and "P=" in res.error_message
