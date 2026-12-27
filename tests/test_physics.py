"""Physics first-principles verification tests (Phase 4)."""

from __future__ import annotations

import math

from core.fluids import build_neqsim_fluid
from core.pipeline import GRAVITY, run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)


def _iterative_colebrook_f(re: float, eps_over_d: float) -> float:
    denom = math.log10((eps_over_d / 3.7) + (5.74 / (re ** 0.9)))
    f = 0.25 / (denom ** 2)
    for _ in range(15):
        inv_sqrt = -2.0 * math.log10((eps_over_d / 3.7) + (2.51 / (re * math.sqrt(f))))
        f_next = 1.0 / (inv_sqrt ** 2)
        if abs(f_next - f) < 1e-12:
            return f_next
        f = f_next
    return f


def test_single_phase_darcy_colebrook_within_2_pct() -> None:
    """Single-phase turbulent liquid dP matches iterative Darcy-Colebrook within 2%."""
    d_m = 0.20
    length_m = 1000.0
    rough_m = 4.5e-5
    m_dot = 40.0
    proj = ProjectConfig(
        project_name="Physics Darcy-Colebrook Water",
        fluid=FluidConfig(eos="CPA", basis="mol%", components=[ComponentSpec(name="water", amount=100.0)]),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=293.15,
            flow_value=m_dot,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Horizontal Water",
                section_type="Horizontal",
                length_m=length_m,
                diameter_m=d_m,
                roughness_m=rough_m,
                n_increments=20,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success, res.error_message

    rho = sum(n.rho_mix_kg_m3 for n in res.nodes) / len(res.nodes)
    mu = sum(n.mu_mix_pa_s for n in res.nodes) / len(res.nodes)
    area = 0.25 * math.pi * (d_m ** 2)
    vel = m_dot / (rho * area)
    re = rho * vel * d_m / mu
    f_cole = _iterative_colebrook_f(re, rough_m / d_m)
    dp_darcy = f_cole * (length_m / d_m) * 0.5 * rho * (vel ** 2)

    rel_err = abs(res.total_dp_pa - dp_darcy) / dp_darcy
    assert rel_err <= 0.02, f"Darcy-Colebrook mismatch: sim={res.total_dp_pa:.1f} Pa vs ref={dp_darcy:.1f} Pa ({rel_err*100:.2f}%)"


def test_vertical_static_head_within_1_pct() -> None:
    """Vertical upward and downward water static head matches rho * g * dZ within 1%."""
    d_m = 0.25
    length_m = 100.0
    m_dot = 2.0  # low velocity so friction is negligible compared to static head (~9.8 bar)
    for stype, elev_m, angle_deg in (("Vertical up", 100.0, 90.0), ("Vertical down", -100.0, -90.0)):
        proj = ProjectConfig(
            project_name=f"Physics Hydrostatic {stype}",
            fluid=FluidConfig(eos="CPA", basis="mol%", components=[ComponentSpec(name="water", amount=100.0)]),
            conditions=OperatingConditions(
                inlet_pressure_pa=5_000_000.0,
                inlet_temperature_k=293.15,
                flow_value=m_dot,
                flow_unit="kg/s",
                thermal_mode="ISOTHERMAL",
                pipe_model="PipeBeggsAndBrills",
            ),
            sections=[
                PipeSectionConfig(
                    name=stype,
                    section_type=stype,
                    length_m=length_m,
                    elevation_m=elev_m,
                    angle_deg=angle_deg,
                    diameter_m=d_m,
                    roughness_m=4.5e-5,
                    n_increments=20,
                )
            ],
        )
        res = run_pipeline_simulation(proj)
        assert res.success, res.error_message
        rho_avg = sum(n.rho_mix_kg_m3 for n in res.nodes) / len(res.nodes)
        dp_static = rho_avg * GRAVITY * elev_m
        rel_err = abs(res.total_dp_pa - dp_static) / abs(dp_static)
        assert rel_err <= 0.01, f"{stype}: sim={res.total_dp_pa:.1f} Pa vs static={dp_static:.1f} Pa ({rel_err*100:.3f}%)"


def test_specified_u_methane_thermal_exponential_within_0_5_k() -> None:
    """SPECIFIED_U methane: 3 kg/s, 60 bara, 60 C, U=25, Ta=12 C, D=0.2 m, L=3000 m matches analytic within 0.5 K."""
    import neqsim.thermo as nth

    m_dot = 3.0
    p_in = 6_000_000.0
    t_in = 333.15  # 60 C
    t_amb = 285.15  # 12 C
    u_val = 25.0
    d_m = 0.2
    length_m = 3000.0

    cfg = FluidConfig(eos="SRK", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)])
    proj = ProjectConfig(
        project_name="Physics Methane Thermal SPECIFIED_U",
        fluid=cfg,
        conditions=OperatingConditions(
            inlet_pressure_pa=p_in,
            inlet_temperature_k=t_in,
            flow_value=m_dot,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            u_value_w_m2k=u_val,
            ambient_temperature_k=t_amb,
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Subsea Methane",
                section_type="Horizontal",
                length_m=length_m,
                diameter_m=d_m,
                roughness_m=4.5e-5,
                n_increments=30,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success, res.error_message

    # Evaluate effective average Cp from NeqSim along the line
    fl_in = build_neqsim_fluid(cfg, t_in, p_in)
    nth.TPflash(fl_in)
    fl_in.initProperties()
    cp_in = float(fl_in.getCp("J/kgK"))

    fl_out = build_neqsim_fluid(cfg, res.outlet_temperature_k, res.outlet_pressure_pa)
    nth.TPflash(fl_out)
    fl_out.initProperties()
    cp_out = float(fl_out.getCp("J/kgK"))
    cp_avg = 0.5 * (cp_in + cp_out)

    t_analytic = t_amb + (t_in - t_amb) * math.exp(-(u_val * math.pi * d_m * length_m) / (m_dot * cp_avg))
    diff_k = abs(res.outlet_temperature_k - t_analytic)
    assert diff_k <= 0.5, f"Tout={res.outlet_temperature_k - 273.15:.2f} C vs analytic={t_analytic - 273.15:.2f} C (diff={diff_k:.3f} K)"


def test_twofluidpipe_and_beggs_brill_agree_within_2_pct_on_water() -> None:
    """TwoFluidPipe and PipeBeggsAndBrills agree within 2% on single-phase water (horizontal & vertical)."""
    for label, stype, length_m, elev_m, angle_deg, m_dot in (
        ("Horizontal Water", "Horizontal", 200.0, 0.0, 0.0, 30.0),
        ("Vertical Up Water", "Vertical up", 100.0, 100.0, 90.0, 30.0),
    ):
        secs = [
            PipeSectionConfig(
                name=label,
                section_type=stype,
                length_m=length_m,
                elevation_m=elev_m,
                angle_deg=angle_deg,
                diameter_m=0.15,
                roughness_m=4.5e-5,
                n_increments=20,
            )
        ]
        fluid = FluidConfig(eos="CPA", basis="mol%", components=[ComponentSpec(name="water", amount=100.0)])
        p_bb = ProjectConfig(
            project_name=f"{label} BB",
            fluid=fluid,
            conditions=OperatingConditions(
                inlet_pressure_pa=5_000_000.0,
                inlet_temperature_k=298.15,
                flow_value=m_dot,
                flow_unit="kg/s",
                thermal_mode="ADIABATIC",
                pipe_model="PipeBeggsAndBrills",
            ),
            sections=secs,
        )
        p_tf = p_bb.model_copy(deep=True)
        p_tf.conditions.pipe_model = "TwoFluidPipe"

        r_bb = run_pipeline_simulation(p_bb)
        r_tf = run_pipeline_simulation(p_tf)
        assert r_bb.success and r_tf.success
        rel_diff = abs(r_tf.total_dp_pa - r_bb.total_dp_pa) / abs(r_bb.total_dp_pa)
        assert rel_diff <= 0.02, (
            f"{label}: TwoFluidPipe dP={r_tf.total_dp_pa/1e5:.4f} bar vs "
            f"B&B dP={r_bb.total_dp_pa/1e5:.4f} bar ({rel_diff*100:.2f}%)"
        )
