"""Approximate lumped-volume line pack and gas blowdown screening (+).

WARNING: This is a simplified 0D isothermal/isentropic ideal-gas blowdown screening tool
computed outside NeqSim. It is NOT equivalent to OLGA or transient multiphase blowdown
simulators (no axial wave propagation, phase flashing, wall heat-up, or choking dynamics
beyond the classical ideal-gas orifice equation).
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.results import ProjectConfig, SimulationResult


class BlowdownTrajectoryPoint(BaseModel):
    """One time step along an approximate lumped-volume depressurization curve."""

    time_s: float
    pressure_pa: float
    temperature_k: float
    inventory_kg: float
    vent_rate_kg_s: float


class LinePackBlowdownResult(BaseModel):
    """Summary of initial line-pack inventory and approximate blowdown trajectory."""

    success: bool
    initial_volume_m3: float = 0.0
    initial_inventory_kg: float = 0.0
    final_inventory_kg: float = 0.0
    blown_down_mass_kg: float = 0.0
    mass_balance_error_kg: float = 0.0
    target_pressure_pa: float = 0.0
    time_to_target_s: float | None = None
    points: list[BlowdownTrajectoryPoint] = Field(default_factory=list)
    disclaimer: str = (
        "Approximate 0D lumped-volume blowdown screening computed outside NeqSim (+). "
        "Not equivalent to OLGA or transient multiphase blowdown simulators."
    )
    error_message: str | None = None
    computed_outside_neqsim: bool = True


def compute_line_pack_inventory(project: ProjectConfig, sim_result: SimulationResult) -> tuple[float, float]:
    """Compute internal pipe volume [m3] and approximate total mass inventory [kg] from solved nodes."""
    if not sim_result.success or not sim_result.nodes:
        return 0.0, 0.0
    sec_areas = {i: math.pi * (s.diameter_m ** 2) / 4.0 for i, s in enumerate(project.sections)}
    vol_m3 = 0.0
    mass_kg = 0.0
    for i in range(1, len(sim_result.nodes)):
        n0 = sim_result.nodes[i - 1]
        n1 = sim_result.nodes[i]
        dl = max(0.0, float(n1.distance_m) - float(n0.distance_m))
        if dl <= 0.0:
            continue
        area = sec_areas.get(n1.section_index, sec_areas.get(n0.section_index, 0.0))
        dv = area * dl
        rho_avg = 0.5 * (max(0.0, float(n0.rho_mix_kg_m3)) + max(0.0, float(n1.rho_mix_kg_m3)))
        vol_m3 += dv
        mass_kg += dv * rho_avg
    return vol_m3, mass_kg


def simulate_approximate_blowdown(
    project: ProjectConfig,
    sim_result: SimulationResult,
    orifice_diameter_m: float = 0.05,
    discharge_coeff: float = 0.62,
    target_pressure_pa: float = 700_000.0,
    ambient_pressure_pa: float = 101_325.0,
    gamma: float = 1.30,
    dt_s: float = 1.0,
    max_time_s: float = 3600.0,
) -> LinePackBlowdownResult:
    """Integrate approximate 0D gas blowdown through a sharp-edged orifice (outside NeqSim).

    Choked / subcritical ideal-gas orifice mass rate (Perry / API 520 classical form):
        r_crit = (2 / (gamma + 1))^(gamma / (gamma - 1))
        if P_amb / P <= r_crit:
            m_dot = Cd * A_o * sqrt(gamma * rho * P * (2 / (gamma + 1))^((gamma + 1) / (gamma - 1)))
        else:
            r = P_amb / P
            m_dot = Cd * A_o * sqrt(2 * rho * P * (gamma / (gamma - 1)) * (r^(2/gamma) - r^((gamma+1)/gamma)))
    """
    if not sim_result.success or not sim_result.nodes:
        return LinePackBlowdownResult(success=False, error_message="Run a valid pipeline simulation first.")
    if orifice_diameter_m <= 0.0 or discharge_coeff <= 0.0 or gamma <= 1.01 or dt_s <= 0.0:
        return LinePackBlowdownResult(success=False, error_message="Orifice diameter, Cd, dt must be > 0 and gamma > 1.01.")

    vol_m3, m_init = compute_line_pack_inventory(project, sim_result)
    if vol_m3 <= 0.0 or m_init <= 0.0:
        return LinePackBlowdownResult(success=False, error_message="Line-pack volume/inventory is zero.")

    p0 = 0.5 * (float(sim_result.inlet_pressure_pa) + float(sim_result.outlet_pressure_pa))
    t0 = 0.5 * (float(sim_result.inlet_temperature_k) + float(sim_result.outlet_temperature_k))
    rho0 = m_init / vol_m3
    r_spec = p0 / max(1e-9, rho0 * t0)  # effective R/MW from solved initial state
    a_orifice = math.pi * (float(orifice_diameter_m) ** 2) / 4.0
    r_crit = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    choke_factor = (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (gamma - 1.0))

    m_cur = m_init
    p_cur = p0
    t_cur = t0
    vented_total = 0.0
    time_s = 0.0
    t_target: float | None = 0.0 if p_cur <= target_pressure_pa else None
    points: list[BlowdownTrajectoryPoint] = []
    n_steps = max(1, int(math.ceil(max_time_s / dt_s)))
    stride = max(1, n_steps // 200)

    for step in range(n_steps + 1):
        rho_cur = m_cur / vol_m3
        if p_cur <= ambient_pressure_pa * 1.001 or m_cur <= 0.0:
            m_dot = 0.0
        else:
            r_p = ambient_pressure_pa / p_cur
            if r_p <= r_crit:
                m_dot = discharge_coeff * a_orifice * math.sqrt(max(0.0, gamma * rho_cur * p_cur * choke_factor))
            else:
                term = max(0.0, (r_p ** (2.0 / gamma)) - (r_p ** ((gamma + 1.0) / gamma)))
                m_dot = discharge_coeff * a_orifice * math.sqrt(max(0.0, 2.0 * rho_cur * p_cur * (gamma / (gamma - 1.0)) * term))

        if step % stride == 0 or p_cur <= target_pressure_pa or m_dot == 0.0:
            points.append(
                BlowdownTrajectoryPoint(
                    time_s=time_s,
                    pressure_pa=p_cur,
                    temperature_k=t_cur,
                    inventory_kg=m_cur,
                    vent_rate_kg_s=m_dot,
                )
            )

        if p_cur <= target_pressure_pa and t_target is None:
            t_target = time_s
        if p_cur <= target_pressure_pa or m_dot == 0.0 or step == n_steps:
            break

        dm = min(m_cur, m_dot * dt_s)
        m_next = max(0.0, m_cur - dm)
        vented_total += dm
        if m_next > 0.0:
            # Isentropic bulk gas expansion (approximate lower-bound cooling)
            rho_next = m_next / vol_m3
            t_cur = max(150.0, t_cur * ((rho_next / max(1e-9, rho_cur)) ** (gamma - 1.0)))
            p_cur = rho_next * r_spec * t_cur
        else:
            p_cur = ambient_pressure_pa
        m_cur = m_next
        time_s += dt_s

    bal_err = (m_cur + vented_total) - m_init
    return LinePackBlowdownResult(
        success=True,
        initial_volume_m3=vol_m3,
        initial_inventory_kg=m_init,
        final_inventory_kg=m_cur,
        blown_down_mass_kg=vented_total,
        mass_balance_error_kg=bal_err,
        target_pressure_pa=target_pressure_pa,
        time_to_target_s=t_target,
        points=points,
    )
