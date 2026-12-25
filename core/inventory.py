"""Liquid inventory integration, low-point accumulation warnings, and pigging sweep-out estimate."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.results import NodeProfilePoint, SimulationResult


class SectionLiquidInventory(BaseModel):
    """Integrated steady-state liquid inventory for one section."""

    section_index: int
    section_name: str
    section_type: str
    length_m: float
    diameter_m: float
    elevation_change_m: float
    avg_holdup: float
    max_holdup: float
    liquid_volume_m3: float
    liquid_mass_kg: float
    pipe_volume_m3: float
    low_point_or_uphill_risk: bool = False
    risk_reason: str = ""


class LiquidInventorySummary(BaseModel):
    """Pipeline liquid inventory, low-point/uphill highlights, and pigging sweep estimate."""

    total_pipe_volume_m3: float = 0.0
    total_liquid_volume_m3: float = 0.0
    total_liquid_mass_kg: float = 0.0
    overall_avg_holdup: float = 0.0
    pigging_sweep_min_m3: float = 0.0
    pigging_sweep_max_m3: float = 0.0
    pigging_sweep_note: str = ""
    sections: list[SectionLiquidInventory] = Field(default_factory=list)
    low_point_distances_m: list[float] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def _effective_liquid_density(node: NodeProfilePoint) -> float:
    """Weighted liquid density (kg/m3) from NeqSim phase densities and molar fractions."""
    rho_oil = node.rho_oil_kg_m3
    rho_aq = node.rho_aq_kg_m3
    f_oil = max(0.0, node.phase_frac_oil)
    f_aq = max(0.0, node.phase_frac_aq)
    if rho_oil is not None and rho_aq is not None and (f_oil + f_aq) > 1e-12:
        # Volume-weighted approximation using mass/density weights if available;
        # phase mole fractions give a close phase weighting when molar weights are close,
        # fallback average when exact phase volumes aren't stored.
        return (f_oil * rho_oil + f_aq * rho_aq) / (f_oil + f_aq)
    if rho_oil is not None:
        return rho_oil
    if rho_aq is not None:
        return rho_aq
    return node.rho_mix_kg_m3


def compute_liquid_inventory(
    result: SimulationResult,
    high_holdup_threshold: float = 0.25,
) -> LiquidInventorySummary:
    """Integrate H_L * A * dL per segment between adjacent nodes of each pipe section."""
    if not result.sections or not result.nodes:
        return LiquidInventorySummary()

    sec_map = {s.index: s for s in result.sections}
    nodes = result.nodes

    sec_liq_vol: dict[int, float] = {s.index: 0.0 for s in result.sections}
    sec_liq_mass: dict[int, float] = {s.index: 0.0 for s in result.sections}
    sec_covered_len: dict[int, float] = {s.index: 0.0 for s in result.sections}

    for i in range(len(nodes) - 1):
        n1 = nodes[i]
        n2 = nodes[i + 1]
        dl = max(0.0, n2.distance_m - n1.distance_m)
        if dl <= 1e-9:
            continue
        sec_idx = n2.section_index
        sec = sec_map.get(sec_idx)
        if sec is None or sec.length_m <= 0.0:
            continue
        area = math.pi * (sec.diameter_m**2) / 4.0
        hl_mid = 0.5 * (n1.liquid_holdup + n2.liquid_holdup)
        rho_mid = 0.5 * (_effective_liquid_density(n1) + _effective_liquid_density(n2))
        dv = hl_mid * area * dl
        sec_liq_vol[sec_idx] = sec_liq_vol.get(sec_idx, 0.0) + dv
        sec_liq_mass[sec_idx] = sec_liq_mass.get(sec_idx, 0.0) + dv * rho_mid
        sec_covered_len[sec_idx] = sec_covered_len.get(sec_idx, 0.0) + dl

    sec_rows: list[SectionLiquidInventory] = []
    tot_pipe_vol = 0.0
    tot_liq_vol = 0.0
    tot_liq_mass = 0.0
    warnings: list[str] = []

    for sec in result.sections:
        area = math.pi * (sec.diameter_m**2) / 4.0
        pipe_vol = area * sec.length_m
        liq_vol = sec_liq_vol.get(sec.index, 0.0)
        liq_mass = sec_liq_mass.get(sec.index, 0.0)
        if sec.length_m > 0.0 and sec_covered_len.get(sec.index, 0.0) <= 1e-9:
            liq_vol = sec.avg_holdup * pipe_vol
            s_nodes = [n for n in nodes if n.section_index == sec.index]
            rho_l = _effective_liquid_density(s_nodes[0]) if s_nodes else 800.0
            liq_mass = liq_vol * rho_l

        is_uphill = sec.elevation_m > 0.5 and sec.length_m > 0.0
        is_risk = False
        reason = ""
        if sec.length_m > 0.0:
            if is_uphill and sec.max_holdup >= high_holdup_threshold:
                is_risk = True
                reason = f"Uphill (+{sec.elevation_m:.1f} m) with high holdup (max {sec.max_holdup:.3f})"
            elif sec.max_holdup >= max(high_holdup_threshold + 0.15, 0.45):
                is_risk = True
                reason = f"High liquid accumulation (max holdup {sec.max_holdup:.3f})"

        tot_pipe_vol += pipe_vol
        tot_liq_vol += liq_vol
        tot_liq_mass += liq_mass

        sec_rows.append(
            SectionLiquidInventory(
                section_index=sec.index,
                section_name=sec.name,
                section_type=sec.section_type,
                length_m=sec.length_m,
                diameter_m=sec.diameter_m,
                elevation_change_m=sec.elevation_m,
                avg_holdup=sec.avg_holdup,
                max_holdup=sec.max_holdup,
                liquid_volume_m3=liq_vol,
                liquid_mass_kg=liq_mass,
                pipe_volume_m3=pipe_vol,
                low_point_or_uphill_risk=is_risk,
                risk_reason=reason,
            )
        )

    # Identify terrain low points (local minima in elevation along pipe nodes)
    low_pts: list[float] = []
    for i in range(1, len(nodes) - 1):
        z_prev = nodes[i - 1].elevation_m
        z_curr = nodes[i].elevation_m
        z_next = nodes[i + 1].elevation_m
        # Valley: strict dip or bottom corner before rising
        if z_curr <= z_prev and z_curr < z_next and (z_prev - z_curr > 0.1 or z_next - z_curr > 0.1):
            if nodes[i].liquid_holdup >= 0.05:
                d_val = round(nodes[i].distance_m, 2)
                if not low_pts or abs(d_val - low_pts[-1]) > 1e-3:
                    low_pts.append(d_val)
                    sec_i = sec_map.get(nodes[i].section_index)
                    if sec_i and sec_rows[nodes[i].section_index].low_point_or_uphill_risk is False:
                        sec_rows[nodes[i].section_index].low_point_or_uphill_risk = True
                        sec_rows[nodes[i].section_index].risk_reason = (
                            f"Adjacent to terrain low point at {d_val:.0f} m (HL={nodes[i].liquid_holdup:.3f})"
                        )

    if low_pts:
        pts_str = ", ".join(f"{d:.0f} m" for d in low_pts)
        warnings.append(
            f"Terrain low point(s) with liquid present detected near: {pts_str}. "
            "Check drain / pigging slug-catcher capacity."
        )
    uphill_risks = [r for r in sec_rows if r.low_point_or_uphill_risk and r.elevation_change_m > 0.5]
    for ur in uphill_risks:
        warnings.append(f"Section '{ur.section_name}': {ur.risk_reason}.")

    overall_hl = tot_liq_vol / tot_pipe_vol if tot_pipe_vol > 0 else 0.0

    # Rough pigging sweep-out estimate:
    # Steady-state holdup volume is NOT the exact pigged slug volume because continuous inflow adds liquid
    # ahead of a pig traveling at v_mix while thin residual film remains behind; rough scoping band ~ 0.8x to 1.2x V_L
    # (exact sizing requires transient pigging simulation).
    sweep_min = 0.80 * tot_liq_vol
    sweep_max = 1.20 * tot_liq_vol
    sweep_note = (
        "ESTIMATE ONLY (0.8–1.2 × steady-state inventory): assumes full-bore pig displacement without transient "
        "accumulation buildup or bypass modeling; size slug catchers with a transient multiphase simulator."
    )

    return LiquidInventorySummary(
        total_pipe_volume_m3=tot_pipe_vol,
        total_liquid_volume_m3=tot_liq_vol,
        total_liquid_mass_kg=tot_liq_mass,
        overall_avg_holdup=overall_hl,
        pigging_sweep_min_m3=sweep_min,
        pigging_sweep_max_m3=sweep_max,
        pigging_sweep_note=sweep_note,
        sections=sec_rows,
        low_point_distances_m=low_pts,
        warnings=warnings,
        computed_outside_neqsim=True,
    )
