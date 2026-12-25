"""Multilayer cylindrical heat-transfer U-value & ambient conduction calculator.

Computed outside NeqSim (`computed_outside_neqsim = True`) for feeding `SPECIFIED_U`.
Uses standard cylindrical conduction resistances:
- Layer: R'_cyl = ln(r_outer / r_inner) / (2 * pi * k)
- Buried pipe (Carslaw & Jaeger / Holman shape factor): R'_soil = acosh(2 * z / D_outer) / (2 * pi * k_soil)
- Overall U referenced to inside area: U_in = 1 / (2 * pi * r_in * sum(R'))
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.fluids import build_neqsim_fluid, get_jneqsim
from core.logging_config import get_logger
from core.results import FluidConfig, InsulationConfig, OperatingConditions, PipeSectionConfig

logger = get_logger(__name__)


class ThermalResistanceItem(BaseModel):
    """Single radial thermal resistance term per unit pipe length (K*m/W)."""

    layer: str
    r_per_m_km_w: float
    share_pct: float


class MultilayerThermalResult(BaseModel):
    """Computed overall heat transfer coefficient U and layer resistance breakdown."""

    u_inside_w_m2k: float
    u_outside_w_m2k: float
    u_for_neqsim_w_m2k: float
    r_total_km_w: float
    outer_diameter_with_coat_m: float
    resistances: list[ThermalResistanceItem] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def compute_gnielinski_internal_h(
    reynolds: float,
    prandtl: float,
    k_w_mk: float,
    diameter_m: float,
) -> float:
    """Equation E5: Gnielinski turbulent internal convective heat-transfer coefficient h_i [W/(m2*K)].

    Laminar (Re <= 2300): Nu = 3.66; turbulent (Re >= 3000): Gnielinski; linear blend 2300..3000.
    """
    d_m = max(1e-4, float(diameter_m))
    k_val = max(1e-4, float(k_w_mk))
    re = max(1.0, float(reynolds))
    pr_raw = float(prandtl)
    if pr_raw < 0.5 or pr_raw > 2000.0:
        logger.warning(
            "Gnielinski correlation Pr=%.4g outside validated range [0.5, 2000]; clamping lower bound at 0.05 only.",
            pr_raw,
        )
    pr = max(0.05, pr_raw)
    nu_lam = 3.66
    if re <= 2300.0:
        return nu_lam * k_val / d_m

    def _gniel(re_x: float) -> float:
        f = (0.79 * math.log(max(3000.0, re_x)) - 1.64) ** -2
        num = (f / 8.0) * (re_x - 1000.0) * pr
        den = 1.0 + 12.7 * math.sqrt(f / 8.0) * ((pr ** (2.0 / 3.0)) - 1.0)
        return max(nu_lam, num / max(1e-9, den))

    if re >= 3000.0:
        nu = _gniel(re)
    else:
        w = (re - 2300.0) / 700.0
        nu = (1.0 - w) * nu_lam + w * _gniel(3000.0)
    return nu * k_val / d_m


def estimate_fluid_internal_h_w_m2k(
    fluid_cfg: FluidConfig,
    conditions: OperatingConditions,
    section: PipeSectionConfig,
    pressure_pa: float | None = None,
    temperature_k: float | None = None,
) -> tuple[float, str]:
    """Evaluate mixture Re, Pr, k via NeqSim TPflash and return Gnielinski (h_in, note)."""
    jneqsim = get_jneqsim()
    from neqsim.thermo import TPflash

    t_k = float(temperature_k if temperature_k is not None else conditions.inlet_temperature_k)
    p_pa = float(pressure_pa if pressure_pa is not None else conditions.inlet_pressure_pa)
    fl = build_neqsim_fluid(fluid_cfg, t_k, p_pa)
    TPflash(fl)
    fl.initProperties()

    flow_map = {"kg/s": "kg/sec", "kg/h": "kg/hr", "kmol/h": "kmol/hr", "Sm3/h": "Sm3/hr"}
    s_tmp = jneqsim.process.equipment.stream.Stream("gniel_in", fl.clone())
    s_tmp.setFlowRate(float(conditions.flow_value), flow_map.get(conditions.flow_unit, "kg/sec"))
    s_tmp.run()
    m_dot = float(s_tmp.getFlowRate("kg/sec"))

    rho = max(0.05, float(fl.getDensity("kg/m3")))
    mu = max(1e-7, float(fl.getViscosity("kg/msec")))
    cp = max(100.0, float(fl.getCp("J/kgK")))
    k_th = max(1e-3, float(fl.getThermalConductivity("W/mK")))

    d_m = max(1e-4, float(section.diameter_m))
    area = 0.25 * math.pi * (d_m ** 2)
    vel = m_dot / (rho * area) if area > 0.0 else 0.0
    re = rho * vel * d_m / mu
    pr = cp * mu / k_th
    h_in = compute_gnielinski_internal_h(re, pr, k_th, d_m)
    note = f"Gnielinski E5 internal film h_in={h_in:.1f} W/(m2*K) (Re={re:.2e}, Pr={pr:.2f}, k={k_th:.4f} W/mK)."
    return h_in, note


def compute_multilayer_u(
    insul: InsulationConfig,
    section: PipeSectionConfig,
    steel_conductivity_w_mk: float = 45.0,
    internal_h_override_w_m2k: float | None = None,
) -> MultilayerThermalResult:
    """Compute overall cylindrical U-value from inner fluid through steel, layers, and ambient."""
    id_m = max(1e-4, float(section.diameter_m))
    wt_m = max(0.0, float(section.wall_thickness_m))
    od_steel = section.od_m if section.od_m is not None else (id_m + 2.0 * wt_m)
    r_in = 0.5 * id_m
    r_steel_out = 0.5 * od_steel

    raw_res: list[tuple[str, float]] = []
    # 1. Inner convective film (user fixed or Gnielinski E5 override)
    h_in = max(1.0, float(internal_h_override_w_m2k if internal_h_override_w_m2k is not None else insul.internal_h_w_m2k))
    raw_res.append(("Internal fluid film", 1.0 / (2.0 * math.pi * r_in * h_in)))

    # 2. Steel pipe wall
    if r_steel_out > r_in + 1e-9:
        r_st = math.log(r_steel_out / r_in) / (2.0 * math.pi * max(0.1, steel_conductivity_w_mk))
        raw_res.append(("Pipe steel wall", r_st))

    # 3. Radial coating / insulation / concrete layers
    r_cur = r_steel_out
    for layer in insul.layers:
        if layer.thickness_m > 0.0:
            r_next = r_cur + layer.thickness_m
            r_lay = math.log(r_next / r_cur) / (2.0 * math.pi * max(1e-4, layer.conductivity_w_mk))
            raw_res.append((layer.name, r_lay))
            r_cur = r_next

    # 4. External ambient resistance
    notes: list[str] = []
    d_outer = 2.0 * r_cur
    if insul.environment == "buried":
        # Buried depth z to pipe centerline; ensure z > r_cur
        z_m = max(r_cur + 0.02, float(insul.burial_depth_m))
        if insul.burial_depth_m <= r_cur:
            notes.append(f"Burial depth clamped above outer radius ({r_cur:.3f} m) for valid shape factor.")
        ratio = max(1.0001, (2.0 * z_m) / max(1e-6, d_outer))
        r_soil = math.acosh(ratio) / (2.0 * math.pi * max(0.01, insul.soil_conductivity_w_mk))
        raw_res.append(("Surrounding soil", r_soil))
    elif insul.environment == "above_ground":
        # Auto wind convection unless user specifies an explicit manual h_ext override
        h_wind = 5.7 + 3.8 * max(0.0, float(insul.wind_speed_m_s))
        if float(insul.external_h_w_m2k) > 200.0 or float(insul.external_h_w_m2k) <= 0.0:
            h_ext = h_wind
            notes.append(f"Above-ground external air film auto-computed from wind ({insul.wind_speed_m_s:.1f} m/s): h_ext={h_ext:.1f} W/(m2*K).")
        else:
            h_ext = float(insul.external_h_w_m2k)
            notes.append(f"Above-ground manual external h_ext={h_ext:.1f} W/(m2*K) overrides wind speed ({insul.wind_speed_m_s:.1f} m/s).")
        raw_res.append(("External air convection", 1.0 / (2.0 * math.pi * r_cur * max(1.0, h_ext))))
    else:
        # Subsea seawater convection
        h_sea = max(1.0, float(insul.external_h_w_m2k))
        raw_res.append(("External seawater film", 1.0 / (2.0 * math.pi * r_cur * h_sea)))

    r_tot = sum(val for _, val in raw_res)
    u_in = 1.0 / (2.0 * math.pi * r_in * max(1e-12, r_tot))
    u_out = 1.0 / (2.0 * math.pi * r_cur * max(1e-12, r_tot))
    # NeqSim PipeBeggsAndBrills uses heat transfer referenced to inside pipe surface area (pi*D_in*L)
    notes.append("NeqSim PipeBeggsAndBrills applies U referenced to inside pipe area (U_inside).")

    items = [
        ThermalResistanceItem(
            layer=name,
            r_per_m_km_w=val,
            share_pct=(val / r_tot * 100.0) if r_tot > 0 else 0.0,
        )
        for name, val in raw_res
    ]
    return MultilayerThermalResult(
        u_inside_w_m2k=u_in,
        u_outside_w_m2k=u_out,
        u_for_neqsim_w_m2k=u_in,
        r_total_km_w=r_tot,
        outer_diameter_with_coat_m=d_outer,
        resistances=items,
        notes=notes,
    )
