"""Sand erosion & erosional velocity screening (DNV-RP-O501-style & API RP 14E, †).

Combines:
- API RP 14E erosional velocity ratio v / v_e where v_e = 1.22 * C / sqrt(rho_m).
- Ductile carbon/stainless steel sand-erosion rate screening based on the
  DNV-RP-O501 (2015) Sec. 4.2 power-law impact form for straight pipes & bends:
      ER_mass = K * m_dot_sand * F(alpha) * U_p^n / rho_steel
  where K = 2.0e-9, n = 2.6 for ductile carbon steel (DNV-RP-O501 Table 4-1),
  converted to wall-thickness loss rate (mm/yr) over the affected bend/pipe area.
- Remaining wall-thickness & service-life estimate against corrosion/erosion allowance.

Explicitly computed outside NeqSim (`computed_outside_neqsim = True`) as an
engineering screening check (does NOT replace 3D CFD particle-tracking for complex tees).
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.pipeline import compute_api_rp_14e_erosional_velocity
from core.results import ProjectConfig, SimulationResult

# DNV-RP-O501 (2015) ductile steel reference constants (Table 4-1, SI: U_p in m/s)
_MATERIAL_PARAMS: dict[str, tuple[float, float, float]] = {
    # material: (K [(m/s)^-n], n [-], rho_steel [kg/m3])
    "Carbon steel": (2.0e-9, 2.6, 7850.0),
    "Stainless 316L": (2.0e-9, 2.6, 8000.0),
    "Duplex 2205": (1.6e-9, 2.6, 7800.0),
}

_SEC_PER_YEAR = 365.25 * 24.0 * 3600.0


class ErosionSectionRow(BaseModel):
    """Per-section sand erosion and API RP 14E screening output."""

    section_name: str
    section_type: str
    v_mix_max_m_s: float
    v_erosional_api_m_s: float | None = None
    api_ratio: float | None = None
    sand_erosion_rate_mm_yr: float
    wall_allowance_mm: float
    years_to_allowance: float | None = None
    risk_level: str


class ErosionScreeningResult(BaseModel):
    """Pipeline sand erosion and velocity-limit assessment (outside NeqSim, †)."""

    available: bool = True
    unavailable_reason: str | None = None
    material: str = "Carbon steel"
    sand_rate_g_s: float = 0.0
    particle_diameter_um: float = 200.0
    bend_r_over_d: float = 1.5
    max_erosion_rate_mm_yr: float = 0.0
    max_api_ratio: float | None = None
    min_years_to_allowance: float | None = None
    overall_risk: str = "Low"
    rows: list[ErosionSectionRow] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def compute_dnv_sand_erosion_mm_yr(
    sand_rate_kg_s: float,
    velocity_m_s: float,
    diameter_m: float,
    material: str = "Carbon steel",
    geometry: str = "elbow",
    bend_r_over_d: float = 1.5,
    particle_diameter_um: float = 200.0,
) -> float:
    """Estimate ductile steel sand-erosion rate [mm/yr] per DNV-RP-O501-style power law.

    ER_depth [m/s] = (K * m_dot_sand * F_geom * F_size * U_p^n) / (rho_steel * A_eroded)
    """
    m_sand = max(0.0, float(sand_rate_kg_s))
    u_p = max(0.0, float(velocity_m_s))
    d_m = max(0.01, float(diameter_m))
    if m_sand <= 0.0 or u_p <= 0.0:
        return 0.0

    k_mat, n_exp, rho_steel = _MATERIAL_PARAMS.get(material, _MATERIAL_PARAMS["Carbon steel"])
    d_p_m = max(10e-6, float(particle_diameter_um) * 1e-6)
    # Particle-size scaling capped smoothly around reference 200 um
    f_size = min(1.5, max(0.25, (d_p_m / 200e-6) ** 0.5))

    if geometry.lower() in ("elbow", "bend", "elbow 90 deg"):
        rd = max(1.0, float(bend_r_over_d))
        # Tighter bends concentrate particle impact energy (~1 / R/D scaling)
        f_geom = 1.0 / (0.65 * rd)
        a_eroded = math.pi * d_m * (d_m * 0.5)
    else:
        # Straight pipe experiences grazing impacts (~10x lower effective normal impingement)
        f_geom = 0.08
        a_eroded = math.pi * d_m * max(d_m, 1.0)

    er_m_s = (k_mat * m_sand * f_geom * f_size * (u_p**n_exp)) / (rho_steel * a_eroded)
    return er_m_s * 1000.0 * _SEC_PER_YEAR


def compute_erosion_screening(
    project: ProjectConfig,
    sim_result: SimulationResult | None,
    sand_rate_g_s: float = 0.1,
    particle_diameter_um: float = 200.0,
    bend_r_over_d: float = 1.5,
    material: str = "Carbon steel",
) -> ErosionScreeningResult:
    """Evaluate API RP 14E and DNV-RP-O501-style sand erosion across all solved sections."""
    if sim_result is None or not sim_result.success or not sim_result.sections:
        return ErosionScreeningResult(
            available=False,
            unavailable_reason="Run a pipeline simulation first to evaluate velocities and sand erosion.",
        )

    sand_kg_s = max(0.0, float(sand_rate_g_s)) / 1000.0
    ca_mm = max(0.5, float(project.design_basis.corrosion_allowance_m) * 1000.0)
    c_fac = float(project.conditions.erosional_c_factor)

    rows: list[ErosionSectionRow] = []
    warnings: list[str] = []
    max_er = 0.0
    max_api: float | None = None
    min_yrs: float | None = None

    for sec in sim_result.sections:
        sec_nodes = [n for n in sim_result.nodes if n.section_index == sec.index]
        # Pair each node's own (v_mix, rho_mix) to avoid understating v/v_e when low rho occurs at low v.
        best_api_r: float | None = None
        best_v_e: float | None = None
        for nd in sec_nodes:
            if nd.rho_mix_kg_m3 > 0.0:
                v_e_nd = compute_api_rp_14e_erosional_velocity(c_fac, nd.rho_mix_kg_m3)
                if v_e_nd and v_e_nd > 0.0:
                    r_nd = nd.v_mix_m_s / v_e_nd
                    if best_api_r is None or r_nd > best_api_r:
                        best_api_r = r_nd
                        best_v_e = v_e_nd
        d_m = max(0.01, sec.diameter_m)
        v_e = best_v_e
        api_r = best_api_r
        geom = "elbow" if "elbow" in sec.section_type.lower() or "fitting" in sec.section_type.lower() else "straight"
        er_mm_yr = compute_dnv_sand_erosion_mm_yr(
            sand_rate_kg_s=sand_kg_s,
            velocity_m_s=sec.v_mix_max_m_s,
            diameter_m=d_m,
            material=material,
            geometry=geom,
            bend_r_over_d=bend_r_over_d,
            particle_diameter_um=particle_diameter_um,
        )
        yrs = (ca_mm / er_mm_yr) if er_mm_yr > 1e-6 else None
        if er_mm_yr >= 1.0 or (api_r is not None and api_r >= 1.0):
            risk = "High"
        elif er_mm_yr >= 0.2 or (api_r is not None and api_r >= 0.8):
            risk = "Medium"
        else:
            risk = "Low"

        max_er = max(max_er, er_mm_yr)
        if api_r is not None:
            max_api = api_r if max_api is None else max(max_api, api_r)
        if yrs is not None:
            min_yrs = yrs if min_yrs is None else min(min_yrs, yrs)

        rows.append(
            ErosionSectionRow(
                section_name=sec.name,
                section_type=sec.section_type,
                v_mix_max_m_s=sec.v_mix_max_m_s,
                v_erosional_api_m_s=v_e,
                api_ratio=api_r,
                sand_erosion_rate_mm_yr=er_mm_yr,
                wall_allowance_mm=ca_mm,
                years_to_allowance=yrs,
                risk_level=risk,
            )
        )

    if max_er >= 1.0:
        overall = "High"
        warnings.append(f"Peak sand erosion screening rate ({max_er:.3f} mm/yr) >= 1.0 mm/yr — consider larger ID, CRA/hardfacing, or sand control.")
    elif max_er >= 0.2 or (max_api is not None and max_api >= 0.8):
        overall = "Medium"
    else:
        overall = "Low"

    if max_api is not None and max_api >= 1.0:
        warnings.append(f"API RP 14E erosional ratio reached {max_api:.2f} (>= 1.0).")

    return ErosionScreeningResult(
        available=True,
        material=material,
        sand_rate_g_s=float(sand_rate_g_s),
        particle_diameter_um=float(particle_diameter_um),
        bend_r_over_d=float(bend_r_over_d),
        max_erosion_rate_mm_yr=max_er,
        max_api_ratio=max_api,
        min_years_to_allowance=min_yrs,
        overall_risk=overall,
        rows=rows,
        warnings=warnings,
        notes=[
            "Computed outside NeqSim using DNV-RP-O501-style ductile-steel power law (K=2.0e-9, n=2.6 for CS) + API RP 14E.",
            "Screening estimate only; use 3D CFD particle tracking for critical tees, chokes, and high sand-rate elbows.",
        ],
    )
