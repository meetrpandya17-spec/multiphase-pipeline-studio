"""Pure-Python Black-Oil PVT correlations (computed outside NeqSim, marked †).

Provides field-standard empirical PVT correlations for early screening when full
laboratory hydrocarbon composition is unavailable:
- Standing (1947): bubble-point pressure P_b, solution GOR R_s, oil FVF B_o.
- Vasquez & Beggs (1980): separator-corrected P_b, R_s, B_o, undersaturated c_o.
- Glaso (1980): North Sea P_b and B_o.
- Beggs & Robinson (1975): dead-oil and saturated live-oil viscosity.
- Lee, Gonzalez & Eakin (1966): natural gas viscosity.

All public functions accept and return SI units (Pa, K, m3/Sm3, kg/m3, Pa*s),
converting internally to published oilfield units only where correlation constants
are defined. Validity-range violations emit explicit warnings.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.units import PA_PER_BAR

PSIA_PER_PA = 1.0 / 6894.757293168
PA_PER_PSIA = 6894.757293168
SCF_STB_PER_SM3_SM3 = 5.614583333
AIR_MW_G_MOL = 28.9647


def api_from_oil_sg(oil_sg: float) -> float:
    """Convert stock-tank oil specific gravity (water=1) to API gravity."""
    sg = max(0.5, float(oil_sg))
    return 141.5 / sg - 131.5


def oil_sg_from_api(api: float) -> float:
    """Convert API gravity to stock-tank oil specific gravity (water=1)."""
    return 141.5 / max(1.0, 131.5 + float(api))


def _k_to_f(temp_k: float) -> float:
    return (float(temp_k) - 273.15) * 9.0 / 5.0 + 32.0


def _k_to_r(temp_k: float) -> float:
    return float(temp_k) * 9.0 / 5.0


def standing_bubble_point_pa(rs_sm3_sm3: float, gas_sg: float, api: float, temp_k: float) -> float:
    """Standing (1947) bubble-point pressure [Pa].

    P_b [psia] = 18.2 * ( (R_s / gamma_g)^0.83 * 10^(0.00091*T_F - 0.0125*API) - 1.4 )
    """
    rs_scf = max(0.1, float(rs_sm3_sm3) * SCF_STB_PER_SM3_SM3)
    gg = max(0.5, float(gas_sg))
    t_f = _k_to_f(temp_k)
    a = 0.00091 * t_f - 0.0125 * float(api)
    pb_psia = 18.2 * (((rs_scf / gg) ** 0.83) * (10.0**a) - 1.4)
    return max(14.696, pb_psia) * PA_PER_PSIA


def standing_rs_sm3_sm3(pressure_pa: float, gas_sg: float, api: float, temp_k: float) -> float:
    """Standing (1947) solution GOR R_s [Sm3/Sm3] at pressure <= P_b."""
    p_psia = max(14.696, float(pressure_pa) * PSIA_PER_PA)
    gg = max(0.5, float(gas_sg))
    t_f = _k_to_f(temp_k)
    exp_term = 10.0 ** (0.0125 * float(api) - 0.00091 * t_f)
    rs_scf = gg * (((p_psia / 18.2) + 1.4) * exp_term) ** (1.0 / 0.83)
    return max(0.0, rs_scf / SCF_STB_PER_SM3_SM3)


def standing_oil_fvf_m3_sm3(rs_sm3_sm3: float, gas_sg: float, api: float, temp_k: float) -> float:
    """Standing (1947) saturated oil formation volume factor B_o [m3/Sm3].

    B_o [rb/stb] = 0.9759 + 0.00012 * (R_s * sqrt(gamma_g / gamma_o) + 1.25 * T_F)^1.2
    """
    rs_scf = max(0.0, float(rs_sm3_sm3) * SCF_STB_PER_SM3_SM3)
    gg = max(0.5, float(gas_sg))
    go = oil_sg_from_api(api)
    t_f = _k_to_f(temp_k)
    term = rs_scf * math.sqrt(gg / go) + 1.25 * t_f
    return max(1.0, 0.9759 + 0.00012 * (max(0.0, term) ** 1.2))


def _vasquez_beggs_gas_sg(gas_sg: float, api: float, sep_p_pa: float = 790_828.0, sep_t_k: float = 288.71) -> float:
    """Vasquez & Beggs (1980) reference separator-corrected gas specific gravity (100 psig base)."""
    p_sep_psia = max(14.7, float(sep_p_pa) * PSIA_PER_PA)
    t_sep_f = max(32.0, _k_to_f(sep_t_k))
    return float(gas_sg) * (1.0 + 5.912e-5 * float(api) * t_sep_f * math.log10(p_sep_psia / 114.7))


def vasquez_beggs_bubble_point_pa(
    rs_sm3_sm3: float,
    gas_sg: float,
    api: float,
    temp_k: float,
    sep_p_pa: float = 790_828.0,
    sep_t_k: float = 288.71,
) -> float:
    """Vasquez & Beggs (1980) bubble-point pressure [Pa]."""
    rs_scf = max(0.1, float(rs_sm3_sm3) * SCF_STB_PER_SM3_SM3)
    gg_s = max(0.5, _vasquez_beggs_gas_sg(gas_sg, api, sep_p_pa, sep_t_k))
    t_r = max(460.0, _k_to_r(temp_k))
    if api <= 30.0:
        c1, c2, c3 = 0.0362, 1.0937, 25.7240
    else:
        c1, c2, c3 = 0.0178, 1.1870, 23.9310
    pb_psia = (rs_scf / (c1 * gg_s * math.exp(c3 * float(api) / t_r))) ** (1.0 / c2)
    return max(14.696, pb_psia) * PA_PER_PSIA


def vasquez_beggs_oil_fvf_m3_sm3(
    rs_sm3_sm3: float,
    gas_sg: float,
    api: float,
    temp_k: float,
    sep_p_pa: float = 790_828.0,
    sep_t_k: float = 288.71,
) -> float:
    """Vasquez & Beggs (1980) saturated oil formation volume factor B_o [m3/Sm3]."""
    rs_scf = max(0.0, float(rs_sm3_sm3) * SCF_STB_PER_SM3_SM3)
    gg_s = max(0.5, _vasquez_beggs_gas_sg(gas_sg, api, sep_p_pa, sep_t_k))
    t_f = _k_to_f(temp_k)
    if api <= 30.0:
        f1, f2, f3 = 4.677e-4, 1.751e-5, -1.811e-8
    else:
        f1, f2, f3 = 4.670e-4, 1.100e-5, 1.337e-9
    return max(1.0, 1.0 + f1 * rs_scf + (t_f - 60.0) * (float(api) / gg_s) * (f2 + f3 * rs_scf))


def vasquez_beggs_oil_compressibility_1_pa(
    pressure_pa: float,
    rs_sm3_sm3: float,
    gas_sg: float,
    api: float,
    temp_k: float,
    sep_p_pa: float = 790_828.0,
    sep_t_k: float = 288.71,
) -> float:
    """Vasquez & Beggs (1980) undersaturated oil isothermal compressibility c_o [1/Pa]."""
    p_psia = max(14.7, float(pressure_pa) * PSIA_PER_PA)
    rs_scf = max(0.0, float(rs_sm3_sm3) * SCF_STB_PER_SM3_SM3)
    gg_s = max(0.5, _vasquez_beggs_gas_sg(gas_sg, api, sep_p_pa, sep_t_k))
    t_f = _k_to_f(temp_k)
    c_psi = (-1433.0 + 5.0 * rs_scf + 17.2 * t_f - 1180.0 * gg_s + 12.61 * float(api)) / (1e5 * p_psia)
    return max(1e-11, c_psi / PA_PER_PSIA)


def glaso_bubble_point_pa(rs_sm3_sm3: float, gas_sg: float, api: float, temp_k: float) -> float:
    """Glaso (1980, JPT 32:785) North Sea bubble-point pressure [Pa]."""
    rs_scf = max(0.1, float(rs_sm3_sm3) * SCF_STB_PER_SM3_SM3)
    gg = max(0.5, float(gas_sg))
    t_f = max(50.0, _k_to_f(temp_k))
    api_v = max(10.0, float(api))
    pb_star = ((rs_scf / gg) ** 0.816) * (t_f**0.172) / (api_v**0.989)
    log_s = math.log10(max(1e-6, pb_star))
    log_pb = 1.7669 + 1.7447 * log_s - 0.30218 * (log_s**2)
    return max(14.696, 10.0**log_pb) * PA_PER_PSIA


def glaso_oil_fvf_m3_sm3(rs_sm3_sm3: float, gas_sg: float, api: float, temp_k: float) -> float:
    """Glaso (1980, JPT 32:785) saturated oil formation volume factor B_o [m3/Sm3]."""
    rs_scf = max(0.1, float(rs_sm3_sm3) * SCF_STB_PER_SM3_SM3)
    gg = max(0.5, float(gas_sg))
    go = oil_sg_from_api(api)
    t_f = max(50.0, _k_to_f(temp_k))
    b_star = rs_scf * ((gg / go) ** 0.526) + 0.968 * t_f
    log_b = math.log10(max(1.0, b_star))
    log_bo_m1 = -6.58511 + 2.91329 * log_b - 0.27683 * (log_b**2)
    return max(1.0, 1.0 + (10.0**log_bo_m1))


def beggs_robinson_dead_oil_visc_pa_s(api: float, temp_k: float) -> float:
    """Beggs & Robinson (1975, JPT 27:1140) dead-oil dynamic viscosity [Pa*s].

    z = 3.0324 - 0.02023 * API; y = 10^z; x = y * T_F^(-1.163); mu_od [cP] = 10^x - 1
    """
    t_f = max(40.0, _k_to_f(temp_k))
    z = 3.0324 - 0.02023 * float(api)
    y = 10.0**z
    x = min(6.0, y * (t_f**-1.163))
    mu_cp = max(0.05, (10.0**x) - 1.0)
    return mu_cp * 1e-3


def beggs_robinson_saturated_oil_visc_pa_s(api: float, temp_k: float, rs_sm3_sm3: float) -> float:
    """Beggs & Robinson (1975) saturated live-oil dynamic viscosity [Pa*s]."""
    mu_od_cp = beggs_robinson_dead_oil_visc_pa_s(api, temp_k) * 1e3
    rs_scf = max(0.0, float(rs_sm3_sm3) * SCF_STB_PER_SM3_SM3)
    a = 10.715 * ((rs_scf + 100.0) ** -0.515)
    b = 5.44 * ((rs_scf + 150.0) ** -0.338)
    mu_o_cp = max(0.05, a * (mu_od_cp**b))
    return mu_o_cp * 1e-3


def lee_gonzalez_eakin_gas_visc_pa_s(temp_k: float, gas_density_kg_m3: float, gas_sg: float) -> float:
    """Lee, Gonzalez & Eakin (1966, JPT 18:997) natural gas viscosity [Pa*s]."""
    t_r = max(100.0, _k_to_r(temp_k))
    m_g = max(2.0, float(gas_sg) * AIR_MW_G_MOL)
    rho_gcc = max(1e-6, float(gas_density_kg_m3) / 1000.0)
    k = ((9.379 + 0.01607 * m_g) * (t_r**1.5)) / (209.2 + 19.26 * m_g + t_r)
    x = 3.448 + (986.4 / t_r) + 0.01009 * m_g
    y = 2.447 - 0.2224 * x
    mu_cp = 1e-4 * k * math.exp(min(30.0, x * (rho_gcc**y)))
    return max(1e-7, mu_cp * 1e-3)


class BlackOilCorrelationRow(BaseModel):
    """Single correlation evaluation row in the Black-Oil comparison summary."""

    correlation: str
    bubble_point_bar: float
    oil_fvf_m3_sm3: float
    solution_gor_sm3_sm3: float
    notes: str = ""


class BlackOilPVTResult(BaseModel):
    """Comprehensive Black-Oil PVT screening result (computed outside NeqSim, †)."""

    api_gravity: float
    oil_sg: float
    gas_sg: float
    gor_sm3_sm3: float
    temperature_k: float
    pressure_pa: float
    dead_oil_visc_cp: float
    live_oil_visc_cp: float
    gas_visc_cp: float
    oil_compressibility_1_bar: float
    rows: list[BlackOilCorrelationRow] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def evaluate_black_oil_pvt(
    api: float,
    gas_sg: float,
    gor_sm3_sm3: float,
    temperature_k: float,
    pressure_pa: float,
    gas_density_kg_m3: float | None = None,
    sep_p_pa: float = 790_828.0,
    sep_t_k: float = 288.71,
) -> BlackOilPVTResult:
    """Evaluate Standing, Vasquez-Beggs, Glaso, Beggs-Robinson & Lee-Gonzalez-Eakin at (P, T)."""
    warnings: list[str] = []
    api_v = float(api)
    gg = float(gas_sg)
    gor = max(0.0, float(gor_sm3_sm3))
    t_f = _k_to_f(temperature_k)
    p_bar = float(pressure_pa) / PA_PER_BAR

    if not (15.0 <= api_v <= 60.0):
        warnings.append(f"API={api_v:.1f} outside typical correlation range [15, 60]; treat predictions as indicative.")
    if not (0.55 <= gg <= 1.25):
        warnings.append(f"Gas SG={gg:.2f} outside typical natural gas range [0.55, 1.25].")
    if not (60.0 <= t_f <= 325.0):
        warnings.append(f"Temperature={t_f:.1f} degF outside typical Black-Oil range [60, 325 degF].")

    pb_st = standing_bubble_point_pa(gor, gg, api_v, temperature_k)
    bo_st = standing_oil_fvf_m3_sm3(gor, gg, api_v, temperature_k)
    rs_st = gor if pressure_pa >= pb_st else standing_rs_sm3_sm3(pressure_pa, gg, api_v, temperature_k)

    pb_vb = vasquez_beggs_bubble_point_pa(gor, gg, api_v, temperature_k, sep_p_pa, sep_t_k)
    bo_vb = vasquez_beggs_oil_fvf_m3_sm3(gor, gg, api_v, temperature_k, sep_p_pa, sep_t_k)
    co_vb = vasquez_beggs_oil_compressibility_1_pa(pressure_pa, rs_st, gg, api_v, temperature_k, sep_p_pa, sep_t_k)

    pb_gl = glaso_bubble_point_pa(gor, gg, api_v, temperature_k)
    bo_gl = glaso_oil_fvf_m3_sm3(gor, gg, api_v, temperature_k)

    mu_od_cp = beggs_robinson_dead_oil_visc_pa_s(api_v, temperature_k) * 1e3
    mu_o_cp = beggs_robinson_saturated_oil_visc_pa_s(api_v, temperature_k, rs_st) * 1e3

    # Ideal-gas estimate (Z=0.90) only if caller doesn't pass actual gas density
    if gas_density_kg_m3 is None:
        m_kg_kmol = gg * AIR_MW_G_MOL
        rho_g = (pressure_pa * m_kg_kmol) / (0.90 * 8314.462618 * max(100.0, temperature_k))
    else:
        rho_g = float(gas_density_kg_m3)
    mu_g_cp = lee_gonzalez_eakin_gas_visc_pa_s(temperature_k, rho_g, gg) * 1e3

    rows = [
        BlackOilCorrelationRow(
            correlation="Standing (1947)",
            bubble_point_bar=pb_st / PA_PER_BAR,
            oil_fvf_m3_sm3=bo_st,
            solution_gor_sm3_sm3=rs_st,
            notes="California crudes; widely used baseline.",
        ),
        BlackOilCorrelationRow(
            correlation="Vasquez & Beggs (1980)",
            bubble_point_bar=pb_vb / PA_PER_BAR,
            oil_fvf_m3_sm3=bo_vb,
            solution_gor_sm3_sm3=gor if pressure_pa >= pb_vb else rs_st,
            notes="Separator-corrected gas gravity; includes c_o.",
        ),
        BlackOilCorrelationRow(
            correlation="Glaso (1980)",
            bubble_point_bar=pb_gl / PA_PER_BAR,
            oil_fvf_m3_sm3=bo_gl,
            solution_gor_sm3_sm3=gor if pressure_pa >= pb_gl else rs_st,
            notes="North Sea paraffinic crudes.",
        ),
    ]
    if p_bar < min(pb_st, pb_vb, pb_gl) / PA_PER_BAR:
        warnings.append(
            f"Operating pressure ({p_bar:.1f} bar) is below predicted bubble point; free gas is evolved (saturated oil)."
        )

    return BlackOilPVTResult(
        api_gravity=api_v,
        oil_sg=oil_sg_from_api(api_v),
        gas_sg=gg,
        gor_sm3_sm3=gor,
        temperature_k=float(temperature_k),
        pressure_pa=float(pressure_pa),
        dead_oil_visc_cp=mu_od_cp,
        live_oil_visc_cp=mu_o_cp,
        gas_visc_cp=mu_g_cp,
        oil_compressibility_1_bar=co_vb * PA_PER_BAR,
        rows=rows,
        warnings=warnings,
    )
