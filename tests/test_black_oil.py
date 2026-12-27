"""Unit tests with hand-calculated checks for core/black_oil.py."""

from __future__ import annotations

import math

import pytest

from core.black_oil import (
    PA_PER_PSIA,
    SCF_STB_PER_SM3_SM3,
    api_from_oil_sg,
    beggs_robinson_dead_oil_visc_pa_s,
    beggs_robinson_saturated_oil_visc_pa_s,
    evaluate_black_oil_pvt,
    glaso_bubble_point_pa,
    lee_gonzalez_eakin_gas_visc_pa_s,
    oil_sg_from_api,
    standing_bubble_point_pa,
    standing_oil_fvf_m3_sm3,
    standing_rs_sm3_sm3,
    vasquez_beggs_bubble_point_pa,
    vasquez_beggs_oil_compressibility_1_pa,
)


def test_api_oil_sg_roundtrip() -> None:
    """API = 141.5 / 0.85 - 131.5 = 34.9706."""
    api = api_from_oil_sg(0.85)
    assert api == pytest.approx(141.5 / 0.85 - 131.5, rel=1e-6)
    assert oil_sg_from_api(api) == pytest.approx(0.85, rel=1e-6)


def test_standing_bubble_point_and_rs_hand_calc() -> None:
    """Hand check Standing (1947) at API=35, Rs=500 scf/stb, gamma_g=0.75, T=150 F (338.7056 K).

    a = 0.00091 * 150 - 0.0125 * 35 = 0.1365 - 0.4375 = -0.3010
    (500 / 0.75)^0.83 = 666.6667^0.83 = 221.391...
    P_b = 18.2 * (221.391... * 10^-0.3010 - 1.4) = ~1983.2 psia
    """
    t_k = (150.0 - 32.0) * 5.0 / 9.0 + 273.15
    rs_sm3 = 500.0 / SCF_STB_PER_SM3_SM3
    pb_pa = standing_bubble_point_pa(rs_sm3, 0.75, 35.0, t_k)
    pb_psia = pb_pa / PA_PER_PSIA
    expected_psia = 18.2 * (((500.0 / 0.75) ** 0.83) * (10.0 ** (0.00091 * 150.0 - 0.0125 * 35.0)) - 1.4)
    assert pb_psia == pytest.approx(expected_psia, rel=1e-6)
    # Exact inverse check
    rs_back = standing_rs_sm3_sm3(pb_pa, 0.75, 35.0, t_k)
    assert rs_back == pytest.approx(rs_sm3, rel=1e-5)


def test_standing_oil_fvf_hand_calc() -> None:
    """Hand check Standing B_o = 0.9759 + 0.00012*(500*sqrt(0.75/0.84985)+1.25*150)^1.2."""
    t_k = (150.0 - 32.0) * 5.0 / 9.0 + 273.15
    rs_sm3 = 500.0 / SCF_STB_PER_SM3_SM3
    go = 141.5 / (131.5 + 35.0)
    expected = 0.9759 + 0.00012 * ((500.0 * math.sqrt(0.75 / go) + 1.25 * 150.0) ** 1.2)
    assert standing_oil_fvf_m3_sm3(rs_sm3, 0.75, 35.0, t_k) == pytest.approx(expected, rel=1e-6)


def test_beggs_robinson_viscosity_hand_calc() -> None:
    """Hand check Beggs-Robinson (1975) at API=35, T=150 F, Rs=500 scf/stb."""
    t_k = (150.0 - 32.0) * 5.0 / 9.0 + 273.15
    z = 3.0324 - 0.02023 * 35.0
    x = (10.0**z) * (150.0**-1.163)
    mu_od_cp = (10.0**x) - 1.0
    assert beggs_robinson_dead_oil_visc_pa_s(35.0, t_k) * 1e3 == pytest.approx(mu_od_cp, rel=1e-6)

    a = 10.715 * ((500.0 + 100.0) ** -0.515)
    b = 5.44 * ((500.0 + 150.0) ** -0.338)
    mu_o_cp = a * (mu_od_cp**b)
    mu_o = beggs_robinson_saturated_oil_visc_pa_s(35.0, t_k, 500.0 / SCF_STB_PER_SM3_SM3) * 1e3
    assert mu_o == pytest.approx(mu_o_cp, rel=1e-6)
    # Dissolved gas always lowers oil viscosity
    assert mu_o < mu_od_cp


def test_vasquez_beggs_glaso_and_lee_gonzalez_sane() -> None:
    """Verify Vasquez-Beggs, Glaso, and Lee-Gonzalez-Eakin agree within expected physical bands."""
    t_k = 340.0
    rs_sm3 = 90.0
    pb_vb = vasquez_beggs_bubble_point_pa(rs_sm3, 0.75, 35.0, t_k)
    pb_gl = glaso_bubble_point_pa(rs_sm3, 0.75, 35.0, t_k)
    assert 80e5 < pb_vb < 220e5
    assert 80e5 < pb_gl < 220e5
    co = vasquez_beggs_oil_compressibility_1_pa(250e5, rs_sm3, 0.75, 35.0, t_k)
    assert 5e-10 < co < 5e-8
    mu_g = lee_gonzalez_eakin_gas_visc_pa_s(t_k, 65.0, 0.75)
    # High-pressure natural gas viscosity is ~0.012-0.025 cP (1.2e-5 to 2.5e-5 Pa*s)
    assert 1.0e-5 < mu_g < 3.0e-5


def test_evaluate_black_oil_pvt_flags_out_of_range_inputs() -> None:
    """Out-of-range API / operating pressure below bubble point should emit warnings."""
    res = evaluate_black_oil_pvt(api=10.0, gas_sg=0.75, gor_sm3_sm3=120.0, temperature_k=340.0, pressure_pa=50e5)
    assert len(res.rows) == 3
    assert any("API=" in w for w in res.warnings)
    assert any("bubble point" in w for w in res.warnings)
    assert res.computed_outside_neqsim is True
