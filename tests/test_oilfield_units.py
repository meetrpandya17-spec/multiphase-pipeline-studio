"""Hand-calculated unit tests for Phase 5.2 oilfield rate conversions (MMSCFD, STB/d, WC, GOR)."""

from __future__ import annotations

import pytest

from core.units import (
    KMOL_PER_MMSCF,
    M3_PER_BBL,
    SECONDS_PER_DAY,
    kg_s_to_mmscfd,
    kg_s_to_stbd,
    mmscfd_to_kg_s,
    oilfield_gor_wc_to_rates,
    stbd_to_kg_s,
)


def test_mmscfd_to_kg_s_hand_calc_methane() -> None:
    """1 MMSCFD of pure CH4 (MW=0.016043 kg/mol) at 60 F, 14.696 psia."""
    # Hand calculation (exact CODATA R=8.31446261815324, T=288.7055556 K, P=101325 Pa):
    #   V_molar = 8.31446261815324 * 288.7055555555556 / 101325 * 1000 = 23.69041746 m3/kmol
    #   1 MMSCF = 1e6 * (0.3048^3) = 28316.846592 m3
    #   n_kmol  = 28316.846592 / 23.69041746 = 1195.28693986 kmol
    #   mass    = 1195.28693986 * 16.043 = 19175.988376 kg/day
    #   m_dot   = 19175.988376 / 86400 = 0.2219443099 kg/s
    expected = (KMOL_PER_MMSCF * 16.043) / SECONDS_PER_DAY
    assert expected == pytest.approx(0.2219443099, rel=1e-7)
    got = mmscfd_to_kg_s(1.0, 0.016043)
    assert got == pytest.approx(expected, rel=1e-9)
    assert kg_s_to_mmscfd(got, 0.016043) == pytest.approx(1.0, rel=1e-9)


def test_stbd_to_kg_s_hand_calc_water() -> None:
    """1000 STB/d of water (rho = 1000 kg/m3)."""
    # Hand calculation:
    #   1 STB = 0.158987294928 m3
    #   1000 STB/d = 158.987294928 m3/d = 158987.294928 kg/d
    #   m_dot = 158987.294928 / 86400 = 1.84013073 kg/s
    got = stbd_to_kg_s(1000.0, 1000.0)
    assert got == pytest.approx(1000.0 * M3_PER_BBL * 1000.0 / 86400.0, rel=1e-9)
    assert got == pytest.approx(1.84013073, rel=1e-7)
    assert kg_s_to_stbd(got, 1000.0) == pytest.approx(1000.0, rel=1e-9)


def test_oilfield_gor_wc_split_hand_calc() -> None:
    """5000 STB/d total liquid, 20% WC, GOR=1000 scf/STB, MW_gas=18 g/mol, rho_oil=850, rho_water=1000."""
    # Hand calculation:
    #   Q_water = 5000 * 0.20 = 1000 STB/d -> 1.84013073 kg/s
    #   Q_oil   = 5000 * 0.80 = 4000 STB/d -> 4000 * 0.158987294928 * 850 / 86400 = 6.25644448 kg/s
    #   Q_gas   = 4000 * 1000 / 1e6 = 4.0 MMSCFD
    #   m_gas   = 4.0 * 1195.28693986 * 18 / 86400 = 0.9960724499 kg/s
    res = oilfield_gor_wc_to_rates(5000.0, 20.0, 1000.0, 0.018, oil_density_kg_m3=850.0, water_density_kg_m3=1000.0)
    assert res["q_water_stbd"] == pytest.approx(1000.0, rel=1e-9)
    assert res["q_oil_stbd"] == pytest.approx(4000.0, rel=1e-9)
    assert res["q_gas_mmscfd"] == pytest.approx(4.0, rel=1e-9)
    assert res["m_water_kg_s"] == pytest.approx(1.84013073, rel=1e-6)
    assert res["m_oil_kg_s"] == pytest.approx(6.25644448, rel=1e-6)
    assert res["m_gas_kg_s"] == pytest.approx(0.9960724499, rel=1e-7)
    assert res["m_total_kg_s"] == pytest.approx(res["m_oil_kg_s"] + res["m_water_kg_s"] + res["m_gas_kg_s"], rel=1e-12)


def test_oilfield_conversions_reject_invalid_inputs() -> None:
    """Negative rates or water cut outside [0, 100] raise ValueError."""
    with pytest.raises(ValueError):
        mmscfd_to_kg_s(-1.0, 0.016)
    with pytest.raises(ValueError):
        stbd_to_kg_s(-10.0, 850.0)
    with pytest.raises(ValueError):
        oilfield_gor_wc_to_rates(1000.0, 120.0, 500.0, 0.018)
