"""Unit tests for core/erosion.py and core/deposits.py (scale + asphaltene)."""

from __future__ import annotations

import math

import pytest

from core.deposits import compute_asphaltene_screening, compute_scale_profile
from core.erosion import compute_dnv_sand_erosion_mm_yr, compute_erosion_screening
from core.pipeline import run_pipeline_simulation
from tests.fixtures import make_test_projects


def test_dnv_sand_erosion_hand_calc_and_monotonicity() -> None:
    """Hand check DNV-RP-O501-style carbon steel elbow (R/D=1.5, d_p=200 um, D=0.2 m, U=10 m/s, m=1e-4 kg/s).

    K=2.0e-9, n=2.6, rho=7850, f_geom=1/(0.65*1.5)=1.02564, f_size=1.0,
    a_eroded = pi * 0.2 * 0.1 = 0.06283185 m2
    er_m_s = (2e-9 * 1e-4 * 1.02564 * 10^2.6) / (7850 * 0.06283185)
    """
    er = compute_dnv_sand_erosion_mm_yr(1e-4, 10.0, 0.2, "Carbon steel", "elbow", 1.5, 200.0)
    f_geom = 1.0 / (0.65 * 1.5)
    expected_m_s = (2.0e-9 * 1e-4 * f_geom * (10.0**2.6)) / (7850.0 * math.pi * 0.2 * 0.1)
    expected_mm_yr = expected_m_s * 1000.0 * (365.25 * 24.0 * 3600.0)
    assert er == pytest.approx(expected_mm_yr, rel=1e-6)
    # Zero sand => zero erosion; higher velocity => strictly higher erosion
    assert compute_dnv_sand_erosion_mm_yr(0.0, 15.0, 0.2) == 0.0
    assert compute_dnv_sand_erosion_mm_yr(1e-4, 20.0, 0.2) > er
    # Straight pipe < tight elbow
    assert compute_dnv_sand_erosion_mm_yr(1e-4, 10.0, 0.2, geometry="straight") < er


def test_erosion_scale_and_asphaltene_on_wet_gas_fixture() -> None:
    """Verify erosion, scale (NaN-guarded FeCO3), and de Boer + SARA CII run cleanly."""
    proj = make_test_projects()["Air-Water (Two-Phase)"]
    sim = run_pipeline_simulation(proj)
    assert sim.success

    ero = compute_erosion_screening(proj, sim, sand_rate_g_s=0.1, material="Carbon steel")
    assert ero.available is True
    assert len(ero.rows) == len(sim.sections)
    assert ero.max_erosion_rate_mm_yr >= 0.0
    assert ero.computed_outside_neqsim is True

    sc = compute_scale_profile(sim, calcium_mg_l=500.0, bicarbonate_mg_l=300.0, barium_mg_l=50.0, sulfate_mg_l=100.0, iron_mg_l=0.0)
    assert sc.available is True
    assert len(sc.nodes) >= 2
    assert sc.max_feco3_si is None  # NaN guarded cleanly when Fe=0
    assert sc.max_baso4_si is not None and sc.max_baso4_si > 0.0

    asp = compute_asphaltene_screening(
        reservoir_pressure_bar=350.0,
        saturation_pressure_bar=180.0,
        in_situ_density_kg_m3=680.0,
        asphaltene_wt_pct=2.5,
        saturates_wt_pct=55.0,
        aromatics_wt_pct=25.0,
        resins_wt_pct=17.5,
    )
    assert asp.available is True
    assert asp.cii == pytest.approx((55.0 + 2.5) / (25.0 + 17.5), rel=1e-6)
    assert asp.resin_to_asphaltene == pytest.approx(17.5 / 2.5, rel=1e-6)
    assert "Unstable" in asp.sara_assessment


def test_scale_and_erosion_report_unavailable_without_sim() -> None:
    """Missing simulation returns available=False with a clear message."""
    proj = make_test_projects()["Air-Water (Two-Phase)"]
    assert compute_erosion_screening(proj, None).available is False
    assert compute_scale_profile(None).available is False
