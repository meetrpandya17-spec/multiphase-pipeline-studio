"""Regression tests for accuracy audit fixes (lb/MMscf basis, Gnielinski Pr warning, Colebrook cutoff, de Waard 1995)."""

from __future__ import annotations

import logging

import pytest

from core.bb_reference import _colebrook_darcy_f
from core.corrosion import de_waard_dugstad_1995_mm_yr
from core.crosscheck import solve_colebrook_friction
from core.fluids import compute_water_content_summary
from core.results import ComponentSpec, FluidConfig
from core.thermal import compute_gnielinski_internal_h


def test_water_content_lb_per_mmscf_exact_roundtrip() -> None:
    """10 lb/MMscf at 60 F, 14.696 psia must convert back to 10.000 lb/MMscf (no 0.19% ISO drift)."""
    y_w = (10.0 * 25.1782) / 1_195_280.0
    cfg = FluidConfig(
        eos="CPA",
        basis="mol%",
        components=[
            ComponentSpec(name="methane", amount=(1.0 - y_w) * 100.0),
            ComponentSpec(name="water", amount=y_w * 100.0),
        ],
    )
    summary = compute_water_content_summary(cfg, temperature_k=313.15, pressure_pa=5_000_000.0)
    assert summary["lb_per_mmscf"] is not None
    assert summary["lb_per_mmscf"] == pytest.approx(10.0, rel=1e-6)


def test_colebrook_laminar_cutoff_consistent_across_modules() -> None:
    """Both crosscheck and bb_reference must agree at Re=2200 (laminar 64/Re)."""
    assert _colebrook_darcy_f(2200.0, 0.001) == pytest.approx(64.0 / 2200.0, rel=1e-9)
    assert solve_colebrook_friction(2200.0, 0.001) == pytest.approx(64.0 / 2200.0, rel=1e-9)
    assert _colebrook_darcy_f(2200.0, 0.001) == pytest.approx(solve_colebrook_friction(2200.0, 0.001), rel=1e-9)


def test_gnielinski_warns_outside_pr_validity_range(caplog: pytest.LogCaptureFixture) -> None:
    """Pr outside [0.5, 2000] must emit a warning instead of clamping silently."""
    with caplog.at_level(logging.WARNING, logger="core.thermal"):
        h_val = compute_gnielinski_internal_h(reynolds=50_000.0, prandtl=0.01, k_w_mk=0.1, diameter_m=0.2)
    assert h_val > 0.0
    assert any("outside validated range" in rec.message for rec in caplog.records)


def test_de_waard_dugstad_1995_matches_hand_calc() -> None:
    """Verify Paper 128 (1995) reaction + mass-transfer formula at 25 C, fCO2=1.0 bar, U=2.0 m/s, D=0.2027 m."""
    # log10(V_r) = 4.93 - 1119/298.15 + 0.58*log10(1.0) = 1.176864 -> V_r = 15.0267 mm/yr
    # V_m = 2.45 * (2.0^0.8 / 0.2027^0.2) * 1.0 = 5.8672 mm/yr
    # 1 / V = 1/V_r + 1/V_m -> V = 4.2196 mm/yr
    v_corr, v_r, v_m = de_waard_dugstad_1995_mm_yr(298.15, 1.0, 2.0, 0.2027)
    assert v_r == pytest.approx(15.0267, rel=1e-3)
    assert v_m == pytest.approx(5.8672, rel=1e-3)
    assert v_corr == pytest.approx(4.2196, rel=1e-3)
