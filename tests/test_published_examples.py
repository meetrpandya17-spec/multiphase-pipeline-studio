"""Published literature worked-example validation checks (T5.4).

Only verifiable primary numbers are asserted; unverified external textbook tables skip explicitly
rather than fabricating reference constants.
"""

from __future__ import annotations

import math

import pytest

from core.pipeline import compute_api_rp_14e_erosional_velocity
from core.units import M_PER_FT


def test_api_rp_14e_erosional_velocity_worked_check() -> None:
    """API RP 14E Sec. 2.5 (v_e = C / sqrt(rho_m [lbm/ft3])): C=100, rho=3.024 lbm/ft3 -> 57.50 ft/s (17.53 m/s)."""
    # Hand calculation:
    # rho_m = 3.024 lbm/ft3 * 16.01846337 kg/m3 per (lbm/ft3) = 48.439833 kg/m3
    # v_e = (100 / sqrt(3.024)) * 0.3048 m/ft = 57.50304 ft/s * 0.3048 = 17.52693 m/s
    rho_lb_ft3 = 3.024
    rho_kg_m3 = rho_lb_ft3 * 16.01846337
    expected_m_s = (100.0 / math.sqrt(rho_lb_ft3)) * M_PER_FT
    got_m_s = compute_api_rp_14e_erosional_velocity(c_factor=100.0, rho_kg_m3=rho_kg_m3)
    assert got_m_s is not None
    # 1.22 is the 2-decimal SI factor in API RP 14E metric vs exact 0.3048*sqrt(16.018463)=1.219926 (0.006% diff)
    assert got_m_s == pytest.approx(expected_m_s, rel=1e-4)


def test_beggs_brill_1973_published_worked_example() -> None:
    """Pending verified primary input/output numbers from Beggs & Brill (JPT 1973) or SPE Monograph 17."""
    pytest.skip(
        "reference value unverified: primary printed table from Beggs & Brill (1973) / "
        "Brill & Mukherjee (SPE Monograph 17) is not accessible in this environment; "
        "need verified printed inputs and HL / dP/dL outputs from the human."
    )


def test_gray_1974_published_worked_example() -> None:
    """Pending verified primary input/output numbers from Gray (1974, API 14B manual) or SPE Monograph 17."""
    pytest.skip(
        "reference value unverified: primary printed table from Gray (1974, API 14B) / "
        "Brill & Mukherjee (SPE Monograph 17) is not accessible in this environment; "
        "need verified printed wet-gas well inputs and dP/dh outputs from the human."
    )
