"""Numerical regression guard: refactors must not move solver results.

If this test fails after a refactor, the refactor changed physics. Revert it.
Only regenerate the baseline (scripts/make_golden.py --write) for an INTENTIONAL,
documented physics change.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.make_golden import GOLDEN, collect

REL_TOL = 1e-4  # cross-platform safe (baseline made on Linux); real physics changes move results far more than this


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden baseline not generated")
def test_solver_results_match_golden_baseline() -> None:
    expected = json.loads(Path(GOLDEN).read_text(encoding="utf-8"))
    actual = collect()
    assert set(actual) == set(expected), "project set changed; regenerate baseline intentionally"
    for name, exp in expected.items():
        for key, exp_val in exp.items():
            act_val = actual[name][key]
            assert act_val == pytest.approx(exp_val, rel=REL_TOL, abs=1e-9), (
                f"{name}.{key}: expected {exp_val}, got {act_val}"
            )
