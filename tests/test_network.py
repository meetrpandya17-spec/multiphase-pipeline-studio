"""Unit tests for Phase 5.4 branch/merge pipeline network solver (core/network.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.network import (
    NetworkBranchSpec,
    solve_gathering_merge_network,
    solve_parallel_split_merge_network,
    solve_single_branch_network,
)
from core.pipeline import run_pipeline_simulation
from core.results import load_project_json

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "projects" / "sample_wet_gas_flowline.json"


def test_single_branch_network_matches_forward_solver() -> None:
    """Single-branch network reproduces run_pipeline_simulation identically."""
    proj = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    fwd = run_pipeline_simulation(proj)
    net = solve_single_branch_network(proj)
    assert net.success
    res = net.branches["Main"]
    assert res.total_dp_pa == pytest.approx(fwd.total_dp_pa, rel=1e-12)
    assert res.outlet_pressure_pa == pytest.approx(fwd.outlet_pressure_pa, rel=1e-12)
    assert res.max_holdup == pytest.approx(fwd.max_holdup, rel=1e-12)
    assert net.total_inlet_mass_kg_s == pytest.approx(net.total_outlet_mass_kg_s, rel=1e-12)


def test_parallel_split_merge_conserves_mass_at_every_node() -> None:
    """60/40 parallel split-merge conserves mass exactly at both split and merge nodes."""
    base = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    b1 = base.model_copy(deep=True)
    b2 = base.model_copy(deep=True)
    b2.sections[0].diameter_m = base.sections[0].diameter_m * 0.9
    net = solve_parallel_split_merge_network(
        base,
        branches=[NetworkBranchSpec(name="Loop A", project=b1), NetworkBranchSpec(name="Loop B", project=b2)],
        split_fractions=[0.6, 0.4],
    )
    assert net.success, net.error_message
    assert len(net.node_balances) == 2
    for nb in net.node_balances:
        assert abs(nb.mass_balance_error_kg_s) <= 1e-6
    assert net.total_inlet_mass_kg_s == pytest.approx(net.total_outlet_mass_kg_s, abs=1e-6)


def test_gathering_merge_conserves_mass_into_trunk() -> None:
    """Two incoming tieback branches merging into a trunk line conserve mass exactly."""
    base = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    b1 = base.model_copy(deep=True)
    b1.conditions.flow_value = 6.0
    b2 = base.model_copy(deep=True)
    b2.conditions.flow_value = 4.0
    trunk = base.model_copy(deep=True)
    net = solve_gathering_merge_network(
        inlet_branches=[NetworkBranchSpec(name="Well A", project=b1), NetworkBranchSpec(name="Well B", project=b2)],
        trunk_project=trunk,
    )
    assert net.success, net.error_message
    assert net.trunk is not None
    assert len(net.node_balances) == 1
    assert abs(net.node_balances[0].mass_balance_error_kg_s) <= 1e-6
    assert net.total_inlet_mass_kg_s == pytest.approx(10.0, rel=1e-3)
    assert net.total_outlet_mass_kg_s == pytest.approx(net.total_inlet_mass_kg_s, abs=1e-6)


def test_parallel_split_rejects_bad_fractions() -> None:
    """Split fractions not summing to 1.0 return a clear error."""
    base = load_project_json(SAMPLE_PATH.read_text(encoding="utf-8"))
    res = solve_parallel_split_merge_network(
        base,
        branches=[NetworkBranchSpec(name="A", project=base), NetworkBranchSpec(name="B", project=base)],
        split_fractions=[0.5, 0.3],
    )
    assert not res.success
    assert "sum to 1.0" in (res.error_message or "").lower()
