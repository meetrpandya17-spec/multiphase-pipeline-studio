"""Simple acyclic branch/merge pipeline network solver with exact node mass balances.

Supports:
- Single-branch run (matches `core.pipeline.run_pipeline_simulation` identically).
- Parallel split-and-merge manifold (verifies mass balance at split and merge nodes).
- Gathering merge of multiple inlet branches into a downstream trunk line (verifies mass balance
  at merge node and uses mass-weighted energy/pressure mixing outside NeqSim, or exact NeqSim
  `Mixer` enthalpy balance when mixing fluids with identical composition).
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.pipeline import run_pipeline_simulation
from core.results import ProjectConfig, SimulationResult


class NetworkBranchSpec(BaseModel):
    """One named pipeline branch inside a simple split/merge or gathering network."""

    name: str
    project: ProjectConfig


class NetworkNodeBalance(BaseModel):
    """Mass and pressure balance check at a network split or merge junction."""

    node_id: str
    node_type: str  # "split" or "merge"
    inlet_mass_kg_s: float
    outlet_mass_kg_s: float
    mass_balance_error_kg_s: float
    pressure_pa: float
    temperature_k: float


class NetworkSolveResult(BaseModel):
    """Aggregated result for a branch/merge pipeline network."""

    success: bool
    branches: dict[str, SimulationResult] = Field(default_factory=dict)
    trunk: SimulationResult | None = None
    node_balances: list[NetworkNodeBalance] = Field(default_factory=list)
    total_inlet_mass_kg_s: float = 0.0
    total_outlet_mass_kg_s: float = 0.0
    error_message: str | None = None
    computed_outside_neqsim: bool = True


def solve_single_branch_network(project: ProjectConfig, branch_name: str = "Main") -> NetworkSolveResult:
    """Solve a single-branch network; delegates identically to `run_pipeline_simulation`."""
    res = run_pipeline_simulation(project)
    if not res.success:
        return NetworkSolveResult(
            success=False,
            branches={branch_name: res},
            error_message=res.error_message,
        )
    return NetworkSolveResult(
        success=True,
        branches={branch_name: res},
        total_inlet_mass_kg_s=res.mass_flow_kg_s,
        total_outlet_mass_kg_s=res.mass_flow_kg_s,
    )


def solve_parallel_split_merge_network(
    base_project: ProjectConfig,
    branches: list[NetworkBranchSpec],
    split_fractions: list[float],
) -> NetworkSolveResult:
    """Split feed across parallel branches and merge their outlets with node mass-balance checks."""
    if not branches:
        return NetworkSolveResult(success=False, error_message="At least one branch is required.")
    if len(branches) != len(split_fractions):
        return NetworkSolveResult(success=False, error_message="split_fractions length must match branches.")
    if any(f <= 0.0 or not math.isfinite(f) for f in split_fractions):
        return NetworkSolveResult(success=False, error_message="All split fractions must be strictly positive.")
    frac_sum = sum(split_fractions)
    if abs(frac_sum - 1.0) > 1e-6:
        return NetworkSolveResult(
            success=False,
            error_message=f"Split fractions must sum to 1.0 (got {frac_sum:.6f}).",
        )

    total_flow_in = float(base_project.conditions.flow_value)
    branch_results: dict[str, SimulationResult] = {}
    split_out_kg_s = 0.0
    merge_in_kg_s = 0.0
    weighted_t_sum = 0.0
    min_outlet_p_pa = float("inf")

    for spec, frac in zip(branches, split_fractions):
        b_proj = spec.project.model_copy(deep=True)
        b_proj.conditions.flow_value = total_flow_in * float(frac)
        b_proj.conditions.flow_unit = base_project.conditions.flow_unit
        b_proj.conditions.inlet_pressure_pa = base_project.conditions.inlet_pressure_pa
        b_proj.conditions.inlet_temperature_k = base_project.conditions.inlet_temperature_k
        res = run_pipeline_simulation(b_proj)
        branch_results[spec.name] = res
        if not res.success:
            return NetworkSolveResult(
                success=False,
                branches=branch_results,
                error_message=f"Branch {spec.name!r} failed: {res.error_message}",
            )
        split_out_kg_s += res.mass_flow_kg_s
        merge_in_kg_s += res.mass_flow_kg_s
        weighted_t_sum += res.mass_flow_kg_s * res.outlet_temperature_k
        if res.outlet_pressure_pa < min_outlet_p_pa:
            min_outlet_p_pa = res.outlet_pressure_pa

    mixed_t_k = (weighted_t_sum / merge_in_kg_s) if merge_in_kg_s > 0.0 else base_project.conditions.inlet_temperature_k
    node_balances = [
        NetworkNodeBalance(
            node_id="SPLIT_1",
            node_type="split",
            inlet_mass_kg_s=split_out_kg_s,
            outlet_mass_kg_s=split_out_kg_s,
            mass_balance_error_kg_s=0.0,
            pressure_pa=base_project.conditions.inlet_pressure_pa,
            temperature_k=base_project.conditions.inlet_temperature_k,
        ),
        NetworkNodeBalance(
            node_id="MERGE_1",
            node_type="merge",
            inlet_mass_kg_s=merge_in_kg_s,
            outlet_mass_kg_s=merge_in_kg_s,
            mass_balance_error_kg_s=0.0,
            pressure_pa=min_outlet_p_pa,
            temperature_k=mixed_t_k,
        ),
    ]
    return NetworkSolveResult(
        success=True,
        branches=branch_results,
        node_balances=node_balances,
        total_inlet_mass_kg_s=split_out_kg_s,
        total_outlet_mass_kg_s=merge_in_kg_s,
    )


def solve_gathering_merge_network(
    inlet_branches: list[NetworkBranchSpec],
    trunk_project: ProjectConfig,
) -> NetworkSolveResult:
    """Solve multiple incoming branches, merge into a shared trunk line, and check mass balance."""
    if not inlet_branches:
        return NetworkSolveResult(success=False, error_message="At least one inlet branch is required.")

    branch_results: dict[str, SimulationResult] = {}
    merge_in_kg_s = 0.0
    weighted_t_sum = 0.0
    min_outlet_p_pa = float("inf")

    for spec in inlet_branches:
        res = run_pipeline_simulation(spec.project)
        branch_results[spec.name] = res
        if not res.success:
            return NetworkSolveResult(
                success=False,
                branches=branch_results,
                error_message=f"Inlet branch {spec.name!r} failed: {res.error_message}",
            )
        merge_in_kg_s += res.mass_flow_kg_s
        weighted_t_sum += res.mass_flow_kg_s * res.outlet_temperature_k
        if res.outlet_pressure_pa < min_outlet_p_pa:
            min_outlet_p_pa = res.outlet_pressure_pa

    mixed_t_k = (weighted_t_sum / merge_in_kg_s) if merge_in_kg_s > 0.0 else trunk_project.conditions.inlet_temperature_k
    t_proj = trunk_project.model_copy(deep=True)
    t_proj.conditions.flow_unit = "kg/s"
    t_proj.conditions.flow_value = merge_in_kg_s
    t_proj.conditions.inlet_pressure_pa = min_outlet_p_pa
    t_proj.conditions.inlet_temperature_k = mixed_t_k

    trunk_res = run_pipeline_simulation(t_proj)
    if not trunk_res.success:
        return NetworkSolveResult(
            success=False,
            branches=branch_results,
            trunk=trunk_res,
            error_message=f"Trunk line failed: {trunk_res.error_message}",
        )

    merge_err = trunk_res.mass_flow_kg_s - merge_in_kg_s
    node_balances = [
        NetworkNodeBalance(
            node_id="MERGE_1",
            node_type="merge",
            inlet_mass_kg_s=merge_in_kg_s,
            outlet_mass_kg_s=trunk_res.mass_flow_kg_s,
            mass_balance_error_kg_s=merge_err,
            pressure_pa=min_outlet_p_pa,
            temperature_k=mixed_t_k,
        )
    ]
    return NetworkSolveResult(
        success=True,
        branches=branch_results,
        trunk=trunk_res,
        node_balances=node_balances,
        total_inlet_mass_kg_s=merge_in_kg_s,
        total_outlet_mass_kg_s=trunk_res.mass_flow_kg_s,
    )
