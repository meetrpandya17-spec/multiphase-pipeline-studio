"""Operating cases matrix solver and worst-case flow-assurance envelope extractor."""

from __future__ import annotations

from typing import Callable

import jpype
from pydantic import BaseModel, Field

from core.concurrency import run_parallel_jvm_tasks
from core.logging_config import get_logger
from core.pipeline import run_pipeline_simulation
from core.results import OperatingCaseSpec, ProjectConfig, SimulationResult

logger = get_logger(__name__)


class OperatingCaseRow(BaseModel):
    """Solved hydraulic and worst-case hydrate/thermal summary for one operating case."""

    name: str
    flow_value: float
    flow_unit: str
    inlet_pressure_pa: float
    inlet_temperature_k: float
    success: bool
    dp_pa: float = 0.0
    outlet_pressure_pa: float = 0.0
    outlet_temperature_k: float = 0.0
    min_node_temp_k: float = 0.0
    pressure_at_min_temp_pa: float = 0.0
    max_holdup: float = 0.0
    max_v_mix_m_s: float = 0.0
    max_erosional_ratio: float | None = None
    water_mass_flow_kg_s: float = 0.0
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)
    result: SimulationResult | None = None


class OperatingCasesEnvelope(BaseModel):
    """Combined operating-case comparison and worst-case hydrate/inhibitor boundary."""

    rows: list[OperatingCaseRow] = Field(default_factory=list)
    worst_min_temp_k: float | None = None
    worst_min_temp_case: str | None = None
    pressure_at_worst_temp_pa: float | None = None
    max_water_mass_flow_kg_s: float = 0.0
    max_water_case: str | None = None
    warnings: list[str] = Field(default_factory=list)
    cancelled: bool = False


def _estimate_water_mass_rate_with_warning(
    project: ProjectConfig,
    res: SimulationResult,
) -> tuple[float, str | None]:
    """Estimate produced + condensed water mass flow (kg/s) at worst node, returning (rate, warning_or_none)."""
    if not res.success or not res.nodes:
        return 0.0, None
    node = min(res.nodes, key=lambda n: n.temperature_k)
    aq_mol = max(0.0, node.phase_frac_aq)
    if aq_mol <= 1e-12:
        return 0.0, None
    fail_reason: str | None = None
    try:
        from core.fluids import run_tp_flash

        nf, fl = run_tp_flash(project.fluid, node.temperature_k, node.pressure_pa)
        if nf is not None and fl.success:
            for ph in fl.phases:
                if "aq" in ph.phase_name.lower() and ph.mass_fraction is not None:
                    return float(ph.mass_fraction) * res.mass_flow_kg_s, None
            fail_reason = "no aqueous mass fraction in flash result"
        else:
            fail_reason = fl.error_message or "flash did not converge"
    except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
        fail_reason = str(exc)

    logger.warning(
        "Operating-case water mass-rate flash failed at worst node (%.2f K, %.0f Pa): %s; using 0.5*aq_mol fallback.",
        node.temperature_k,
        node.pressure_pa,
        fail_reason,
    )
    warn_msg = (
        f"Aqueous mass-fraction flash failed ({fail_reason}); "
        "used molar fallback (0.5 * aq_mol * mass_flow) for case water rate."
    )
    return aq_mol * res.mass_flow_kg_s * 0.5, warn_msg


def _estimate_water_mass_rate_kg_s(project: ProjectConfig, res: SimulationResult) -> float:
    """Estimate produced + condensed water mass flow (kg/s) at worst node from NeqSim flash."""
    rate, _ = _estimate_water_mass_rate_with_warning(project, res)
    return rate


def build_project_for_case(project: ProjectConfig, case: OperatingCaseSpec) -> ProjectConfig:
    """Apply an `OperatingCaseSpec` onto a deep copy of `project` cleanly using Fluid water modes."""
    c = project.model_copy(deep=True)
    c.conditions.flow_value = float(case.flow_value)
    c.conditions.flow_unit = case.flow_unit
    c.conditions.inlet_pressure_pa = float(case.inlet_pressure_pa)
    c.conditions.inlet_temperature_k = float(case.inlet_temperature_k)
    w_mode = getattr(case, "water_spec_mode", "inherit") or "inherit"
    w_val = case.water_cut_or_amount

    if w_mode != "inherit":
        if w_mode in ("saturate", "bbl_per_mmscf", "water_cut_pct", "mg_per_sm3", "lb_per_mmscf"):
            # Drop manual water row so `build_neqsim_fluid` computes water from the explicit engineering mode
            c.fluid.components = [comp for comp in c.fluid.components if comp.name.strip().lower() != "water"]
            c.fluid.water_spec_mode = w_mode  # type: ignore[assignment]
            c.fluid.water_spec_value = float(w_val) if w_val is not None else 0.0
        elif w_mode == "components" and w_val is not None:
            c.fluid.water_spec_mode = "components"
            c.fluid.water_spec_value = 0.0
            w_found = False
            for comp in c.fluid.components:
                if comp.name.strip().lower() == "water":
                    comp.amount = float(w_val)
                    w_found = True
                    break
            if not w_found and w_val > 0.0:
                from core.results import ComponentSpec

                c.fluid.components.append(ComponentSpec(name="water", amount=float(w_val)))
    elif w_val is not None:
        if c.fluid.water_spec_mode != "components":
            c.fluid.water_spec_value = float(w_val)
        else:
            # Treat bare override cleanly as water_cut_pct if components didn't have water or basis is mass%/flow,
            # or use fluid water_cut_pct conversion consistently through `build_neqsim_fluid`.
            c.fluid.components = [comp for comp in c.fluid.components if comp.name.strip().lower() != "water"]
            c.fluid.water_spec_mode = "water_cut_pct"
            c.fluid.water_spec_value = min(99.9, max(0.0, float(w_val)))
    return c


def run_operating_cases(
    project: ProjectConfig,
    cases: list[OperatingCaseSpec] | None = None,
    max_workers: int = 4,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> OperatingCasesEnvelope:
    """Solve all operating cases in parallel and extract worst-case hydrate/water envelope."""
    active_cases = list(cases) if cases else list(project.operating_cases)
    if not active_cases:
        active_cases = [
            OperatingCaseSpec(
                name="Design Base",
                flow_value=project.conditions.flow_value,
                flow_unit=project.conditions.flow_unit,
                inlet_pressure_pa=project.conditions.inlet_pressure_pa,
                inlet_temperature_k=project.conditions.inlet_temperature_k,
            )
        ]

    case_projs = [build_project_for_case(project, cs) for cs in active_cases]
    results, cancelled = run_parallel_jvm_tasks(
        case_projs, run_pipeline_simulation, max_workers=max_workers, progress_cb=progress_cb, cancel_check=cancel_check
    )

    rows: list[OperatingCaseRow] = []
    worst_t: float | None = None
    worst_t_case: str | None = None
    worst_p: float | None = None
    max_w_rate = 0.0
    max_w_case: str | None = None
    env_warnings: list[str] = []

    for cs, c_proj, res in zip(active_cases, case_projs, results):
        if res is None or not res.success or not res.nodes:
            rows.append(
                OperatingCaseRow(
                    name=cs.name,
                    flow_value=cs.flow_value,
                    flow_unit=cs.flow_unit,
                    inlet_pressure_pa=cs.inlet_pressure_pa,
                    inlet_temperature_k=cs.inlet_temperature_k,
                    success=False,
                    error_message=res.error_message if res else "Cancelled",
                )
            )
            continue

        cold_node = min(res.nodes, key=lambda n: n.temperature_k)
        vmax = max((n.v_mix_m_s for n in res.nodes), default=0.0)
        w_rate, w_warn = _estimate_water_mass_rate_with_warning(c_proj, res)
        row_warns = [f"{cs.name}: {w_warn}"] if w_warn else []
        for w in row_warns:
            if w not in env_warnings:
                env_warnings.append(w)

        if worst_t is None or cold_node.temperature_k < worst_t:
            worst_t = cold_node.temperature_k
            worst_t_case = cs.name
            worst_p = cold_node.pressure_pa
        if w_rate >= max_w_rate:
            max_w_rate = w_rate
            max_w_case = cs.name

        rows.append(
            OperatingCaseRow(
                name=cs.name,
                flow_value=cs.flow_value,
                flow_unit=cs.flow_unit,
                inlet_pressure_pa=cs.inlet_pressure_pa,
                inlet_temperature_k=cs.inlet_temperature_k,
                success=True,
                dp_pa=res.total_dp_pa,
                outlet_pressure_pa=res.outlet_pressure_pa,
                outlet_temperature_k=res.outlet_temperature_k,
                min_node_temp_k=cold_node.temperature_k,
                pressure_at_min_temp_pa=cold_node.pressure_pa,
                max_holdup=res.max_holdup,
                max_v_mix_m_s=vmax,
                max_erosional_ratio=res.max_erosional_ratio,
                water_mass_flow_kg_s=w_rate,
                warnings=row_warns,
                result=res,
            )
        )

    return OperatingCasesEnvelope(
        rows=rows,
        worst_min_temp_k=worst_t,
        worst_min_temp_case=worst_t_case,
        pressure_at_worst_temp_pa=worst_p,
        max_water_mass_flow_kg_s=max_w_rate,
        max_water_case=max_w_case,
        warnings=env_warnings,
        cancelled=cancelled,
    )
