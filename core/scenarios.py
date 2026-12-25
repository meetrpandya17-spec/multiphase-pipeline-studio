"""Scenario Manager: store named runs, diff input parameters, and compute KPI deltas."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel

from core.results import ProjectConfig, SimulationResult
from core.units import UnitPreferences, pressure_from_si, temperature_from_si


class SavedScenario(BaseModel):
    """Snapshot of a solved pipeline run with inputs and outputs."""

    name: str
    timestamp_utc: str
    project: ProjectConfig
    result: SimulationResult


def make_saved_scenario(name: str, project: ProjectConfig, result: SimulationResult) -> SavedScenario:
    """Create a deep-copied snapshot of inputs and solved results."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return SavedScenario(
        name=name.strip() or project.project_name,
        timestamp_utc=ts,
        project=project.model_copy(deep=True),
        result=result.model_copy(deep=True),
    )


def summarize_input_diff(base: ProjectConfig, other: ProjectConfig, units: UnitPreferences) -> str:
    """Summarize exact input parameter differences between baseline and candidate scenario."""
    diffs: list[str] = []
    p_u = units.pressure
    t_u = units.temperature

    if base.fluid.eos != other.fluid.eos:
        diffs.append(f"EoS: {base.fluid.eos} -> {other.fluid.eos}")
    if base.fluid.basis != other.fluid.basis or [
        (c.name.lower(), round(c.amount, 4)) for c in base.fluid.components if c.amount > 0
    ] != [(c.name.lower(), round(c.amount, 4)) for c in other.fluid.components if c.amount > 0]:
        diffs.append("Fluid composition")

    bc, oc = base.conditions, other.conditions
    if bc.pipe_model != oc.pipe_model:
        diffs.append(f"Model: {bc.pipe_model} -> {oc.pipe_model}")
    if bc.thermal_mode != oc.thermal_mode:
        diffs.append(f"Thermal: {bc.thermal_mode} -> {oc.thermal_mode}")
    if abs(bc.inlet_pressure_pa - oc.inlet_pressure_pa) > 10.0:
        diffs.append(
            f"Pin: {pressure_from_si(bc.inlet_pressure_pa, p_u):.2f} -> {pressure_from_si(oc.inlet_pressure_pa, p_u):.2f} {p_u}"
        )
    if abs(bc.inlet_temperature_k - oc.inlet_temperature_k) > 0.05:
        diffs.append(
            f"Tin: {temperature_from_si(bc.inlet_temperature_k, t_u):.1f} -> {temperature_from_si(oc.inlet_temperature_k, t_u):.1f} {t_u}"
        )
    if bc.flow_unit != oc.flow_unit or abs(bc.flow_value - oc.flow_value) > 1e-4:
        diffs.append(f"Flow: {bc.flow_value:g} {bc.flow_unit} -> {oc.flow_value:g} {oc.flow_unit}")
    if len(base.sections) != len(other.sections):
        diffs.append(f"Sections: {len(base.sections)} -> {len(other.sections)}")
    else:
        for bs, os in zip(base.sections, other.sections):
            if abs(bs.diameter_m - os.diameter_m) > 1e-5:
                diffs.append(f"{bs.name} ID: {bs.diameter_m * 1000:.1f} -> {os.diameter_m * 1000:.1f} mm")
            elif abs(bs.length_m - os.length_m) > 0.05:
                diffs.append(f"{bs.name} L: {bs.length_m:.0f} -> {os.length_m:.0f} m")
            elif abs(bs.roughness_m - os.roughness_m) > 1e-7:
                diffs.append(f"{bs.name} ε changed")

    return "; ".join(diffs) if diffs else "Identical inputs"


class ScenarioDeltaRow(BaseModel):
    """Structured comparison between one scenario and the selected baseline."""

    name: str
    is_baseline: bool
    input_changes: str
    eos: str
    pipe_model: str
    total_dp_pa: float
    delta_dp_pa: float
    delta_dp_pct: float
    outlet_p_pa: float
    outlet_t_k: float
    max_holdup: float
    delta_holdup: float
    dominant_regime: str
    max_erosional_ratio: float | None = None
    total_length_m: float


def build_scenario_deltas(
    scenarios: list[SavedScenario],
    baseline_name: str | None = None,
    units: UnitPreferences | None = None,
) -> list[ScenarioDeltaRow]:
    """Compute exact input diffs and output KPI deltas against a baseline scenario."""
    if not scenarios:
        return []
    u = units or UnitPreferences()
    base = next((s for s in scenarios if s.name == baseline_name), scenarios[0])
    base_dp = base.result.total_dp_pa

    rows: list[ScenarioDeltaRow] = []
    for sc in scenarios:
        is_base = sc.name == base.name
        ddp = sc.result.total_dp_pa - base_dp
        ddp_pct = (ddp / base_dp * 100.0) if abs(base_dp) > 1e-9 else 0.0
        rows.append(
            ScenarioDeltaRow(
                name=sc.name,
                is_baseline=is_base,
                input_changes="Baseline" if is_base else summarize_input_diff(base.project, sc.project, u),
                eos=sc.project.fluid.eos,
                pipe_model=sc.project.conditions.pipe_model,
                total_dp_pa=sc.result.total_dp_pa,
                delta_dp_pa=ddp,
                delta_dp_pct=ddp_pct,
                outlet_p_pa=sc.result.outlet_pressure_pa,
                outlet_t_k=sc.result.outlet_temperature_k,
                max_holdup=sc.result.max_holdup,
                delta_holdup=sc.result.max_holdup - base.result.max_holdup,
                dominant_regime=sc.result.dominant_flow_regime,
                max_erosional_ratio=sc.result.max_erosional_ratio,
                total_length_m=sc.result.total_length_m,
            )
        )
    return rows
