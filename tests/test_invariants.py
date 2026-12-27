"""Mass, momentum/pressure-drop, thermal monotonicity, and boundedness invariants across fixtures (T5.5)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from core.pipeline import run_pipeline_simulation
from core.results import ProjectConfig, load_project_json
from tests.fixtures import make_test_projects

ROOT = Path(__file__).resolve().parents[1]


def _all_projects() -> list[tuple[str, ProjectConfig]]:
    items: list[tuple[str, ProjectConfig]] = list(make_test_projects().items())
    sample = load_project_json((ROOT / "projects" / "sample_wet_gas_flowline.json").read_text(encoding="utf-8"))
    items.append(("sample_wet_gas_flowline", sample))
    return items


_CASES = _all_projects()


@pytest.mark.parametrize(("name", "project"), _CASES, ids=[n for n, _ in _CASES])
def test_fixture_mass_momentum_thermal_and_bounds_invariants(name: str, project: ProjectConfig) -> None:
    """Every fixture must satisfy mass balance, dP sum identity, bounded holdup/velocities, and T monotonicity."""
    res = run_pipeline_simulation(project)
    assert res.success, f"{name} failed: {res.error_message}"
    assert res.nodes, f"{name} returned no profile nodes"
    assert res.sections, f"{name} returned no section results"

    # 1. Inlet == outlet mass flow and all-node mass conservation (rho_mix * v_mix * A == m_dot).
    areas = [0.25 * math.pi * (s.diameter_m**2) for s in project.sections]
    m_in = res.nodes[0].rho_mix_kg_m3 * res.nodes[0].v_mix_m_s * areas[res.nodes[0].section_index]
    m_out = res.nodes[-1].rho_mix_kg_m3 * res.nodes[-1].v_mix_m_s * areas[res.nodes[-1].section_index]
    assert m_out == pytest.approx(m_in, rel=1e-6)
    for node in res.nodes:
        m_node = node.rho_mix_kg_m3 * node.v_mix_m_s * areas[node.section_index]
        assert m_node == pytest.approx(res.mass_flow_kg_s, rel=1e-5)

    # 2. Exact dP decomposition identity per section & across the pipeline
    for sec in res.sections:
        if sec.section_type not in ("Elbow 90 deg", "Generic fitting (K only)"):
            assert sec.dp_fitting_pa == 0.0
            rhs = sec.dp_friction_pa + sec.dp_gravity_pa + sec.dp_accel_pa
        else:
            rhs = sec.dp_friction_pa + sec.dp_gravity_pa + sec.dp_accel_pa + sec.dp_fitting_pa
        tol = 1e-6 * max(1.0, abs(sec.dp_total_pa))
        assert abs(sec.dp_total_pa - rhs) < tol, (
            f"{name} section {sec.name!r}: total={sec.dp_total_pa:.6f} vs sum={rhs:.6f}"
        )

    tot_decomp = sum(
        s.dp_friction_pa + s.dp_gravity_pa + s.dp_accel_pa + s.dp_fitting_pa for s in res.sections
    )
    assert abs(res.total_dp_pa - tot_decomp) < 1e-6 * max(1.0, abs(res.total_dp_pa))

    # 3. Monotonic temperature drop for SPECIFIED_U when T_amb < T_in
    cond = project.conditions
    if cond.thermal_mode == "SPECIFIED_U" and cond.ambient_temperature_k < cond.inlet_temperature_k:
        for i in range(len(res.nodes) - 1):
            assert res.nodes[i + 1].temperature_k <= res.nodes[i].temperature_k + 1e-9, (
                f"{name} SPECIFIED_U T increased at x={res.nodes[i + 1].distance_m}: "
                f"{res.nodes[i].temperature_k:.6f} -> {res.nodes[i + 1].temperature_k:.6f}"
            )

    # 4. Physical bounds on holdup and velocities
    for node in res.nodes:
        assert 0.0 <= node.liquid_holdup <= 1.0
        assert node.v_mix_m_s >= 0.0
        assert node.v_sg_m_s >= 0.0
        assert node.v_sl_m_s >= 0.0
