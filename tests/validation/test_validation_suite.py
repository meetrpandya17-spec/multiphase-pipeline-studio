"""Validation benchmark suite (B1-B7), discovered automatically by `python start.py --test`."""

from core.export import export_html_report
from core.pipeline import run_pipeline_simulation
from core.units import UnitPreferences
from tests.fixtures import make_test_projects
from core.verification import (
    benchmark_b1_liquid_darcy,
    benchmark_b2_gas_compressible,
    benchmark_b3_hydrostatic,
    benchmark_b4_mass_and_adiabatic_energy,
    run_all_preset_invariants,
    run_independent_sanity_check,
    run_mesh_convergence,
    run_verification_suite,
)


def test_b1_single_phase_liquid_darcy_weisbach() -> None:
    row = benchmark_b1_liquid_darcy()
    print(f"\n[B1] ours={row.our_value}, ref={row.reference_value}, diff={row.pct_diff}% | {row.details}")
    assert row.passed, f"B1 failed: {row}"


def test_b2_single_phase_gas_isothermal_compressible() -> None:
    row = benchmark_b2_gas_compressible()
    print(f"\n[B2] ours={row.our_value}, ref={row.reference_value}, diff={row.pct_diff}% | {row.details}")
    assert row.passed, f"B2 failed: {row}"


def test_b3_hydrostatic_vertical_water() -> None:
    row = benchmark_b3_hydrostatic()
    print(f"\n[B3] ours={row.our_value}, ref={row.reference_value}, diff={row.pct_diff}% | {row.details}")
    assert row.passed, f"B3 failed: {row}"


def test_b4_mass_balance_and_adiabatic_energy() -> None:
    row = benchmark_b4_mass_and_adiabatic_energy()
    print(f"\n[B4] ours={row.our_value}, ref={row.reference_value}, diff={row.pct_diff}% | {row.details}")
    assert row.passed, f"B4 failed: {row}"


def test_b5_mesh_convergence() -> None:
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"].model_copy(deep=True)
    res = run_mesh_convergence(proj)
    print("\n[B5] Mesh sweep:", [(p.n_increments, round(p.total_dp_pa / 1e5, 4), p.rel_change_pct) for p in res.points])
    assert len(res.points) == 6
    assert [p.n_increments for p in res.points] == [1, 2, 5, 10, 20, 50]
    assert res.converged_below_0_5_pct
    assert res.recommended_n in (2, 5, 10, 20, 50)


def test_b6_independent_sanity_solver() -> None:
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"].model_copy(deep=True)
    comp = run_independent_sanity_check(proj)
    print(
        f"\n[B6] main={comp.main_dp_pa/1e5:.4f} bar, sanity={comp.sanity_dp_pa/1e5:.4f} bar, diff={comp.pct_diff}% | {comp.disclaimer}"
    )
    assert comp.main_dp_pa > 0.0
    assert comp.sanity_dp_pa > 0.0
    assert "not ground truth" in comp.disclaimer.lower()


def test_b7_all_presets_all_models_invariants() -> None:
    row = run_all_preset_invariants()
    print(f"\n[B7] {row.our_value} | {row.details}")
    assert row.passed, f"B7 failed: {row.details}"


def test_b8_verification_suite_and_html_report_inclusion() -> None:
    proj = make_test_projects()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"].model_copy(deep=True)
    res = run_pipeline_simulation(proj)
    assert res.success
    rows, mesh_res, sanity_res = run_verification_suite(proj)
    assert len(rows) == 7
    assert all(r.passed for r in rows), f"Failed rows: {[r for r in rows if not r.passed]}"
    assert mesh_res is not None
    assert sanity_res is not None
    html_bytes = export_html_report(proj, res, UnitPreferences(), verification_rows=rows)
    html_str = html_bytes.decode("utf-8")
    assert "Verification Suite" in html_str
    assert "B1" in html_str and "B7" in html_str

