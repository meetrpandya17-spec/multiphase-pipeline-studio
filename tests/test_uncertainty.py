"""Unit tests for Feature 6: Monte Carlo Uncertainty Propagation."""

from __future__ import annotations

from app.charts import (
    build_uncertainty_dp_histogram_figure,
    build_uncertainty_pressure_band_figure,
)
from app.style import get_theme_palette
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)
from core.uncertainty import (
    UncertaintySpec,
    generate_lhs_draws,
    run_monte_carlo_uncertainty,
)
from core.units import UnitPreferences


def _unc_project() -> ProjectConfig:
    return ProjectConfig(
        project_name="MC Test",
        fluid=FluidConfig(
            eos="PR",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=88.0),
                ComponentSpec(name="ethane", amount=7.0),
                ComponentSpec(name="n-pentane", amount=5.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=310.0,
            flow_value=7.0,
            flow_unit="kg/s",
            thermal_mode="SPECIFIED_U",
            u_value_w_m2k=12.0,
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Line",
                section_type="Horizontal",
                length_m=1500.0,
                diameter_m=0.15,
                roughness_m=4.5e-5,
                n_increments=8,
            )
        ],
    )


def test_lhs_stratification() -> None:
    n = 15
    draws = generate_lhs_draws(n, 4, seed=7)
    assert len(draws) == n
    for dim in range(4):
        col = sorted(row[dim] for row in draws)
        for k, val in enumerate(col):
            assert k / n <= val < (k + 1) / n


def test_monte_carlo_p10_p50_p90_and_charts() -> None:
    proj = _unc_project()
    prog_calls: list[tuple[int, int]] = []
    res = run_monte_carlo_uncertainty(
        proj,
        UncertaintySpec(n_samples=8, flow_rel_pct=15.0, roughness_rel_pct=30.0),
        max_workers=4,
        progress_cb=lambda done, tot: prog_calls.append((done, tot)),
    )
    assert res.n_completed == 8
    assert res.n_succeeded == 8
    assert res.cancelled is False
    assert len(prog_calls) >= 2
    assert len(res.distances_m) == len(res.p10_pressure_pa) == len(res.p50_pressure_pa) == len(res.p90_pressure_pa)
    assert all(p10 <= p50 + 1e-6 and p50 <= p90 + 1e-6 for p10, p50, p90 in zip(res.p10_pressure_pa, res.p50_pressure_pa, res.p90_pressure_pa))
    assert res.dp_p10_pa <= res.dp_p50_pa <= res.dp_p90_pa
    assert res.dp_std_pa > 0.0

    pal = get_theme_palette(False)
    units = UnitPreferences()
    fig_band = build_uncertainty_pressure_band_figure(res, units, pal)
    fig_hist = build_uncertainty_dp_histogram_figure(res, units, pal)
    assert len(fig_band.data) == 3
    assert len(fig_hist.data) == 4  # Histogram + P10/P50/P90 legend traces


def test_monte_carlo_cancellation_stops_early() -> None:
    proj = _unc_project()
    calls = {"count": 0}

    def _cancel_after_one() -> bool:
        calls["count"] += 1
        return calls["count"] > 1

    res = run_monte_carlo_uncertainty(
        proj,
        UncertaintySpec(n_samples=16),
        max_workers=4,
        cancel_check=_cancel_after_one,
    )
    assert res.cancelled is True
    assert res.n_completed == 4
    assert res.n_succeeded == 4
