"""Unit tests for Feature 8: Measured-Data Overlay, RMSE/MAPE/Bias, and Parity."""

from __future__ import annotations

import pytest

from app.charts import build_measured_overlay_figure, build_measured_parity_figure
from app.style import get_theme_palette
from core.measured import compare_measured_to_simulation, parse_measured_csv
from core.results import NodeProfilePoint, SimulationResult
from core.units import UnitPreferences


def _sim_with_linear_profile() -> SimulationResult:
    nodes = [
        NodeProfilePoint(
            distance_m=0.0,
            elevation_m=0.0,
            section_index=0,
            section_name="Pipe",
            section_type="Horizontal",
            pressure_pa=5_000_000.0,  # 50 bar
            temperature_k=323.15,  # 50 C
            liquid_holdup=0.10,
            flow_regime="SEGREGATED",
            v_mix_m_s=5.0,
            v_sg_m_s=4.5,
            v_sl_m_s=0.5,
            rho_mix_kg_m3=50.0,
            mu_mix_pa_s=1e-5,
        ),
        NodeProfilePoint(
            distance_m=1000.0,
            elevation_m=0.0,
            section_index=0,
            section_name="Pipe",
            section_type="Horizontal",
            pressure_pa=4_000_000.0,  # 40 bar
            temperature_k=303.15,  # 30 C
            liquid_holdup=0.20,
            flow_regime="SEGREGATED",
            v_mix_m_s=5.5,
            v_sg_m_s=4.9,
            v_sl_m_s=0.6,
            rho_mix_kg_m3=45.0,
            mu_mix_pa_s=1e-5,
        ),
    ]
    return SimulationResult(
        success=True,
        pipe_model="PipeBeggsAndBrills",
        eos="PR",
        nodes=nodes,
    )


def test_parse_csv_and_exact_rmse_mape_bias() -> None:
    # At d=0: sim P=50 bar, d=500: sim P=45 bar, d=1000: sim P=40 bar
    # Measured P = [49, 44, 39] -> sim - meas = +1 bar = +100,000 Pa at every point
    csv_txt = (
        "distance_m,P_bar,T_C,holdup\n"
        "0,49.0,50.0,0.10\n"
        "500,44.0,40.0,0.15\n"
        "1000,39.0,30.0,0.20\n"
    )
    ds = parse_measured_csv(csv_txt)
    assert len(ds.points) == 3
    res = _sim_with_linear_profile()
    comp = compare_measured_to_simulation(ds, res)

    pm = comp.metrics["pressure"]
    assert pm.count == 3
    assert abs(pm.rmse - 100_000.0) < 1e-3
    assert abs(pm.bias - 100_000.0) < 1e-3  # sim overpredicts by +1 bar
    expected_mape = (1 / 49 + 1 / 44 + 1 / 39) / 3.0 * 100.0
    assert abs((pm.mape_pct or 0.0) - expected_mape) < 1e-4

    # T and holdup match interpolated values exactly -> 0 RMSE
    assert comp.metrics["temperature"].rmse < 1e-6
    assert comp.metrics["holdup"].rmse < 1e-9

    pal = get_theme_palette(False)
    units = UnitPreferences()
    fig_ov = build_measured_overlay_figure(comp, res, units, pal)
    fig_par = build_measured_parity_figure(comp, units, pal, quantity="pressure")
    assert len(fig_ov.data) == 6  # 3 sim + 3 measured
    assert len(fig_par.data) == 4  # 1:1, +10%, -10%, scatter


def test_parse_csv_without_holdup_and_validation_error() -> None:
    csv_no_hl = "distance,P,T\n0,50,40\n1,42,35\n"
    ds = parse_measured_csv(csv_no_hl, length_unit="km", pressure_unit="bar", temp_unit="C")
    assert ds.points[1].distance_m == 1000.0
    assert ds.points[1].liquid_holdup is None
    comp = compare_measured_to_simulation(ds, _sim_with_linear_profile())
    assert "holdup" not in comp.metrics
    assert "pressure" in comp.metrics

    with pytest.raises(ValueError, match="distance"):
        parse_measured_csv("P,T\n50,30\n")
