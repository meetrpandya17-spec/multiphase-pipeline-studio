"""Unit tests for Feature 9: Reproducible HTML & PDF Engineering Reports."""

from __future__ import annotations

from app.charts import build_pipeline_profile_figure, prepare_fig_for_export
from app.style import get_theme_palette
from core.design_check import evaluate_design_check_summary
from core.export import export_excel_bytes, export_html_report, export_pdf_report, get_runtime_metadata
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    DesignBasisConfig,
    FluidConfig,
    OperatingCaseSpec,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)
from core.units import UnitPreferences
from core.verification import VerificationRow


def test_reproducible_html_and_pdf_report_contents() -> None:
    proj = ProjectConfig(
        project_name="North Field Export",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=85.0),
                ComponentSpec(name="propane", amount=5.0),
                ComponentSpec(name="water", amount=10.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=315.0,
            flow_value=7.0,
            flow_unit="kg/s",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Trunkline",
                section_type="Horizontal",
                length_m=1200.0,
                diameter_m=0.20,
                roughness_m=4.5e-5,
                n_increments=8,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success

    meta = get_runtime_metadata("CPA")
    assert meta["neqsim_version"] != "unknown"
    assert meta["eos_class"] == "SystemSrkCPAstatoil"
    assert meta["mixing_rule"] == "10"

    units = UnitPreferences()
    fig = build_pipeline_profile_figure(res, units, get_theme_palette(False))
    snippet = prepare_fig_for_export(fig).to_html(full_html=False, include_plotlyjs=True)

    verif_rows = [
        VerificationRow(
            check_id="B1",
            name="Darcy-Weisbach Single-Phase Gas",
            passed=True,
            our_value="0.412 bar",
            reference_value="0.410 bar",
            pct_diff=0.49,
            tolerance_note="< 2%",
            details="Verified single-phase benchmark",
        )
    ]

    html_bytes = export_html_report(
        proj,
        res,
        units,
        chart_html_snippets=[("Pipeline Profile", snippet)],
        verification_rows=verif_rows,
    )
    html_text = html_bytes.decode("utf-8")
    assert "North Field Export" in html_text
    assert meta["neqsim_version"] in html_text
    assert meta["python_version"] in html_text
    assert "SystemSrkCPAstatoil" in html_text
    assert "rule=<code>10</code>" in html_text
    assert "PipeBeggsAndBrills" in html_text
    assert "Trunkline" in html_text
    assert "Verification Suite" in html_text
    assert "Darcy-Weisbach Single-Phase Gas" in html_text
    assert "Computed Outside NeqSim" in html_text
    assert "Model Assumptions" in html_text
    assert "window.print()" in html_text

    pdf_bytes = export_pdf_report(proj, res, units, verification_rows=verif_rows)
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    assert b"North Field Export" in pdf_bytes
    assert b"SystemSrkCPAstatoil" in pdf_bytes
    assert b"Darcy-Weisbach Single-Phase Gas" in pdf_bytes
    assert b"Design Check Summary" in pdf_bytes
    assert "Design Check Summary" in html_text

    # Verify Excel workbook places "Design Check Summary" as sheet 1
    import io
    import openpyxl

    xl_bytes = export_excel_bytes(proj, res, units)
    wb = openpyxl.load_workbook(io.BytesIO(xl_bytes))
    assert wb.sheetnames[0] == "Design Check Summary"


def test_b1_design_check_summary_criteria_and_no_free_water() -> None:
    """B1: Design Check Summary covers all 15 criteria, worst operating case & 'No free water' state."""
    proj = ProjectConfig(
        project_name="Dehydrated Gas Check",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=97.0),
                ComponentSpec(name="CO2", amount=2.9),
                ComponentSpec(name="H2S", amount=0.1),  # 0.1% * 60 bar = 6 kPa >= 0.3 kPa -> Sour WARN
            ],
            water_spec_mode="mg_per_sm3",
            water_spec_value=25.0,  # dry above water dew point at 25 C @ 60 bar
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=6_000_000.0,
            inlet_temperature_k=298.15,
            flow_value=12.0,
            flow_unit="kg/s",
            ambient_temperature_k=288.15,
            thermal_mode="SPECIFIED_U",
            u_value_w_m2k=5.0,
        ),
        design_basis=DesignBasisConfig(
            design_pressure_pa=7_500_000.0,
            max_allowed_dp_pa=1_000_000.0,
            min_outlet_pressure_pa=4_000_000.0,
            min_arrival_temp_k=278.15,
            slug_catcher_capacity_m3=25.0,
            inhibitor_capacity_kg_h=500.0,
            required_no_touch_hours=4.0,
        ),
        operating_cases=[
            OperatingCaseSpec(name="Peak Flow", flow_value=16.0, flow_unit="kg/s", inlet_pressure_pa=6_000_000.0, inlet_temperature_k=298.15),
        ],
        sections=[PipeSectionConfig(name="Main Line", length_m=1000.0, od_m=0.27305, wall_thickness_m=0.00927, n_increments=10)],
    )
    res = run_pipeline_simulation(proj)
    assert res.success
    units = UnitPreferences()

    dc = evaluate_design_check_summary(proj, res, units, run_all_operating_cases=True)
    # Stricter contract: DC-16 (operating/shut-in P vs Design P/MAOP) and DC-17 (T vs Design T/MDMT) added.
    assert len(dc.rows) == 17
    by_id = {r.criterion_id: r for r in dc.rows}
    assert by_id["DC-01"].governing_case == "Peak Flow"
    assert "no free water" in by_id["DC-07"].value_display.lower()
    assert by_id["DC-07"].status == "PASS"
    assert by_id["DC-15"].status == "WARN"  # sour service flagged
    assert "DC-16" in by_id and "DC-17" in by_id
    assert dc.n_pass + dc.n_warn + dc.n_fail == 17
    assert all(r.target_nav and r.target_page_label for r in dc.rows)


def test_export_excel_handles_unreachable_inhibitor_dosing() -> None:
    """Excel export must not raise TypeError when lean_inhibitor_kg_h is None (unreachable dosing)."""
    from core.hydrates import HydrateAnalysisResult, InhibitorDosingResult

    proj = ProjectConfig(
        project_name="Unreachable Dosing Excel Test",
        fluid=FluidConfig(eos="PR", basis="mol%", components=[ComponentSpec(name="methane", amount=100.0)]),
        conditions=OperatingConditions(inlet_pressure_pa=5_000_000.0, inlet_temperature_k=300.0, flow_value=5.0, flow_unit="kg/s"),
        sections=[PipeSectionConfig(name="Line", length_m=500.0, od_m=0.21908, wall_thickness_m=0.00818, n_increments=5)],
    )
    res = run_pipeline_simulation(proj)
    assert res.success

    hyd = HydrateAnalysisResult(
        available=True,
        hydrates_possible=True,
        worst_t_hyd_k=285.0,
        max_subcooling_k=5.0,
        salinity_depression_k=0.0,
        dosing=InhibitorDosingResult(
            inhibitor_type="MEG",
            target_temp_k=275.0,
            target_pressure_pa=5_000_000.0,
            required_depression_k=10.0,
            neat_inhibitor_kg_h=None,
            lean_inhibitor_kg_h=None,
            unreachable_error="Required inhibitor exceeds aqueous solubility",
        ),
    )
    xl = export_excel_bytes(proj, res, UnitPreferences(), hydrate_res=hyd)
    assert len(xl) > 0
