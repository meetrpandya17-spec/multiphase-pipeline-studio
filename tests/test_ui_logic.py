"""Unit tests for pure UI helper logic extracted into `app/_logic.py`."""

from __future__ import annotations

import pytest

from app._logic import (
    ambient_override_from_display,
    ambient_override_to_display,
    apply_fitting_preset_selection,
    default_operating_cases,
    import_composition_text,
    match_pipe_schedule_label,
    merge_parsed_components,
    parse_inline_fittings_rows,
    parse_operating_cases_rows,
    pick_default_component,
)
from core.results import ComponentSpec, OperatingConditions, PipeSectionConfig
from core.standards import get_pipe_catalog


def test_match_pipe_schedule_label_matches_catalog_and_custom() -> None:
    """Schedule matcher returns exact NPS/schedule label when OD/WT match catalog, else Custom."""
    catalog = get_pipe_catalog("ASME B36.10M")
    sp = catalog[0]
    sec_match = PipeSectionConfig(
        name="S1",
        length_m=100.0,
        diameter_m=sp.id_m,
        od_m=sp.od_m,
        wall_thickness_m=sp.wall_m,
    )
    assert match_pipe_schedule_label(sec_match, catalog) == sp.label

    sec_custom = PipeSectionConfig(
        name="S2",
        length_m=100.0,
        diameter_m=0.175,
        od_m=0.200,
        wall_thickness_m=0.0125,
    )
    assert match_pipe_schedule_label(sec_custom, catalog) == "Custom OD / WT"


def test_apply_fitting_preset_selection_updates_k_minor() -> None:
    """Changing fitting label updates Crane K; selecting the same label returns False."""
    sec = PipeSectionConfig(
        name="Fit",
        section_type="Generic fitting (K only)",
        fitting_label="Custom K",
        k_minor=0.50,
    )
    assert apply_fitting_preset_selection(sec, "Custom K") is False
    assert apply_fitting_preset_selection(sec, "Gate valve, fully open") is True
    assert sec.fitting_label == "Gate valve, fully open"
    assert sec.k_minor == pytest.approx(0.17, rel=1e-9)


def test_parse_inline_fittings_rows_filters_blanks_and_clamps() -> None:
    """Inline fitting row parser ignores blank labels and clamps negative distances/counts."""
    rows = [
        {"Fitting": "90 deg standard elbow (R/D = 1.0)", "Distance (m)": -5.0, "Count": 0, "K Method": "Hooper 2-K"},
        {"Fitting": "  ", "Distance (m)": 10.0, "Count": 2, "K Method": "Crane"},
        {"Fitting": "Tee, branch flow", "Distance (m)": 42.5, "Count": 2, "K Method": "InvalidMethod"},
    ]
    parsed = parse_inline_fittings_rows(rows)
    assert len(parsed) == 2
    assert parsed[0].distance_m == pytest.approx(0.0, abs=1e-12)
    assert parsed[0].count == 1
    assert parsed[0].k_method == "Hooper 2-K"
    assert parsed[1].k_method == "Crane"
    assert parsed[1].distance_m == pytest.approx(42.5, rel=1e-9)


@pytest.mark.parametrize(
    ("temp_unit", "ambient_k", "expected_disp"),
    [
        ("C", 283.15, 10.0),
        ("K", 283.15, 283.15),
        ("F", 283.15, 50.0),
    ],
)
def test_ambient_override_round_trip(temp_unit: str, ambient_k: float, expected_disp: float) -> None:
    """Ambient temperature override round-trips across C, K, and F and yields None when disabled."""
    disp = ambient_override_to_display(None, ambient_k, temp_unit)
    assert disp == pytest.approx(expected_disp, abs=0.05)
    back_k = ambient_override_from_display(disp, temp_unit, enabled=True)
    assert back_k is not None
    assert back_k == pytest.approx(ambient_k, abs=0.1)
    assert ambient_override_from_display(disp, temp_unit, enabled=False) is None


def test_pick_default_component_prefers_unadded_common_species() -> None:
    """Default picker chooses the next missing common component before falling back."""
    db = ["ethane", "methane", "water", "CO2", "argon"]
    assert pick_default_component(db, set()) == "water"
    assert pick_default_component(db, {"water", "CO2"}) == "methane"
    assert pick_default_component(db, {"water", "CO2", "methane", "ethane"}) == "argon"
    assert pick_default_component([], set()) == ""


def test_import_and_merge_composition_text() -> None:
    """Pasted/CSV composition parsing maps aliases cleanly in both replace and merge modes."""
    db = ["methane", "ethane", "CO2", "water"]
    existing = [ComponentSpec(name="methane", amount=80.0), ComponentSpec(name="CO2", amount=20.0)]

    updated_rep, aliases, unmatched, parsed = import_composition_text(
        "C1\t70.0\nH2O\t10.0\nBOGUS\t5.0",
        db,
        existing,
        replace_mode=True,
    )
    assert len(parsed) == 2
    assert aliases == {"C1": "methane", "H2O": "water"}
    assert "BOGUS" in unmatched
    assert [(c.name, c.amount) for c in updated_rep] == [("methane", 70.0), ("water", 10.0)]

    updated_merge = merge_parsed_components(existing, parsed, replace_mode=False)
    by_name = {c.name: c.amount for c in updated_merge}
    assert by_name == {"methane": 70.0, "CO2": 20.0, "water": 10.0}


def test_default_and_parsed_operating_cases() -> None:
    """Default operating cases scale flow/P/T cleanly and table parser skips malformed rows."""
    cond = OperatingConditions(
        inlet_pressure_pa=6_000_000.0,
        inlet_temperature_k=320.0,
        flow_value=10.0,
        flow_unit="kg/s",
    )
    defaults = default_operating_cases(cond)
    assert len(defaults) == 4
    assert defaults[0].flow_value == pytest.approx(5.0, rel=1e-9)
    assert defaults[2].flow_value == pytest.approx(13.0, rel=1e-9)

    rows = [
        {
            "Case": "Winter Peak",
            "Flow Value": 12.5,
            "Flow Unit": "kg/s",
            "Inlet P (bar)": 60.0,
            "Inlet T (degC)": 25.0,
            "Water Mode": "water_cut_pct",
            "Water Value": 5.0,
        },
        {
            "Case": "Malformed",
            "Flow Value": "not-a-number",
            "Flow Unit": "kg/s",
            "Inlet P (bar)": 60.0,
            "Inlet T (degC)": 25.0,
            "Water Mode": "inherit",
            "Water Value": float("nan"),
        },
    ]
    parsed = parse_operating_cases_rows(rows, pressure_unit="bar", temp_unit="C", default_flow_unit="kg/s")
    assert len(parsed) == 1
    assert parsed[0].name == "Winter Peak"
    assert parsed[0].inlet_pressure_pa == pytest.approx(6_000_000.0, rel=1e-6)
    assert parsed[0].inlet_temperature_k == pytest.approx(298.15, abs=0.05)
    assert parsed[0].water_cut_or_amount == pytest.approx(5.0, rel=1e-9)
