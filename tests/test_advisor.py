"""Unit tests for Model Advisor (12+ canonical compositions, GERG checks, pipe advice, EoS agreement)."""

import pytest

from core.advisor import advise_models, check_eos_agreement, classify_component
from core.results import ComponentSpec, PipeSectionConfig


@pytest.mark.parametrize(
    "label,comps,T_K,P_pa,expected_first_eos",
    [
        (
            "1_wet_natural_gas",
            [ComponentSpec(name="methane", amount=85), ComponentSpec(name="ethane", amount=8), ComponentSpec(name="water", amount=7)],
            310.0, 5_000_000.0, "CPA",
        ),
        (
            "2_meg_gas_hydrate_inhibition",
            [ComponentSpec(name="methane", amount=80), ComponentSpec(name="MEG", amount=10), ComponentSpec(name="water", amount=10)],
            280.0, 6_000_000.0, "CPA",
        ),
        (
            "3_methanol_hydrocarbon",
            [ComponentSpec(name="methane", amount=70), ComponentSpec(name="propane", amount=15), ComponentSpec(name="methanol", amount=15)],
            290.0, 4_000_000.0, "CPA",
        ),
        (
            "4_dry_sweet_natural_gas",
            [ComponentSpec(name="methane", amount=88), ComponentSpec(name="ethane", amount=7), ComponentSpec(name="propane", amount=3), ComponentSpec(name="nitrogen", amount=2)],
            300.0, 5_000_000.0, "GERG-2008",
        ),
        (
            "5_sweet_gas_with_co2",
            [ComponentSpec(name="methane", amount=85), ComponentSpec(name="ethane", amount=5), ComponentSpec(name="CO2", amount=8), ComponentSpec(name="nitrogen", amount=2)],
            310.0, 7_000_000.0, "GERG-2008",
        ),
        (
            "6_dry_co2_rich_ccs",
            [ComponentSpec(name="CO2", amount=96), ComponentSpec(name="nitrogen", amount=4)],
            313.15, 9_000_000.0, "PR",
        ),
        (
            "7_wet_co2_rich_ccs",
            [ComponentSpec(name="CO2", amount=92), ComponentSpec(name="water", amount=8)],
            313.15, 6_000_000.0, "CPA",
        ),
        (
            "8_hydrogen_methane_blend",
            [ComponentSpec(name="hydrogen", amount=25), ComponentSpec(name="methane", amount=75)],
            300.0, 5_000_000.0, "GERG-2008",
        ),
        (
            "9_hydrogen_water_electrolyzer",
            [ComponentSpec(name="hydrogen", amount=90), ComponentSpec(name="water", amount=10)],
            303.15, 3_000_000.0, "CPA",
        ),
        (
            "10_heavy_condensate_c7plus",
            [ComponentSpec(name="methane", amount=45), ComponentSpec(name="propane", amount=15), ComponentSpec(name="n-heptane", amount=20), ComponentSpec(name="n-octane", amount=20)],
            320.0, 4_000_000.0, "PR",
        ),
        (
            "11_refrigerant_r134a",
            [ComponentSpec(name="R134a", amount=100)],
            300.0, 1_000_000.0, "PR",
        ),
        (
            "12_nonideal_chemical_mix",
            [ComponentSpec(name="ethanol", amount=50), ComponentSpec(name="water", amount=50)],
            310.0, 500_000.0, "PC-SAFT",
        ),
        (
            "13_air_water",
            [ComponentSpec(name="nitrogen", amount=71), ComponentSpec(name="oxygen", amount=19), ComponentSpec(name="water", amount=10)],
            298.15, 1_000_000.0, "CPA",
        ),
    ],
)
def test_advisor_canonical_compositions(label, comps, T_K, P_pa, expected_first_eos) -> None:
    sections = [PipeSectionConfig(name="Main", section_type="Horizontal", length_m=500.0, diameter_m=0.15)]
    report = advise_models(comps, T_K, P_pa, sections, check_critical=True)
    assert len(report.recommendations) >= 1
    assert report.recommendations[0].eos == expected_first_eos, (
        f"{label}: expected {expected_first_eos}, got {report.recommendations[0].eos} (rule={report.rule_matched})"
    )


def test_advisor_gerg_drops_unsupported_component() -> None:
    # A light gas mix with R134a trace must drop GERG-2008 and explain why
    comps = [
        ComponentSpec(name="methane", amount=90),
        ComponentSpec(name="ethane", amount=8),
        ComponentSpec(name="R134a", amount=2),
    ]
    report = advise_models(comps, 300.0, 4_000_000.0, [])
    rec_eos = [r.eos for r in report.recommendations]
    assert "GERG-2008" not in rec_eos
    # Either general_hc or dropped reason if dry_sweet_gas was matched; verify classification catches refrigerant
    assert classify_component("R134a") == "refrigerant"


def test_advisor_near_critical_refrigerant_low_confidence() -> None:
    # R134a Tc ~ 374.2 K, Pc ~ 40.59 bar
    comps = [ComponentSpec(name="R134a", amount=100)]
    report = advise_models(comps, 370.0, 3_900_000.0, [], check_critical=True)
    assert report.recommendations[0].confidence == "Low"
    assert any("critical" in w.lower() for w in report.warnings)


def test_advisor_pipe_steep_warning_and_eos_agreement() -> None:
    comps = [
        ComponentSpec(name="methane", amount=75),
        ComponentSpec(name="n-pentane", amount=15),
        ComponentSpec(name="water", amount=10),
    ]
    sections = [
        PipeSectionConfig(name="Riser", section_type="Vertical up", length_m=50.0, diameter_m=0.15, elevation_m=50.0, angle_deg=90.0)
    ]
    report = advise_models(comps, 310.0, 5_000_000.0, sections)
    assert any("15°" in w or "vertical" in w.lower() for w in report.pipe_warnings)

    agr = check_eos_agreement(comps, ["CPA", "PR", "SRK"], 310.0, 5_000_000.0)
    assert len(agr.rows) == 3
    assert all(r.success for r in agr.rows)
    assert agr.density_spread_pct >= 0.0
