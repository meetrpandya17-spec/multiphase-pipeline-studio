"""Unit tests for unit conversions, composition normalization, validation, and CSV profile parsing."""

import pytest

from core.advisor import advise_models
from core.checks import has_blocking_errors, validate_project
from core.fluids import compute_phase_envelope, get_component_database, normalize_components, run_tp_flash
from core.pipeline import parse_elevation_profile_csv
from tests.fixtures import make_test_projects
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)
from core.units import (
    flow_from_kg_s,
    flow_to_kg_s,
    length_from_si,
    length_to_si,
    pressure_from_si,
    pressure_to_si,
    temperature_from_si,
    temperature_to_si,
)


def test_pressure_conversions_roundtrip() -> None:
    for unit in ("bar", "MPa", "kPa", "psi", "Pa"):
        pa = pressure_to_si(10.0, unit)
        assert pressure_from_si(pa, unit) == pytest.approx(10.0, rel=1e-9)
    assert pressure_to_si(1.0, "bar") == pytest.approx(100_000.0)
    assert pressure_to_si(1.0, "MPa") == pytest.approx(1_000_000.0)


def test_temperature_conversions_roundtrip() -> None:
    for unit in ("C", "K", "F"):
        k = temperature_to_si(25.0, unit)
        assert temperature_from_si(k, unit) == pytest.approx(25.0, rel=1e-9)
    assert temperature_to_si(0.0, "C") == pytest.approx(273.15)
    assert temperature_to_si(32.0, "F") == pytest.approx(273.15)


def test_length_and_flow_conversions() -> None:
    assert length_to_si(150.0, "mm") == pytest.approx(0.15)
    assert length_from_si(0.15, "mm") == pytest.approx(150.0)
    assert flow_to_kg_s(3600.0, "kg/h") == pytest.approx(1.0)
    assert flow_from_kg_s(1.0, "kg/h") == pytest.approx(3600.0)

    # Molar & standard volume flow roundtrip with methane molar mass
    m_ch4 = 0.016043  # kg/mol
    kg_s = flow_to_kg_s(100.0, "kmol/h", m_ch4)
    assert flow_from_kg_s(kg_s, "kmol/h", m_ch4) == pytest.approx(100.0, rel=1e-9)
    kg_s_sm3 = flow_to_kg_s(1000.0, "Sm3/h", m_ch4)
    assert flow_from_kg_s(kg_s_sm3, "Sm3/h", m_ch4) == pytest.approx(1000.0, rel=1e-9)


def test_composition_normalization() -> None:
    comps = [
        ComponentSpec(name="methane", amount=3.0),
        ComponentSpec(name="ethane", amount=1.0),
    ]
    norm = normalize_components(comps, target_total=100.0)
    assert sum(c.amount for c in norm) == pytest.approx(100.0, rel=1e-6)
    assert norm[0].amount == pytest.approx(75.0)
    assert norm[1].amount == pytest.approx(25.0)


def test_component_database_lookup() -> None:
    db = get_component_database()
    assert len(db) > 100
    for required in ("water", "nitrogen", "oxygen", "hydrogen", "CO2", "methane"):
        assert required in db


def test_live_tp_flash_summary() -> None:
    cfg = FluidConfig(
        eos="CPA",
        basis="mol%",
        components=[
            ComponentSpec(name="methane", amount=80.0),
            ComponentSpec(name="water", amount=20.0),
        ],
    )
    _, summary = run_tp_flash(cfg, temperature_k=300.0, pressure_pa=3_000_000.0)
    assert summary.success
    assert summary.n_phases == 2
    assert summary.mixture_density_kg_m3 > 0.0
    assert summary.mixture_viscosity_pa_s > 0.0
    assert summary.molar_mass_kg_mol > 0.0


def test_elevation_profile_csv_parser() -> None:
    csv_text = "distance_m,elevation_m\n0,0\n100,0\n200,10\n300,5\n"
    secs = parse_elevation_profile_csv(csv_text, default_diameter_m=0.2)
    assert len(secs) == 3
    assert secs[0].section_type == "Horizontal"
    assert secs[0].length_m == pytest.approx(100.0)
    assert secs[1].section_type == "Inclined"
    assert secs[1].elevation_m == pytest.approx(10.0)
    assert secs[2].elevation_m == pytest.approx(-5.0)


def test_validation_catches_invalid_and_warns_steep() -> None:
    bad = ProjectConfig(
        project_name="Bad",
        fluid=FluidConfig(eos="SRK", basis="mol%", components=[]),
        conditions=OperatingConditions(inlet_pressure_pa=-10.0, flow_value=0.0),
        sections=[PipeSectionConfig(name="Riser", section_type="Vertical up", length_m=50.0, elevation_m=50.0, angle_deg=90.0)],
    )
    issues = validate_project(bad)
    assert has_blocking_errors(issues)
    assert any(i.level == "warning" and i.category == "Correlation" for i in issues)


def test_custom_mass_fraction_flash_and_envelope() -> None:
    cfg = FluidConfig(
        eos="CPA",
        basis="mass%",
        components=[
            ComponentSpec(name="methane", amount=60.0),
            ComponentSpec(name="CO2", amount=30.0),
            ComponentSpec(name="water", amount=10.0),
        ],
    )
    _, summary = run_tp_flash(cfg, temperature_k=305.0, pressure_pa=4_500_000.0)
    assert summary.success, summary.error_message
    assert summary.mixture_density_kg_m3 > 0.0

    env = compute_phase_envelope(cfg, temperature_k=305.0, pressure_pa=4_500_000.0)
    assert env.available, env.error_message
    assert len(env.segments) >= 1

    adv = advise_models(
        components=cfg.components,
        temperature_k=305.0,
        pressure_pa=4_500_000.0,
        sections=[],
        fluid_basis="mass%",
        current_eos="PR",
    )
    assert adv.recommendations and adv.recommendations[0].eos == "CPA"


def test_phase_envelope_succeeds_across_all_test_cases_and_single_component() -> None:
    for name, case_cfg in make_test_projects().items():
        env = compute_phase_envelope(
            case_cfg.fluid,
            case_cfg.conditions.inlet_temperature_k,
            case_cfg.conditions.inlet_pressure_pa,
        )
        assert env.available, f"Case {name!r} phase envelope failed: {env.error_message}"
        assert len(env.segments) >= 1
        for seg in env.segments:
            ts = seg["temperatures_k"]
            ps = seg["pressures_pa"]
            assert len(ts) >= 2 and len(ps) == len(ts)

    pure_co2 = FluidConfig(
        eos="PR",
        basis="mol%",
        components=[ComponentSpec(name="CO2", amount=100.0)],
    )
    env_pure = compute_phase_envelope(pure_co2, temperature_k=300.0, pressure_pa=4_000_000.0)
    assert env_pure.available, env_pure.error_message
    assert len(env_pure.segments) >= 1

    pcsaft_mix = FluidConfig(
        eos="PC-SAFT",
        basis="mol%",
        components=[
            ComponentSpec(name="methane", amount=85.0),
            ComponentSpec(name="ethane", amount=10.0),
            ComponentSpec(name="propane", amount=5.0),
        ],
    )
    env_pcsaft = compute_phase_envelope(pcsaft_mix, temperature_k=260.0, pressure_pa=3_000_000.0)
    assert env_pcsaft.available, env_pcsaft.error_message
    assert len(env_pcsaft.segments) >= 1



def test_unit_constants_and_temp_delta_helpers() -> None:
    """Verify canonical physical constants and temperature-difference helpers in core.units."""
    from core.units import (
        G_ACCEL,
        M_PER_FT,
        M_PER_IN,
        PA_PER_BAR,
        STD_PRES_BARA,
        STD_PRES_PA,
        STD_TEMP_K,
        ZERO_C_K,
        temp_delta_from_si,
        temp_delta_to_si,
    )

    assert G_ACCEL == pytest.approx(9.80665, rel=1e-12)
    assert PA_PER_BAR == pytest.approx(100_000.0, rel=1e-12)
    assert ZERO_C_K == pytest.approx(273.15, rel=1e-12)
    assert M_PER_FT == pytest.approx(0.3048, rel=1e-12)
    assert M_PER_IN == pytest.approx(0.0254, rel=1e-12)
    assert STD_TEMP_K == pytest.approx(288.15, rel=1e-12)
    assert STD_PRES_BARA == pytest.approx(STD_PRES_PA / PA_PER_BAR, rel=1e-12)
    assert temp_delta_from_si(10.0, "F") == pytest.approx(18.0, rel=1e-12)
    assert temp_delta_from_si(10.0, "C") == pytest.approx(10.0, rel=1e-12)
    assert temp_delta_to_si(18.0, "F") == pytest.approx(10.0, rel=1e-12)
    assert temp_delta_to_si(temp_delta_from_si(5.5, "F"), "F") == pytest.approx(5.5, rel=1e-12)
