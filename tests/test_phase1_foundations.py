"""Phase 1 foundation tests: empty project, schema migration, OD/WT/ID, paste/CSV, C7+ characterization, water sat, data catalogs."""

from __future__ import annotations

from pathlib import Path
import pytest

from core.checks import has_blocking_errors, validate_project
from core.fluids import (
    build_neqsim_fluid,
    compute_water_saturation_spec,
    get_characterized_pseudocomponents,
    parse_composition_text,
    run_tp_flash,
    run_tp_flash_cached,
)
from core.results import (
    CharacterizationConfig,
    ComponentSpec,
    FluidConfig,
    PipeSectionConfig,
    PlusFractionSpec,
    TbpCutSpec,
    load_project_json,
    new_empty_project,
)
from core.standards import (
    get_b318_location_factors,
    get_fittings_catalog,
    get_fittings_meta,
    get_material_grades,
    get_materials_meta,
    get_pipe_catalog,
    get_pipe_schedules_meta,
    get_roughness_presets,
)


def test_empty_project_has_no_components_and_blocks_run() -> None:
    proj = new_empty_project()
    assert proj.schema_version == 2
    assert proj.fluid.components == []
    assert len(proj.sections) == 1
    assert proj.sections[0].od_m == pytest.approx(0.2191, rel=1e-6)
    assert proj.sections[0].diameter_m == pytest.approx(0.2191 - 2.0 * 0.00818, rel=1e-6)
    issues = validate_project(proj)
    assert has_blocking_errors(issues)


def test_presets_module_removed() -> None:
    assert not (Path(__file__).resolve().parent.parent / "core" / "presets.py").exists()


def test_legacy_v1_project_migration_sample_file() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "projects" / "sample_wet_gas_flowline.json"
    proj = load_project_json(sample_path.read_text(encoding="utf-8"))
    assert proj.schema_version == 2
    assert proj.project_name == "Sample Wet Gas Flowline"
    assert proj.sections[0].od_m == pytest.approx(0.2 + 2.0 * 0.01, rel=1e-6)
    assert proj.sections[0].diameter_m == pytest.approx(0.2, rel=1e-6)


def test_od_wt_derives_id_and_rejects_invalid_wall() -> None:
    sec = PipeSectionConfig(od_m=0.2191, wall_thickness_m=0.00818)
    assert sec.diameter_m == pytest.approx(0.20274, abs=1e-6)
    with pytest.raises(ValueError, match="exceed 2 \\* wall thickness"):
        PipeSectionConfig(od_m=0.050, wall_thickness_m=0.030)


def test_data_catalogs_and_source_metadata() -> None:
    src_p, ed_p = get_pipe_schedules_meta()
    assert "ASME B36.10M" in src_p and "edition" in ed_p.lower()
    asme = get_pipe_catalog("ASME")
    api5l = get_pipe_catalog("API5L")
    dn = get_pipe_catalog("DN")
    assert len(asme) >= 80
    assert any(r.nps == "1/2" for r in asme) and any(r.nps == "48" for r in asme)
    assert len(api5l) >= 50 and len(dn) >= 30
    for row in asme[:10]:
        assert row.id_mm == pytest.approx(row.od_mm - 2.0 * row.wall_mm, abs=1e-9)

    src_m, ed_m = get_materials_meta()
    assert "API 5L" in src_m and "edition" in ed_m.lower()
    grades = get_material_grades()
    for req in ("API 5L Grade B", "API 5L X52", "API 5L X65", "API 5L X70", "ASTM A106 Grade B", "ASTM A333 Grade 6", "Duplex 2205 (S32205)", "SS 316L (A312 TP316L)"):
        assert req in grades
    locs = get_b318_location_factors()
    assert locs["Class 1 Div 1"] == pytest.approx(0.80)
    assert locs["Class 4"] == pytest.approx(0.40)

    src_f, _ = get_fittings_meta()
    assert "Crane" in src_f
    fits = get_fittings_catalog()
    assert len(fits) >= 12
    assert fits["90 deg standard elbow (R/D = 1.0)"].k_std == pytest.approx(0.75)
    assert len(get_roughness_presets()) >= 5


def test_paste_gas_analysis_aliases_and_unmatched() -> None:
    sample = "Component, mol%\nC1, 80.5\nC2, 7.5\niC4, 1.5\nnC4, 2.5\ncarbon dioxide, 3.0\nH2O, 5.0\nUnobtainiumX, 0.5\n"
    specs, aliases, unmatched = parse_composition_text(sample)
    by_name = {s.name: s.amount for s in specs}
    assert by_name["methane"] == pytest.approx(80.5)
    assert by_name["ethane"] == pytest.approx(7.5)
    assert by_name["i-butane"] == pytest.approx(1.5)
    assert by_name["n-butane"] == pytest.approx(2.5)
    assert by_name["CO2"] == pytest.approx(3.0)
    assert by_name["water"] == pytest.approx(5.0)
    assert aliases["C1"] == "methane"
    assert aliases["carbon dioxide"] == "CO2"
    assert "UnobtainiumX" in unmatched


def test_heavy_end_tbp_plus_characterization_and_flash() -> None:
    fc = FluidConfig(
        eos="PR",
        basis="mol%",
        components=[
            ComponentSpec(name="methane", amount=70.0),
            ComponentSpec(name="ethane", amount=10.0),
        ],
        characterization=CharacterizationConfig(
            tbp_cuts=[TbpCutSpec(name="C7", amount=12.0, molar_mass_kg_mol=0.100, specific_gravity=0.74)],
            plus_fraction=PlusFractionSpec(name="C10+", amount=8.0, molar_mass_kg_mol=0.220, specific_gravity=0.84),
        ),
    )
    rows = get_characterized_pseudocomponents(fc, 313.15, 5_000_000.0)
    assert len(rows) >= 2
    assert all(float(r["tc_k"]) > 400.0 and float(r["pc_bar"]) > 5.0 for r in rows)
    _, summary = run_tp_flash(fc, 313.15, 5_000_000.0)
    assert summary.success
    assert summary.mixture_density_kg_m3 > 50.0
    cached = run_tp_flash_cached(fc.model_dump_json(), 313.15, 5_000_000.0)
    assert cached.mixture_density_kg_m3 == pytest.approx(summary.mixture_density_kg_m3, rel=1e-9)


def test_saturate_with_water_and_salinity_fluid() -> None:
    dry = FluidConfig(
        eos="CPA",
        basis="mol%",
        components=[ComponentSpec(name="methane", amount=90.0), ComponentSpec(name="ethane", amount=10.0)],
    )
    sat = compute_water_saturation_spec(dry, 313.15, 5_000_000.0)
    w_comp = next((c for c in sat.components if c.name.lower() == "water"), None)
    assert w_comp is not None and 0.05 < w_comp.amount < 1.0

    sat_salt = sat.model_copy(deep=True)
    sat_salt.salinity_wt_pct = 5.0
    f_salt = build_neqsim_fluid(sat_salt, 300.0, 5_000_000.0, apply_salinity=True)
    names = [str(f_salt.getComponent(i).getComponentName()) for i in range(int(f_salt.getNumberOfComponents()))]
    assert "Na+" in names and "Cl-" in names
