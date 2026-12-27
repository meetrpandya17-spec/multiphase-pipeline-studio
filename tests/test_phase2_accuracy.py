"""Phase 2 accuracy regression tests (B4, B7, B5, corrosion, slug length label, Boe terrain)."""

from __future__ import annotations

import math

import pytest

from core.fluids import build_neqsim_fluid
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)


@pytest.mark.parametrize("eos_name", ["PR", "CPA"])
def test_b4_water_cut_volume_basis_and_no_oil_error(eos_name: str) -> None:
    """B4/E2: Flashed volume water cut at 15 C, 1.01325 bar matches requested +/- 0.5 pp; errors if no oil."""
    import neqsim.thermo as nth

    cfg = FluidConfig(
        eos=eos_name,
        basis="mol%",
        components=[
            ComponentSpec(name="methane", amount=30.0),
            ComponentSpec(name="n-heptane", amount=30.0),
            ComponentSpec(name="nC10", amount=40.0),
        ],
        water_spec_mode="water_cut_pct",
        water_spec_value=10.0,
    )
    fl = build_neqsim_fluid(cfg, 288.15, 101_325.0)
    nth.TPflash(fl)
    fl.initProperties()
    assert fl.hasPhaseType("aqueous") and fl.hasPhaseType("oil")
    aq = fl.getPhase("aqueous")
    oil = fl.getPhase("oil")
    v_aq = float(aq.getMass()) / float(aq.getDensity("kg/m3"))
    v_oil = float(oil.getMass()) / float(oil.getDensity("kg/m3"))
    wc_pct = 100.0 * v_aq / (v_aq + v_oil)
    assert abs(wc_pct - 10.0) <= 0.5, f"Expected ~10.0% water cut for {eos_name}, got {wc_pct:.3f}%"

    dry_gas = FluidConfig(
        eos=eos_name,
        basis="mol%",
        components=[ComponentSpec(name="methane", amount=95.0), ComponentSpec(name="ethane", amount=5.0)],
        water_spec_mode="water_cut_pct",
        water_spec_value=10.0,
    )
    with pytest.raises(ValueError, match="(?i)oil"):
        build_neqsim_fluid(dry_gas, 288.15, 101_325.0)


def test_b7_erosional_velocity_e3_all_models_and_fittings() -> None:
    """B7/E3: v_e = 1.22 * C / sqrt(rho [kg/m3]) across every pipe model and fitting."""
    from core.pipeline import compute_api_rp_14e_erosional_velocity

    v_unit = compute_api_rp_14e_erosional_velocity(100.0, 998.0)
    assert v_unit is not None
    assert round(v_unit, 2) == 3.86

    for pipe_model, thermal_mode in (
        ("PipeBeggsAndBrills", "SPECIFIED_U"),
        ("TwoFluidPipe", "ADIABATIC"),
        ("PipeGray", "ISOTHERMAL"),
    ):
        proj = ProjectConfig(
            project_name=f"B7 Water {pipe_model}",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[ComponentSpec(name="water", amount=100.0)],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=5_000_000.0,
                inlet_temperature_k=288.15,
                flow_value=10.0,
                flow_unit="kg/s",
                thermal_mode=thermal_mode,
                pipe_model=pipe_model,
                erosional_c_factor=100.0,
            ),
            sections=[
                PipeSectionConfig(
                    name="Pipe 1",
                    section_type="Horizontal",
                    length_m=100.0,
                    diameter_m=0.15,
                    roughness_m=4.5e-5,
                    n_increments=10,
                ),
                PipeSectionConfig(
                    name="Elbow 1",
                    section_type="Elbow 90 deg",
                    length_m=0.0,
                    diameter_m=0.15,
                    k_minor=0.75,
                ),
            ],
        )
        res = run_pipeline_simulation(proj)
        assert res.success, res.error_message
        for sec_res in res.sections:
            assert sec_res.v_erosional_m_s is not None
            assert 3.80 < sec_res.v_erosional_m_s < 3.92, (
                f"{pipe_model}/{sec_res.name}: expected ~3.86 m/s, got {sec_res.v_erosional_m_s:.4f}"
            )
            assert sec_res.erosional_computed_outside_neqsim is True
            assert sec_res.erosional_ratio is not None
            assert math.isclose(
                sec_res.erosional_ratio,
                sec_res.v_mix_max_m_s / sec_res.v_erosional_m_s,
                rel_tol=1e-6,
            )


def test_b5_holdup_multiplier_removed_and_legacy_json_loads() -> None:
    """B5: holdup_multiplier is removed from OperatingConditions while legacy JSON still loads."""
    import json
    from core.results import OperatingConditions, load_project_json

    assert "holdup_multiplier" not in OperatingConditions.model_fields
    legacy_payload = ProjectConfig(
        project_name="Legacy B5",
        fluid=FluidConfig(
            eos="PR",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=100.0)],
        ),
        conditions=OperatingConditions(),
        sections=[PipeSectionConfig(name="Line 1", length_m=100.0)],
    ).model_dump()
    legacy_payload["conditions"]["holdup_multiplier"] = 1.75
    loaded = load_project_json(json.dumps(legacy_payload))
    assert not hasattr(loaded.conditions, "holdup_multiplier")


def test_corrosion_uses_liquid_velocity_all_nodes_and_skips_tiny_holdup() -> None:
    """E4 Corrosion: evaluate all nodes reusing cached flashes, U_L = v_SL/H_L, skip H_L < 1e-4 and report."""
    from core.corrosion import compute_corrosion_profile

    proj = ProjectConfig(
        project_name="Phase2 Corrosion E4",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[
                ComponentSpec(name="methane", amount=85.0),
                ComponentSpec(name="CO2", amount=3.0),
                ComponentSpec(name="water", amount=12.0),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=5_000_000.0,
            inlet_temperature_k=313.15,
            flow_value=12.0,
            flow_unit="kg/s",
            thermal_mode="ADIABATIC",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Main",
                section_type="Horizontal",
                length_m=1000.0,
                diameter_m=0.20,
                n_increments=60,
            )
        ],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    assert len(sim.nodes) == 61

    corr = compute_corrosion_profile(proj, sim)
    assert corr.available
    # Must evaluate all 41 nodes (previously capped at ~25)
    assert len(corr.nodes) == len(sim.nodes)
    # Wetted node velocity must be v_SL / H_L, not v_mix
    for sim_n, corr_n in zip(sim.nodes, corr.nodes):
        if corr_n.free_water_present and sim_n.liquid_holdup >= 1e-4:
            expected_ul = sim_n.v_sl_m_s / sim_n.liquid_holdup
            assert math.isclose(corr_n.velocity_m_s, expected_ul, rel_tol=1e-6)
            assert corr_n.velocity_m_s < sim_n.v_mix_m_s

    # Inject one synthetic low-holdup node (H_L = 5e-5 < 1e-4) and check skip + reporting
    sim_tiny = sim.model_copy(deep=True)
    sim_tiny.nodes[5].liquid_holdup = 5.0e-5
    corr_tiny = compute_corrosion_profile(proj, sim_tiny)
    assert corr_tiny.nodes[5].cr_uninhibited_mm_yr == 0.0
    assert corr_tiny.skipped_low_holdup_nodes >= 1
    assert any("1e-4" in msg for msg in corr_tiny.warnings + corr_tiny.notes)


def test_slug_length_labelled_brill_1981() -> None:
    """Slug length correlation note and model label must credit Brill et al. (1981), not Scott-Shoham-Brill."""
    from core.slugging import compute_brill_1981_slug_length_m, compute_slugging_and_velocity

    l_m = compute_brill_1981_slug_length_m(6.0, 0.1524)
    expected = math.exp(-2.663 + 5.441 * math.sqrt(math.log(6.0)) + 0.059 * math.log(6.0 / 0.3048)) * 0.3048
    assert math.isclose(l_m, expected, rel_tol=1e-6)

    proj = ProjectConfig(
        project_name="Brill 1981 Label Check",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=70.0), ComponentSpec(name="water", amount=30.0)],
        ),
        conditions=OperatingConditions(inlet_pressure_pa=3_000_000.0, inlet_temperature_k=303.15, flow_value=5.0, flow_unit="kg/s"),
        sections=[PipeSectionConfig(name="Main", length_m=200.0, diameter_m=0.15, n_increments=8)],
    )
    sim = run_pipeline_simulation(proj)
    assert sim.success
    sl = compute_slugging_and_velocity(proj, sim)
    assert any("Brill et al. (1981)" in n for n in sl.notes)
    assert not any("Scott-Shoham-Brill" in n or "Scott, Shoham" in n for n in sl.notes)


def test_boe_merges_consecutive_downhill_and_uphill_segments() -> None:
    """Boe (1981) must merge consecutive downhill segments into one flowline and consecutive uphill into one riser."""
    from core.slugging import compute_slugging_and_velocity

    # Split a 300 m (-24 m) valley and a 30 m (+30 m) riser into 2 segments each (150+150 and 15+15)
    # and compare against the equivalent unsplit 1-segment valley + 1-segment riser.
    common_fluid = FluidConfig(
        eos="CPA",
        basis="mol%",
        components=[ComponentSpec(name="methane", amount=85.0), ComponentSpec(name="water", amount=15.0)],
    )
    common_cond = OperatingConditions(
        inlet_pressure_pa=3_000_000.0,
        inlet_temperature_k=303.15,
        flow_value=3.0,
        flow_unit="kg/s",
    )
    unsplit = ProjectConfig(
        project_name="Boe Unsplit",
        fluid=common_fluid,
        conditions=common_cond,
        sections=[
            PipeSectionConfig(name="Down", section_type="Inclined", length_m=300.0, angle_deg=-4.588, elevation_m=-24.0, diameter_m=0.15, n_increments=10),
            PipeSectionConfig(name="Up", section_type="Vertical up", length_m=30.0, angle_deg=90.0, elevation_m=30.0, diameter_m=0.15, n_increments=6),
        ],
    )
    split = ProjectConfig(
        project_name="Boe Split",
        fluid=common_fluid,
        conditions=common_cond,
        sections=[
            PipeSectionConfig(name="Down 1", section_type="Inclined", length_m=150.0, angle_deg=-4.588, elevation_m=-12.0, diameter_m=0.15, n_increments=5),
            PipeSectionConfig(name="Down 2", section_type="Inclined", length_m=150.0, angle_deg=-4.588, elevation_m=-12.0, diameter_m=0.15, n_increments=5),
            PipeSectionConfig(name="Up 1", section_type="Vertical up", length_m=15.0, angle_deg=90.0, elevation_m=15.0, diameter_m=0.15, n_increments=3),
            PipeSectionConfig(name="Up 2", section_type="Vertical up", length_m=15.0, angle_deg=90.0, elevation_m=15.0, diameter_m=0.15, n_increments=3),
        ],
    )
    sim_u = run_pipeline_simulation(unsplit)
    sim_s = run_pipeline_simulation(split)
    assert sim_u.success and sim_s.success

    sl_u = compute_slugging_and_velocity(unsplit, sim_u)
    sl_s = compute_slugging_and_velocity(split, sim_s)
    assert len(sl_u.severe_slug_pairs) == 1
    assert len(sl_s.severe_slug_pairs) == 1
    pair_u = sl_u.severe_slug_pairs[0]
    pair_s = sl_s.severe_slug_pairs[0]
    assert math.isclose(pair_s.riser_height_m, 30.0, rel_tol=1e-4)
    assert math.isclose(pair_s.boe_pi_ss, pair_u.boe_pi_ss, rel_tol=0.05)
