"""Automated validation tests against verified open datasets tracked in report/data/external/.

Asserts only directly downloaded experimental/published data:
- EXT-1: McKeon et al. (2004) Princeton Superpipe smooth-pipe compressed-air measurements.
- EXT-4: Equinor published OLGA 2025.1.0 vs TwoFluidPipe lean gas-condensate comparison (simulator-to-simulator).

Minimal deploy mirrors without ``report/data/external/`` skip the file-backed tests cleanly.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.advisor import advise_models
from core.pipeline import run_pipeline_simulation
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
)

ROOT = Path(__file__).resolve().parents[1]
SUPERPIPE_DIR = ROOT / "report" / "data" / "external" / "superpipe_mckeon"


def _parse_superpipe_file(path: Path) -> dict[str, float]:
    kv: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()[:18]:
        match = re.match(r"^([A-Za-z0-9 ()/^]+?)\s{2,}([\d.E+-]+)\s*$", line.strip())
        if match:
            kv[match.group(1).strip()] = float(match.group(2))
    return kv


@pytest.mark.parametrize("filename", ["10f.txt", "15f.txt", "20f.txt"])
def test_superpipe_mckeon_2004_single_phase_dpdx(filename: str) -> None:
    """Single-phase SRK pipe dP/dx agrees within 3% of McKeon et al. (2004) Princeton Superpipe data."""
    fp = SUPERPIPE_DIR / filename
    if not fp.exists():
        pytest.skip("EXT-1 Superpipe dataset not bundled in this checkout.")

    kv = _parse_superpipe_file(fp)
    d_m = kv["Diameter (m)"]
    p_pa = kv["Pressure (Pa)"]
    t_k = kv["Temperature oC"] + 273.15
    rho_exp = kv["Density (kg/m^3)"]
    v_exp = kv["Average velocity (m/s)"]
    dpdx_exp = kv["Pressure drop (Pa/m)"]
    mdot = rho_exp * v_exp * (3.141592653589793 * d_m * d_m / 4.0)

    proj = ProjectConfig(
        project_name=f"Superpipe_{filename}",
        fluid=FluidConfig(
            eos="SRK",
            components=[
                ComponentSpec(name="nitrogen", amount=0.79),
                ComponentSpec(name="oxygen", amount=0.21),
            ],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=p_pa,
            inlet_temperature_k=t_k,
            flow_value=mdot,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
            pipe_model="PipeBeggsAndBrills",
        ),
        sections=[
            PipeSectionConfig(
                name="Superpipe",
                section_type="Horizontal",
                length_m=100.0,
                diameter_m=d_m,
                roughness_m=0.0,
                n_increments=10,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    assert res.success, res.error_message
    dpdx_sim = res.total_dp_pa / 100.0
    assert dpdx_sim == pytest.approx(dpdx_exp, rel=0.03)


def test_equinor_lean_gas_condensate_twofluid_vs_olga() -> None:
    """Published Equinor lean gas-condensate case: TwoFluidPipe matches OLGA 2025.1.0 within 10% and beats B&B."""
    # Source: report/data/external/NeqSimTwoFluid.md (EXT-4, simulator-to-simulator, not field data)
    # 30 km, 355 mm ID, level, 69.4 kg/s, 113.85 bara inlet -> 80.00 bara OLGA outlet (OLGA dP = 33.85 bar)
    olga_dp_pa = (113.85 - 80.0) * 1e5
    base_fluid = FluidConfig(
        eos="SRK",
        components=[
            ComponentSpec(name="methane", amount=88.0),
            ComponentSpec(name="ethane", amount=6.0),
            ComponentSpec(name="propane", amount=3.0),
            ComponentSpec(name="n-pentane", amount=2.0),
            ComponentSpec(name="nC10", amount=1.0),
        ],
    )
    sec = PipeSectionConfig(
        name="Trunk",
        section_type="Horizontal",
        length_m=30_000.0,
        diameter_m=0.355,
        roughness_m=4.5e-5,
        n_increments=78,
    )
    proj_tf = ProjectConfig(
        project_name="Lean_TF",
        fluid=base_fluid,
        conditions=OperatingConditions(
            inlet_pressure_pa=113.85e5,
            inlet_temperature_k=323.15,
            flow_value=69.4,
            flow_unit="kg/s",
            thermal_mode="ADIABATIC",
            pipe_model="TwoFluidPipe",
        ),
        sections=[sec],
    )
    proj_bb = proj_tf.model_copy(
        update={
            "conditions": proj_tf.conditions.model_copy(
                update={"pipe_model": "PipeBeggsAndBrills", "thermal_mode": "ISOTHERMAL"}
            )
        }
    )

    res_tf = run_pipeline_simulation(proj_tf)
    res_bb = run_pipeline_simulation(proj_bb)
    assert res_tf.success, res_tf.error_message
    assert res_bb.success, res_bb.error_message

    tf_err = abs(res_tf.total_dp_pa - olga_dp_pa) / olga_dp_pa
    bb_err = abs(res_bb.total_dp_pa - olga_dp_pa) / olga_dp_pa
    assert tf_err <= 0.10
    assert tf_err < bb_err


def test_advisor_ranks_twofluid_first_for_multiphase_and_bb_for_single_phase() -> None:
    """Advisor ranks TwoFluidPipe first for horizontal multiphase/3-phase lines and B&B first for single-phase gas."""
    horiz = [PipeSectionConfig(name="Line", section_type="Horizontal", length_m=1000.0, diameter_m=0.2)]

    three_phase = [
        ComponentSpec(name="methane", amount=50.0),
        ComponentSpec(name="n-decane", amount=25.0),
        ComponentSpec(name="water", amount=25.0),
    ]
    adv_3p = advise_models(three_phase, 310.0, 30e5, horiz, thermal_mode="SPECIFIED_U")
    assert adv_3p.recommended_pipe_models[0] == "TwoFluidPipe"

    wet_gas = [
        ComponentSpec(name="methane", amount=90.0),
        ComponentSpec(name="ethane", amount=4.0),
        ComponentSpec(name="n-pentane", amount=3.0),
        ComponentSpec(name="water", amount=3.0),
    ]
    adv_wet = advise_models(wet_gas, 315.0, 50e5, horiz, thermal_mode="SPECIFIED_U")
    assert adv_wet.recommended_pipe_models[0] == "TwoFluidPipe"

    dry_gas = [ComponentSpec(name="methane", amount=100.0)]
    adv_dry = advise_models(dry_gas, 315.0, 50e5, horiz, thermal_mode="SPECIFIED_U")
    assert adv_dry.recommended_pipe_models[0] == "PipeBeggsAndBrills"
