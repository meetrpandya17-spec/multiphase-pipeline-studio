"""Verification benchmarks (B1-B7), mesh convergence, and independent sanity solver."""

from __future__ import annotations

import math
from typing import Callable

from pydantic import BaseModel, Field

from core.fluids import build_neqsim_fluid, get_jneqsim
from core.pipeline import (
    GRAVITY,
    _flash_node_fluid,
    resolve_section_geometry,
    run_pipeline_simulation,
)
from core.results import (
    ComponentSpec,
    FluidConfig,
    OperatingConditions,
    PipeSectionConfig,
    ProjectConfig,
    SimulationResult,
)


def _benchmark_cases() -> dict[str, ProjectConfig]:
    """Explicit self-contained engineering verification test cases (built in code, no presets)."""
    return {
        "Air-Water (Two-Phase)": ProjectConfig(
            project_name="Air-Water Two-Phase Test",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[
                    ComponentSpec(name="nitrogen", amount=71.1),
                    ComponentSpec(name="oxygen", amount=18.9),
                    ComponentSpec(name="water", amount=10.0),
                ],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=1_000_000.0,
                inlet_temperature_k=298.15,
                flow_value=1.0,
                flow_unit="kg/s",
                ambient_temperature_k=293.15,
                u_value_w_m2k=15.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Horizontal Run", section_type="Horizontal", length_m=150.0, diameter_m=0.10, roughness_m=4.5e-5, n_increments=20),
                PipeSectionConfig(name="90 deg Elbow", section_type="Elbow 90 deg", length_m=0.0, diameter_m=0.10, k_minor=0.75, fitting_label="90 deg standard elbow (R/D = 1.0)", n_increments=1),
                PipeSectionConfig(name="Vertical Riser", section_type="Vertical up", length_m=15.0, diameter_m=0.10, angle_deg=90.0, elevation_m=15.0, roughness_m=4.5e-5, n_increments=15),
            ],
        ),
        "CO2-Water (Dense/Gas + Aqueous)": ProjectConfig(
            project_name="CO2-Water Pipeline",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[ComponentSpec(name="CO2", amount=92.0), ComponentSpec(name="water", amount=8.0)],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=6_000_000.0,
                inlet_temperature_k=313.15,
                flow_value=15.0,
                flow_unit="kg/s",
                ambient_temperature_k=283.15,
                u_value_w_m2k=12.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Downhill Slope", section_type="Inclined", length_m=800.0, diameter_m=0.15, angle_deg=-2.5, elevation_m=-34.9, roughness_m=4.5e-5, n_increments=20),
                PipeSectionConfig(name="Uphill Climb", section_type="Inclined", length_m=600.0, diameter_m=0.15, angle_deg=4.0, elevation_m=41.85, roughness_m=4.5e-5, n_increments=20),
            ],
        ),
        "Light Hydrocarbon Mix (C1-C2-C3-nC5)": ProjectConfig(
            project_name="Light Hydrocarbon Condensate Line",
            fluid=FluidConfig(
                eos="PR",
                basis="mol%",
                components=[
                    ComponentSpec(name="methane", amount=78.0),
                    ComponentSpec(name="ethane", amount=10.0),
                    ComponentSpec(name="propane", amount=7.0),
                    ComponentSpec(name="n-pentane", amount=5.0),
                ],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=5_000_000.0,
                inlet_temperature_k=313.15,
                flow_value=12.0,
                flow_unit="kg/s",
                ambient_temperature_k=280.15,
                u_value_w_m2k=18.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Feed Header", section_type="Horizontal", length_m=500.0, diameter_m=0.15, roughness_m=4.5e-5, n_increments=20),
                PipeSectionConfig(name="90 deg Bend", section_type="Elbow 90 deg", length_m=0.0, diameter_m=0.15, k_minor=0.75, fitting_label="90 deg standard elbow (R/D = 1.0)", n_increments=1),
                PipeSectionConfig(name="Inclined Tie-in", section_type="Inclined", length_m=400.0, diameter_m=0.15, angle_deg=3.0, elevation_m=20.93, roughness_m=4.5e-5, n_increments=20),
            ],
        ),
        "Wet Gas (Hydrocarbons + Water)": ProjectConfig(
            project_name="Wet Gas Gathering Trunkline",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[
                    ComponentSpec(name="methane", amount=80.0),
                    ComponentSpec(name="ethane", amount=8.0),
                    ComponentSpec(name="propane", amount=4.0),
                    ComponentSpec(name="n-pentane", amount=3.0),
                    ComponentSpec(name="water", amount=5.0),
                ],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=6_500_000.0,
                inlet_temperature_k=323.15,
                flow_value=20.0,
                flow_unit="kg/s",
                ambient_temperature_k=285.15,
                u_value_w_m2k=14.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Subsea Trunk", section_type="Horizontal", length_m=1500.0, diameter_m=0.20, roughness_m=4.5e-5, n_increments=25),
                PipeSectionConfig(name="Riser Elbow", section_type="Elbow 90 deg", length_m=0.0, diameter_m=0.20, k_minor=0.75, fitting_label="90 deg standard elbow (R/D = 1.0)", n_increments=1),
                PipeSectionConfig(name="Riser Segment", section_type="Vertical up", length_m=80.0, diameter_m=0.20, angle_deg=90.0, elevation_m=80.0, roughness_m=4.5e-5, n_increments=20),
            ],
        ),
        "Hydrogen-Water (Two-Phase)": ProjectConfig(
            project_name="Hydrogen-Water Line",
            fluid=FluidConfig(
                eos="CPA",
                basis="mol%",
                components=[ComponentSpec(name="hydrogen", amount=90.0), ComponentSpec(name="water", amount=10.0)],
            ),
            conditions=OperatingConditions(
                inlet_pressure_pa=3_000_000.0,
                inlet_temperature_k=303.15,
                flow_value=1.5,
                flow_unit="kg/s",
                ambient_temperature_k=293.15,
                u_value_w_m2k=20.0,
                thermal_mode="SPECIFIED_U",
            ),
            sections=[
                PipeSectionConfig(name="Horizontal Transfer", section_type="Horizontal", length_m=300.0, diameter_m=0.10, roughness_m=3.0e-5, n_increments=20),
                PipeSectionConfig(name="Valve / Fitting", section_type="Generic fitting (K only)", length_m=0.0, diameter_m=0.10, k_minor=1.5, fitting_label="Full-open ball/gate fitting", n_increments=1),
                PipeSectionConfig(name="Inclined Return", section_type="Inclined", length_m=150.0, diameter_m=0.10, angle_deg=5.0, elevation_m=13.07, roughness_m=3.0e-5, n_increments=15),
            ],
        ),
    }


class MeshConvergencePoint(BaseModel):
    """Single mesh-refinement run output."""

    n_increments: int
    total_dp_pa: float
    outlet_pressure_pa: float
    max_holdup: float
    rel_change_pct: float | None = None


class MeshConvergenceResult(BaseModel):
    """Mesh-convergence sweep summary (B5)."""

    points: list[MeshConvergencePoint] = Field(default_factory=list)
    recommended_n: int = 20
    converged_below_0_5_pct: bool = False
    note: str = ""


class SanityComparison(BaseModel):
    """Independent pure-Python homogeneous + Lockhart-Martinelli cross-check (B6)."""

    main_dp_pa: float
    sanity_dp_pa: float
    pct_diff: float
    exceeds_threshold: bool
    threshold_pct: float = 30.0
    disclaimer: str = (
        "Independent sanity check only (homogeneous no-slip + Lockhart-Martinelli) — not ground truth."
    )
    note: str = ""


class VerificationRow(BaseModel):
    """One row in the B1-B7 Verification table."""

    check_id: str
    name: str
    passed: bool
    our_value: str
    reference_value: str
    pct_diff: float | None = None
    tolerance_note: str = ""
    details: str = ""


def swamee_jain_friction_factor(re: float, rel_roughness: float) -> float:
    """Compute Darcy friction factor via laminar 64/Re or Swamee-Jain explicit equation."""
    if re <= 0.0:
        return 0.0
    if re < 2300.0:
        return 64.0 / re
    term = (rel_roughness / 3.7) + (5.74 / (re ** 0.9))
    return 0.25 / (math.log10(max(term, 1e-15)) ** 2)


def benchmark_b1_liquid_darcy() -> VerificationRow:
    """B1: Single-phase water (10 kg/s, 1000 m, D=0.1 m, k=45 um) vs Darcy-Weisbach + Swamee-Jain (<3%)."""
    proj = ProjectConfig(
        project_name="B1_Water_Darcy",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="water", amount=100.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=1_500_000.0,
            inlet_temperature_k=298.15,
            flow_value=10.0,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
        ),
        sections=[
            PipeSectionConfig(
                name="Horizontal Water",
                section_type="Horizontal",
                length_m=1000.0,
                diameter_m=0.10,
                roughness_m=45e-6,
                n_increments=20,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    if not res.success:
        return VerificationRow(
            check_id="B1",
            name="Single-phase liquid vs Darcy-Weisbach",
            passed=False,
            our_value="FAILED",
            reference_value="N/A",
            details=res.error_message or "",
        )

    n0 = res.nodes[0]
    rho = n0.rho_mix_kg_m3
    mu = n0.mu_mix_pa_s
    d = 0.10
    length = 1000.0
    area = math.pi * d * d / 4.0
    v = 10.0 / (rho * area)
    re = rho * v * d / mu
    f = swamee_jain_friction_factor(re, 45e-6 / d)
    dp_ref_pa = f * (length / d) * 0.5 * rho * v * v
    dp_our_pa = res.total_dp_pa
    pct_diff = abs(dp_our_pa - dp_ref_pa) / dp_ref_pa * 100.0
    return VerificationRow(
        check_id="B1",
        name="Single-phase liquid vs Darcy-Weisbach (Swamee-Jain)",
        passed=pct_diff <= 3.0,
        our_value=f"{dp_our_pa/1e5:.4f} bar",
        reference_value=f"{dp_ref_pa/1e5:.4f} bar",
        pct_diff=round(pct_diff, 3),
        tolerance_note="<= 3.0%",
        details=f"Re={re:.0f}, f={f:.5f}, rho={rho:.2f} kg/m3, mu={mu:.3e} Pa*s",
    )


def benchmark_b2_gas_compressible() -> VerificationRow:
    """B2: Single-phase methane (3 kg/s, 3000 m, D=0.2 m, 50 bar, 27 C) vs isothermal compressible eq (<3%)."""
    p1_pa = 5_000_000.0
    t_k = 300.15  # 27 C
    d = 0.20
    length = 3000.0
    m_dot = 3.0
    rough = 45e-6

    proj = ProjectConfig(
        project_name="B2_Gas_Compressible",
        fluid=FluidConfig(
            eos="SRK",
            basis="mol%",
            components=[ComponentSpec(name="methane", amount=100.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=p1_pa,
            inlet_temperature_k=t_k,
            flow_value=m_dot,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
        ),
        sections=[
            PipeSectionConfig(
                name="Gas Trunk",
                section_type="Horizontal",
                length_m=length,
                diameter_m=d,
                roughness_m=rough,
                n_increments=30,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    if not res.success:
        return VerificationRow(
            check_id="B2",
            name="Single-phase gas vs isothermal compressible flow",
            passed=False,
            our_value="FAILED",
            reference_value="N/A",
            details=res.error_message or "",
        )

    n0 = res.nodes[0]
    rho1 = n0.rho_mix_kg_m3
    mu1 = n0.mu_mix_pa_s
    area = math.pi * d * d / 4.0
    g_flux = m_dot / area
    re = g_flux * d / mu1
    f = swamee_jain_friction_factor(re, rough / d)
    p2_sq = p1_pa ** 2 - f * (length / d) * (g_flux ** 2) * (p1_pa / rho1)
    p2_ref_pa = math.sqrt(max(0.0, p2_sq))
    dp_ref_pa = p1_pa - p2_ref_pa
    dp_our_pa = res.total_dp_pa
    pct_diff = abs(dp_our_pa - dp_ref_pa) / dp_ref_pa * 100.0
    return VerificationRow(
        check_id="B2",
        name="Single-phase gas vs isothermal compressible flow",
        passed=pct_diff <= 3.0,
        our_value=f"{dp_our_pa/1e5:.4f} bar (P2={res.outlet_pressure_pa/1e5:.3f} bar)",
        reference_value=f"{dp_ref_pa/1e5:.4f} bar (P2={p2_ref_pa/1e5:.3f} bar)",
        pct_diff=round(pct_diff, 3),
        tolerance_note="<= 3.0%",
        details=f"Re={re:.0f}, f={f:.5f}, G={g_flux:.2f} kg/(m2*s), rho1={rho1:.2f} kg/m3",
    )


def benchmark_b3_hydrostatic() -> VerificationRow:
    """B3: Vertical water column (100 m up, tiny flow 0.01 kg/s, P_in=20 bar) vs rho*g*h (<1%)."""
    h = 100.0
    proj = ProjectConfig(
        project_name="B3_Hydrostatic",
        fluid=FluidConfig(
            eos="CPA",
            basis="mol%",
            components=[ComponentSpec(name="water", amount=100.0)],
        ),
        conditions=OperatingConditions(
            inlet_pressure_pa=2_000_000.0,
            inlet_temperature_k=298.15,
            flow_value=0.01,
            flow_unit="kg/s",
            thermal_mode="ISOTHERMAL",
        ),
        sections=[
            PipeSectionConfig(
                name="Vertical Water Column",
                section_type="Vertical up",
                length_m=h,
                diameter_m=0.15,
                angle_deg=90.0,
                elevation_m=h,
                n_increments=20,
            )
        ],
    )
    res = run_pipeline_simulation(proj)
    if not res.success:
        return VerificationRow(
            check_id="B3",
            name="Hydrostatic vertical water column (rho*g*h)",
            passed=False,
            our_value="FAILED",
            reference_value="N/A",
            details=res.error_message or "",
        )

    rho = sum(n.rho_mix_kg_m3 for n in res.nodes) / len(res.nodes)
    dp_ref_pa = rho * GRAVITY * h
    dp_our_pa = res.total_dp_pa
    pct_diff = abs(dp_our_pa - dp_ref_pa) / dp_ref_pa * 100.0
    return VerificationRow(
        check_id="B3",
        name="Hydrostatic vertical water column (rho*g*h)",
        passed=pct_diff <= 1.0,
        our_value=f"{dp_our_pa/1e5:.4f} bar",
        reference_value=f"{dp_ref_pa/1e5:.4f} bar",
        pct_diff=round(pct_diff, 3),
        tolerance_note="<= 1.0%",
        details=f"rho_avg={rho:.2f} kg/m3, h={h} m",
    )


def benchmark_b4_mass_and_adiabatic_energy() -> VerificationRow:
    """B4: Mass balance across chained sections + adiabatic Joule-Thomson cooling sanity."""
    jneqsim = get_jneqsim()
    from neqsim.thermo import TPflash

    Stream = jneqsim.process.equipment.stream.Stream
    PipeBB = jneqsim.process.equipment.pipeline.PipeBeggsAndBrills

    # Run chained adiabatic high-pressure gas line directly on NeqSim to check exact inlet/outlet mass flow & JT cooling
    f = jneqsim.thermo.system.SystemSrkEos(320.15, 7_000_000.0 / 1e5)
    f.addComponent("methane", 0.85)
    f.addComponent("ethane", 0.10)
    f.addComponent("propane", 0.05)
    f.setMixingRule("classic")
    f.setMultiPhaseCheck(True)
    TPflash(f)
    f.initProperties()

    s_in = Stream("b4_in", f)
    s_in.setFlowRate(15.0, "kg/sec")
    s_in.run()
    m_in = float(s_in.getFlowRate("kg/sec"))
    t_in = float(s_in.getTemperature("K"))

    p1 = PipeBB("b4_p1", s_in)
    p1.setDiameter(0.15)
    p1.setLength(1000.0)
    p1.setElevation(0.0)
    p1.setNumberOfIncrements(15)
    p1.setHeatTransferMode(PipeBB.HeatTransferMode.ADIABATIC)
    p1.setIncludeJouleThomsonEffect(True)
    p1.run()

    s_out = p1.getOutletStream()
    m_out = float(s_out.getFlowRate("kg/sec"))
    t_out = float(s_out.getTemperature("K"))
    p_out = float(s_out.getPressure("bara"))
    mass_err_pct = abs(m_out - m_in) / m_in * 100.0

    # Also verify via full studio solver on Adiabatic benchmark
    proj = _benchmark_cases()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"].model_copy(deep=True)
    proj.conditions.thermal_mode = "ADIABATIC"
    res = run_pipeline_simulation(proj)

    dt_jt = t_out - t_in
    passed = (
        mass_err_pct < 1e-4
        and dt_jt < -0.1  # gas expansion JT cooling
        and res.success
        and res.outlet_temperature_k < res.inlet_temperature_k
    )
    return VerificationRow(
        check_id="B4",
        name="Mass conservation & adiabatic JT energy sanity",
        passed=passed,
        our_value=f"m_out={m_out:.5f} kg/s, dT_JT={dt_jt:.2f} K",
        reference_value=f"m_in={m_in:.5f} kg/s, dT_JT < 0 K",
        pct_diff=round(mass_err_pct, 6),
        tolerance_note="mass err < 1e-4%, JT cooling",
        details=f"P_out={p_out:.2f} bar, adiabatic preset dT={res.outlet_temperature_k - res.inlet_temperature_k:.2f} K",
    )


def run_mesh_convergence(
    project: ProjectConfig,
    increments: tuple[int, ...] = (1, 2, 5, 10, 20, 50),
    progress_cb: Callable[[int, int], None] | None = None,
) -> MeshConvergenceResult:
    """B5: Sweep n_increments in (1, 2, 5, 10, 20, 50) and recommend smallest n with <0.5% dP change."""
    points: list[MeshConvergencePoint] = []
    prev_dp: float | None = None
    recommended_n: int | None = None

    total = len(increments)
    for idx, n in enumerate(increments):
        if progress_cb is not None:
            progress_cb(idx, total)
        cand = project.model_copy(deep=True)
        for sec in cand.sections:
            if sec.section_type not in ("Elbow 90 deg", "Generic fitting (K only)"):
                sec.n_increments = int(n)
        res = run_pipeline_simulation(cand)
        if not res.success:
            return MeshConvergenceResult(
                points=points,
                recommended_n=increments[-1],
                converged_below_0_5_pct=False,
                note=f"Mesh sweep failed at n={n}: {res.error_message}",
            )

        rel_change: float | None = None
        if prev_dp is not None and abs(prev_dp) > 1e-6:
            rel_change = abs(res.total_dp_pa - prev_dp) / abs(prev_dp) * 100.0
            if recommended_n is None and rel_change < 0.5:
                recommended_n = int(n)
        prev_dp = res.total_dp_pa
        points.append(
            MeshConvergencePoint(
                n_increments=int(n),
                total_dp_pa=res.total_dp_pa,
                outlet_pressure_pa=res.outlet_pressure_pa,
                max_holdup=res.max_holdup,
                rel_change_pct=rel_change,
            )
        )

    if progress_cb is not None:
        progress_cb(total, total)

    if recommended_n is not None:
        return MeshConvergenceResult(
            points=points,
            recommended_n=recommended_n,
            converged_below_0_5_pct=True,
            note=f"Smallest increment count with <0.5% relative dP change is n={recommended_n}.",
        )
    return MeshConvergenceResult(
        points=points,
        recommended_n=increments[-1],
        converged_below_0_5_pct=False,
        note=f"Did not reach <0.5% change by n={increments[-1]}; recommending n={increments[-1]}.",
    )


def run_independent_sanity_check(
    project: ProjectConfig,
    main_result: SimulationResult | None = None,
    threshold_pct: float = 30.0,
) -> SanityComparison:
    """B6: Pure-Python homogeneous + Lockhart-Martinelli cross-check using NeqSim only for phase properties."""
    if main_result is None:
        main_result = run_pipeline_simulation(project)
    if not main_result.success:
        return SanityComparison(
            main_dp_pa=0.0,
            sanity_dp_pa=0.0,
            pct_diff=0.0,
            exceeds_threshold=False,
            threshold_pct=threshold_pct,
            note=f"Main simulation failed: {main_result.error_message}",
        )

    jneqsim = get_jneqsim()
    from neqsim.thermo import TPflash

    cond = project.conditions
    fluid = build_neqsim_fluid(
        project.fluid, cond.inlet_temperature_k, cond.inlet_pressure_pa
    )
    TPflash(fluid)
    fluid.initProperties()

    flow_map = {"kg/s": "kg/sec", "kg/h": "kg/hr", "kmol/h": "kmol/hr", "Sm3/h": "Sm3/hr"}
    s_tmp = jneqsim.process.equipment.stream.Stream("sanity_in", fluid)
    s_tmp.setFlowRate(float(cond.flow_value), flow_map[cond.flow_unit])
    s_tmp.run()
    m_dot = float(s_tmp.getFlowRate("kg/sec"))

    p_curr_pa = cond.inlet_pressure_pa
    t_curr_k = cond.inlet_temperature_k
    total_sanity_dp = 0.0

    for idx, sec in enumerate(project.sections):
        # Use main solver node T/P midpoint if available so thermal state matches, while hydraulics are pure Python
        sec_nodes = [n for n in main_result.nodes if n.section_index == idx]
        t_eval = (
            sum(n.temperature_k for n in sec_nodes) / len(sec_nodes)
            if sec_nodes
            else t_curr_k
        )
        p_eval = max(10_000.0, p_curr_pa)
        snap = _flash_node_fluid(fluid, t_eval, p_eval)

        rho_g = snap["rho_gas"]
        rho_l = snap["rho_liq"]
        mu_g = snap["mu_gas"]
        mu_l = snap["mu_liq"]

        # Mass quality x_g from phase volume/density
        if rho_g and rho_l and snap["n_phases"] >= 2:
            # Compute mass fractions from gas vs liquid molar volumes & densities
            gv = snap["v_sg_est"](m_dot, 1.0) * rho_g
            lv = snap["v_sl_est"](m_dot, 1.0) * rho_l
            tot_m = gv + lv
            x_g = gv / tot_m if tot_m > 0 else 0.0
            rho_h = 1.0 / ((x_g / rho_g) + ((1.0 - x_g) / rho_l))
        elif rho_g and snap["n_phases"] == 1 and snap["frac_gas"] > 0.5:
            x_g = 1.0
            rho_h = rho_g
        else:
            x_g = 0.0
            rho_h = rho_l or snap["rho_mix"] or 1.0

        area = math.pi * (sec.diameter_m ** 2) / 4.0
        g_tot = m_dot / area if area > 0 else 0.0

        if sec.section_type in ("Elbow 90 deg", "Generic fitting (K only)"):
            v_h = g_tot / rho_h if rho_h > 0 else 0.0
            dp_sec = max(0.0, sec.k_minor) * 0.5 * rho_h * (v_h ** 2)
        else:
            length_m, elev_m, _ = resolve_section_geometry(sec)
            dp_grav = rho_h * GRAVITY * elev_m

            if 0.0 < x_g < 1.0 and rho_g and rho_l and mu_g and mu_l:
                g_g = g_tot * x_g
                g_l = g_tot * (1.0 - x_g)
                re_l = g_l * sec.diameter_m / mu_l
                re_g = g_g * sec.diameter_m / mu_g
                f_l = swamee_jain_friction_factor(re_l, sec.roughness_m / sec.diameter_m)
                f_g = swamee_jain_friction_factor(re_g, sec.roughness_m / sec.diameter_m)
                dpdl_l = f_l * (g_l ** 2) / (2.0 * sec.diameter_m * rho_l)
                dpdl_g = f_g * (g_g ** 2) / (2.0 * sec.diameter_m * rho_g)
                if dpdl_g > 0 and dpdl_l > 0:
                    x_lm = math.sqrt(dpdl_l / dpdl_g)
                    if re_l >= 2000 and re_g >= 2000:
                        c_lm = 20.0
                    elif re_l < 2000 and re_g >= 2000:
                        c_lm = 12.0
                    elif re_l >= 2000 and re_g < 2000:
                        c_lm = 10.0
                    else:
                        c_lm = 5.0
                    phi_l2 = 1.0 + (c_lm / x_lm) + (1.0 / (x_lm ** 2))
                    dp_fric = phi_l2 * dpdl_l * length_m
                else:
                    dp_fric = (dpdl_l + dpdl_g) * length_m
            else:
                mu_single = (mu_g if x_g >= 0.5 else mu_l) or snap["mu_mix"] or 1e-5
                re_s = g_tot * sec.diameter_m / mu_single
                f_s = swamee_jain_friction_factor(re_s, sec.roughness_m / sec.diameter_m)
                dp_fric = f_s * (length_m / sec.diameter_m) * (g_tot ** 2) / (2.0 * rho_h)

            dp_fit = 0.0
            if sec.k_minor > 0.0:
                v_h = g_tot / rho_h if rho_h > 0 else 0.0
                dp_fit = sec.k_minor * 0.5 * rho_h * (v_h ** 2)

            dp_sec = dp_fric + dp_grav + dp_fit

        total_sanity_dp += dp_sec
        p_curr_pa = max(10_000.0, p_curr_pa - dp_sec)

    main_dp = main_result.total_dp_pa
    pct_diff = (
        abs(main_dp - total_sanity_dp) / abs(main_dp) * 100.0
        if abs(main_dp) > 1e-6
        else 0.0
    )
    return SanityComparison(
        main_dp_pa=main_dp,
        sanity_dp_pa=total_sanity_dp,
        pct_diff=round(pct_diff, 2),
        exceeds_threshold=pct_diff > threshold_pct,
        threshold_pct=threshold_pct,
        note=(
            f"Sanity band diff = {pct_diff:.1f}% (threshold {threshold_pct:.0f}%)."
        ),
    )


def check_result_invariants(res: SimulationResult) -> list[str]:
    """B7: Check physical & bookkeeping invariants on a solved SimulationResult; return list of violations."""
    violations: list[str] = []
    if not res.success:
        violations.append(f"Simulation failed: {res.error_message}")
        return violations
    if res.outlet_pressure_pa <= 0.0:
        violations.append(f"Outlet pressure <= 0 Pa ({res.outlet_pressure_pa})")

    for n in res.nodes:
        if not (0.0 <= n.liquid_holdup <= 1.0):
            violations.append(f"Holdup out of [0,1] at d={n.distance_m} m: {n.liquid_holdup}")

    for s in res.sections:
        decomp_sum = s.dp_friction_pa + s.dp_gravity_pa + s.dp_accel_pa + s.dp_fitting_pa
        if abs(decomp_sum - s.dp_total_pa) > 1.0:
            violations.append(
                f"Section {s.name}: decomposition sum {decomp_sum:.2f} Pa != total {s.dp_total_pa:.2f} Pa"
            )
        if s.section_type == "Horizontal":
            if s.p_out_pa > s.p_in_pa + 1e-3:
                violations.append(
                    f"Horizontal section {s.name}: pressure increased ({s.p_in_pa:.1f} -> {s.p_out_pa:.1f} Pa)"
                )
            if s.dp_friction_pa < -1e-3:
                violations.append(
                    f"Horizontal section {s.name}: negative friction ({s.dp_friction_pa:.2f} Pa)"
                )
            sec_nodes = [n for n in res.nodes if n.section_index == s.index]
            for a, b in zip(sec_nodes, sec_nodes[1:]):
                if b.pressure_pa > a.pressure_pa + 1e-3:
                    violations.append(
                        f"Horizontal section {s.name}: node pressure increased at d={b.distance_m:.1f} m"
                    )

    if len(res.nodes) < len(res.sections):
        violations.append(
            f"Node count ({len(res.nodes)}) < section count ({len(res.sections)})"
        )
    return violations


def run_all_preset_invariants(
    models: tuple[str, ...] = ("PipeBeggsAndBrills", "TwoFluidPipe", "PipeGray"),
) -> VerificationRow:
    """B7: Check invariants across standard benchmark cases x selected models concurrently."""
    from core.concurrency import run_parallel_jvm_tasks

    cases = _benchmark_cases()
    items = [(pname, base_proj, model) for pname, base_proj in cases.items() for model in models]
    total_runs = len(items)

    def _run_case(item: tuple[str, ProjectConfig, str]) -> list[str]:
        pname, base_proj, model = item
        proj = base_proj.model_copy(deep=True)
        proj.conditions.pipe_model = model  # type: ignore[assignment]
        if model == "PipeGray":
            proj.conditions.thermal_mode = "ISOTHERMAL"
        res = run_pipeline_simulation(proj)
        viols = check_result_invariants(res)
        return [f"{pname} [{model}]: " + "; ".join(viols)] if viols else []

    out_lists, _ = run_parallel_jvm_tasks(items, _run_case, max_workers=4)
    failures: list[str] = [msg for sub in out_lists if sub for msg in sub]

    passed = len(failures) == 0
    return VerificationRow(
        check_id="B7",
        name=f"Preset x Model invariants ({total_runs} runs)",
        passed=passed,
        our_value=f"{total_runs - len(failures)}/{total_runs} passed",
        reference_value=f"{total_runs}/{total_runs} passed",
        pct_diff=0.0 if passed else round(len(failures) / total_runs * 100.0, 2),
        tolerance_note="0 violations",
        details="; ".join(failures[:5]) if failures else "All holdup, monotonic horizontal P, friction>=0, dP balance (<=1 Pa), P_out>0, and node-count invariants passed.",
    )


def run_verification_suite(
    current_project: ProjectConfig | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[list[VerificationRow], MeshConvergenceResult | None, SanityComparison | None]:
    """B8: Run B1-B7 sequentially with optional progress callback and return table + B5/B6 details."""
    steps = [
        ("B1", "Single-phase liquid vs Darcy-Weisbach"),
        ("B2", "Single-phase gas vs isothermal compressible"),
        ("B3", "Hydrostatic vertical water column"),
        ("B4", "Mass conservation & adiabatic JT energy"),
        ("B5", "Mesh convergence (n = 1..50)"),
        ("B6", "Independent homogeneous + Lockhart-Martinelli sanity check"),
        ("B7", "All presets x models invariants"),
    ]
    rows: list[VerificationRow] = []
    mesh_res: MeshConvergenceResult | None = None
    sanity_res: SanityComparison | None = None

    total = len(steps)
    for idx, (cid, label) in enumerate(steps):
        if progress_cb is not None:
            progress_cb(idx, total, f"Running {cid}: {label}...")
        if cid == "B1":
            rows.append(benchmark_b1_liquid_darcy())
        elif cid == "B2":
            rows.append(benchmark_b2_gas_compressible())
        elif cid == "B3":
            rows.append(benchmark_b3_hydrostatic())
        elif cid == "B4":
            rows.append(benchmark_b4_mass_and_adiabatic_energy())
        elif cid == "B5":
            target = current_project or _benchmark_cases()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
            mesh_res = run_mesh_convergence(target)
            rows.append(
                VerificationRow(
                    check_id="B5",
                    name="Mesh convergence (n = 1, 2, 5, 10, 20, 50)",
                    passed=mesh_res.converged_below_0_5_pct and len(mesh_res.points) == 6,
                    our_value=f"Recommended n={mesh_res.recommended_n}",
                    reference_value="< 0.5% step change",
                    pct_diff=round(mesh_res.points[-1].rel_change_pct, 3) if mesh_res.points and mesh_res.points[-1].rel_change_pct is not None else None,
                    tolerance_note="< 0.5%",
                    details=mesh_res.note,
                )
            )
        elif cid == "B6":
            target = current_project or _benchmark_cases()["Light Hydrocarbon Mix (C1-C2-C3-nC5)"]
            sanity_res = run_independent_sanity_check(target)
            warn_txt = (
                f" [WARNING: exceeds {sanity_res.threshold_pct:.0f}% sanity band]"
                if sanity_res.exceeds_threshold
                else " [Within sanity band]"
            )
            rows.append(
                VerificationRow(
                    check_id="B6",
                    name="Independent sanity band (Homogeneous + L-M)",
                    passed=(sanity_res.main_dp_pa > 0.0 and sanity_res.sanity_dp_pa > 0.0),
                    our_value=f"{sanity_res.main_dp_pa/1e5:.4f} bar",
                    reference_value=f"{sanity_res.sanity_dp_pa/1e5:.4f} bar (sanity)",
                    pct_diff=sanity_res.pct_diff,
                    tolerance_note=f"Warn > {sanity_res.threshold_pct:.0f}%",
                    details=f"{sanity_res.disclaimer}{warn_txt}",
                )
            )
        elif cid == "B7":
            rows.append(run_all_preset_invariants())

    if progress_cb is not None:
        progress_cb(total, total, "Verification complete.")
    return rows, mesh_res, sanity_res
