"""Gas hydrate equilibrium, water dew point, free-water gating, inhibitor partitioning & case envelope.

Thermodynamic hydrate equilibrium curves (`hydrateEquilibriumLine`), water dew-point curves
(`waterDewPointLine` / `waterDewPointTemperatureFlash`), node hydrate dissociation points
(`hydrateFormationTemperature`), salt (`Na+`/`Cl-`) depression, MEG/methanol/ethanol dosing
(`hydrateInhibitorConcentration`), iterative phase partitioning flashes, and isenthalpic blowdown JT checks
(`PHflash`) execute inside NeqSim using `SystemSrkCPAstatoil`.

All calculations first normalize the user composition into canonical mole basis via
`convert_fluid_to_mol_basis`, ensuring invariance across `mol%`, `mass%`, and `flow` inputs.
Empirical cross-checks (Hammerschmidt 1934, Nielsen-Bucklin 1983) and KHI/AA mass rates run outside NeqSim.
"""

from __future__ import annotations

import math

import jpype
from pydantic import BaseModel, Field

from core.fluids import build_neqsim_fluid, convert_fluid_to_mol_basis, get_jneqsim
from core.logging_config import get_logger
from core.results import ComponentSpec, FluidConfig, NodeProfilePoint, ProjectConfig, SimulationResult

logger = get_logger(__name__)

HYDRATE_FORMERS = {
    "methane",
    "ethane",
    "propane",
    "i-butane",
    "n-butane",
    "CO2",
    "H2S",
    "nitrogen",
}

_INH_MOLAR_MASS = {
    "MEG": 62.068,
    "methanol": 32.042,
    "ethanol": 46.069,
}

# Hammerschmidt (1934) empirical K_H in DeltaT[K] = K_H * W / (M * (100 - W))
# Literature constants: methanol/ethanol 1297.2 C*g/mol (2335 degF*lb/lbmol); glycols ~1222-1500 depending on source.
_HAMMERSCHMIDT_K_C = {
    "methanol": 1297.2,
    "ethanol": 1297.2,
    "MEG": 1500.0,
}

# Literature validity bounds (wt% in aqueous phase) for Hammerschmidt (1934)
_HAMMERSCHMIDT_MAX_WT = {
    "methanol": 25.0,
    "ethanol": 25.0,
    "MEG": 70.0,
}


class HydrateCurvePoint(BaseModel):
    """Single pressure-temperature point on a CPA phase/hydrate boundary."""

    pressure_pa: float
    temperature_k: float


class HydrateNodeRisk(BaseModel):
    """Hydrate equilibrium, water dew point, free-water gate, and subcooling along distance."""

    distance_m: float
    pressure_pa: float
    temperature_k: float
    t_hyd_uninhibited_k: float | None = None
    water_dew_point_k: float | None = None
    wdp_margin_k: float | None = None
    free_water_present: bool = False
    water_condensing: bool = False
    aq_phase_frac_cpa: float = 0.0
    subcooling_k: float = 0.0
    margin_k: float = 0.0
    at_risk: bool = False


class InhibitorDosingResult(BaseModel):
    """Basis-invariant inhibitor requirement & dual-state (worst node + inlet) partitioning."""

    inhibitor_type: str
    target_temp_k: float
    target_pressure_pa: float
    required_depression_k: float
    aqueous_wt_pct_neqsim: float | None = None
    aqueous_wt_pct_hammerschmidt: float | None = None
    aqueous_wt_pct_nielsen_bucklin: float | None = None
    gas_loss_pct: float = 0.0
    oil_loss_pct: float = 0.0
    gas_loss_pct_worst: float = 0.0
    oil_loss_pct_worst: float = 0.0
    gas_loss_pct_inlet: float = 0.0
    oil_loss_pct_inlet: float = 0.0
    governing_loss_state: str = "Worst Node"
    water_mass_flow_kg_h: float = 0.0
    neat_inhibitor_kg_h: float | None = 0.0
    lean_inhibitor_kg_h: float | None = 0.0
    khi_dosage_ppm: float | None = None
    unreachable_error: str | None = None
    validity_warning: str | None = None
    nielsen_bucklin_note: str | None = None
    note: str = ""
    computed_outside_neqsim_notes: list[str] = Field(default_factory=list)


class BlowdownHydrateCheck(BaseModel):
    """Isenthalpic (PHflash) and isentropic (PSflash) blowdown JT hydrate risk check."""

    inlet_pressure_pa: float
    inlet_temperature_k: float
    blowdown_pressure_pa: float
    blowdown_temperature_k: float
    t_hyd_at_blowdown_k: float | None = None
    subcooling_k: float | None = None
    at_risk: bool = False
    evaluated: bool = True
    status: str = "SAFE"  # "RISK" | "SAFE" | "NOT_EVALUATED"
    below_min_material_temp: bool = False
    min_material_temp_c: float | None = None
    initial_state: str = "Inlet"
    isentropic_temperature_k: float | None = None
    isentropic_subcooling_k: float | None = None
    isentropic_at_risk: bool = False
    note: str = ""


class HydrateAnalysisResult(BaseModel):
    """Complete pipeline hydrate equilibrium, water dew point, dosing, and blowdown check."""

    available: bool = True
    unavailable_reason: str | None = None
    hydrates_possible: bool = True
    hydrates_status_message: str = ""
    eos_used_for_hydrate: str = "CPA (SystemSrkCPAstatoil)"
    curve_uninhibited: list[HydrateCurvePoint] = Field(default_factory=list)
    curve_with_salt: list[HydrateCurvePoint] = Field(default_factory=list)
    water_dew_point_curve: list[HydrateCurvePoint] = Field(default_factory=list)
    node_risks: list[HydrateNodeRisk] = Field(default_factory=list)
    min_wdp_margin_k: float | None = None
    worst_wdp_k: float | None = None
    max_subcooling_k: float = 0.0
    min_margin_k: float = 0.0
    worst_node_distance_m: float = 0.0
    worst_node_temp_k: float = 0.0
    worst_node_pressure_pa: float = 0.0
    worst_t_hyd_k: float = 0.0
    salinity_depression_k: float = 0.0
    dosing: InhibitorDosingResult | None = None
    blowdown: BlowdownHydrateCheck | None = None
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class HydrateEnvelopeCaseRow(BaseModel):
    """Per-operating-case hydrate & dosing summary."""

    case_name: str
    success: bool = True
    hydrates_possible: bool = False
    min_temp_k: float = 0.0
    water_mass_flow_kg_h: float = 0.0
    min_margin_k: float = 0.0
    min_wdp_margin_k: float | None = None
    required_aq_wt_pct: float = 0.0
    lean_inhibitor_kg_h: float = 0.0
    status: str = ""


class HydrateEnvelopeResult(BaseModel):
    """Governing operating-case hydrate sizing across all operating cases."""

    case_rows: list[HydrateEnvelopeCaseRow] = Field(default_factory=list)
    governing_case_name: str = ""
    governing_analysis: HydrateAnalysisResult | None = None
    computed_outside_neqsim: bool = True


def _has_water_and_formers(mol_fluid: FluidConfig) -> tuple[bool, bool]:
    """Return (has_water, has_hydrate_former) from canonical mole-basis FluidConfig."""
    has_water = any(c.name.lower() == "water" and c.amount > 1e-10 for c in mol_fluid.components)
    has_former = any(c.name in HYDRATE_FORMERS and c.amount > 1e-8 for c in mol_fluid.components)
    return has_water, has_former


def _build_hydrate_cpa_fluid(
    mol_fluid_cfg: FluidConfig,
    temperature_k: float,
    pressure_pa: float,
    extra_inhibitor_moles: tuple[str, float] | None = None,
    include_salt: bool = True,
    hydrate_check: bool = True,
):
    """Build a SystemSrkCPAstatoil fluid from canonical mol% config."""
    cpa_cfg = mol_fluid_cfg.model_copy(deep=True)
    cpa_cfg.eos = "CPA"
    cpa_cfg.basis = "mol%"
    cpa_cfg.water_spec_mode = "components"
    cpa_cfg.water_spec_value = 0.0
    if not include_salt:
        cpa_cfg.salinity_wt_pct = 0.0
    if extra_inhibitor_moles is not None:
        inh_name, inh_amt_mol = extra_inhibitor_moles
        cpa_cfg.components = [c for c in cpa_cfg.components if c.name != inh_name]
        if inh_amt_mol > 0.0:
            cpa_cfg.components.append(ComponentSpec(name=inh_name, amount=float(inh_amt_mol)))
    f = build_neqsim_fluid(
        cpa_cfg,
        temperature_k,
        pressure_pa,
        apply_salinity=bool(include_salt and cpa_cfg.salinity_wt_pct > 0.0),
    )
    if hydrate_check:
        f.setHydrateCheck(True)
    return f


def compute_hammerschmidt_wt_pct(inhibitor_type: str, delta_t_k: float) -> float | None:
    """Classical Hammerschmidt (1934) aqueous inhibitor wt% (computed outside NeqSim)."""
    if delta_t_k <= 0.0 or inhibitor_type not in _INH_MOLAR_MASS:
        return 0.0 if inhibitor_type in _INH_MOLAR_MASS else None
    mw = _INH_MOLAR_MASS[inhibitor_type]
    kh = _HAMMERSCHMIDT_K_C[inhibitor_type]
    wt = (100.0 * delta_t_k * mw) / (kh + delta_t_k * mw)
    return min(95.0, max(0.0, wt))


def compute_lean_inhibitor_mass_rate(
    w: float,
    y: float,
    mw_kg_h: float,
    k: float = 1.0,
) -> tuple[float, float]:
    """Equation E1: exact lean & neat inhibitor mass rates accounting for water in the lean stream.

    m_lean = w * m_w / (k * y * (1 - w) - w * (1 - y)),  m_neat = y * m_lean
    where w = required aqueous inhibitor mass fraction, y = lean inhibitor mass fraction purity,
    mw_kg_h = free water mass flow rate (kg/h), and k = fraction of inhibitor remaining in aqueous phase.
    Raises ValueError when denominator <= 0 (target concentration unreachable with given purity y and retention k).
    """
    if w <= 0.0 or mw_kg_h <= 0.0:
        return 0.0, 0.0
    if y <= 0.0 or y > 1.0:
        raise ValueError(f"Lean inhibitor purity y={y:.4f} is invalid (must satisfy 0 < y <= 1.0).")
    if w >= 1.0:
        raise ValueError(f"Target aqueous inhibitor fraction w={w:.4f} >= 1.0 is unreachable.")
    if k <= 0.0:
        raise ValueError(f"Aqueous inhibitor retention k={k:.4f} <= 0 makes target w={w*100:.1f} wt% unreachable.")
    denom = k * y * (1.0 - w) - w * (1.0 - y)
    if denom <= 0.0:
        raise ValueError(
            f"Target aqueous concentration ({w * 100.0:.2f} wt%) is unreachable with lean purity "
            f"{y * 100.0:.2f} wt% and aqueous retention k={k * 100.0:.2f}% (denominator={denom:.5f} <= 0)."
        )
    m_lean = (w * mw_kg_h) / denom
    m_neat = y * m_lean
    return m_lean, m_neat


def hammerschmidt_delta_t_from_wt(inhibitor_type: str, wt_pct: float) -> float | None:
    """Inverse Hammerschmidt (1934) dT [K] for a given aqueous inhibitor wt%."""
    if wt_pct <= 0.0 or inhibitor_type not in _INH_MOLAR_MASS:
        return 0.0 if inhibitor_type in _INH_MOLAR_MASS else None
    w = min(98.0, float(wt_pct))
    mw = _INH_MOLAR_MASS[inhibitor_type]
    kh = _HAMMERSCHMIDT_K_C[inhibitor_type]
    return (kh * w) / max(1e-6, mw * (100.0 - w))


def compute_nielsen_bucklin_wt_pct(inhibitor_type: str, delta_t_k: float) -> float | None:
    """Nielsen-Bucklin (1983) osmotic correlation (-72 ln x_w); methanol only."""
    if inhibitor_type != "methanol":
        return None
    if delta_t_k <= 0.0:
        return 0.0
    mw = _INH_MOLAR_MASS["methanol"]
    x_w = math.exp(-delta_t_k / 72.0)
    x_inh = max(0.0, 1.0 - x_w)
    mass_inh = x_inh * mw
    mass_w = x_w * 18.015
    denom = mass_inh + mass_w
    return min(98.0, (100.0 * mass_inh / denom) if denom > 0 else 0.0)


def _extract_cpa_pt_line(fluid_cpa, method_name: str, p_min_bar: float, p_max_bar: float) -> list[HydrateCurvePoint]:
    """Run NeqSim ThermodynamicOperations line trace (`data[0]=T_K`, `data[1]=P_bara` verified)."""
    jneqsim = get_jneqsim()
    ops = jneqsim.thermodynamicoperations.ThermodynamicOperations(fluid_cpa)
    getattr(ops, method_name)(float(max(1.5, p_min_bar)), float(max(p_min_bar + 5.0, p_max_bar)))
    data = ops.getData()
    if data is None or len(data) < 2 or len(data[0]) == 0:
        return []
    # Runtime-verified order in NeqSim 3.30.0: data[0] = T [K], data[1] = P [bara]
    t_list = [float(v) for v in data[0]]
    p_list = [float(v) for v in data[1]]

    pts = [
        HydrateCurvePoint(pressure_pa=p * 100_000.0, temperature_k=t)
        for p, t in zip(p_list, t_list)
        if math.isfinite(p) and math.isfinite(t) and 150.0 <= t <= 550.0 and p > 0.0
    ]
    pts.sort(key=lambda pt: pt.pressure_pa)
    return pts


def _interp_t_curve(curve: list[HydrateCurvePoint], p_pa: float) -> float | None:
    """Linearly interpolate T(P) inside curve bounds; return None outside bounds (no silent clamping)."""
    if not curve or p_pa < curve[0].pressure_pa - 100.0 or p_pa > curve[-1].pressure_pa + 100.0:
        return None
    if abs(p_pa - curve[0].pressure_pa) <= 100.0:
        return curve[0].temperature_k
    if abs(p_pa - curve[-1].pressure_pa) <= 100.0:
        return curve[-1].temperature_k
    for i in range(len(curve) - 1):
        p1, t1 = curve[i].pressure_pa, curve[i].temperature_k
        p2, t2 = curve[i + 1].pressure_pa, curve[i + 1].temperature_k
        if p1 <= p_pa <= p2:
            frac = (p_pa - p1) / max(1e-6, p2 - p1)
            return t1 + frac * (t2 - t1)
    return None


def _solve_partitioning_at_state(
    mol_fluid_cfg: FluidConfig,
    temperature_k: float,
    pressure_pa: float,
    inh_type: str,
    target_aq_wt_pct: float,
    include_salt: bool = True,
) -> tuple[float, float, float]:
    """Solve exact inhibitor partitioning (aq_kept_pct, gas_loss_pct, oil_loss_pct) at target aq wt%.

    Iterates inhibitor moles until the flashed free aqueous phase hits `target_aq_wt_pct`, or falls back
    cleanly to vapor-phase flash if water evaporates completely at high inlet temperature.
    """
    from neqsim.thermo import TPflash

    if target_aq_wt_pct <= 1e-6:
        return 100.0, 0.0, 0.0

    # Total water moles in normalized 100-mol canonical feed
    f_base = _build_hydrate_cpa_fluid(mol_fluid_cfg, temperature_k, pressure_pa, include_salt=include_salt, hydrate_check=False)
    f_base.init(0)
    n_w_mol = 0.0
    for i in range(int(f_base.getNumberOfComponents())):
        c = f_base.getComponent(i)
        if str(c.getComponentName()).lower() == "water":
            n_w_mol += float(c.getNumberOfmoles())
    if n_w_mol <= 1e-12:
        return 100.0, 0.0, 0.0

    mw_inh = _INH_MOLAR_MASS[inh_type]  # g/mol
    w_t = min(0.95, target_aq_wt_pct / 100.0)
    # Initial stoichiometric guess ignoring gas/oil partitioning
    m_w_g = n_w_mol * 18.01528
    n_inh = (m_w_g * (w_t / max(1e-6, 1.0 - w_t))) / mw_inh

    gas_loss = 0.0
    oil_loss = 0.0
    aq_kept = 100.0

    for _ in range(5):
        f_p = _build_hydrate_cpa_fluid(
            mol_fluid_cfg,
            temperature_k,
            pressure_pa,
            extra_inhibitor_moles=(inh_type, n_inh),
            include_salt=include_salt,
            hydrate_check=False,
        )
        TPflash(f_p)
        f_p.initProperties()

        tot_inh = max(1e-14, float(f_p.getComponent(inh_type).getNumberOfmoles()))
        g_inh = float(f_p.getPhase("gas").getComponent(inh_type).getNumberOfMolesInPhase()) if f_p.hasPhaseType("gas") else 0.0
        o_inh = float(f_p.getPhase("oil").getComponent(inh_type).getNumberOfMolesInPhase()) if f_p.hasPhaseType("oil") else 0.0
        gas_loss = min(99.5, max(0.0, 100.0 * g_inh / tot_inh))
        oil_loss = min(99.5, max(0.0, 100.0 * o_inh / tot_inh))
        aq_kept = max(0.0, 100.0 - gas_loss - oil_loss)

        if not f_p.hasPhaseType("aqueous"):
            break

        aq_ph = f_p.getPhase("aqueous")
        c_inh_aq = aq_ph.getComponent(inh_type)
        x_inh = float(c_inh_aq.getx())
        mw_c = float(c_inh_aq.getMolarMass())
        tot_mass_mol = sum(
            float(aq_ph.getComponent(k).getx()) * float(aq_ph.getComponent(k).getMolarMass())
            for k in range(int(aq_ph.getNumberOfComponents()))
        )
        w_act = ((x_inh * mw_c) / tot_mass_mol) if tot_mass_mol > 0.0 else 0.0
        if abs(w_act - w_t) < 0.0005:
            break
        ratio = (w_t * max(1e-4, 1.0 - w_act)) / (max(1e-6, w_act) * max(1e-4, 1.0 - w_t))
        n_inh = max(1e-9, n_inh * max(0.2, min(5.0, ratio)))

    return aq_kept, gas_loss, oil_loss


def compute_hydrate_analysis(
    project: ProjectConfig,
    sim_result: SimulationResult | None = None,
    blowdown_p_pa: float = 1_000_000.0,
) -> HydrateAnalysisResult:
    """Evaluate water dew point, free-water gating, hydrate risk, inhibitor dosing & blowdown."""
    if sim_result is None or not sim_result.success or not sim_result.nodes:
        return HydrateAnalysisResult(
            available=False,
            hydrates_possible=False,
            unavailable_reason="Run a pipeline simulation first — hydrate dosing requires solved node profiles and mass flow rate.",
        )
    cond = project.conditions
    if cond.pipe_model == "PipeGray" or (sim_result is not None and sim_result.pipe_model == "PipeGray"):
        return HydrateAnalysisResult(
            available=False,
            hydrates_possible=False,
            unavailable_reason="PipeGray runs isothermally in NeqSim and cannot supply realistic thermal profiles for hydrate analysis; re-run with PipeBeggsAndBrills or TwoFluidPipe.",
        )
    try:
        mol_fluid = convert_fluid_to_mol_basis(project.fluid, cond.inlet_temperature_k, cond.inlet_pressure_pa)
    except Exception as exc:
        return HydrateAnalysisResult(available=False, unavailable_reason=f"Invalid fluid composition: {exc}")

    has_water, has_former = _has_water_and_formers(mol_fluid)
    if not has_water:
        return HydrateAnalysisResult(
            available=False,
            hydrates_possible=False,
            unavailable_reason="No water present in fluid composition — hydrate analysis is inactive.",
        )
    if not has_former:
        return HydrateAnalysisResult(
            available=False,
            hydrates_possible=False,
            unavailable_reason="No hydrate-forming guest molecules (C1-C4, CO2, H2S, N2) present in fluid.",
        )

    jneqsim = get_jneqsim()
    from neqsim.thermo import TPflash

    ops_cls = jneqsim.thermodynamicoperations.ThermodynamicOperations
    nodes: list[NodeProfilePoint] = (
        sim_result.nodes if (sim_result is not None and sim_result.success and sim_result.nodes) else []
    )
    all_ps = ([n.pressure_pa for n in nodes] if nodes else [cond.inlet_pressure_pa]) + [float(blowdown_p_pa)]
    p_max_bar = max(120.0, max(all_ps) / 1e5 * 1.25)
    p_min_bar = max(0.5, min(all_ps) / 1e5 * 0.7)

    warnings: list[str] = []
    notes: list[str] = [
        "Hydrate equilibrium P-T line, water dew-point line & inhibitor partitioning computed inside NeqSim CPA (SystemSrkCPAstatoil)."
    ]
    if project.fluid.eos != "CPA":
        notes.append(f"Hydraulics used {project.fluid.eos}; hydrate and water-dew equilibrium evaluated using CPA.")

    # Hydrate equilibrium uses saturated water amount (or 10 mol% aqueous basis) so curve converges cleanly even on trace water
    curve_cfg = mol_fluid.model_copy(deep=True)
    w_tot = sum(c.amount for c in curve_cfg.components if c.name.lower() == "water")
    if w_tot < 2.0:
        curve_cfg.components = [c for c in curve_cfg.components if c.name.lower() != "water"]
        curve_cfg.components.append(ComponentSpec(name="water", amount=10.0))

    f_no_salt = _build_hydrate_cpa_fluid(curve_cfg, cond.inlet_temperature_k, cond.inlet_pressure_pa, include_salt=False)
    curve_pure = _extract_cpa_pt_line(f_no_salt, "hydrateEquilibriumLine", p_min_bar, p_max_bar)
    curve_salt: list[HydrateCurvePoint] = []
    salinity_dep_k = 0.0
    active_curve = curve_pure

    if mol_fluid.salinity_wt_pct > 0.0:
        f_salt = _build_hydrate_cpa_fluid(curve_cfg, cond.inlet_temperature_k, cond.inlet_pressure_pa, include_salt=True)
        curve_salt = _extract_cpa_pt_line(f_salt, "hydrateEquilibriumLine", p_min_bar, p_max_bar)
        if curve_salt:
            active_curve = curve_salt
            t_p = _interp_t_curve(curve_pure, cond.inlet_pressure_pa)
            t_s = _interp_t_curve(curve_salt, cond.inlet_pressure_pa)
            if t_p is not None and t_s is not None:
                salinity_dep_k = max(0.0, t_p - t_s)

    if not active_curve:
        return HydrateAnalysisResult(
            available=False,
            unavailable_reason="NeqSim CPA hydrate equilibrium curve did not converge for this composition.",
        )

    # Trace Water Dew Point Curve on actual user water content
    wdp_curve: list[HydrateCurvePoint] = []
    try:
        f_wdp = _build_hydrate_cpa_fluid(mol_fluid, cond.inlet_temperature_k, cond.inlet_pressure_pa, include_salt=False, hydrate_check=False)
        wdp_curve = _extract_cpa_pt_line(f_wdp, "waterDewPointLine", p_min_bar, p_max_bar)
    except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
        logger.warning("CPA water dew-point line trace failed (%s); falling back to node-level dew-point flashes.", exc)
        warnings.append(f"Water dew-point curve trace failed ({exc}); using per-node dew-point flash where possible.")

    sample_pts = nodes if nodes else [
        NodeProfilePoint(
            distance_m=0.0, elevation_m=0.0, section_index=0, section_name="Inlet", section_type="Horizontal",
            pressure_pa=cond.inlet_pressure_pa, temperature_k=cond.inlet_temperature_k, liquid_holdup=0.0,
            flow_regime="SINGLE_PHASE", v_mix_m_s=0.0, v_sg_m_s=0.0, v_sl_m_s=0.0,
            rho_mix_kg_m3=1.0, mu_mix_pa_s=1e-5, n_phases=1,
        )
    ]

    # Sample CPA flash + free-water detection across nodes
    node_risks: list[HydrateNodeRisk] = []
    prev_aq = 0.0
    outside_curve_warned = False
    wdp_flash_failures = 0
    cpa_aq_failures = 0
    for idx_n, n in enumerate(sample_pts):
        t_h = _interp_t_curve(active_curve, n.pressure_pa)
        if t_h is None:
            outside_curve_warned = True
            t_h = active_curve[-1].temperature_k if n.pressure_pa > active_curve[-1].pressure_pa else active_curve[0].temperature_k

        t_wdp = _interp_t_curve(wdp_curve, n.pressure_pa)
        if t_wdp is None:
            try:
                fw_pt = _build_hydrate_cpa_fluid(mol_fluid, n.temperature_k, n.pressure_pa, include_salt=False, hydrate_check=False)
                ops_cls(fw_pt).waterDewPointTemperatureFlash()
                t_wdp_val = float(fw_pt.getTemperature("K"))
                if 150.0 <= t_wdp_val <= 550.0:
                    t_wdp = t_wdp_val
            except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
                wdp_flash_failures += 1
                logger.warning("Node CPA water dew-point flash failed at %.1f m: %s", n.distance_m, exc)
                t_wdp = None

        # Verify CPA aqueous phase fraction cleanly at node
        aq_frac = float(n.phase_frac_aq)
        if project.fluid.eos != "CPA" or aq_frac <= 1e-8:
            try:
                f_nd = _build_hydrate_cpa_fluid(mol_fluid, n.temperature_k, n.pressure_pa, include_salt=True, hydrate_check=False)
                TPflash(f_nd)
                f_nd.initProperties()
                aq_frac = float(f_nd.getPhase("aqueous").getBeta()) if f_nd.hasPhaseType("aqueous") else 0.0
            except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
                cpa_aq_failures += 1
                logger.warning("Node CPA free-water check failed at %.1f m: %s", n.distance_m, exc)

        condensing = (idx_n > 0 and aq_frac > prev_aq + 1e-6) or (t_wdp is not None and n.temperature_k <= t_wdp + 0.1)
        free_water = (aq_frac > 1e-8) or condensing
        prev_aq = aq_frac

        wdp_margin = (n.temperature_k - t_wdp) if t_wdp is not None else None
        subcool = t_h - n.temperature_k
        margin = n.temperature_k - t_h
        node_risks.append(
            HydrateNodeRisk(
                distance_m=n.distance_m,
                pressure_pa=n.pressure_pa,
                temperature_k=n.temperature_k,
                t_hyd_uninhibited_k=t_h,
                water_dew_point_k=t_wdp,
                wdp_margin_k=wdp_margin,
                free_water_present=free_water,
                water_condensing=condensing,
                aq_phase_frac_cpa=aq_frac,
                subcooling_k=subcool,
                margin_k=margin,
                at_risk=bool(free_water and (margin < project.hydrate_design_margin_k)),
            )
        )

    if outside_curve_warned:
        warnings.append("One or more pressures fell outside the traced hydrate equilibrium curve; boundary points used.")
    if wdp_flash_failures > 0:
        warnings.append(
            f"CPA water dew-point point flash failed at {wdp_flash_failures} node(s); WDP margin omitted where missing."
        )
    if cpa_aq_failures > 0:
        warnings.append(
            f"CPA free-water verification flash failed at {cpa_aq_failures} node(s); hydraulic model aq_frac retained."
        )

    free_nodes = [r for r in node_risks if r.free_water_present]
    wdp_margins = [r.wdp_margin_k for r in node_risks if r.wdp_margin_k is not None]
    min_wdp_margin = min(wdp_margins) if wdp_margins else None
    worst_wdp_node = min([r for r in node_risks if r.water_dew_point_k is not None], key=lambda r: r.wdp_margin_k or 0.0, default=None)

    if not free_nodes:
        # Hydrates not possible because no free aqueous water forms anywhere along line
        coldest = min(node_risks, key=lambda r: r.temperature_k)
        status_msg = (
            f"Hydrates not possible: no free water (min T = {coldest.temperature_k - 273.15:.1f} C"
            + (f", dew-point margin = {min_wdp_margin:+.1f} K" if min_wdp_margin is not None else "")
            + ")."
        )
        return HydrateAnalysisResult(
            available=True,
            hydrates_possible=False,
            hydrates_status_message=status_msg,
            curve_uninhibited=curve_pure,
            curve_with_salt=curve_salt,
            water_dew_point_curve=wdp_curve,
            node_risks=node_risks,
            min_wdp_margin_k=min_wdp_margin,
            worst_wdp_k=worst_wdp_node.water_dew_point_k if worst_wdp_node else None,
            max_subcooling_k=0.0,
            min_margin_k=coldest.margin_k,
            worst_node_distance_m=coldest.distance_m,
            worst_node_temp_k=coldest.temperature_k,
            worst_node_pressure_pa=coldest.pressure_pa,
            worst_t_hyd_k=coldest.t_hyd_uninhibited_k or 0.0,
            salinity_depression_k=salinity_dep_k,
            dosing=None,
            blowdown=None,
            warnings=warnings,
            notes=notes + [status_msg],
        )

    worst = min(free_nodes, key=lambda r: r.margin_k)
    # Direct exact NeqSim point check at governing wetted node
    try:
        f_worst = _build_hydrate_cpa_fluid(curve_cfg, worst.temperature_k, worst.pressure_pa, include_salt=True)
        ops_cls(f_worst).hydrateFormationTemperature()
        t_hyd_exact = float(f_worst.getTemperature("K"))
        if 150.0 <= t_hyd_exact <= 360.0:
            worst.t_hyd_uninhibited_k = t_hyd_exact
            worst.subcooling_k = t_hyd_exact - worst.temperature_k
            worst.margin_k = worst.temperature_k - t_hyd_exact
            worst.at_risk = worst.margin_k < project.hydrate_design_margin_k
    except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
        logger.warning("CPA exact hydrateFormationTemperature refinement skipped at governing node: %s", exc)
        msg = (
            f"CPA-exact hydrate refinement skipped at governing node ({exc}); "
            "curve screening value used for T_hyd and margin."
        )
        warnings.append(msg)
        notes.append(msg)

    if worst.subcooling_k > 0.0:
        t_hyd_str = f"{worst.t_hyd_uninhibited_k - 273.15:.1f} C" if worst.t_hyd_uninhibited_k is not None else "N/A"
        warnings.append(
            f"Hydrate risk detected (free water present): worst wetted node ({worst.temperature_k - 273.15:.1f} C at {worst.pressure_pa/1e5:.1f} bar) "
            f"is {worst.subcooling_k:.1f} K inside the hydrate zone (T_hyd={t_hyd_str})."
        )
    elif worst.margin_k < project.hydrate_design_margin_k:
        warnings.append(
            f"Hydrate design margin violated (free water present): minimum margin is {worst.margin_k:.1f} K vs required {project.hydrate_design_margin_k:.1f} K."
        )

    # Aqueous water mass flow: evaluate governing node AND largest free-water rate along line
    mass_flow_kg_s = float(sim_result.mass_flow_kg_s)
    water_mass_kg_h = 0.0
    sample_states: list[tuple[float, float, float]] = [(worst.distance_m, worst.temperature_k, worst.pressure_pa)]
    if len(nodes) > 1:
        coldest_node = min(nodes, key=lambda n: n.temperature_k)
        sample_states.append((coldest_node.distance_m, coldest_node.temperature_k, coldest_node.pressure_pa))
        sample_states.append((nodes[-1].distance_m, nodes[-1].temperature_k, nodes[-1].pressure_pa))
    seen_nd: set[float] = set()
    for d_nd, t_nd, p_nd in sample_states:
        if d_nd in seen_nd:
            continue
        seen_nd.add(d_nd)
        try:
            f_aq = _build_hydrate_cpa_fluid(mol_fluid, t_nd, p_nd, include_salt=True, hydrate_check=False)
            TPflash(f_aq)
            f_aq.initProperties()
            if f_aq.hasPhaseType("aqueous"):
                tot_kg = float(f_aq.getTotalNumberOfMoles()) * float(f_aq.getMolarMass("kg/mol"))
                aq_ph = f_aq.getPhase("aqueous")
                aq_kg = float(aq_ph.getNumberOfMolesInPhase()) * float(aq_ph.getMolarMass("kg/mol"))
                if tot_kg > 0:
                    water_mass_kg_h = max(water_mass_kg_h, mass_flow_kg_s * (aq_kg / tot_kg) * 3600.0)
        except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            logger.warning("CPA aqueous mass-flow flash failed at %.1f m: %s", d_nd, exc)
            warnings.append(f"CPA aqueous mass-flow calculation failed at {d_nd:.0f} m ({exc}).")

    # Inhibitor dosing
    target_t_k = worst.temperature_k - project.hydrate_design_margin_k
    req_dep_k = max(0.0, (worst.t_hyd_uninhibited_k or 0.0) - target_t_k)
    inh_type = project.inhibitor_type

    if inh_type == "KHI/AA":
        khi_kg_h = water_mass_kg_h * (project.khi_dosage_ppm / 1e6)
        dosing = InhibitorDosingResult(
            inhibitor_type="KHI/AA",
            target_temp_k=target_t_k,
            target_pressure_pa=worst.pressure_pa,
            required_depression_k=req_dep_k,
            khi_dosage_ppm=project.khi_dosage_ppm,
            water_mass_flow_kg_h=water_mass_kg_h,
            neat_inhibitor_kg_h=khi_kg_h,
            lean_inhibitor_kg_h=khi_kg_h,
            note="KHI/AA dosage is concentration-based (ppm in water); thermodynamic dT curve not applicable.",
            computed_outside_neqsim_notes=["KHI/AA mass rate computed outside NeqSim from aqueous water flow and ppm target."],
        )
    else:
        wt_neqsim: float | None = None
        if req_dep_k > 0.0:
            try:
                f_inh = _build_hydrate_cpa_fluid(
                    curve_cfg, target_t_k, worst.pressure_pa, extra_inhibitor_moles=(inh_type, 0.05), include_salt=True
                )
                ops_cls(f_inh).hydrateInhibitorConcentration(inh_type, float(target_t_k))
                if f_inh.hasPhaseType("aqueous"):
                    aq_ph = f_inh.getPhase("aqueous")
                    c_inh = aq_ph.getComponent(inh_type)
                    x_inh = float(c_inh.getx())
                    mw_inh = float(c_inh.getMolarMass())
                    tot_mass_mol = sum(
                        float(aq_ph.getComponent(k).getx()) * float(aq_ph.getComponent(k).getMolarMass())
                        for k in range(int(aq_ph.getNumberOfComponents()))
                    )
                    wt_neqsim = (100.0 * (x_inh * mw_inh) / tot_mass_mol) if tot_mass_mol > 0.0 else 0.0
            except Exception as exc:
                warnings.append(f"NeqSim hydrateInhibitorConcentration({inh_type}) failed cleanly ({exc}); refer to cross-check.")
        else:
            wt_neqsim = 0.0

        wt_ham = compute_hammerschmidt_wt_pct(inh_type, req_dep_k)
        wt_nb = compute_nielsen_bucklin_wt_pct(inh_type, req_dep_k)
        use_wt = wt_neqsim if wt_neqsim is not None else (wt_ham or 0.0)

        # Hammerschmidt validity & NeqSim divergence checks
        val_msgs: list[str] = []
        max_ham_wt = _HAMMERSCHMIDT_MAX_WT.get(inh_type, 25.0)
        if wt_ham is not None and wt_ham > max_ham_wt:
            val_msgs.append(
                f"Hammerschmidt (1934) cross-check ({wt_ham:.1f} wt%) exceeds literature limit "
                f"({max_ham_wt:.0f} wt% max for {inh_type}); rely on NeqSim CPA."
            )
        if wt_neqsim is not None and wt_ham is not None and req_dep_k > 0.0:
            dt_ham_at_neq = hammerschmidt_delta_t_from_wt(inh_type, wt_neqsim)
            if dt_ham_at_neq is not None and abs(dt_ham_at_neq - req_dep_k) > 2.0:
                val_msgs.append(
                    f"Hammerschmidt (dT={dt_ham_at_neq:.1f} K at {wt_neqsim:.1f} wt%) diverges from "
                    f"NeqSim CPA (dT={req_dep_k:.1f} K) by {abs(dt_ham_at_neq - req_dep_k):.1f} K (> 2 K)."
                )
        val_warn_str = " ".join(val_msgs) if val_msgs else None
        if val_warn_str:
            warnings.append(val_warn_str)
        nb_note = (
            None
            if inh_type == "methanol"
            else "Nielsen-Bucklin (1983) -72*ln(x_w) applies to methanol only; omitted for non-methanol inhibitors."
        )

        # Solve basis-invariant inhibitor partitioning at (a) worst node and (b) inlet state
        aq_kept_w, g_loss_w, o_loss_w = _solve_partitioning_at_state(
            mol_fluid, worst.temperature_k, worst.pressure_pa, inh_type, use_wt, include_salt=True
        )
        aq_kept_in, g_loss_in, o_loss_in = _solve_partitioning_at_state(
            mol_fluid, cond.inlet_temperature_k, cond.inlet_pressure_pa, inh_type, use_wt, include_salt=True
        )
        # Governing split: higher combined gas+oil loss (smaller aqueous retention)
        if aq_kept_in < aq_kept_w:
            gov_aq_kept, g_loss, o_loss, gov_lbl = aq_kept_in, g_loss_in, o_loss_in, "Inlet"
        else:
            gov_aq_kept, g_loss, o_loss, gov_lbl = aq_kept_w, g_loss_w, o_loss_w, "Worst Node"

        w_req = max(0.0, use_wt / 100.0)
        y_lean = project.lean_inhibitor_wt_pct / 100.0
        k_aq = max(0.0, gov_aq_kept / 100.0)
        neat_kg_h: float | None = 0.0
        lean_kg_h: float | None = 0.0
        unreach_err: str | None = None
        if w_req > 0.0:
            try:
                lean_kg_h, neat_kg_h = compute_lean_inhibitor_mass_rate(
                    w=w_req, y=y_lean, mw_kg_h=water_mass_kg_h, k=k_aq
                )
            except ValueError as exc:
                lean_kg_h = None
                neat_kg_h = None
                unreach_err = str(exc)
                warnings.append(unreach_err)

        dosing = InhibitorDosingResult(
            inhibitor_type=inh_type,
            target_temp_k=target_t_k,
            target_pressure_pa=worst.pressure_pa,
            required_depression_k=req_dep_k,
            aqueous_wt_pct_neqsim=wt_neqsim,
            aqueous_wt_pct_hammerschmidt=wt_ham,
            aqueous_wt_pct_nielsen_bucklin=wt_nb,
            gas_loss_pct=g_loss,
            oil_loss_pct=o_loss,
            gas_loss_pct_worst=g_loss_w,
            oil_loss_pct_worst=o_loss_w,
            gas_loss_pct_inlet=g_loss_in,
            oil_loss_pct_inlet=o_loss_in,
            governing_loss_state=gov_lbl,
            water_mass_flow_kg_h=water_mass_kg_h,
            neat_inhibitor_kg_h=neat_kg_h,
            lean_inhibitor_kg_h=lean_kg_h,
            unreachable_error=unreach_err,
            validity_warning=val_warn_str,
            nielsen_bucklin_note=nb_note,
            note="Inhibitor aqueous concentration & dual-state (worst node + inlet) phase split solved in NeqSim CPA (mol-basis invariant).",
            computed_outside_neqsim_notes=[
                "Hammerschmidt (1934) & Nielsen-Bucklin (1983, methanol only) cross-checks computed outside NeqSim.",
                "Lean vs neat injection scaling uses water flow & governing gas/oil loss split outside NeqSim.",
            ],
        )

    # Isenthalpic (PHflash) & isentropic (PSflash) blowdown JT bounds
    # Prefer cold shut-in initial state (ambient T, settle-out P) when available; otherwise inlet state.
    from core.standards import get_material_grades

    grades = get_material_grades()
    mat_min_c = grades[project.design_basis.material_grade].min_temp_c if project.design_basis.material_grade in grades else -29.0
    bd_init_p_pa = float(project.shutin_settle_pressure_pa) if project.shutin_settle_pressure_pa else cond.inlet_pressure_pa
    bd_init_t_k = min(cond.inlet_temperature_k, cond.ambient_temperature_k) if project.shutin_settle_pressure_pa else cond.inlet_temperature_k
    bd_init_lbl = "Cold shut-in (min T, settle-out P)" if project.shutin_settle_pressure_pa else "Inlet state"

    blowdown: BlowdownHydrateCheck | None = None
    try:
        bd_p_pa = max(101_325.0, min(float(blowdown_p_pa), bd_init_p_pa))
        f_bd = _build_hydrate_cpa_fluid(mol_fluid, bd_init_t_k, bd_init_p_pa, include_salt=True, hydrate_check=False)
        TPflash(f_bd)
        f_bd.initProperties()
        h_in_j_mol = float(f_bd.getEnthalpy("J/mol"))
        s_in_j_molk = float(f_bd.getEntropy("J/molK"))

        f_bd.setPressure(bd_p_pa / 100_000.0, "bara")
        ops_cls(f_bd).PHflash(h_in_j_mol, "J/mol")
        t_bd_k = float(f_bd.getTemperature("K"))

        t_isen_k: float | None = None
        try:
            f_isen = _build_hydrate_cpa_fluid(mol_fluid, bd_init_t_k, bd_init_p_pa, include_salt=True, hydrate_check=False)
            f_isen.setPressure(bd_p_pa / 100_000.0, "bara")
            ops_cls(f_isen).PSflash(s_in_j_molk, "J/molK")
            t_cand = float(f_isen.getTemperature("K"))
            if 100.0 <= t_cand <= 600.0 and math.isfinite(t_cand):
                t_isen_k = t_cand
        except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            logger.debug("Optional isentropic PSflash blowdown check failed: %s", exc, exc_info=True)
            t_isen_k = None

        t_hyd_bd = _interp_t_curve(active_curve, bd_p_pa)
        bd_sub = (t_hyd_bd - t_bd_k) if t_hyd_bd is not None else None
        isen_sub = (t_hyd_bd - t_isen_k) if (t_hyd_bd is not None and t_isen_k is not None) else None
        if t_hyd_bd is None:
            bd_eval = False
            bd_status = "NOT_EVALUATED"
            ph_risk = False
            ps_risk = False
            warnings.append(
                f"Blowdown hydrate risk NOT EVALUATED at {bd_p_pa/1e5:.2f} bar: pressure lies outside the CPA hydrate curve."
            )
        else:
            bd_eval = True
            ph_risk = bool(bd_sub is not None and bd_sub > -project.hydrate_design_margin_k)
            ps_risk = bool(isen_sub is not None and isen_sub > -project.hydrate_design_margin_k)
            bd_status = "RISK" if (ph_risk or ps_risk) else "SAFE"

        t_min_bd_c = (min(t_bd_k, t_isen_k) if t_isen_k is not None else t_bd_k) - 273.15
        below_mdmt = t_min_bd_c < mat_min_c
        if below_mdmt:
            warnings.append(
                f"Blowdown temperature ({t_min_bd_c:.1f} C) is BELOW material minimum design temperature "
                f"({mat_min_c:.1f} C for {project.design_basis.material_grade}) — brittle-fracture / LTCS check required!"
            )

        isen_txt = (
            f"; isentropic PSflash T_isen={t_isen_k - 273.15:.1f} C (retained gas bound)"
            if t_isen_k is not None
            else ""
        )
        blowdown = BlowdownHydrateCheck(
            inlet_pressure_pa=bd_init_p_pa,
            inlet_temperature_k=bd_init_t_k,
            blowdown_pressure_pa=bd_p_pa,
            blowdown_temperature_k=t_bd_k,
            t_hyd_at_blowdown_k=t_hyd_bd,
            subcooling_k=bd_sub,
            at_risk=ph_risk or ps_risk,
            evaluated=bd_eval,
            status=bd_status,
            below_min_material_temp=below_mdmt,
            min_material_temp_c=mat_min_c,
            initial_state=bd_init_lbl,
            isentropic_temperature_k=t_isen_k,
            isentropic_subcooling_k=isen_sub,
            isentropic_at_risk=ps_risk,
            note=f"[{bd_init_lbl}] Isenthalpic PHflash from {bd_init_p_pa/1e5:.1f} to {bd_p_pa/1e5:.1f} bar gives T_JT={t_bd_k-273.15:.1f} C{isen_txt}.",
        )
    except Exception as exc:
        blowdown = BlowdownHydrateCheck(
            inlet_pressure_pa=bd_init_p_pa,
            inlet_temperature_k=bd_init_t_k,
            blowdown_pressure_pa=blowdown_p_pa,
            blowdown_temperature_k=bd_init_t_k,
            evaluated=False,
            status="NOT_EVALUATED",
            min_material_temp_c=mat_min_c,
            initial_state=bd_init_lbl,
            note=f"Blowdown PHflash unavailable: {exc}",
        )

    status_msg = (
        f"Free water present: min hydrate margin {worst.margin_k:+.1f} K at {worst.distance_m:.0f} m "
        f"(design margin {project.hydrate_design_margin_k:.1f} K)."
    )
    return HydrateAnalysisResult(
        available=True,
        hydrates_possible=True,
        hydrates_status_message=status_msg,
        curve_uninhibited=curve_pure,
        curve_with_salt=curve_salt,
        water_dew_point_curve=wdp_curve,
        node_risks=node_risks,
        min_wdp_margin_k=min_wdp_margin,
        worst_wdp_k=worst_wdp_node.water_dew_point_k if worst_wdp_node else None,
        max_subcooling_k=worst.subcooling_k,
        min_margin_k=worst.margin_k,
        worst_node_distance_m=worst.distance_m,
        worst_node_temp_k=worst.temperature_k,
        worst_node_pressure_pa=worst.pressure_pa,
        worst_t_hyd_k=worst.t_hyd_uninhibited_k or 0.0,
        salinity_depression_k=salinity_dep_k,
        dosing=dosing,
        blowdown=blowdown,
        warnings=warnings,
        notes=notes,
    )


def compute_hydrate_envelope(
    project: ProjectConfig,
    cases_envelope,
    base_sim_result: SimulationResult | None = None,
    blowdown_p_pa: float = 1_000_000.0,
) -> HydrateEnvelopeResult:
    """Evaluate hydrate margin and inhibitor demand across EVERY operating case to select governing case."""
    from core.cases import build_project_for_case

    rows: list[HydrateEnvelopeCaseRow] = []
    gov_analysis: HydrateAnalysisResult | None = None
    gov_name = ""
    gov_score = (-1e9, -1e9)  # (lean_kg_h, -min_margin_k) -> largest injection / smallest margin wins

    spec_by_name = {c.name: c for c in project.operating_cases}

    if cases_envelope is None or not getattr(cases_envelope, "rows", None):
        res_base = compute_hydrate_analysis(project, base_sim_result, blowdown_p_pa=blowdown_p_pa)
        lean = float(res_base.dosing.lean_inhibitor_kg_h or 0.0) if res_base.dosing else 0.0
        wt = (res_base.dosing.aqueous_wt_pct_neqsim or 0.0) if res_base.dosing else 0.0
        rows.append(
            HydrateEnvelopeCaseRow(
                case_name="Base Case",
                success=True,
                hydrates_possible=res_base.hydrates_possible,
                min_temp_k=res_base.worst_node_temp_k,
                water_mass_flow_kg_h=res_base.dosing.water_mass_flow_kg_h if res_base.dosing else 0.0,
                min_margin_k=res_base.min_margin_k,
                min_wdp_margin_k=res_base.min_wdp_margin_k,
                required_aq_wt_pct=wt,
                lean_inhibitor_kg_h=lean,
                status=res_base.hydrates_status_message or (res_base.unavailable_reason or ""),
            )
        )
        return HydrateEnvelopeResult(
            case_rows=rows,
            governing_case_name="Base Case",
            governing_analysis=res_base,
        )

    for crow in cases_envelope.rows:
        if not crow.success or crow.result is None:
            rows.append(
                HydrateEnvelopeCaseRow(
                    case_name=crow.name,
                    success=False,
                    status=crow.error_message or "Solver failed",
                )
            )
            continue

        cs_spec = spec_by_name.get(crow.name)
        c_proj = build_project_for_case(project, cs_spec) if cs_spec is not None else project.model_copy(deep=True)
        c_proj.conditions.flow_value = crow.flow_value
        c_proj.conditions.flow_unit = crow.flow_unit
        c_proj.conditions.inlet_pressure_pa = crow.inlet_pressure_pa
        c_proj.conditions.inlet_temperature_k = crow.inlet_temperature_k

        h_res = compute_hydrate_analysis(c_proj, crow.result, blowdown_p_pa=blowdown_p_pa)
        lean = float(h_res.dosing.lean_inhibitor_kg_h or 0.0) if h_res.dosing else 0.0
        wt = (h_res.dosing.aqueous_wt_pct_neqsim or 0.0) if h_res.dosing else 0.0
        w_rate_h = h_res.dosing.water_mass_flow_kg_h if h_res.dosing else (crow.water_mass_flow_kg_s * 3600.0)

        rows.append(
            HydrateEnvelopeCaseRow(
                case_name=crow.name,
                success=True,
                hydrates_possible=h_res.hydrates_possible,
                min_temp_k=h_res.worst_node_temp_k,
                water_mass_flow_kg_h=w_rate_h,
                min_margin_k=h_res.min_margin_k,
                min_wdp_margin_k=h_res.min_wdp_margin_k,
                required_aq_wt_pct=wt,
                lean_inhibitor_kg_h=lean,
                status=h_res.hydrates_status_message or (h_res.unavailable_reason or ""),
            )
        )

        # Pick governing case: highest lean chemical demand, tie-break by lowest margin (only among free-water cases first)
        score = (1 if h_res.hydrates_possible else 0, lean, -h_res.min_margin_k)
        if gov_analysis is None or score > (1 if gov_analysis.hydrates_possible else 0, gov_score[0], gov_score[1]):
            gov_analysis = h_res
            gov_name = crow.name
            gov_score = (lean, -h_res.min_margin_k)

    return HydrateEnvelopeResult(
        case_rows=rows,
        governing_case_name=gov_name,
        governing_analysis=gov_analysis,
    )
