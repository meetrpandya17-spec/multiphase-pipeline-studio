"""Model Advisor: heuristic EoS & pipe-correlation recommendations + multi-EoS agreement check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jpype
from pydantic import BaseModel, Field

from core.fluids import build_neqsim_fluid, get_jneqsim, run_tp_flash
from core.logging_config import get_logger
from core.pipeline import resolve_section_geometry
from core.results import ComponentSpec, FluidConfig, PipeSectionConfig, SimulationResult

logger = get_logger(__name__)

ComponentClass = Literal[
    "polar_associating",
    "acid_gas",
    "light_inert",
    "hc_light",
    "hc_heavy",
    "refrigerant",
    "other",
]

ConfidenceLevel = Literal["High", "Medium", "Low"]

# Verified 21 ISO 20765 components supported by NeqSim's GERG-2008 implementation
GERG2008_SUPPORTED_COMPONENTS: set[str] = {
    "methane",
    "nitrogen",
    "co2",
    "ethane",
    "propane",
    "n-butane",
    "i-butane",
    "n-pentane",
    "i-pentane",
    "n-hexane",
    "n-heptane",
    "n-octane",
    "n-nonane",
    "n-decane",
    "hydrogen",
    "oxygen",
    "co",
    "water",
    "h2s",
    "helium",
    "argon",
}

_COMPONENT_LOOKUP: dict[str, ComponentClass] = {
    # Polar / associating
    "water": "polar_associating",
    "methanol": "polar_associating",
    "ethanol": "polar_associating",
    "1-propanol": "polar_associating",
    "2-propanol": "polar_associating",
    "meg": "polar_associating",
    "deg": "polar_associating",
    "teg": "polar_associating",
    "ammonia": "polar_associating",
    "mdea": "polar_associating",
    "dea": "polar_associating",
    "mea": "polar_associating",
    "pz": "polar_associating",
    "acetone": "polar_associating",
    "acetic acid": "polar_associating",
    # Acid gases
    "co2": "acid_gas",
    "h2s": "acid_gas",
    # Light inerts
    "nitrogen": "light_inert",
    "hydrogen": "light_inert",
    "helium": "light_inert",
    "oxygen": "light_inert",
    "argon": "light_inert",
    "co": "light_inert",
    # Light hydrocarbons C1-C6
    "methane": "hc_light",
    "ethane": "hc_light",
    "propane": "hc_light",
    "i-butane": "hc_light",
    "n-butane": "hc_light",
    "i-pentane": "hc_light",
    "n-pentane": "hc_light",
    "n-hexane": "hc_light",
    "2-methylpentane": "hc_light",
    "3-methylpentane": "hc_light",
    "cyclopentane": "hc_light",
    "cyclohexane": "hc_light",
    # Heavy hydrocarbons C7+
    "n-heptane": "hc_heavy",
    "n-octane": "hc_heavy",
    "n-nonane": "hc_heavy",
    "n-decane": "hc_heavy",
    "n-undecane": "hc_heavy",
    "n-dodecane": "hc_heavy",
    "benzene": "hc_heavy",
    "toluene": "hc_heavy",
    "o-xylene": "hc_heavy",
    "m-xylene": "hc_heavy",
    "p-xylene": "hc_heavy",
    # Refrigerants
    "r12": "refrigerant",
    "r134a": "refrigerant",
    "r22": "refrigerant",
    "r32": "refrigerant",
    "r125": "refrigerant",
    "r143a": "refrigerant",
    "r152a": "refrigerant",
    "r410a": "refrigerant",
}


@dataclass
class AdvisorRule:
    """Editable heuristic rule mapping fluid traits to ranked EoS candidates."""

    rule_id: str
    description: str
    recommended_eos: list[tuple[str, ConfidenceLevel, str]]
    warnings: list[str]


# Editable heuristic rule table
EDITABLE_EOS_RULES: dict[str, AdvisorRule] = {
    "polar_with_gas_hc": AdvisorRule(
        rule_id="polar_with_gas_hc",
        description="Polar/associating species (water, alcohols, glycols) with hydrocarbons or gases",
        recommended_eos=[
            ("CPA", "High", "CPA models hydrogen bonding in water/glycols/alcohols alongside gas/hydrocarbon phases."),
            ("UMR-PRU", "Medium", "UMR-PRU-MC handles asymmetric polar + hydrocarbon phase split via UNIFAC mixing."),
        ],
        warnings=["Standard cubic EoS (SRK/PR) handle water and polar association poorly."],
    ),
    "dry_sweet_gas": AdvisorRule(
        rule_id="dry_sweet_gas",
        description="Dry/sweet natural gas (C1-C5, N2, low CO2, no polar species)",
        recommended_eos=[
            ("GERG-2008", "High", "ISO 20765 reference EoS for natural gas mixtures within the 21 supported components."),
            ("PR", "Medium", "Peng-Robinson is a fast, robust fallback across gas and condensate states."),
        ],
        warnings=[],
    ),
    "co2_rich": AdvisorRule(
        rule_id="co2_rich",
        description="CO2-rich stream (> 50 mol% CO2)",
        recommended_eos=[
            ("PR", "Medium", "Peng-Robinson captures dense-phase and supercritical CO2 density well."),
            ("SRK-Peneloux", "Medium", "Volume-translated SRK improves dense-phase liquid CO2 density."),
        ],
        warnings=["Flag: check for dense-phase / near-critical CO2 behavior (Tc=30.98 C, Pc=73.8 bar)."],
    ),
    "co2_rich_wet": AdvisorRule(
        rule_id="co2_rich_wet",
        description="CO2-rich (> 50 mol%) with water/polar species",
        recommended_eos=[
            ("CPA", "High", "CPA accounts for CO2-water cross-association and aqueous phase equilibrium."),
            ("UMR-PRU", "Medium", "UMR-PRU-MC provides a secondary three-phase alternative."),
        ],
        warnings=["Flag: CO2 + water can form corrosive aqueous phase and dense-phase transitions near 73.8 bar."],
    ),
    "hydrogen_rich": AdvisorRule(
        rule_id="hydrogen_rich",
        description="Hydrogen-rich mixture (>= 10 mol% H2)",
        recommended_eos=[
            ("GERG-2008", "Medium", "NeqSim GERG-2008 supports H2 (and has a GERG-2008-H2 variant) for gas mixtures."),
            ("PR", "Low", "PR handles supercritical H2 mixtures; verify transport/density predictions against data."),
            ("CPA", "Medium", "Use CPA if water/polar species are present with hydrogen."),
        ],
        warnings=["Hydrogen mixtures carry Low/Medium correlation confidence for density/viscosity and slip holdup."],
    ),
    "heavy_condensate": AdvisorRule(
        rule_id="heavy_condensate",
        description="Heavy hydrocarbon liquid / condensate (significant C7+ fraction)",
        recommended_eos=[
            ("PR", "High", "Peng-Robinson gives accurate liquid densities and vapor-liquid splits for C7+ fluids."),
            ("SRK-Peneloux", "Medium", "Peneloux volume shift improves liquid density over standard SRK."),
        ],
        warnings=[],
    ),
    "refrigerant_or_pure": AdvisorRule(
        rule_id="refrigerant_or_pure",
        description="Refrigerant or single-component fluid",
        recommended_eos=[
            ("PR", "Medium", "Peng-Robinson models pure-component vapor pressure and saturated densities reliably."),
            ("SRK-Peneloux", "Medium", "SRK-Peneloux provides volume-translated liquid density."),
        ],
        warnings=[],
    ),
    "nonideal_chemical": AdvisorRule(
        rule_id="nonideal_chemical",
        description="Strongly non-ideal polar/chemical mixture",
        recommended_eos=[
            ("PC-SAFT", "Low", "PC-SAFT models chain and polar chemical interactions beyond cubic EoS."),
            ("UMR-PRU", "Low", "UMR-PRU-MC uses UNIFAC group contributions for non-ideal chemical mixtures."),
        ],
        warnings=["Strongly non-ideal chemical mixtures carry Low confidence; verify VLE against experimental data."],
    ),
    "general_hc": AdvisorRule(
        rule_id="general_hc",
        description="General hydrocarbon / gas mixture",
        recommended_eos=[
            ("PR", "Medium", "Peng-Robinson is a versatile default for non-polar hydrocarbon/gas mixtures."),
            ("SRK", "Medium", "Soave-Redlich-Kwong provides consistent gas/light-oil phase behavior."),
        ],
        warnings=[],
    ),
}


class EosRecommendation(BaseModel):
    """Ranked EoS recommendation from the Model Advisor."""

    rank: int
    eos: str
    confidence: ConfidenceLevel
    reason: str


class EosAgreementRow(BaseModel):
    """Single EoS flash comparison row for Step 4 agreement check."""

    eos: str
    success: bool
    n_phases: int = 0
    density_kg_m3: float = 0.0
    viscosity_pa_s: float = 0.0
    gas_mol_frac: float = 0.0
    liq_mol_frac: float = 0.0
    error_message: str | None = None


class EosAgreementResult(BaseModel):
    """Summary of multi-EoS inlet flash agreement check."""

    rows: list[EosAgreementRow] = Field(default_factory=list)
    density_spread_pct: float = 0.0
    viscosity_spread_pct: float = 0.0
    phase_count_differs: bool = False
    warnings: list[str] = Field(default_factory=list)


class AdvisorReport(BaseModel):
    """Full Model Advisor output."""

    rule_matched: str
    classifications: dict[str, ComponentClass] = Field(default_factory=dict)
    recommendations: list[EosRecommendation] = Field(default_factory=list)
    dropped_eos_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    pipe_model_advice: str = ""
    pipe_warnings: list[str] = Field(default_factory=list)
    recommended_pipe_models: list[str] = Field(default_factory=list)
    module_guidance: dict[str, str] = Field(default_factory=dict)
    material_advice: str = ""


def classify_component(name: str) -> ComponentClass:
    """Classify a NeqSim component name into engineering fluid families."""
    low = name.strip().lower()
    if low in _COMPONENT_LOOKUP:
        return _COMPONENT_LOOKUP[low]
    if low.startswith(("r1", "r2", "r3", "r4", "r5")) and any(ch.isdigit() for ch in low):
        return "refrigerant"
    if "glycol" in low or "amine" in low or "alcohol" in low:
        return "polar_associating"
    if low.startswith("nc") and low[2:].isdigit():
        n_c = int(low[2:])
        return "hc_light" if n_c <= 6 else "hc_heavy"
    return "other"


def _gerg2008_unsupported(comp_names: list[str]) -> list[str]:
    return [c for c in comp_names if c.strip().lower() not in GERG2008_SUPPORTED_COMPONENTS]


def _check_near_critical(fluid_cfg: FluidConfig, temperature_k: float, pressure_pa: float) -> list[str]:
    """Use NeqSim component Tc/Pc (or pseudo-critical average) to flag near-critical conditions."""
    try:
        get_jneqsim()
        f = build_neqsim_fluid(fluid_cfg, temperature_k, pressure_pa)
        f.init(0)
        n_c = int(f.getNumberOfComponents())
        if n_c == 0:
            return []
        z_sum = 0.0
        tc_mix = 0.0
        pc_mix_bar = 0.0
        for i in range(n_c):
            comp = f.getComponent(i)
            z = float(comp.getz())
            tc_mix += z * float(comp.getTC())
            pc_mix_bar += z * float(comp.getPC())
            z_sum += z
        if z_sum <= 0 or tc_mix <= 0 or pc_mix_bar <= 0:
            return []
        t_r = temperature_k / tc_mix
        p_r = (pressure_pa / 1e5) / pc_mix_bar
        notes: list[str] = []
        if 0.90 <= t_r <= 1.12 and 0.85 <= p_r <= 1.25:
            notes.append(
                f"Operating state is near mixture pseudo-critical region (Tr={t_r:.2f}, Pr={p_r:.2f}); properties are sensitive — Low confidence."
            )
        return notes
    except (jpype.JException, RuntimeError, ValueError, TypeError, ZeroDivisionError) as exc:
        logger.debug("Near-critical check skipped: %s", exc, exc_info=True)
        return []


def advise_models(
    components: list[ComponentSpec],
    temperature_k: float,
    pressure_pa: float,
    sections: list[PipeSectionConfig],
    fluid_basis: str = "mol%",
    current_eos: str = "PR",
    check_critical: bool = True,
    thermal_mode: str = "SPECIFIED_U",
) -> AdvisorReport:
    """Rank EoS and pipe-correlation recommendations with reasons, confidence, and warnings."""
    active = [c for c in components if c.amount > 0.0]
    if not active:
        return AdvisorReport(
            rule_matched="empty",
            warnings=["Add at least one component to generate model recommendations."],
            pipe_model_advice="Use PipeBeggsAndBrills (default) once a fluid is defined.",
        )

    tot_amt = sum(c.amount for c in active)
    if fluid_basis == "mass%":
        # Convert mass fractions to approximate mole fractions via NeqSim Fluid when available
        try:
            f_tmp = build_neqsim_fluid(
                FluidConfig(eos="PR", basis="mass%", components=active),
                temperature_k,
                pressure_pa,
            )
            f_tmp.init(0)
            ph0 = f_tmp.getPhase(0)
            mol_fracs = {
                str(ph0.getComponent(i).getComponentName()).lower(): float(ph0.getComponent(i).getz())
                for i in range(int(f_tmp.getNumberOfComponents()))
            }
        except (jpype.JException, RuntimeError, ValueError, TypeError, ZeroDivisionError) as exc:
            logger.debug("Mass-to-mole basis conversion in advisor fell back to raw weighting: %s", exc, exc_info=True)
            mol_fracs = {c.name.lower(): c.amount / tot_amt for c in active}
    else:
        mol_fracs = {c.name.lower(): c.amount / tot_amt for c in active}
    classifications = {c.name: classify_component(c.name) for c in active}
    classes_present = set(classifications.values())

    polar_frac = sum(mol_fracs[c.name.lower()] for c in active if classifications[c.name] == "polar_associating")
    co2_frac = mol_fracs.get("co2", 0.0)
    h2_frac = mol_fracs.get("hydrogen", 0.0)
    heavy_frac = sum(mol_fracs[c.name.lower()] for c in active if classifications[c.name] == "hc_heavy")
    has_hc_or_gas = bool(classes_present & {"hc_light", "hc_heavy", "light_inert", "acid_gas"})

    # Step 2: Select heuristic rule
    if co2_frac > 0.50 and polar_frac > 0.0:
        rule = EDITABLE_EOS_RULES["co2_rich_wet"]
    elif co2_frac > 0.50:
        rule = EDITABLE_EOS_RULES["co2_rich"]
    elif h2_frac >= 0.10:
        rule = EDITABLE_EOS_RULES["hydrogen_rich"]
    elif polar_frac > 0.0 and has_hc_or_gas:
        rule = EDITABLE_EOS_RULES["polar_with_gas_hc"]
    elif polar_frac > 0.0 and not has_hc_or_gas:
        rule = EDITABLE_EOS_RULES["nonideal_chemical"]
    elif "refrigerant" in classes_present or len(active) == 1:
        rule = EDITABLE_EOS_RULES["refrigerant_or_pure"]
    elif heavy_frac >= 0.15:
        rule = EDITABLE_EOS_RULES["heavy_condensate"]
    elif not (classes_present & {"polar_associating", "refrigerant", "other"}) and heavy_frac < 0.05:
        rule = EDITABLE_EOS_RULES["dry_sweet_gas"]
    else:
        rule = EDITABLE_EOS_RULES["general_hc"]

    warnings = list(rule.warnings)
    dropped: list[str] = []
    recs_raw = list(rule.recommended_eos)

    # Filter H2+water vs dry H2
    if rule.rule_id == "hydrogen_rich":
        if polar_frac > 0.0:
            recs_raw = [
                ("CPA", "Medium", "CPA supports hydrogen alongside water/polar phases."),
                ("PR", "Low", "PR handles H2 gas phase, though polar interaction is approximate."),
            ]
        else:
            recs_raw = [
                ("GERG-2008", "Medium", "GERG-2008 (and GERG-2008-H2 in NeqSim) supports H2 + natural gas."),
                ("PR", "Low", "PR handles supercritical H2 gas mixtures with moderate accuracy."),
            ]

    # Check GERG-2008 component compatibility explicitly
    unsupported_gerg = _gerg2008_unsupported([c.name for c in active])
    filtered_recs: list[EosRecommendation] = []
    for eos_name, conf, reason in recs_raw:
        if eos_name == "GERG-2008" and unsupported_gerg:
            dropped.append(
                f"GERG-2008 dropped: unsupported component(s) for NeqSim GERG-2008: {', '.join(unsupported_gerg)}."
            )
            continue
        filtered_recs.append(
            EosRecommendation(rank=len(filtered_recs) + 1, eos=eos_name, confidence=conf, reason=reason)
        )

    if not filtered_recs:
        filtered_recs.append(
            EosRecommendation(
                rank=1,
                eos="PR",
                confidence="Medium",
                reason="Peng-Robinson fallback when specialized EoS cannot cover all components.",
            )
        )

    # Near-critical warning for pure fluids, refrigerants, or CO2-rich streams
    if check_critical and (rule.rule_id in ("refrigerant_or_pure", "co2_rich", "co2_rich_wet")):
        basis_val = fluid_basis if fluid_basis in ("mol%", "mass%", "flow") else "mol%"
        crit_notes = _check_near_critical(
            FluidConfig(eos=filtered_recs[0].eos, basis=basis_val, components=active),  # type: ignore[arg-type]
            temperature_k,
            pressure_pa,
        )
        if crit_notes:
            warnings.extend(crit_notes)
            filtered_recs[0].confidence = "Low"

    # Step 3: Pipe correlation advice
    pipe_warnings: list[str] = []
    steep_or_vert: list[str] = []
    pipe_advice = "Beggs & Brill (PipeBeggsAndBrills) is recommended as the general steady-state multiphase default."
    pipe_secs = [s for s in sections if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")]
    if pipe_secs:
        steep_or_vert = []
        vert_count = 0
        for s in pipe_secs:
            _, _, ang = resolve_section_geometry(s)
            if s.section_type in ("Vertical up", "Vertical down") or abs(ang) > 75.0:
                vert_count += 1
                steep_or_vert.append(f"{s.name} ({ang:.0f}°)")
            elif abs(ang) > 15.0:
                steep_or_vert.append(f"{s.name} ({ang:.1f}°)")

        if steep_or_vert:
            pipe_warnings.append(
                f"Sections steeper than 15° or vertical: {', '.join(steep_or_vert)}. Beggs & Brill accuracy drops in steep/vertical flow."
            )
        if vert_count == len(pipe_secs):
            pipe_advice = (
                "All pipe sections are vertical: Beggs & Brill remains default; "
                "TwoFluidPipe is recommended alongside Beggs & Brill for vertical riser dynamics."
            )

    # Single-phase inlet check
    is_single_phase_inlet = False
    is_wet_gas_or_cond = False
    n_inlet_phases = 0
    try:
        _, flash = run_tp_flash(
            FluidConfig(eos=current_eos, basis=fluid_basis if fluid_basis in ("mol%", "mass%", "flow") else "mol%", components=active),  # type: ignore[arg-type]
            temperature_k,
            pressure_pa,
        )
        if flash.success:
            n_inlet_phases = int(flash.n_phases)
        if flash.success and flash.n_phases == 1:
            is_single_phase_inlet = True
            ph_name = flash.phases[0].phase_name if flash.phases else "single-phase"
            pipe_advice += f" Inlet flash is single-phase ({ph_name}); if no phase change occurs along the pipe, single-phase Darcy/compressible flow is sufficient."
        elif flash.success:
            gas_f = sum(p.mole_fraction for p in flash.phases if p.phase_name.lower() == "gas")
            if gas_f >= 0.85:
                is_wet_gas_or_cond = True
    except (jpype.JException, RuntimeError, ValueError, TypeError) as exc:
        logger.warning("Model advisor inlet TP flash failed for %s: %s", current_eos, exc, exc_info=True)

    if n_inlet_phases >= 3:
        if steep_or_vert:
            pipe_warnings.append(
                "3-phase multiphase flow (gas + oil + water): TUFFP / OSTI 940760 reports Beggs & Brill "
                "vertical 3-phase MAPE of 20.4% (401 cases). Compare pipe models and calibrate against test points."
            )
        else:
            pipe_warnings.append(
                "Horizontal/near-horizontal 3-phase flow (gas + oil + water): TUFFP / OSTI 940760 reports Beggs & Brill "
                "MAPE of 232.9% (438 cases) and 92.9% in Hall slug flow (107 cases). "
                "Treat raw dP/holdup as screening only — compare models and use Multi-Point Calibration."
            )
    elif n_inlet_phases == 2 and not is_single_phase_inlet:
        pipe_warnings.append(
            "Multiphase regime caution: Tengesdal (2002, 55 runs) shows Beggs & Brill flags INTERMITTENT flow on "
            "8/15 stable flowline and 9/15 stable riser runs. Check holdup spread across models before sizing slug catchers."
        )

    # Pipe model ranking based on layout, inclination, pressure, thermal mode & phase split
    p_bar = pressure_pa / 100_000.0
    max_abs_ang = 0.0
    if pipe_secs:
        max_abs_ang = max(abs(resolve_section_geometry(s)[2]) for s in pipe_secs)
    has_undulating = bool(
        pipe_secs
        and any(resolve_section_geometry(s)[2] < -1.0 for s in pipe_secs)
        and any(resolve_section_geometry(s)[2] > 1.0 for s in pipe_secs)
    )
    if is_single_phase_inlet:
        rec_pipes = ["PipeBeggsAndBrills", "TwoFluidPipe"]
        pipe_advice = (
            f"Single-phase flow at {p_bar:.1f} bar: Beggs & Brill matches analytical Darcy-Colebrook "
            "and hydrostatic limits well and is fast and reliable."
        )
    elif is_wet_gas_or_cond and thermal_mode == "ISOTHERMAL":
        rec_pipes = ["PipeGray", "PipeBeggsAndBrills"]
        pipe_advice = (
            f"Gas-dominant wet gas / condensate at {p_bar:.1f} bar in ISOTHERMAL mode: "
            "Gray (PipeGray) is tailored for high-GOR wet-gas/condensate flow; Beggs & Brill is a solid backup."
        )
    elif (steep_or_vert or has_undulating) and thermal_mode != "ISOTHERMAL":
        rec_pipes = ["TwoFluidPipe", "PipeBeggsAndBrills"]
        reason_geo = "steep/vertical sections" if steep_or_vert else "undulating terrain"
        pipe_advice = (
            f"Multiphase line with {reason_geo} (max angle {max_abs_ang:.1f} deg) at {p_bar:.1f} bar: "
            "Two-Fluid Mechanistic (TwoFluidPipe) is recommended alongside Beggs & Brill for better terrain/riser slip physics. "
            "Note: PipeGray requires switching thermal mode to ISOTHERMAL."
        )
    elif is_wet_gas_or_cond:
        rec_pipes = ["TwoFluidPipe", "PipeBeggsAndBrills", "PipeGray"]
        pipe_advice = (
            f"Wet gas / condensate at {p_bar:.1f} bar ({thermal_mode}): Two-Fluid Mechanistic (TwoFluidPipe) "
            "is ranked first based on closer agreement with OLGA 2025.1.0 on published lean gas-condensate cases "
            "than Beggs & Brill; use PipeBeggsAndBrills as a fast cross-check (or switch to ISOTHERMAL for PipeGray)."
        )
    else:
        rec_pipes = ["TwoFluidPipe", "PipeBeggsAndBrills"]
        pipe_advice = (
            f"Horizontal/gentle multiphase flow (max angle {max_abs_ang:.1f} deg) at {p_bar:.1f} bar: "
            "Two-Fluid Mechanistic (TwoFluidPipe) is ranked first for stronger mass/momentum physics than "
            "empirical Beggs & Brill (which shows large 3-phase errors in OSTI 940760). Keep PipeBeggsAndBrills as a fast cross-check."
        )

    if p_bar >= 60.0:
        pipe_advice += f" High inlet pressure ({p_bar:.1f} bar): verify dense-phase / compressibility behavior across EOS."
    elif p_bar <= 5.0 and not is_single_phase_inlet:
        pipe_advice += f" Low inlet pressure ({p_bar:.1f} bar): watch gas expansion, acceleration dP, and erosional velocity."

    # Flow-assurance module recommendations & material selection advice (ISO 15156)
    has_water = "water" in mol_fracs and mol_fracs["water"] > 1e-8
    has_h2s = "h2s" in mol_fracs and mol_fracs["h2s"] > 1e-8
    has_co2 = co2_frac > 1e-8
    has_former = any(k in mol_fracs and mol_fracs[k] > 1e-8 for k in ("methane", "ethane", "propane", "co2", "h2s", "nitrogen"))
    p_h2s_pa = mol_fracs.get("h2s", 0.0) * pressure_pa

    mod_guide = {
        "hydrates": (
            "Active (water + hydrate formers present)"
            if (has_water and has_former)
            else "Inactive (requires water and C1-C4/CO2/H2S/N2)"
        ),
        "corrosion": (
            "Active (water + acid gas CO2/H2S present)"
            if (has_water and (has_co2 or has_h2s))
            else "Inactive (requires water with CO2 or H2S)"
        ),
        "wax": "Disabled (NeqSim WAT unavailable without wax characterization fractions)",
    }

    mat_adv = "Standard carbon steel (API 5L Grade B to X70) is suitable for dry/sweet service subject to B31.8/B31.3 stress checks."
    if has_h2s and has_water and p_h2s_pa >= 300.0:
        mat_adv = (
            f"ISO 15156 / NACE MR0175 Sour Service triggered (p_H2S ~ {p_h2s_pa/1000:.2f} kPa >= 0.3 kPa): "
            "specify SSC-qualified carbon steel (<= 22 HRC) or Duplex 2205 / Alloy CRA."
        )
    elif has_co2 and has_water:
        mat_adv = (
            "Sweet CO2 aqueous service: carbon steel requires corrosion allowance + continuous inhibitor injection, "
            "or upgrade to 316L / Duplex 2205 stainless steel."
        )

    return AdvisorReport(
        rule_matched=rule.rule_id,
        classifications=classifications,
        recommendations=filtered_recs,
        dropped_eos_reasons=dropped,
        warnings=warnings,
        pipe_model_advice=pipe_advice,
        pipe_warnings=pipe_warnings,
        recommended_pipe_models=rec_pipes,
        module_guidance=mod_guide,
        material_advice=mat_adv,
    )


def check_eos_agreement(
    components: list[ComponentSpec],
    eos_candidates: list[str],
    temperature_k: float,
    pressure_pa: float,
    basis: str = "mol%",
) -> EosAgreementResult:
    """Step 4: Run inlet TP flash across top 2-3 candidate EoS concurrently and quantify spread."""
    from core.concurrency import run_parallel_jvm_tasks

    active = [c for c in components if c.amount > 0.0]
    b_val = basis if basis in ("mol%", "mass%", "flow") else "mol%"

    def _run_one(eos: str) -> EosAgreementRow:
        cfg = FluidConfig(eos=eos, basis=b_val, components=active)  # type: ignore[arg-type]
        _, summary = run_tp_flash(cfg, temperature_k, pressure_pa)
        if not summary.success:
            return EosAgreementRow(eos=eos, success=False, error_message=summary.error_message)
        gas_f = sum(p.mole_fraction for p in summary.phases if p.phase_name.lower() == "gas")
        liq_f = sum(p.mole_fraction for p in summary.phases if p.phase_name.lower() != "gas")
        return EosAgreementRow(
            eos=eos,
            success=True,
            n_phases=summary.n_phases,
            density_kg_m3=summary.mixture_density_kg_m3,
            viscosity_pa_s=summary.mixture_viscosity_pa_s,
            gas_mol_frac=gas_f,
            liq_mol_frac=liq_f,
        )

    raw_rows, _ = run_parallel_jvm_tasks(list(eos_candidates[:3]), _run_one, max_workers=1)
    rows: list[EosAgreementRow] = [r for r in raw_rows if r is not None]

    ok_rows = [r for r in rows if r.success]
    warnings: list[str] = []
    rho_spread = 0.0
    mu_spread = 0.0
    phase_diff = False

    if len(ok_rows) >= 2:
        rhos = [r.density_kg_m3 for r in ok_rows if r.density_kg_m3 > 0]
        mus = [r.viscosity_pa_s for r in ok_rows if r.viscosity_pa_s > 0]
        phase_counts = {r.n_phases for r in ok_rows}
        phase_diff = len(phase_counts) > 1
        if rhos:
            mean_r = sum(rhos) / len(rhos)
            rho_spread = ((max(rhos) - min(rhos)) / mean_r * 100.0) if mean_r > 0 else 0.0
        if mus:
            mean_m = sum(mus) / len(mus)
            mu_spread = ((max(mus) - min(mus)) / mean_m * 100.0) if mean_m > 0 else 0.0
        if rho_spread > 5.0:
            warnings.append(
                f"Candidate EoS mixture densities differ by {rho_spread:.1f}% (> 5% threshold)."
            )
        if phase_diff:
            warnings.append(
                f"Candidate EoS predict different phase counts: {sorted(phase_counts)}."
            )

    return EosAgreementResult(
        rows=rows,
        density_spread_pct=round(rho_spread, 2),
        viscosity_spread_pct=round(mu_spread, 2),
        phase_count_differs=phase_diff,
        warnings=warnings,
    )


def compute_accuracy_evidence_badge(sim_result: SimulationResult | None) -> tuple[str, str, str]:
    """Return `(badge_label, tone, detail)` summarizing benchmark evidence for a solved run.

    `tone` is one of `"ok"`, `"info"`, `"warning"`. Values cite `docs/VALIDATION.md` Section 6.3.
    """
    if sim_result is None or not sim_result.success or not sim_result.nodes:
        return ("No solved run", "info", "Run a simulation to inspect accuracy evidence.")

    pipe_nodes = [n for n in sim_result.nodes if n.flow_regime != "FITTING"]
    if not pipe_nodes:
        return ("Fitting only", "info", "No pipe sections evaluated.")

    if all(n.n_phases == 1 for n in pipe_nodes):
        return (
            "Single-phase: benchmarked ~1% Darcy f MAPE (McKeon 2004 Superpipe, n=18)",
            "ok",
            "Smooth-pipe GERG-2008 / SRK friction matched McKeon et al. (2004) within ±5% on 100% of runs.",
        )

    max_ph = max(n.n_phases for n in pipe_nodes)
    has_vertical = any(
        s.section_type in ("Vertical up", "Vertical down")
        for s in sim_result.sections
    )
    has_intermittent = any(
        "SLUG" in (n.flow_regime or "").upper() or "INTERMITTENT" in (n.flow_regime or "").upper()
        for n in pipe_nodes
    )

    if max_ph >= 3 and not has_vertical:
        return (
            "High uncertainty: horiz. 3-phase B&B MAPE 232.9% (OSTI 940760) — compare & calibrate",
            "warning",
            "TUFFP / OSTI 940760 (438 horiz 3-phase cases; 92.9% MAPE on 107 Hall slug cases). Run All Models Comparison and Multi-Point Calibration.",
        )
    if max_ph >= 3 and has_vertical:
        return (
            "Moderate uncertainty: vertical 3-phase B&B MAPE 20.4% (OSTI 940760)",
            "warning",
            "TUFFP / OSTI 940760 (401 vertical 3-phase cases). Cross-check holdup before sizing risers or slug catchers.",
        )
    if has_intermittent:
        return (
            "Regime caution: intermittent/slug predicted (Tengesdal 2002: 8/15–9/15 false positives)",
            "warning",
            "Beggs & Brill over-predicts intermittent flow on stable lines; compare models and check holdup spread.",
        )
    return (
        "Multiphase correlation: not validated against field data (compare models)",
        "warning",
        "Check All Models Comparison and calibrate with test points where available (see docs/VALIDATION.md).",
    )
