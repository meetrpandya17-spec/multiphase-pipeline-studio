"""NeqSim fluid construction, component database queries, EoS factory, flash, and phase envelope."""

from __future__ import annotations

import csv
from functools import lru_cache
import io
import math
import re
from dataclasses import dataclass
from typing import Any

import jpype

from core.hosted import IS_HOSTED
from core.logging_config import get_logger
from core.results import (
    ComponentSpec,
    FlashSummary,
    FluidConfig,
    NodeProfilePoint,
    PhaseEnvelopeResult,
    PhaseFlashSummary,
    PhasePathAnalysis,
    PhasePathPointMargin,
)
from core.standards import get_component_aliases
from core.units import STD_MOLAR_VOL_M3_PER_KMOL, STD_PRES_BARA, STD_TEMP_K, pressure_from_si

logger = get_logger(__name__)


@dataclass(frozen=True)
class EosMetadata:
    """Descriptor for an Equation of State supported by NeqSim."""

    key: str
    label: str
    class_name: str
    mixing_rule: str | int
    hint: str


EOS_CATALOG: dict[str, EosMetadata] = {
    "SRK": EosMetadata(
        key="SRK",
        label="SRK (Soave-Redlich-Kwong)",
        class_name="SystemSrkEos",
        mixing_rule="classic",
        hint="General-purpose cubic EoS for hydrocarbons, gases, and non-polar mixtures.",
    ),
    "PR": EosMetadata(
        key="PR",
        label="PR (Peng-Robinson)",
        class_name="SystemPrEos",
        mixing_rule="classic",
        hint="Cubic EoS with good liquid-density and CO2/chemical phase behavior.",
    ),
    "CPA": EosMetadata(
        key="CPA",
        label="CPA (SRK-CPA Statoil)",
        class_name="SystemSrkCPAstatoil",
        mixing_rule=10,
        hint="Recommended for associating/polar fluids (water, alcohols, glycols, wet gas).",
    ),
    "CPA-PR": EosMetadata(
        key="CPA-PR",
        label="CPA-PR (Peng-Robinson CPA)",
        class_name="SystemPrCPA",
        mixing_rule=10,
        hint="Peng-Robinson variant with association term for polar + hydrocarbon systems.",
    ),
    "GERG-2008": EosMetadata(
        key="GERG-2008",
        label="GERG-2008",
        class_name="SystemGERG2008Eos",
        mixing_rule="classic",
        hint="ISO 20765 reference EoS for dry/sweet/sour natural gas mixtures.",
    ),
    "UMR-PRU": EosMetadata(
        key="UMR-PRU",
        label="UMR-PRU-MC",
        class_name="SystemUMRPRUMCEos",
        mixing_rule="HV",
        hint="Universal Mixing Rule PRU with UNIFAC/HV mixing for asymmetric and polar mixtures.",
    ),
    "SRK-Peneloux": EosMetadata(
        key="SRK-Peneloux",
        label="SRK-Peneloux (Volume Translated)",
        class_name="SystemSrkPenelouxEos",
        mixing_rule="classic",
        hint="SRK with Peneloux volume shift for improved liquid densities.",
    ),
    "PC-SAFT": EosMetadata(
        key="PC-SAFT",
        label="PC-SAFT",
        class_name="SystemPCSAFT",
        mixing_rule="classic",
        hint="Perturbed-Chain SAFT molecular EoS for chain/associating/chemical fluids.",
    ),
}


def _ensure_java_home() -> None:
    """Populate JAVA_HOME from PATH or standard JDK directories if unset."""
    import os
    import shutil
    from pathlib import Path

    if os.environ.get("JAVA_HOME") and Path(os.environ["JAVA_HOME"]).exists():
        return
    java_exe = shutil.which("java")
    if java_exe:
        cand = Path(java_exe).resolve().parent.parent
        if (cand / "bin").exists():
            os.environ["JAVA_HOME"] = str(cand)
            return
    for base in (
        Path("C:/Program Files/Eclipse Adoptium"),
        Path("C:/Program Files/Java"),
        Path("C:/Program Files/Microsoft"),
    ):
        if base.exists():
            for cand in sorted(base.glob("jdk*"), reverse=True):
                if (cand / "bin").exists():
                    os.environ["JAVA_HOME"] = str(cand)
                    return


_JNEQSIM_CACHED: Any = None
_FLUID_TEMPLATE_CACHE: dict[tuple[int, str, bool], Any] = {}


def get_jneqsim() -> Any:
    """Import and return NeqSim's JPype gateway (`jneqsim`) with fast-path cache."""
    global _JNEQSIM_CACHED
    if _JNEQSIM_CACHED is not None:
        return _JNEQSIM_CACHED
    _ensure_java_home()
    from neqsim import jneqsim

    _JNEQSIM_CACHED = jneqsim
    return jneqsim


def get_component_database() -> list[str]:
    """Return sorted list of all component names in the NeqSim database."""
    jneqsim = get_jneqsim()
    names = [str(n) for n in jneqsim.util.database.NeqSimDataBase.getComponentNames()]
    return sorted(set(names), key=str.lower)


def normalize_components(
    components: list[ComponentSpec], target_total: float = 100.0
) -> list[ComponentSpec]:
    """Scale non-negative component amounts to sum to `target_total`."""
    total = sum(max(0.0, c.amount) for c in components)
    if total <= 0.0:
        return [ComponentSpec(name=c.name, amount=0.0) for c in components]
    scale = target_total / total
    return [
        ComponentSpec(name=c.name, amount=round(max(0.0, c.amount) * scale, 6))
        for c in components
    ]


def parse_composition_text(
    raw_text: str,
    db_components: list[str] | None = None,
) -> tuple[list[ComponentSpec], dict[str, str], list[str]]:
    """Parse pasted clipboard/CSV gas or liquid analysis into NeqSim ComponentSpecs.

    Returns `(matched_specs, alias_hits, unmatched_names)` without raising on unmatched rows.
    """
    if not raw_text or not raw_text.strip():
        return [], {}, []

    db_list = db_components if db_components is not None else get_component_database()
    db_lookup = {name.lower(): name for name in db_list}
    aliases = get_component_aliases()

    merged: dict[str, float] = {}
    alias_hits: dict[str, str] = {}
    unmatched: list[str] = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Split on tab, semicolon, comma, or >=2 spaces / single space before trailing number
        if "\t" in line:
            parts = [p.strip() for p in line.split("\t") if p.strip()]
        elif ";" in line:
            parts = [p.strip() for p in line.split(";") if p.strip()]
        elif "," in line:
            reader = next(csv.reader(io.StringIO(line)))
            parts = [p.strip() for p in reader if p.strip()]
        else:
            m = re.match(r"^(.+?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*%?$", line)
            parts = [m.group(1).strip(), m.group(2).strip()] if m else line.split()

        if len(parts) < 2:
            continue
        name_raw = parts[0].strip().strip('"').strip("'")
        val_str = parts[1].replace("%", "").strip()
        try:
            amt = float(val_str)
        except ValueError:
            # Header row such as "Component, mol%"
            continue
        if amt < 0.0:
            unmatched.append(f"{name_raw} (negative amount {amt})")
            continue

        key_low = name_raw.lower()
        canonical = db_lookup.get(key_low)
        if canonical is None and key_low in aliases:
            cand = aliases[key_low]
            canonical = db_lookup.get(cand.lower(), cand)
            if canonical.lower() in db_lookup and canonical.lower() != key_low:
                alias_hits[name_raw] = canonical
        if canonical is None or canonical.lower() not in db_lookup:
            unmatched.append(name_raw)
            continue
        merged[canonical] = merged.get(canonical, 0.0) + amt

    specs = [ComponentSpec(name=k, amount=round(v, 6)) for k, v in merged.items()]
    return specs, alias_hits, unmatched


def _compute_total_moles_basis(fluid: Any) -> float:
    """Return total moles added to a NeqSim SystemInterface prior to flash."""
    try:
        return sum(float(fluid.getComponent(i).getNumberOfmoles()) for i in range(int(fluid.getNumberOfComponents())))
    except Exception:
        return 1.0


def build_neqsim_fluid(
    fluid_cfg: FluidConfig,
    temperature_k: float,
    pressure_pa: float,
    apply_salinity: bool = False,
) -> Any:
    """Construct and return an initialized NeqSim `SystemInterface` at (T, P) in SI."""
    if fluid_cfg.eos not in EOS_CATALOG:
        raise ValueError(f"Unknown EoS {fluid_cfg.eos!r}. Available: {list(EOS_CATALOG)}")
    active = [c for c in fluid_cfg.components if c.amount > 0.0]
    tbp_cuts = [c for c in fluid_cfg.characterization.tbp_cuts if c.amount > 0.0]
    plus_frac = (
        fluid_cfg.characterization.plus_fraction
        if fluid_cfg.characterization.plus_fraction and fluid_cfg.characterization.plus_fraction.amount > 0.0
        else None
    )
    if not active and not tbp_cuts and plus_frac is None:
        raise ValueError("Fluid must contain at least one component or heavy fraction with positive amount.")
    if temperature_k <= 0.0:
        raise ValueError("Temperature must be > 0 K.")
    if pressure_pa <= 0.0:
        raise ValueError("Pressure must be > 0 Pa.")

    jneqsim = get_jneqsim()
    meta = EOS_CATALOG[fluid_cfg.eos]
    eos_cls = getattr(jneqsim.thermo.system, meta.class_name)
    pressure_bara = pressure_from_si(pressure_pa, "bara")

    # Fast thread-local template clone for fixed-composition fluids (avoids rebuilding EoS/mixing rules per Monte Carlo run)
    can_cache_tmpl = fluid_cfg.water_spec_mode != "saturate"
    tmpl_key: tuple[int, str, bool] | None = None
    if can_cache_tmpl:
        import threading

        tmpl_key = (threading.get_ident(), fluid_cfg.model_dump_json(), bool(apply_salinity))
        tmpl = _FLUID_TEMPLATE_CACHE.get(tmpl_key)
        if tmpl is not None:
            cloned = tmpl.clone()
            cloned.setTemperature(float(temperature_k), "K")
            cloned.setPressure(float(pressure_bara), "bara")
            return cloned

    fluid = eos_cls(float(temperature_k), float(pressure_bara))

    db = jneqsim.util.database.NeqSimDataBase
    has_explicit_water = False
    for comp in active:
        if not db.hasComponent(comp.name):
            raise ValueError(f"Component {comp.name!r} is not in the NeqSim database.")
        if comp.name.strip().lower() == "water":
            has_explicit_water = True
        if fluid_cfg.basis == "mass%":
            fluid.addComponent(comp.name, float(comp.amount), "kg/sec")
        else:
            fluid.addComponent(comp.name, float(comp.amount))

    for cut in tbp_cuts:
        amt_mol = (float(cut.amount) / cut.molar_mass_kg_mol) if fluid_cfg.basis == "mass%" else float(cut.amount)
        if cut.boiling_point_k is not None:
            fluid.addTBPfraction_Mw_Sg_Tb(
                cut.name,
                amt_mol,
                float(cut.molar_mass_kg_mol),
                float(cut.specific_gravity),
                float(cut.boiling_point_k),
            )
        else:
            fluid.addTBPfraction(
                cut.name,
                amt_mol,
                float(cut.molar_mass_kg_mol),
                float(cut.specific_gravity),
            )

    if plus_frac is not None:
        amt_mol = (
            float(plus_frac.amount) / plus_frac.molar_mass_kg_mol
            if fluid_cfg.basis == "mass%"
            else float(plus_frac.amount)
        )
        plus_name_clean = plus_frac.name.strip().rstrip("+") or "C10"
        fluid.addPlusFraction(
            plus_name_clean,
            amt_mol,
            float(plus_frac.molar_mass_kg_mol),
            float(plus_frac.specific_gravity),
        )
        fluid.getCharacterization().characterisePlusFraction()

    # Optional automatic water addition by engineering specification mode
    w_mode = fluid_cfg.water_spec_mode
    w_val = float(fluid_cfg.water_spec_value)
    if w_mode not in ("none", "components") and has_explicit_water:
        raise ValueError(
            f"water_spec_mode={w_mode!r} cannot be applied because 'water' is already listed in fluid components. "
            "Remove the explicit 'water' row to use automatic water specification, or set water_spec_mode='components'."
        )
    if w_mode == "bbl_per_mmscf" and w_val > 0.0 and not has_explicit_water:
        # 1 bbl water (998.2 kg/m3, 0.158987 m3/bbl) = 8.8090 kmol; 1 MMscf @ 60F, 14.696 psia = 1195.28 kmol
        base_moles = max(1e-6, _compute_total_moles_basis(fluid))
        w_moles = base_moles * (w_val * 8.8090 / 1195.28)
        fluid.addComponent("water", w_moles)
        has_explicit_water = True
    elif w_mode == "mg_per_sm3" and w_val > 0.0 and not has_explicit_water:
        # 1 Sm3 (15 C, 1.01325 bar) = 42.2931 mol gas; water MW = 18.01528 g/mol -> w_mg * 1e-3 / 18.01528 mol H2O / Sm3
        base_moles = max(1e-6, _compute_total_moles_basis(fluid))
        y_w_ratio = (w_val * 1e-3 / 18.01528) / 42.2931
        w_moles = base_moles * (y_w_ratio / max(1e-9, 1.0 - y_w_ratio))
        fluid.addComponent("water", w_moles)
        has_explicit_water = True
    elif w_mode == "lb_per_mmscf" and w_val > 0.0 and not has_explicit_water:
        # 1 lb H2O = 453.59237 g / 18.01528 = 25.1782 mol; 1 MMscf @ 60F, 14.696 psia = 1,195,280 mol gas
        base_moles = max(1e-6, _compute_total_moles_basis(fluid))
        y_w_ratio = (w_val * 25.1782) / 1_195_280.0
        w_moles = base_moles * (y_w_ratio / max(1e-9, 1.0 - y_w_ratio))
        fluid.addComponent("water", w_moles)
        has_explicit_water = True
    elif w_mode == "water_cut_pct" and w_val >= 100.0:
        raise ValueError(f"Water cut must be < 100% (got {w_val:.2f}%).")
    elif w_mode == "water_cut_pct" and 0.0 < w_val < 100.0 and not has_explicit_water:
        # Equation E2: volume-basis water cut at standard conditions (15 C = 288.15 K, 1.01325 bar)
        from neqsim.thermo import TPflash

        fluid.setMixingRule(meta.mixing_rule)
        fluid.setMultiPhaseCheck(True)
        std_fluid = fluid.clone()
        std_fluid.setTemperature(STD_TEMP_K, "K")
        std_fluid.setPressure(STD_PRES_BARA, "bara")
        TPflash(std_fluid)
        std_fluid.initProperties()
        if not std_fluid.hasPhaseType("oil"):
            raise ValueError(
                f"Cannot apply volume water cut ({w_val:.2f}%): no oil phase exists at standard conditions (15 C, 1.01325 bar)."
            )
        oil_ph = std_fluid.getPhase("oil")
        rho_oil_std = float(oil_ph.getDensity("kg/m3"))
        v_oil = (float(oil_ph.getMass()) / rho_oil_std) if rho_oil_std > 0.0 else 0.0
        if v_oil <= 0.0:
            raise ValueError(
                f"Cannot apply volume water cut ({w_val:.2f}%): oil phase volume at 15 C, 1.01325 bar is zero."
            )
        wc = w_val / 100.0
        v_w = v_oil * (wc / (1.0 - wc))
        w_moles = v_w * 999.0 / 0.018015
        fluid.addComponent("water", w_moles)
        has_explicit_water = True

    fluid.setMixingRule(meta.mixing_rule)
    if w_mode == "saturate" and not has_explicit_water:
        ops = jneqsim.thermodynamicoperations.ThermodynamicOperations(fluid)
        ops.saturateWithWater()
        has_explicit_water = True

    # Optional aqueous NaCl salinity (applied cleanly for hydrate/electrolyte CPA calculations)
    if apply_salinity and fluid_cfg.salinity_wt_pct > 0.0 and has_explicit_water:
        try:
            fluid.init(0)
            w_idx = -1
            for i in range(int(fluid.getNumberOfComponents())):
                if str(fluid.getComponent(i).getComponentName()).lower() == "water":
                    w_idx = i
                    break
            if w_idx >= 0:
                n_w = float(fluid.getComponent(w_idx).getNumberOfmoles())
                mass_w_kg = n_w * 0.01801528
                s_frac = min(0.30, max(0.0, fluid_cfg.salinity_wt_pct / 100.0))
                mass_nacl_kg = mass_w_kg * (s_frac / max(1e-6, 1.0 - s_frac))
                n_nacl = mass_nacl_kg / 0.0584428
                if n_nacl > 0.0:
                    fluid.addComponent("Na+", n_nacl)
                    fluid.addComponent("Cl-", n_nacl)
                    fluid.setMixingRule(meta.mixing_rule)
        except Exception as exc:
            logger.warning("Could not apply NaCl salinity to fluid: %s", exc)

    fluid.setMultiPhaseCheck(True)
    if tmpl_key is not None:
        max_templates = 8 if IS_HOSTED else 32
        if len(_FLUID_TEMPLATE_CACHE) >= max_templates:
            _FLUID_TEMPLATE_CACHE.clear()
        _FLUID_TEMPLATE_CACHE[tmpl_key] = fluid.clone()
    return fluid


def compute_water_saturation_spec(
    fluid_cfg: FluidConfig,
    temperature_k: float,
    pressure_pa: float,
) -> FluidConfig:
    """Return a copy of `fluid_cfg` saturated with water at (T, P) using NeqSim `saturateWithWater()`."""
    jneqsim = get_jneqsim()
    dry_comps = [c for c in fluid_cfg.components if c.name.strip().lower() != "water" and c.amount > 0.0]
    dry_cfg = fluid_cfg.model_copy(deep=True)
    dry_cfg.components = dry_comps
    dry_cfg.water_spec_mode = "components"
    dry_cfg.water_spec_value = 0.0

    fluid = build_neqsim_fluid(dry_cfg, temperature_k, pressure_pa)
    ops = jneqsim.thermodynamicoperations.ThermodynamicOperations(fluid)
    ops.saturateWithWater()
    fluid.init(0)

    new_comps: list[ComponentSpec] = []
    tot_mass = 0.0
    if fluid_cfg.basis == "mass%":
        for i in range(int(fluid.getNumberOfComponents())):
            c = fluid.getComponent(i)
            tot_mass += float(c.getz()) * float(c.getMolarMass())
    for i in range(int(fluid.getNumberOfComponents())):
        c = fluid.getComponent(i)
        cname = str(c.getComponentName())
        if cname.endswith("_PC"):
            continue
        if fluid_cfg.basis == "mass%" and tot_mass > 0.0:
            amt = (float(c.getz()) * float(c.getMolarMass()) / tot_mass) * 100.0
        else:
            amt = float(c.getz()) * 100.0
        new_comps.append(ComponentSpec(name=cname, amount=round(amt, 6)))

    out_cfg = fluid_cfg.model_copy(deep=True)
    out_cfg.components = new_comps
    out_cfg.water_spec_mode = "components"
    out_cfg.water_spec_value = 0.0
    return out_cfg


def convert_fluid_to_mol_basis(
    fluid_cfg: FluidConfig,
    temperature_k: float = 313.15,
    pressure_pa: float = 5_000_000.0,
) -> FluidConfig:
    """Convert any FluidConfig (mol%, mass%, flow, auto water modes) to canonical mol% normalized to 100%.

    Resolves water_spec_mode and mass->mole ratios via NeqSim `fluid.init(0)` so downstream
    thermodynamic/hydrate calculations remain invariant to the user's input basis.
    """
    nf = build_neqsim_fluid(fluid_cfg, temperature_k, pressure_pa, apply_salinity=False)
    nf.init(0)
    tot_moles = max(1e-12, float(nf.getTotalNumberOfMoles()))
    mol_comps: list[ComponentSpec] = []
    for i in range(int(nf.getNumberOfComponents())):
        comp = nf.getComponent(i)
        cname = str(comp.getComponentName())
        if cname.endswith("_PC") or comp.isIsTBPfraction() or comp.isIsPlusFraction():
            continue
        amt_pct = float(comp.getNumberOfmoles()) / tot_moles * 100.0
        if amt_pct > 0.0:
            mol_comps.append(ComponentSpec(name=cname, amount=amt_pct))

    out = fluid_cfg.model_copy(deep=True)
    out.basis = "mol%"
    out.water_spec_mode = "components"
    out.water_spec_value = 0.0
    out.components = mol_comps
    for tc in out.characterization.tbp_cuts:
        if tc.amount > 0.0:
            raw_m = (tc.amount / tc.molar_mass_kg_mol) if fluid_cfg.basis == "mass%" else tc.amount
            tc.amount = raw_m / tot_moles * 100.0
    if out.characterization.plus_fraction and out.characterization.plus_fraction.amount > 0.0:
        pf = out.characterization.plus_fraction
        raw_m = (pf.amount / pf.molar_mass_kg_mol) if fluid_cfg.basis == "mass%" else pf.amount
        pf.amount = raw_m / tot_moles * 100.0
    return out


def compute_water_content_summary(
    fluid_cfg: FluidConfig,
    temperature_k: float = 313.15,
    pressure_pa: float = 5_000_000.0,
) -> dict[str, float | None]:
    """Compute canonical water mol%, mg/Sm3 (15 C, 1.01325 bar), lb/MMscf (60 F, 14.696 psia) & CPA WDP."""
    mol_cfg = convert_fluid_to_mol_basis(fluid_cfg, temperature_k, pressure_pa)
    water_pct = sum(c.amount for c in mol_cfg.components if c.name.lower() == "water")
    y_w = water_pct / 100.0
    # 1 kmol gas at ISO standard (15 C, 1.01325 bar) = R*288.15 / 101325 = 23.6445 m3/kmol
    v_molar_sm3_kmol = STD_MOLAR_VOL_M3_PER_KMOL
    mw_water_kg_kmol = 18.01528
    mg_sm3 = (y_w * mw_water_kg_kmol * 1e6) / v_molar_sm3_kmol
    # Exact inverse of input basis: 1 lb H2O = 25.1782 mol, 1 MMscf @ 60 F, 14.696 psia = 1,195,280 mol gas
    lb_mmscf = y_w * (1_195_280.0 / 25.1782)

    wdp_k: float | None = None
    if y_w > 1e-12:
        try:
            jneqsim = get_jneqsim()
            cpa_cfg = mol_cfg.model_copy(deep=True)
            cpa_cfg.eos = "CPA"
            cpa_cfg.basis = "mol%"
            fw = build_neqsim_fluid(cpa_cfg, temperature_k, pressure_pa, apply_salinity=False)
            jneqsim.thermodynamicoperations.ThermodynamicOperations(fw).waterDewPointTemperatureFlash()
            t_cand = float(fw.getTemperature("K"))
            if 150.0 <= t_cand <= 550.0:
                wdp_k = t_cand
        except Exception:
            wdp_k = None
    return {
        "water_mol_pct": water_pct,
        "mg_per_sm3": mg_sm3,
        "lb_per_mmscf": lb_mmscf,
        "water_dew_point_k": wdp_k,
        "wdp_margin_k": (temperature_k - wdp_k) if wdp_k is not None else None,
    }


def get_characterized_pseudocomponents(
    fluid_cfg: FluidConfig,
    temperature_k: float = 313.15,
    pressure_pa: float = 5_000_000.0,
) -> list[dict[str, float | str]]:
    """Return characterized pseudo-components (Tc, Pc, omega, MW, mol%) from NeqSim."""
    has_heavy = bool(
        [c for c in fluid_cfg.characterization.tbp_cuts if c.amount > 0.0]
        or (fluid_cfg.characterization.plus_fraction and fluid_cfg.characterization.plus_fraction.amount > 0.0)
    )
    if not has_heavy:
        return []
    fluid = build_neqsim_fluid(fluid_cfg, temperature_k, pressure_pa)
    fluid.init(0)
    rows: list[dict[str, float | str]] = []
    for i in range(int(fluid.getNumberOfComponents())):
        comp = fluid.getComponent(i)
        cname = str(comp.getComponentName())
        if "_PC" in cname or comp.isIsTBPfraction() or comp.isIsPlusFraction():
            rows.append(
                {
                    "name": cname,
                    "mol_pct": round(float(comp.getz()) * 100.0, 4),
                    "mw_kg_kmol": round(float(comp.getMolarMass()) * 1000.0, 2),
                    "tc_k": round(float(comp.getTC()), 2),
                    "pc_bar": round(float(comp.getPC()), 2),
                    "omega": round(float(comp.getAcentricFactor()), 4),
                }
            )
    return rows


@lru_cache(maxsize=64 if IS_HOSTED else 256)
def _run_tp_flash_cached_impl(
    fluid_json: str,
    temperature_k: float,
    pressure_pa: float,
) -> FlashSummary:
    """Pure cached TP-flash summary that raises on failure so errors are never cached."""
    cfg = FluidConfig.model_validate_json(fluid_json)
    get_jneqsim()
    from neqsim.thermo import TPflash

    fluid = build_neqsim_fluid(cfg, temperature_k, pressure_pa)
    TPflash(fluid)
    fluid.initProperties()
    summary = extract_flash_summary(fluid)
    if not summary.success:
        raise RuntimeError(summary.error_message or "TP flash returned unsuccessful result")
    return summary


def run_tp_flash_cached(
    fluid_json: str,
    temperature_k: float,
    pressure_pa: float,
) -> FlashSummary:
    """Cached TP-flash summary keyed by serialized FluidConfig + (T, P); never caches failures."""
    try:
        return _run_tp_flash_cached_impl(fluid_json, temperature_k, pressure_pa)
    except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
        logger.exception("TP flash failed at T=%.2f K, P=%.1f Pa", temperature_k, pressure_pa)
        return FlashSummary(
            success=False,
            error_message=str(exc),
            pressure_pa=pressure_pa,
            temperature_k=temperature_k,
        )


def run_tp_flash(
    fluid_cfg: FluidConfig,
    temperature_k: float,
    pressure_pa: float,
) -> tuple[Any, FlashSummary]:
    """Build fluid, execute TP flash + initProperties, and return (neqsim_fluid, FlashSummary)."""
    try:
        get_jneqsim()
        from neqsim.thermo import TPflash

        fluid = build_neqsim_fluid(fluid_cfg, temperature_k, pressure_pa)
        TPflash(fluid)
        fluid.initProperties()
        summary = extract_flash_summary(fluid)
        return fluid, summary
    except Exception as exc:
        logger.exception("TP flash failed at T=%.2f K, P=%.1f Pa", temperature_k, pressure_pa)
        return None, FlashSummary(
            success=False,
            error_message=str(exc),
            pressure_pa=pressure_pa,
            temperature_k=temperature_k,
        )


@lru_cache(maxsize=16 if IS_HOSTED else 64)
def _compute_phase_envelope_cached_impl(
    fluid_json: str,
    temperature_k: float,
    pressure_pa: float,
) -> PhaseEnvelopeResult:
    """Pure cached phase-envelope builder that raises on failure so errors are never cached."""
    cfg = FluidConfig.model_validate_json(fluid_json)
    res = compute_phase_envelope(cfg, temperature_k, pressure_pa)
    if not res.available:
        raise RuntimeError(res.error_message or "Phase envelope did not converge")
    return res


def compute_phase_envelope_cached(
    fluid_json: str,
    temperature_k: float,
    pressure_pa: float,
) -> PhaseEnvelopeResult:
    """Cached phase-envelope wrapper keyed by serialized FluidConfig + inlet (T, P)."""
    try:
        return _compute_phase_envelope_cached_impl(fluid_json, temperature_k, pressure_pa)
    except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
        logger.warning("Cached phase envelope failed at T=%.2f K, P=%.1f Pa: %s", temperature_k, pressure_pa, exc)
        return PhaseEnvelopeResult(available=False, error_message=str(exc))


def extract_flash_summary(fluid: Any) -> FlashSummary:
    """Extract SI thermodynamic and transport properties from a flashed NeqSim fluid."""
    n_phases = int(fluid.getNumberOfPhases())
    mix_rho = _safe_float(fluid.getDensity("kg/m3"), 0.0)
    mix_mu = _safe_float(fluid.getViscosity("kg/msec"), 0.0)
    mix_m = _safe_float(fluid.getMolarMass("kg/mol"), 0.0)
    p_pa = float(fluid.getPressure("bara")) * 100_000.0
    t_k = float(fluid.getTemperature("K"))

    phases: list[PhaseFlashSummary] = []
    comp_names = [str(n) for n in fluid.getComponentNames()]

    # Compute total mass per mole of mixture to obtain phase mass fractions cleanly
    total_mass_per_mol = 0.0
    phase_masses: list[float] = []
    for idx in range(n_phases):
        ph = fluid.getPhase(idx)
        beta = _safe_float(ph.getBeta(), 0.0)
        m_ph = _safe_float(ph.getMolarMass("kg/mol"), 0.0)
        pm = beta * m_ph
        phase_masses.append(pm)
        total_mass_per_mol += pm

    for idx in range(n_phases):
        ph = fluid.getPhase(idx)
        comp_x: dict[str, float] = {}
        for cname in comp_names:
            try:
                comp_x[cname] = _safe_float(ph.getComponent(cname).getx(), 0.0)
            except (jpype.JException, AttributeError, TypeError, ValueError):
                comp_x[cname] = 0.0
        mass_frac = (
            phase_masses[idx] / total_mass_per_mol if total_mass_per_mol > 0 else None
        )
        phases.append(
            PhaseFlashSummary(
                phase_name=str(ph.getPhaseTypeName()),
                mole_fraction=_safe_float(ph.getBeta(), 0.0),
                mass_fraction=mass_frac,
                density_kg_m3=_safe_float(ph.getDensity("kg/m3"), 0.0),
                viscosity_pa_s=_safe_float(ph.getViscosity("kg/msec"), 0.0),
                molar_mass_kg_mol=_safe_float(ph.getMolarMass("kg/mol"), 0.0),
                comp_mole_fractions=comp_x,
            )
        )

    ift_map: dict[str, float] = {}
    for i in range(n_phases):
        for j in range(i + 1, n_phases):
            try:
                ift = float(fluid.getInterfacialTension(i, j, "N/m"))
                if math.isfinite(ift) and ift >= 0.0:
                    label = f"{phases[i].phase_name} / {phases[j].phase_name}"
                    ift_map[label] = ift
            except (jpype.JException, RuntimeError, ValueError, TypeError, ZeroDivisionError) as exc:
                logger.debug("Optional IFT lookup failed (%d, %d): %s", i, j, exc, exc_info=True)

    return FlashSummary(
        success=True,
        pressure_pa=p_pa,
        temperature_k=t_k,
        n_phases=n_phases,
        molar_mass_kg_mol=mix_m,
        mixture_density_kg_m3=mix_rho,
        mixture_viscosity_pa_s=mix_mu,
        interfacial_tension_n_m=ift_map,
        phases=phases,
    )


_AQUEOUS_POLAR_NAMES = {"water", "meg", "deg", "teg"}


def _extract_envelope_segments(ops: Any, label_prefix: str = "") -> list[dict[str, object]]:
    """Extract finite (T[K], P[Pa]) segments from NeqSim ThermodynamicOperations."""
    segs = ops.getEnvelopeSegments()
    parsed: list[dict[str, object]] = []
    for seg in segs:
        raw_ts = [float(x) for x in seg.getTemperatures()]
        raw_ps = [float(x) * 100_000.0 for x in seg.getPressures()]  # bara -> Pa
        pts = [(t, p) for t, p in zip(raw_ts, raw_ps) if math.isfinite(t) and math.isfinite(p) and t > 0.0 and p > 0.0]
        if len(pts) >= 2:
            raw_lbl = str(seg.getPhaseType()).strip() or "Envelope"
            lbl = f"{label_prefix}{raw_lbl}".strip()
            parsed.append(
                {
                    "label": lbl,
                    "temperatures_k": [pt[0] for pt in pts],
                    "pressures_pa": [pt[1] for pt in pts],
                }
            )
    return parsed


def _pressure_grid_pa(max_p_pa: float, n_points: int = 16) -> list[float]:
    """Generate log-spaced pressure grid from 1 bar up to max(120 bar, 1.4 * operating P)."""
    p_lo = 100_000.0
    p_hi = max(12_000_000.0, min(30_000_000.0, max_p_pa * 1.4))
    ratio = (p_hi / p_lo) ** (1.0 / max(1, n_points - 1))
    return [p_lo * (ratio ** i) for i in range(n_points)]


def _trace_water_dew_line(
    fluid_cfg: FluidConfig,
    max_p_pa: float,
) -> dict[str, object] | None:
    """Compute multiphase water dew-point temperature curve vs pressure using NeqSim."""
    jneqsim = get_jneqsim()
    ts: list[float] = []
    ps: list[float] = []
    for p_pa in _pressure_grid_pa(max_p_pa, n_points=14):
        try:
            fluid = build_neqsim_fluid(fluid_cfg, 320.0, p_pa)
            ops = jneqsim.thermodynamicoperations.ThermodynamicOperations(fluid)
            ops.waterDewPointTemperatureMultiphaseFlash()
            t_dew = float(fluid.getTemperature("K"))
            if math.isfinite(t_dew) and 150.0 < t_dew < 900.0:
                if not ts or t_dew >= ts[-1] - 2.0:
                    ts.append(t_dew)
                    ps.append(p_pa)
        except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            logger.debug("Water dew-point trace step failed at %.0f Pa: %s", p_pa, exc, exc_info=True)
            continue
    if len(ts) < 2:
        return None
    return {
        "label": "Water Dew",
        "temperatures_k": ts,
        "pressures_pa": ps,
    }


def _trace_pure_saturation_curve(
    fluid_cfg: FluidConfig,
) -> tuple[dict[str, object] | None, float | None, float | None]:
    """Trace single-component vapor pressure curve from 0.55 Tc up to critical point."""
    jneqsim = get_jneqsim()
    probe = build_neqsim_fluid(fluid_cfg, 280.0, 100_000.0)
    comp = probe.getPhase(0).getComponent(0)
    comp_name = str(comp.getComponentName())
    tc = _safe_float(comp.getTC(), 0.0)
    pc_bar = _safe_float(comp.getPC(), 0.0)
    if tc <= 20.0 or pc_bar <= 0.0:
        return None, None, None

    t_start = max(50.0, 0.55 * tc)
    t_end = 0.98 * tc
    n_pts = 16
    ts: list[float] = []
    ps: list[float] = []
    for i in range(n_pts):
        t_k = t_start + i * (t_end - t_start) / max(1, n_pts - 1)
        try:
            f_pt = build_neqsim_fluid(fluid_cfg, t_k, max(0.2, 0.4 * pc_bar) * 100_000.0)
            ops = jneqsim.thermodynamicoperations.ThermodynamicOperations(f_pt)
            ops.bubblePointPressureFlash(False)
            p_bar = float(f_pt.getPressure("bara"))
            if math.isfinite(p_bar) and 0.01 <= p_bar <= pc_bar * 1.05:
                if not ps or p_bar * 100_000.0 >= ps[-1]:
                    ts.append(t_k)
                    ps.append(p_bar * 100_000.0)
        except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            logger.debug("Pure saturation trace step failed at %.2f K: %s", t_k, exc, exc_info=True)
            continue

    if ts and tc > ts[-1] and pc_bar * 100_000.0 >= ps[-1]:
        ts.append(tc)
        ps.append(pc_bar * 100_000.0)

    if len(ts) < 2:
        return None, tc, pc_bar * 100_000.0
    return (
        {
            "label": f"{comp_name} Vapor Pressure",
            "temperatures_k": ts,
            "pressures_pa": ps,
        },
        tc,
        pc_bar * 100_000.0,
    )


def _trace_dew_bubble_sweep(
    fluid_cfg: FluidConfig,
    max_p_pa: float,
) -> list[dict[str, object]]:
    """Fallback pressure-sweep dew/bubble curve tracer when calcPTphaseEnvelope cannot converge."""
    jneqsim = get_jneqsim()
    dew_t: list[float] = []
    dew_p: list[float] = []
    bub_t: list[float] = []
    bub_p: list[float] = []

    for p_pa in _pressure_grid_pa(max_p_pa, n_points=14):
        try:
            fd = build_neqsim_fluid(fluid_cfg, 250.0, p_pa)
            od = jneqsim.thermodynamicoperations.ThermodynamicOperations(fd)
            od.dewPointTemperatureFlash()
            td = float(fd.getTemperature("K"))
            if math.isfinite(td) and 40.0 < td < 900.0:
                dew_t.append(td)
                dew_p.append(p_pa)
        except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            logger.debug("Fallback dew-point flash failed at %.0f Pa: %s", p_pa, exc, exc_info=True)
        try:
            fb = build_neqsim_fluid(fluid_cfg, 180.0, p_pa)
            ob = jneqsim.thermodynamicoperations.ThermodynamicOperations(fb)
            ob.bubblePointTemperatureFlash()
            tb = float(fb.getTemperature("K"))
            if math.isfinite(tb) and 40.0 < tb < 900.0 and (not bub_t or tb >= bub_t[-1] - 5.0):
                bub_t.append(tb)
                bub_p.append(p_pa)
        except (jpype.JException, RuntimeError, ValueError, TypeError, ArithmeticError) as exc:
            logger.debug("Fallback bubble-point flash failed at %.0f Pa: %s", p_pa, exc, exc_info=True)

    segs: list[dict[str, object]] = []
    if len(dew_t) >= 2:
        segs.append({"label": "Dew", "temperatures_k": dew_t, "pressures_pa": dew_p})
    if len(bub_t) >= 2:
        segs.append({"label": "Bubble", "temperatures_k": bub_t, "pressures_pa": bub_p})
    return segs


def compute_phase_envelope(
    fluid_cfg: FluidConfig,
    temperature_k: float,
    pressure_pa: float,
) -> PhaseEnvelopeResult:
    """Compute PT phase envelope using NeqSim with robust wet/polar/single-component fallbacks."""
    try:
        jneqsim = get_jneqsim()
        fluid = build_neqsim_fluid(fluid_cfg, temperature_k, pressure_pa)
        active = [c for c in fluid_cfg.components if c.amount > 0.0]
        has_heavy = bool(
            [c for c in fluid_cfg.characterization.tbp_cuts if c.amount > 0.0]
            or (fluid_cfg.characterization.plus_fraction and fluid_cfg.characterization.plus_fraction.amount > 0.0)
        )

        # Single-component pure saturation curve
        if len(active) == 1 and not has_heavy:
            sat_seg, tc, pc_pa = _trace_pure_saturation_curve(fluid_cfg)
            if sat_seg is not None:
                return PhaseEnvelopeResult(
                    available=True,
                    note=f"Pure-component vapor-pressure curve for {active[0].name} up to critical point (Tc={tc:.1f} K).",
                    critical_temperature_k=tc,
                    critical_pressure_pa=pc_pa,
                    segments=[sat_seg],
                )
            return PhaseEnvelopeResult(
                available=False,
                error_message="Could not trace vapor-pressure curve for this single component.",
            )

        # Tier 1: Direct full-mixture NeqSim PT envelope tracer
        direct_err: str | None = None
        try:
            ops = jneqsim.thermodynamicoperations.ThermodynamicOperations(fluid)
            ops.calcPTphaseEnvelope()
            parsed = _extract_envelope_segments(ops)
            if parsed:
                return PhaseEnvelopeResult(available=True, segments=parsed)
        except Exception as exc:
            direct_err = str(exc)

        # Tier 2: Aqueous/glycol-bearing systems -> water dew line + non-aqueous envelope
        active_names_lower = {c.name.lower() for c in active}
        has_water = "water" in active_names_lower
        non_aq = [c for c in active if c.name.lower() not in _AQUEOUS_POLAR_NAMES]

        segments_out: list[dict[str, object]] = []
        notes: list[str] = []
        crit_t: float | None = None
        crit_p: float | None = None

        if len(non_aq) < len(active):
            if has_water:
                wdew = _trace_water_dew_line(fluid_cfg, pressure_pa)
                if wdew is not None:
                    segments_out.append(wdew)
                    notes.append("Water Dew line computed on the full wet mixture via NeqSim waterDewPointTemperatureMultiphaseFlash().")

            if len(non_aq) >= 2:
                dry_cfg = FluidConfig(eos=fluid_cfg.eos, basis=fluid_cfg.basis, components=non_aq)
                dry_segs: list[dict[str, object]] = []
                try:
                    dry_fluid = build_neqsim_fluid(dry_cfg, temperature_k, pressure_pa)
                    dry_ops = jneqsim.thermodynamicoperations.ThermodynamicOperations(dry_fluid)
                    dry_ops.calcPTphaseEnvelope()
                    dry_segs = _extract_envelope_segments(dry_ops, label_prefix="Dry-basis ")
                except Exception:
                    dry_segs = _trace_dew_bubble_sweep(dry_cfg, pressure_pa)
                    for s in dry_segs:
                        s["label"] = f"Dry-basis {s['label']}"
                if dry_segs:
                    segments_out.extend(dry_segs)
                    notes.append("Non-aqueous Dew/Bubble envelope traced on the water-free basis.")
            elif len(non_aq) == 1:
                pure_cfg = FluidConfig(eos=fluid_cfg.eos, basis=fluid_cfg.basis, components=non_aq)
                sat_seg, tc, pc_pa = _trace_pure_saturation_curve(pure_cfg)
                # Only plot non-aqueous pure saturation alongside water dew if Tc is not far cryogenic (< 150 K)
                if sat_seg is not None and (not has_water or (tc is not None and tc >= 150.0)):
                    segments_out.append(sat_seg)
                    crit_t, crit_p = tc, pc_pa
                    notes.append(f"{non_aq[0].name} vapor-pressure curve shown up to its critical point (Tc={tc:.1f} K).")

            if segments_out:
                return PhaseEnvelopeResult(
                    available=True,
                    note=" ".join(notes),
                    critical_temperature_k=crit_t,
                    critical_pressure_pa=crit_p,
                    segments=segments_out,
                )

        # Tier 3: Dry multicomponent fallback (e.g. PC-SAFT or difficult mixtures)
        sweep_segs = _trace_dew_bubble_sweep(fluid_cfg, pressure_pa)
        if sweep_segs:
            return PhaseEnvelopeResult(
                available=True,
                note="Constructed via NeqSim dew/bubble temperature flashes across pressure (direct envelope tracer did not converge).",
                segments=sweep_segs,
            )

        return PhaseEnvelopeResult(
            available=False,
            error_message=direct_err or "NeqSim could not converge a phase envelope for this mixture/EoS.",
        )
    except Exception as exc:
        logger.warning("Phase envelope failed: %s", exc)
        return PhaseEnvelopeResult(available=False, error_message=str(exc))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError, jpype.JException):
        return default


def _segment_floats(seg: dict[str, object], key: str) -> list[float]:
    raw = seg.get(key)
    if not isinstance(raw, (list, tuple)):
        return []
    return [float(x) for x in raw if isinstance(x, (int, float))]


def _curve_margin(
    t_k: float,
    p_pa: float,
    segments: list[dict[str, object]],
    kind: str,
    t_span: float,
    logp_span: float,
) -> tuple[float | None, float | None]:
    """Return signed (dt_k, dp_pa) from node (t_k, p_pa) to matching envelope segments ('DEW' or 'BUBBLE').

    Positive dt_k means warmer than curve at same P (or nearest curve point); positive dp_pa means higher P.
    """
    edges: list[tuple[float, float, float, float]] = []
    for seg in segments:
        if kind not in str(seg.get("label", "")).upper():
            continue
        ts = _segment_floats(seg, "temperatures_k")
        ps = _segment_floats(seg, "pressures_pa")
        for i in range(len(ts) - 1):
            if ps[i] > 0 and ps[i + 1] > 0:
                edges.append((ts[i], ps[i], ts[i + 1], ps[i + 1]))
    if not edges:
        return None, None

    best_dt: float | None = None
    best_dp: float | None = None
    for t1, p1, t2, p2 in edges:
        if (p1 - p_pa) * (p2 - p_pa) <= 0.0 and abs(p2 - p1) > 1e-6:
            frac = (p_pa - p1) / (p2 - p1)
            t_cross = t1 + frac * (t2 - t1)
            dt = t_k - t_cross
            if best_dt is None or abs(dt) < abs(best_dt):
                best_dt = dt
        if (t1 - t_k) * (t2 - t_k) <= 0.0 and abs(t2 - t1) > 1e-6:
            frac = (t_k - t1) / (t2 - t1)
            p_cross = p1 + frac * (p2 - p1)
            dp = p_pa - p_cross
            if best_dp is None or abs(dp) < abs(best_dp):
                best_dp = dp

    if best_dt is not None and best_dp is not None:
        return best_dt, best_dp

    # Fallback: closest point on polyline in normalized (T, ln P) coordinates
    best_norm = float("inf")
    fb_dt = 0.0
    fb_dp = 0.0
    ln_p = math.log(max(p_pa, 1.0))
    for t1, p1, t2, p2 in edges:
        x1, y1 = t1 / t_span, math.log(max(p1, 1.0)) / logp_span
        x2, y2 = t2 / t_span, math.log(max(p2, 1.0)) / logp_span
        px, py = t_k / t_span, ln_p / logp_span
        dx, dy = x2 - x1, y2 - y1
        denom = dx * dx + dy * dy
        s = 0.0 if denom <= 1e-18 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / denom))
        cx = x1 + s * dx
        cy = y1 + s * dy
        d = math.hypot(px - cx, py - cy)
        if d < best_norm:
            best_norm = d
            fb_dt = t_k - (t1 + s * (t2 - t1))
            fb_dp = p_pa - math.exp((math.log(max(p1, 1.0)) + s * (math.log(max(p2, 1.0)) - math.log(max(p1, 1.0)))))

    return (best_dt if best_dt is not None else fb_dt), (best_dp if best_dp is not None else fb_dp)


def analyze_phase_envelope_path(
    env: PhaseEnvelopeResult,
    nodes: list[NodeProfilePoint],
) -> PhasePathAnalysis:
    """Evaluate distance from every operating node (T, P) to dew/bubble curves and flag phase changes."""
    if not nodes:
        return PhasePathAnalysis(envelope_available=env.available)

    # 1. Detect condensation / evaporation directly from NeqSim node flash fractions
    events: list[str] = []
    warnings: list[str] = []
    condensation = False
    evaporation = False

    liq_fracs = [n.phase_frac_oil + n.phase_frac_aq for n in nodes]
    min_liq = liq_fracs[0]
    min_liq_dist = nodes[0].distance_m
    max_liq = liq_fracs[0]
    max_liq_dist = nodes[0].distance_m
    max_cond_gain = 0.0
    cond_span = (nodes[0].distance_m, nodes[0].distance_m, 0.0, 0.0)
    max_evap_drop = 0.0
    evap_span = (nodes[0].distance_m, nodes[0].distance_m, 0.0, 0.0)

    for idx in range(1, len(nodes)):
        lf = liq_fracs[idx]
        d_m = nodes[idx].distance_m
        if lf - min_liq > max_cond_gain:
            max_cond_gain = lf - min_liq
            cond_span = (min_liq_dist, d_m, min_liq, lf)
        if max_liq - lf > max_evap_drop:
            max_evap_drop = max_liq - lf
            evap_span = (max_liq_dist, d_m, max_liq, lf)
        if lf < min_liq:
            min_liq = lf
            min_liq_dist = d_m
        if lf > max_liq:
            max_liq = lf
            max_liq_dist = d_m

    if max_cond_gain > 0.002:
        condensation = True
        msg = (
            f"Condensation detected along pipeline: liquid mole fraction rises from "
            f"{cond_span[2]:.3f} ({cond_span[0]:.0f} m) to {cond_span[3]:.3f} ({cond_span[1]:.0f} m)."
        )
        events.append(msg)
        warnings.append(msg)

    if max_evap_drop > 0.002:
        evaporation = True
        msg = (
            f"Evaporation / flashing detected along pipeline: liquid mole fraction drops from "
            f"{evap_span[2]:.3f} ({evap_span[0]:.0f} m) to {evap_span[3]:.3f} ({evap_span[1]:.0f} m)."
        )
        events.append(msg)
        warnings.append(msg)

    if not env.available or not env.segments:
        return PhasePathAnalysis(
            envelope_available=False,
            condensation_detected=condensation,
            evaporation_detected=evaporation,
            events=events,
            warnings=warnings,
        )

    all_ts = [t for s in env.segments for t in _segment_floats(s, "temperatures_k")]
    all_ps = [p for s in env.segments for p in _segment_floats(s, "pressures_pa") if p > 0]
    t_span = max((max(all_ts) - min(all_ts)) if all_ts else 100.0, 10.0)
    logp_span = max(
        (math.log(max(all_ps)) - math.log(min(all_ps))) if all_ps else 2.0,
        0.2,
    )

    margins: list[PhasePathPointMargin] = []
    min_dew_dt: float | None = None
    min_dew_dp: float | None = None
    min_dew_d: float | None = None
    min_bub_dt: float | None = None
    min_bub_dp: float | None = None
    min_bub_d: float | None = None

    for n in nodes:
        dew_dt, dew_dp = _curve_margin(n.temperature_k, n.pressure_pa, env.segments, "DEW", t_span, logp_span)
        bub_dt, bub_dp = _curve_margin(n.temperature_k, n.pressure_pa, env.segments, "BUBBLE", t_span, logp_span)
        margins.append(
            PhasePathPointMargin(
                distance_m=n.distance_m,
                temperature_k=n.temperature_k,
                pressure_pa=n.pressure_pa,
                dew_dt_k=dew_dt,
                dew_dp_pa=dew_dp,
                bubble_dt_k=bub_dt,
                bubble_dp_pa=bub_dp,
            )
        )
        if dew_dt is not None and (min_dew_dt is None or abs(dew_dt) < abs(min_dew_dt)):
            min_dew_dt = dew_dt
            min_dew_dp = dew_dp
            min_dew_d = n.distance_m
        if bub_dt is not None and (min_bub_dt is None or abs(bub_dt) < abs(min_bub_dt)):
            min_bub_dt = bub_dt
            min_bub_dp = bub_dp
            min_bub_d = n.distance_m

    dew_signs = [m.dew_dt_k for m in margins if m.dew_dt_k is not None]
    if dew_signs and min(dew_signs) < 0.0 < max(dew_signs):
        w = "Operating PT path crosses the dew-point curve along the pipeline."
        if w not in warnings:
            warnings.append(w)
    elif min_dew_dt is not None and abs(min_dew_dt) < 5.0 and not condensation:
        warnings.append(
            f"Operating path approaches within {abs(min_dew_dt):.1f} K of the dew curve at {min_dew_d:.0f} m."
        )

    bub_signs = [m.bubble_dt_k for m in margins if m.bubble_dt_k is not None]
    if bub_signs and min(bub_signs) < 0.0 < max(bub_signs):
        w = "Operating PT path crosses the bubble-point curve (flashing/condensation transition)."
        if w not in warnings:
            warnings.append(w)
    elif min_bub_dt is not None and abs(min_bub_dt) < 5.0 and not evaporation:
        warnings.append(
            f"Operating path approaches within {abs(min_bub_dt):.1f} K of the bubble curve at {min_bub_d:.0f} m."
        )

    return PhasePathAnalysis(
        envelope_available=True,
        min_dew_dt_k=min_dew_dt,
        min_dew_dp_pa=min_dew_dp,
        min_dew_node_distance_m=min_dew_d,
        min_bubble_dt_k=min_bub_dt,
        min_bubble_dp_pa=min_bub_dp,
        min_bubble_node_distance_m=min_bub_d,
        condensation_detected=condensation,
        evaporation_detected=evaporation,
        events=events,
        warnings=warnings,
        node_margins=margins,
        computed_outside_neqsim=True,
    )
