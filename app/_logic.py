"""Pure, UI-framework-free helpers extracted from app/ui_*.py for direct unit testing."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from core.fluids import parse_composition_text
from core.logging_config import get_logger
from core.pipeline import TYPICAL_FITTING_K
from core.results import ComponentSpec, InlineFittingSpec, OperatingCaseSpec, OperatingConditions, PipeSectionConfig
from core.standards import PipeCatalogEntry
from core.units import pressure_to_si, temperature_from_si, temperature_to_si

logger = get_logger(__name__)


def match_pipe_schedule_label(sec: PipeSectionConfig, catalog: list[PipeCatalogEntry]) -> str:
    """Return matching NPS/schedule label for a section's OD/wall or 'Custom OD / WT'."""
    od_cur_m = sec.od_m if sec.od_m is not None else (sec.diameter_m + 2.0 * sec.wall_thickness_m)
    return next(
        (
            sp.label
            for sp in catalog
            if abs(od_cur_m - sp.od_m) < 3e-4 and abs(sec.wall_thickness_m - sp.wall_m) < 2e-4
        ),
        "Custom OD / WT",
    )


def apply_fitting_preset_selection(sec: PipeSectionConfig, fitting_label: str) -> bool:
    """Update standalone fitting label & Crane K if selection changed; return True if modified."""
    if fitting_label != sec.fitting_label and fitting_label in TYPICAL_FITTING_K:
        sec.fitting_label = fitting_label
        sec.k_minor = TYPICAL_FITTING_K[fitting_label]
        return True
    return False


def parse_inline_fittings_rows(rows: Iterable[Mapping[str, Any]]) -> list[InlineFittingSpec]:
    """Parse edited inline-fitting table records into `InlineFittingSpec` objects."""
    parsed: list[InlineFittingSpec] = []
    for fr in rows:
        lbl = str(fr.get("Fitting") or "").strip()
        if not lbl:
            continue
        k_method_raw = str(fr.get("K Method") or "Crane")
        k_method = k_method_raw if k_method_raw in ("Crane", "Hooper 2-K", "Darby 3-K") else "Crane"
        parsed.append(
            InlineFittingSpec(
                fitting_label=lbl,
                distance_m=max(0.0, float(fr.get("Distance (m)") or 0.0)),
                count=max(1, int(fr.get("Count") or 1)),
                k_method=k_method,  # type: ignore[arg-type]
            )
        )
    return parsed


def ambient_override_to_display(
    override_k: float | None,
    global_ambient_k: float,
    temp_unit: str,
) -> float:
    """Convert section ambient override (or global default) from K to user display temperature."""
    base_k = override_k if override_k is not None else global_ambient_k
    return float(round(temperature_from_si(base_k, temp_unit), 2))


def ambient_override_from_display(
    display_val: float,
    temp_unit: str,
    enabled: bool,
) -> float | None:
    """Convert display ambient override value back to SI Kelvin, or None when disabled."""
    if not enabled:
        return None
    return temperature_to_si(float(display_val), temp_unit)


def pick_default_component(db_components: list[str], existing_names: set[str]) -> str:
    """Choose the next suggested component from the database that is not already present."""
    if not db_components:
        return ""
    for cand in ["water", "CO2", "methane", "ethane", "propane", "nitrogen", *db_components]:
        if cand in db_components and cand not in existing_names:
            return cand
    return db_components[0]


def merge_parsed_components(
    existing: list[ComponentSpec],
    parsed_specs: list[ComponentSpec],
    replace_mode: bool,
) -> list[ComponentSpec]:
    """Return updated ComponentSpec list after applying parsed imports in replace or merge mode."""
    if replace_mode:
        return [sp.model_copy(deep=True) for sp in parsed_specs]
    merged = [c.model_copy(deep=True) for c in existing]
    by_name = {c.name: c for c in merged}
    for sp in parsed_specs:
        if sp.name in by_name:
            by_name[sp.name].amount = sp.amount
        else:
            copied = sp.model_copy(deep=True)
            merged.append(copied)
            by_name[copied.name] = copied
    return merged


def import_composition_text(
    raw_text: str,
    db_components: list[str],
    existing: list[ComponentSpec],
    replace_mode: bool,
) -> tuple[list[ComponentSpec], dict[str, str], list[str], list[ComponentSpec]]:
    """Parse pasted/CSV composition text and return (updated_list, alias_hits, unmatched, parsed_specs)."""
    parsed_specs, alias_hits, unmatched = parse_composition_text(raw_text, db_components)
    if not parsed_specs:
        return [c.model_copy(deep=True) for c in existing], alias_hits, unmatched, []
    updated = merge_parsed_components(existing, parsed_specs, replace_mode=replace_mode)
    return updated, alias_hits, unmatched, parsed_specs


def default_operating_cases(cond: OperatingConditions) -> list[OperatingCaseSpec]:
    """Generate default Turndown / Normal / Peak / Late-Life operating cases from conditions."""
    return [
        OperatingCaseSpec(
            name="Turndown (50%)",
            flow_value=cond.flow_value * 0.5,
            flow_unit=cond.flow_unit,
            inlet_pressure_pa=cond.inlet_pressure_pa,
            inlet_temperature_k=cond.inlet_temperature_k,
        ),
        OperatingCaseSpec(
            name="Normal (100%)",
            flow_value=cond.flow_value,
            flow_unit=cond.flow_unit,
            inlet_pressure_pa=cond.inlet_pressure_pa,
            inlet_temperature_k=cond.inlet_temperature_k,
        ),
        OperatingCaseSpec(
            name="Peak (130%)",
            flow_value=cond.flow_value * 1.3,
            flow_unit=cond.flow_unit,
            inlet_pressure_pa=cond.inlet_pressure_pa,
            inlet_temperature_k=cond.inlet_temperature_k,
        ),
        OperatingCaseSpec(
            name="Late-Life Low P",
            flow_value=cond.flow_value * 0.75,
            flow_unit=cond.flow_unit,
            inlet_pressure_pa=max(5e5, cond.inlet_pressure_pa * 0.65),
            inlet_temperature_k=max(260.0, cond.inlet_temperature_k - 10.0),
        ),
    ]


def parse_operating_cases_rows(
    rows: Iterable[Mapping[str, Any]],
    pressure_unit: str,
    temp_unit: str,
    default_flow_unit: str,
) -> list[OperatingCaseSpec]:
    """Parse edited operating-case table records into validated `OperatingCaseSpec` objects."""
    t_disp = f"deg{temp_unit}" if temp_unit in ("C", "F") else temp_unit
    p_col = f"Inlet P ({pressure_unit})"
    t_col = f"Inlet T ({t_disp})"
    parsed_cases: list[OperatingCaseSpec] = []
    for r in rows:
        try:
            nm = str(r["Case"] or "").strip()
            fv = float(r["Flow Value"])
            fu = str(r["Flow Unit"] or default_flow_unit)
            ip = pressure_to_si(float(r[p_col]), pressure_unit)
            it = temperature_to_si(float(r[t_col]), temp_unit)
            wm = str(r.get("Water Mode") or "inherit")
            wc_raw = r.get("Water Value")
            wc: float | None
            if wc_raw is None or (isinstance(wc_raw, float) and math.isnan(wc_raw)) or str(wc_raw) in ("<NA>", "nan", "NaN", "None", ""):
                wc = None
            else:
                wc = float(wc_raw)
            if nm and math.isfinite(fv) and math.isfinite(ip) and math.isfinite(it) and fv > 0 and ip > 0 and it > 0:
                parsed_cases.append(
                    OperatingCaseSpec(
                        name=nm,
                        flow_value=fv,
                        flow_unit=fu,
                        inlet_pressure_pa=ip,
                        inlet_temperature_k=it,
                        water_spec_mode=wm,  # type: ignore[arg-type]
                        water_cut_or_amount=wc,
                    )
                )
        except (ValueError, TypeError, KeyError) as exc:
            logger.warning("Skipped invalid operating-case table row: %s", exc, exc_info=True)
            continue
    return parsed_cases
