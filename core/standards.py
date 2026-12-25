"""Typed reference loaders for ASME/API pipe schedules, material grades, fittings, and aliases."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class PipeCatalogEntry:
    """Single nominal pipe size and wall specification (OD, WT, derived ID)."""

    nps: str
    dn: int
    schedule: str
    od_mm: float
    wall_mm: float
    standard: str  # "ASME B36.10M", "API 5L", "ISO DN"

    @property
    def id_mm(self) -> float:
        return self.od_mm - 2.0 * self.wall_mm

    @property
    def od_m(self) -> float:
        return self.od_mm / 1000.0

    @property
    def wall_m(self) -> float:
        return self.wall_mm / 1000.0

    @property
    def id_m(self) -> float:
        return self.id_mm / 1000.0

    @property
    def label(self) -> str:
        if self.standard == "ISO DN":
            return f"DN {self.dn} (WT {self.wall_mm:.1f} mm)"
        return f'NPS {self.nps} ({self.schedule})'


@dataclass(frozen=True)
class MaterialGradeSpec:
    """Mechanical properties and indicative allowable stresses for pipe grades."""

    grade: str
    family: str
    smys_mpa: float
    smts_mpa: float
    allowable_stress_b313_mpa: float
    density_kg_m3: float
    cp_j_kgk: float
    k_w_mk: float
    y_factor_b313: float
    min_temp_c: float
    max_temp_c: float


@dataclass(frozen=True)
class FittingCatalogEntry:
    """Crane TP-410 / Hooper 2-K / Darby 3-K minor-loss coefficient definition."""

    label: str
    category: str
    k_std: float
    le_d: float
    hooper_k1: float
    hooper_kinf: float
    darby_k1: float
    darby_ki: float
    darby_kd: float


@lru_cache(maxsize=8)
def _load_json(filename: str) -> dict[str, Any]:
    path = DATA_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def get_pipe_schedules_meta() -> tuple[str, str]:
    """Return (source, edition_note) for the pipe schedules table."""
    raw = _load_json("pipe_schedules.json")
    return str(raw.get("source", "")), str(raw.get("edition_note", ""))


def get_pipe_catalog(standard_filter: str = "ASME") -> list[PipeCatalogEntry]:
    """Return pipe schedule entries filtered by standard ('ASME', 'API5L', 'DN', or 'ALL')."""
    raw = _load_json("pipe_schedules.json")
    filt = standard_filter.strip().upper()
    asme_rows = [
        PipeCatalogEntry(
            nps=str(r["nps"]),
            dn=int(r["dn"]),
            schedule=str(r["schedule"]),
            od_mm=float(r["od_mm"]),
            wall_mm=float(r["wall_mm"]),
            standard="ASME B36.10M",
        )
        for r in raw.get("asme_schedules", [])
    ]
    if filt in ("ASME", "ASME B36.10M"):
        return asme_rows

    if filt in ("API5L", "API 5L"):
        # Distinct NPS + OD paired with standard API 5L line-pipe wall series
        seen_od: dict[float, tuple[str, int]] = {}
        for r in asme_rows:
            if r.od_mm >= 60.3 and r.od_mm not in seen_od:
                seen_od[r.od_mm] = (r.nps, r.dn)
        api_entries: list[PipeCatalogEntry] = []
        for od_mm, (nps, dn) in sorted(seen_od.items()):
            for wt in raw.get("api5l_walls_mm", []):
                w = float(wt)
                if od_mm - 2.0 * w >= 20.0:
                    api_entries.append(
                        PipeCatalogEntry(
                            nps=nps,
                            dn=dn,
                            schedule=f"WT {w:.1f} mm",
                            od_mm=od_mm,
                            wall_mm=w,
                            standard="API 5L",
                        )
                    )
        return api_entries

    if filt in ("DN", "ISO DN", "METRIC"):
        dn_entries: list[PipeCatalogEntry] = []
        for row in raw.get("dn_metric_series", []):
            dn_val = int(row["dn"])
            od_mm = float(row["od_mm"])
            for w in row.get("walls_mm", []):
                dn_entries.append(
                    PipeCatalogEntry(
                        nps=f"DN{dn_val}",
                        dn=dn_val,
                        schedule=f"WT {float(w):.1f} mm",
                        od_mm=od_mm,
                        wall_mm=float(w),
                        standard="ISO DN",
                    )
                )
        return dn_entries

    return asme_rows + get_pipe_catalog("DN")


def get_materials_meta() -> tuple[str, str]:
    raw = _load_json("materials.json")
    return str(raw.get("source", "")), str(raw.get("edition_note", ""))


def get_material_grades() -> dict[str, MaterialGradeSpec]:
    raw = _load_json("materials.json")
    return {
        str(m["grade"]): MaterialGradeSpec(
            grade=str(m["grade"]),
            family=str(m["family"]),
            smys_mpa=float(m["smys_mpa"]),
            smts_mpa=float(m["smts_mpa"]),
            allowable_stress_b313_mpa=float(m["allowable_stress_b313_mpa"]),
            density_kg_m3=float(m["density_kg_m3"]),
            cp_j_kgk=float(m["cp_j_kgk"]),
            k_w_mk=float(m["k_w_mk"]),
            y_factor_b313=float(m["y_factor_b313"]),
            min_temp_c=float(m["min_temp_c"]),
            max_temp_c=float(m["max_temp_c"]),
        )
        for m in raw.get("materials", [])
    }


def get_b318_location_factors() -> dict[str, float]:
    raw = _load_json("materials.json")
    return {str(k): float(v) for k, v in raw.get("b318_location_factors", {}).items()}


def get_b318_hydrotest_factors() -> dict[str, float]:
    raw = _load_json("materials.json")
    return {str(k): float(v) for k, v in raw.get("b318_hydrotest_factors", {}).items()}


def get_b318_temp_derating(temperature_k: float) -> float:
    """Linearly interpolate ASME B31.8 Table 841.1.8 temperature derating factor T."""
    t_c = temperature_k - 273.15
    pts = [(float(r["temp_c"]), float(r["factor"])) for r in _load_json("materials.json").get("b318_temp_derating", [])]
    if not pts:
        return 1.0
    if t_c <= pts[0][0]:
        return pts[0][1]
    if t_c >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        t1, f1 = pts[i]
        t2, f2 = pts[i + 1]
        if t1 <= t_c <= t2:
            frac = (t_c - t1) / max(t2 - t1, 1e-9)
            return f1 + frac * (f2 - f1)
    return 1.0


def get_fittings_catalog() -> dict[str, FittingCatalogEntry]:
    raw = _load_json("fittings_and_roughness.json")
    return {
        str(f["label"]): FittingCatalogEntry(
            label=str(f["label"]),
            category=str(f["category"]),
            k_std=float(f["k_std"]),
            le_d=float(f["le_d"]),
            hooper_k1=float(f["hooper_k1"]),
            hooper_kinf=float(f["hooper_kinf"]),
            darby_k1=float(f["darby_k1"]),
            darby_ki=float(f["darby_ki"]),
            darby_kd=float(f["darby_kd"]),
        )
        for f in raw.get("fittings", [])
    }


def get_roughness_presets() -> list[tuple[str, float]]:
    """Return list of (label, roughness_m) from fittings_and_roughness.json."""
    raw = _load_json("fittings_and_roughness.json")
    return [
        (str(r["label"]), float(r["roughness_mm"]) * 1e-3)
        for r in raw.get("roughness_presets", [])
    ]


def get_fittings_meta() -> tuple[str, str]:
    raw = _load_json("fittings_and_roughness.json")
    return str(raw.get("source", "")), str(raw.get("edition_note", ""))


def get_component_aliases() -> dict[str, str]:
    raw = _load_json("component_aliases.json")
    return {str(k).lower(): str(v) for k, v in raw.get("aliases", {}).items()}


def get_flanges_meta() -> tuple[str, str]:
    """Return (source, edition_note) for the ASME B16.5 flange P-T rating catalog."""
    raw = _load_json("flanges.json")
    return str(raw.get("source", "")), str(raw.get("edition_note", ""))


def get_flange_ratings_at_temp(temperature_k: float) -> list[dict[str, float | str]]:
    """Interpolate ASME B16.5 Group 1.1 allowable working pressure (bar) at design temperature."""
    raw = _load_json("flanges.json")
    temps = [float(t) for t in raw.get("temperatures_c", [])]
    classes = raw.get("classes", {})
    t_c = temperature_k - 273.15
    rows: list[dict[str, float | str]] = []
    for cls_name, vals in classes.items():
        p_vals = [float(v) for v in vals]
        if not temps or not p_vals:
            continue
        if t_c <= temps[0]:
            p_bar = p_vals[0]
        elif t_c >= temps[-1]:
            p_bar = p_vals[-1]
        else:
            p_bar = p_vals[-1]
            for i in range(len(temps) - 1):
                if temps[i] <= t_c <= temps[i + 1]:
                    frac = (t_c - temps[i]) / max(temps[i + 1] - temps[i], 1e-9)
                    p_bar = p_vals[i] + frac * (p_vals[i + 1] - p_vals[i])
                    break
        rows.append(
            {
                "flange_class": str(cls_name),
                "rating_barg": round(p_bar, 2),
                "rating_pa": p_bar * 100_000.0 + 101_325.0,
            }
        )
    return rows


def select_minimum_flange_class(design_pressure_pa: float, design_temperature_k: float) -> tuple[str | None, float | None, list[dict[str, float | str]]]:
    """Return (min_passing_class, rating_pa_at_T, all_class_rows) for design pressure & temperature."""
    rows = get_flange_ratings_at_temp(design_temperature_k)
    des_p_barg = (design_pressure_pa - 101_325.0) / 100_000.0
    for r in rows:
        r["passes"] = float(r["rating_barg"]) >= des_p_barg - 1e-6  # type: ignore[assignment]
    passing = [r for r in rows if bool(r.get("passes"))]
    if passing:
        best = passing[0]
        return str(best["flange_class"]), float(best["rating_pa"]), rows
    return None, None, rows
