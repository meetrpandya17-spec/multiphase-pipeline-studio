"""Unit conversions between UI display units and internal SI units.

Internal SI units used throughout core/:
- Pressure: Pa
- Temperature: K
- Length / Diameter / Elevation / Roughness: m
- Mass flow: kg/s
- Density: kg/m3
- Viscosity: Pa*s
- Velocity: m/s
- Heat transfer coefficient U: W/(m2*K)
- Surface tension: N/m
"""

from __future__ import annotations

from dataclasses import dataclass

# Standard physical & conversion constants (exact SI definitions)
G_ACCEL = 9.80665
PA_PER_BAR = 100_000.0
ZERO_C_K = 273.15
M_PER_FT = 0.3048
M_PER_IN = 0.0254
FAHRENHEIT_PER_KELVIN = 9.0 / 5.0  # 1.8 exact

# Standard reference conditions for Sm3 (15 degC, 1.01325 bar)
STD_TEMP_K = 288.15
STD_PRES_PA = 101_325.0
STD_PRES_BARA = STD_PRES_PA / PA_PER_BAR
R_GAS = 8.31446261815324
STD_MOLAR_VOL_M3_PER_KMOL = (R_GAS * STD_TEMP_K / STD_PRES_PA) * 1000.0  # ~23.6445 m3/kmol

PRESSURE_UNITS = ("bar", "MPa", "kPa", "psi", "Pa")
TEMP_UNITS = ("C", "K", "F")
FLOW_UNITS = ("kg/s", "kg/h", "kmol/h", "Sm3/h")
LENGTH_UNITS = ("m", "km", "ft")
DIAMETER_UNITS = ("m", "mm", "in")

_PRESSURE_TO_PA = {
    "Pa": 1.0,
    "kPa": 1_000.0,
    "bar": PA_PER_BAR,
    "bara": PA_PER_BAR,
    "MPa": 1_000_000.0,
    "psi": 6_894.757293168361,
    "psia": 6_894.757293168361,
}

_LENGTH_TO_M = {
    "m": 1.0,
    "mm": 1e-3,
    "km": 1_000.0,
    "in": M_PER_IN,
    "ft": M_PER_FT,
}


@dataclass(frozen=True)
class UnitPreferences:
    """User-selected display units (calculations always run in SI)."""

    pressure: str = "bar"
    temperature: str = "C"
    flow: str = "kg/h"
    length: str = "m"
    diameter: str = "mm"


def pressure_to_si(value: float, unit: str) -> float:
    """Convert pressure from `unit` to Pa."""
    if unit not in _PRESSURE_TO_PA:
        raise ValueError(f"Unsupported pressure unit: {unit!r}")
    return float(value) * _PRESSURE_TO_PA[unit]


def pressure_from_si(value_pa: float, unit: str) -> float:
    """Convert pressure from Pa to `unit`."""
    if unit not in _PRESSURE_TO_PA:
        raise ValueError(f"Unsupported pressure unit: {unit!r}")
    return float(value_pa) / _PRESSURE_TO_PA[unit]


def temperature_to_si(value: float, unit: str) -> float:
    """Convert temperature from `unit` ('C', 'K', 'F') to K."""
    v = float(value)
    if unit == "K":
        return v
    if unit == "C":
        return v + ZERO_C_K
    if unit == "F":
        return (v - 32.0) / FAHRENHEIT_PER_KELVIN + ZERO_C_K
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def temperature_from_si(value_k: float, unit: str) -> float:
    """Convert temperature from K to `unit` ('C', 'K', 'F')."""
    v = float(value_k)
    if unit == "K":
        return v
    if unit == "C":
        return v - ZERO_C_K
    if unit == "F":
        return (v - ZERO_C_K) * FAHRENHEIT_PER_KELVIN + 32.0
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def temp_delta_from_si(delta_k: float, unit: str) -> float:
    """Convert a temperature difference from K to `unit` ('C', 'K', 'F')."""
    v = float(delta_k)
    if unit in ("K", "C"):
        return v
    if unit == "F":
        return v * FAHRENHEIT_PER_KELVIN
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def temp_delta_to_si(delta_val: float, unit: str) -> float:
    """Convert a temperature difference from `unit` ('C', 'K', 'F') to K."""
    v = float(delta_val)
    if unit in ("K", "C"):
        return v
    if unit == "F":
        return v / FAHRENHEIT_PER_KELVIN
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def length_to_si(value: float, unit: str) -> float:
    """Convert length/diameter/roughness from `unit` to m."""
    if unit not in _LENGTH_TO_M:
        raise ValueError(f"Unsupported length unit: {unit!r}")
    return float(value) * _LENGTH_TO_M[unit]


def length_from_si(value_m: float, unit: str) -> float:
    """Convert length/diameter/roughness from m to `unit`."""
    if unit not in _LENGTH_TO_M:
        raise ValueError(f"Unsupported length unit: {unit!r}")
    return float(value_m) / _LENGTH_TO_M[unit]


def flow_to_kg_s(value: float, unit: str, molar_mass_kg_per_mol: float | None = None) -> float:
    """Convert flow rate from `unit` to SI kg/s.

    `molar_mass_kg_per_mol` is required for `kmol/h` and `Sm3/h`.
    """
    v = float(value)
    if unit == "kg/s":
        return v
    if unit == "kg/h":
        return v / 3600.0
    if unit in ("kmol/h", "Sm3/h"):
        if molar_mass_kg_per_mol is None or molar_mass_kg_per_mol <= 0:
            raise ValueError(
                f"Positive mixture molar mass (kg/mol) is required to convert {unit!r} to kg/s."
            )
        m_kg_per_kmol = molar_mass_kg_per_mol * 1000.0
        if unit == "kmol/h":
            return (v * m_kg_per_kmol) / 3600.0
        # Sm3/h -> kmol/h -> kg/s
        kmol_per_h = v / STD_MOLAR_VOL_M3_PER_KMOL
        return (kmol_per_h * m_kg_per_kmol) / 3600.0
    raise ValueError(f"Unsupported flow unit: {unit!r}")


def flow_from_kg_s(
    value_kg_s: float, unit: str, molar_mass_kg_per_mol: float | None = None
) -> float:
    """Convert SI mass flow (kg/s) to `unit`."""
    v = float(value_kg_s)
    if unit == "kg/s":
        return v
    if unit == "kg/h":
        return v * 3600.0
    if unit in ("kmol/h", "Sm3/h"):
        if molar_mass_kg_per_mol is None or molar_mass_kg_per_mol <= 0:
            raise ValueError(
                f"Positive mixture molar mass (kg/mol) is required to convert kg/s to {unit!r}."
            )
        m_kg_per_kmol = molar_mass_kg_per_mol * 1000.0
        kmol_per_h = (v * 3600.0) / m_kg_per_kmol
        if unit == "kmol/h":
            return kmol_per_h
        return kmol_per_h * STD_MOLAR_VOL_M3_PER_KMOL
    raise ValueError(f"Unsupported flow unit: {unit!r}")
