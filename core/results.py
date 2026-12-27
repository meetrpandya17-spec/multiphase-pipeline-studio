"""Pydantic data models for inputs, live flash results, pipe sections, and simulation outputs.

All dimensional physical quantities are stored in SI units:
- Pressure: Pa
- Temperature: K
- Length / Diameter / Elevation / Roughness: m
- Mass flow: kg/s
- Density: kg/m3
- Viscosity: Pa*s
- Velocity: m/s
- Surface tension: N/m
"""

from __future__ import annotations

import json
from typing import Any, Literal
import warnings

from pydantic import BaseModel, Field, model_validator

SectionType = Literal[
    "Horizontal",
    "Inclined",
    "Vertical up",
    "Vertical down",
    "Elbow 90 deg",
    "Generic fitting (K only)",
]

ThermalMode = Literal["ADIABATIC", "ISOTHERMAL", "SPECIFIED_U"]

PipeModelName = Literal[
    "PipeBeggsAndBrills",
    "TwoFluidPipe",
    "PipeGray",
]

CompositionBasis = Literal["mol%", "mass%", "flow"]


class ComponentSpec(BaseModel):
    """Single component entry in the fluid composition table."""

    name: str
    amount: float = Field(ge=0.0)


class TbpCutSpec(BaseModel):
    """True Boiling Point (TBP) heavy oil / condensate cut definition."""

    name: str = "C7"
    amount: float = Field(default=0.0, ge=0.0)
    molar_mass_kg_mol: float = Field(default=0.100, gt=0.01, le=2.0)
    specific_gravity: float = Field(default=0.740, gt=0.40, le=1.30)
    boiling_point_k: float | None = Field(default=None, gt=150.0, le=1200.0)


class PlusFractionSpec(BaseModel):
    """C7+ / C10+ residual plus fraction for NeqSim characterization."""

    name: str = "C10+"
    amount: float = Field(default=0.0, ge=0.0)
    molar_mass_kg_mol: float = Field(default=0.220, gt=0.05, le=2.5)
    specific_gravity: float = Field(default=0.840, gt=0.50, le=1.35)


class CharacterizationConfig(BaseModel):
    """Heavy-end oil/condensate characterization configuration."""

    tbp_cuts: list[TbpCutSpec] = Field(default_factory=list)
    plus_fraction: PlusFractionSpec | None = None
    plus_model: str = "Pedersen"


class FluidConfig(BaseModel):
    """Thermodynamic fluid configuration."""

    eos: str = "SRK"
    basis: CompositionBasis = "mol%"
    components: list[ComponentSpec] = Field(default_factory=list)
    characterization: CharacterizationConfig = Field(default_factory=CharacterizationConfig)
    salinity_wt_pct: float = Field(default=0.0, ge=0.0, le=30.0)
    water_spec_mode: Literal[
        "components",
        "saturate",
        "bbl_per_mmscf",
        "water_cut_pct",
        "mg_per_sm3",
        "lb_per_mmscf",
    ] = "components"
    water_spec_value: float = Field(default=0.0, ge=0.0)


class InlineFittingSpec(BaseModel):
    """Fitting placed inside a pipe section at a given distance along that section."""

    fitting_label: str = "90 deg standard elbow (R/D = 1.0)"
    distance_m: float = Field(default=0.0, ge=0.0)
    count: int = Field(default=1, ge=1)
    k_method: Literal["Crane", "Hooper 2-K", "Darby 3-K", "Custom"] = "Crane"
    k_custom: float | None = Field(default=None, ge=0.0)


class ThermalLayerSpec(BaseModel):
    """One radial pipe coating/insulation layer."""

    name: str = "PU Foam"
    thickness_m: float = Field(default=0.0, ge=0.0)
    conductivity_w_mk: float = Field(default=0.035, gt=0.0)
    density_kg_m3: float = Field(default=900.0, gt=0.0)
    cp_j_kgk: float = Field(default=1800.0, gt=0.0)


class InsulationConfig(BaseModel):
    """Multilayer radial pipe wall + coating/insulation + external ambient model."""

    use_multilayer_u: bool = False
    u_reference: Literal["inside", "outside"] = "inside"
    environment: Literal["buried", "subsea", "above_ground"] = "subsea"
    layers: list[ThermalLayerSpec] = Field(
        default_factory=lambda: [
            ThermalLayerSpec(
                name="FBE Coating", thickness_m=0.0005, conductivity_w_mk=0.30, density_kg_m3=1400.0, cp_j_kgk=1200.0
            ),
            ThermalLayerSpec(
                name="PU Foam Insulation", thickness_m=0.030, conductivity_w_mk=0.035, density_kg_m3=60.0, cp_j_kgk=1400.0
            ),
        ]
    )
    burial_depth_m: float = Field(default=1.0, gt=0.0)
    soil_conductivity_w_mk: float = Field(default=1.2, gt=0.0)
    external_h_w_m2k: float = Field(default=500.0, gt=0.0)
    internal_h_w_m2k: float = Field(default=1000.0, gt=0.0)
    use_gnielinski_internal_h: bool = False
    wind_speed_m_s: float = Field(default=5.0, ge=0.0)


class VelocityCriteriaConfig(BaseModel):
    """Service-based minimum/maximum velocity, momentum, and erosional limits."""

    gas_min_m_s: float = Field(default=3.0, ge=0.0)
    gas_max_m_s: float = Field(default=25.0, gt=0.0)
    liquid_min_m_s: float = Field(default=0.5, ge=0.0)
    liquid_max_m_s: float = Field(default=6.0, gt=0.0)
    multiphase_min_m_s: float = Field(default=2.0, ge=0.0)
    multiphase_max_m_s: float = Field(default=25.0, gt=0.0)
    max_rho_v2_pa: float = Field(default=200_000.0, gt=0.0)
    max_erosional_ratio: float = Field(default=1.0, gt=0.0)


class DesignBasisConfig(BaseModel):
    """Mechanical design basis, material specification, velocity criteria, and acceptance targets."""

    design_life_years: float = Field(default=20.0, gt=0.0, le=100.0)
    design_pressure_pa: float = Field(default=10_000_000.0, gt=0.0)
    design_temperature_k: float = Field(default=333.15, gt=0.0)
    design_code: Literal["ASME B31.8", "ASME B31.3", "ASME B31.4"] = "ASME B31.8"
    location_class: str = "Class 1 Div 2"
    material_grade: str = "API 5L X52"
    custom_smys_mpa: float | None = Field(default=None, gt=0.0)
    custom_allowable_stress_mpa: float | None = Field(default=None, gt=0.0)
    corrosion_allowance_m: float = Field(default=0.003, ge=0.0)
    mill_tolerance_frac: float = Field(default=0.125, ge=0.0, lt=0.5)
    weld_joint_factor: float = Field(default=1.0, gt=0.0, le=1.0)
    schedule_standard: Literal["ASME", "API5L", "DN"] = "ASME"
    use_selected_wall_for_hydraulics: bool = True
    hydrotest_max_pct_smys: float = Field(default=90.0, gt=50.0, le=105.0)
    velocity_criteria: VelocityCriteriaConfig = Field(default_factory=VelocityCriteriaConfig)
    # Design Check Summary target limits (optional / sensible engineering defaults)
    max_allowed_dp_pa: float = Field(default=2_000_000.0, gt=0.0)
    min_outlet_pressure_pa: float = Field(default=1_000_000.0, gt=0.0)
    min_arrival_temp_k: float = Field(default=278.15, gt=150.0)
    slug_catcher_capacity_m3: float = Field(default=50.0, ge=0.0)
    inhibitor_capacity_kg_h: float = Field(default=5_000.0, ge=0.0)
    required_no_touch_hours: float = Field(default=8.0, ge=0.0)


class OperatingCaseSpec(BaseModel):
    """Named operating envelope scenario (e.g., Normal / Min / Max / Late-Life)."""

    name: str = "Normal"
    flow_value: float = Field(default=10.0, gt=0.0)
    flow_unit: str = "kg/s"
    inlet_pressure_pa: float = Field(default=5_000_000.0, gt=0.0)
    inlet_temperature_k: float = Field(default=313.15, gt=0.0)
    water_spec_mode: Literal[
        "inherit",
        "components",
        "saturate",
        "bbl_per_mmscf",
        "water_cut_pct",
        "mg_per_sm3",
        "lb_per_mmscf",
    ] = "inherit"
    water_cut_or_amount: float | None = Field(default=None, ge=0.0)


class OperatingConditions(BaseModel):
    """Boundary and thermal operating conditions (internal SI)."""

    inlet_pressure_pa: float = 5_000_000.0  # 50 bar
    inlet_temperature_k: float = 313.15  # 40 C
    flow_value: float = 10.0  # value in `flow_unit`
    flow_unit: str = "kg/s"
    ambient_temperature_k: float = 288.15  # 15 C
    u_value_w_m2k: float = 15.0
    thermal_mode: ThermalMode = "SPECIFIED_U"
    pipe_model: PipeModelName = "PipeBeggsAndBrills"
    erosional_c_factor: float = 100.0
    single_phase_efficiency: float = Field(default=0.95, gt=0.1, le=1.0)
    friction_multiplier: float = Field(default=1.0, ge=0.2, le=5.0)
    fitting_k_method: Literal["Crane", "Hooper 2-K", "Darby 3-K"] = "Crane"
    use_chisholm_two_phase_fittings: bool = False
    adaptive_increments: bool = False


class PipeSectionConfig(BaseModel):
    """Single ordered pipeline section or fitting (internal SI).

    Geometry follows OD / WT / ID = OD - 2*WT when `od_m` is set.
    """

    name: str = "Section 1"
    section_type: SectionType = "Horizontal"
    length_m: float = 500.0
    nps: str | None = None
    schedule: str | None = None
    od_m: float | None = None
    diameter_m: float = 0.15
    wall_thickness_m: float = 0.008
    roughness_m: float = 4.5e-5
    angle_deg: float = 0.0
    elevation_m: float = 0.0
    n_increments: int = 20
    k_minor: float = 0.0
    fitting_label: str = ""
    inline_fittings: list[InlineFittingSpec] = Field(default_factory=list)
    ambient_temperature_override_k: float | None = None
    design_pressure_override_pa: float | None = Field(default=None, gt=0.0)
    location_class_override: str | None = None
    corrosion_allowance_override_m: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _sync_od_wt_id(self) -> "PipeSectionConfig":
        if self.wall_thickness_m < 0.0:
            raise ValueError("Wall thickness must be >= 0 m.")
        if self.od_m is not None:
            if self.od_m <= 2.0 * self.wall_thickness_m:
                raise ValueError(
                    f"Outside diameter ({self.od_m * 1000:.2f} mm) must exceed 2 * wall thickness ({2 * self.wall_thickness_m * 1000:.2f} mm)."
                )
            if "od_m" in self.model_fields_set and "diameter_m" not in self.model_fields_set:
                self.diameter_m = round(self.od_m - 2.0 * self.wall_thickness_m, 7)
        else:
            if self.diameter_m <= 0.0:
                raise ValueError("Inner diameter must be > 0 m.")
            self.od_m = round(self.diameter_m + 2.0 * self.wall_thickness_m, 7)
        return self

    def apply_od_wt(self, od_m: float, wall_thickness_m: float, nps: str | None = None, schedule: str | None = None) -> None:
        """Update OD & WT strictly and derive ID = OD - 2*WT."""
        if od_m <= 2.0 * wall_thickness_m:
            raise ValueError("OD must exceed 2 * wall thickness.")
        if wall_thickness_m < 0.0:
            raise ValueError("Wall thickness must be >= 0 m.")
        self.od_m = float(od_m)
        self.wall_thickness_m = float(wall_thickness_m)
        self.diameter_m = round(self.od_m - 2.0 * self.wall_thickness_m, 7)
        if nps is not None:
            self.nps = nps
        if schedule is not None:
            self.schedule = schedule


class ProjectConfig(BaseModel):
    """Complete serializable pipeline project definition."""

    schema_version: int = 2
    project_name: str = "Untitled Pipeline"
    fluid: FluidConfig
    conditions: OperatingConditions
    sections: list[PipeSectionConfig] = Field(default_factory=list)
    design_basis: DesignBasisConfig = Field(default_factory=DesignBasisConfig)
    insulation: InsulationConfig = Field(default_factory=InsulationConfig)
    operating_cases: list[OperatingCaseSpec] = Field(default_factory=list)
    hydrate_design_margin_k: float = Field(default=3.0, ge=0.0, le=30.0)
    inhibitor_type: Literal["MEG", "methanol", "ethanol", "KHI/AA"] = "MEG"
    lean_inhibitor_wt_pct: float = Field(default=85.0, gt=0.0, le=100.0)
    khi_dosage_ppm: float = Field(default=5000.0, ge=0.0)
    corrosion_inhibitor_eff_pct: float = Field(default=0.0, ge=0.0, le=99.0)
    corrosion_inhibitor_availability_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    lab_wat_k: float | None = Field(default=None, gt=150.0, le=450.0)
    lab_pour_point_k: float | None = Field(default=None, gt=150.0, le=450.0)
    shutin_settle_pressure_pa: float | None = Field(default=None, gt=0.0)
    migration_warnings: list[str] = Field(default_factory=list, exclude=True)


CURRENT_SCHEMA_VERSION = 2


def new_empty_project() -> ProjectConfig:
    """Return a clean empty project (zero components, one starter Horizontal section, SI defaults)."""
    od_m = 0.2191  # NPS 8 STD
    wt_m = 0.00818
    return ProjectConfig(
        schema_version=CURRENT_SCHEMA_VERSION,
        project_name="Untitled Pipeline",
        fluid=FluidConfig(eos="SRK", basis="mol%", components=[]),
        conditions=OperatingConditions(),
        sections=[
            PipeSectionConfig(
                name="Section 1",
                section_type="Horizontal",
                length_m=1000.0,
                nps="8",
                schedule="Sch 40 (STD)",
                od_m=od_m,
                wall_thickness_m=wt_m,
                roughness_m=4.5e-5,
                n_increments=20,
            )
        ],
    )


def migrate_project_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Upgrade legacy v1 project JSON payloads (such as sample_wet_gas_flowline.json) to schema v2."""
    data = dict(raw)
    ver = int(data.get("schema_version", 1))
    if ver < CURRENT_SCHEMA_VERSION:
        for sec in data.get("sections", []):
            if isinstance(sec, dict) and "od_m" not in sec:
                d_id = float(sec.get("diameter_m", 0.15))
                wt = float(sec.get("wall_thickness_m", 0.008))
                sec["od_m"] = round(d_id + 2.0 * wt, 7)
        data["schema_version"] = CURRENT_SCHEMA_VERSION
    if isinstance(data.get("conditions"), dict):
        cond_dict = dict(data["conditions"])
        cond_dict.pop("holdup_multiplier", None)
        old_pm = cond_dict.get("pipe_model")
        if old_pm in ("PipeHagedornBrown", "PipeMukherjeeAndBrill"):
            cond_dict["pipe_model"] = "PipeBeggsAndBrills"
            mig_notes = list(data.get("migration_warnings", []))
            mig_notes.append(
                f"Legacy pipe model '{old_pm}' is deprecated and has been removed; loaded as 'PipeBeggsAndBrills'."
            )
            data["migration_warnings"] = mig_notes
        data["conditions"] = cond_dict
    return data


def load_project_json(json_text: str) -> ProjectConfig:
    """Parse and migrate a saved project JSON string into a validated `ProjectConfig`."""
    raw = json.loads(json_text)
    if not isinstance(raw, dict):
        raise ValueError("Project JSON root must be an object.")
    migrated = migrate_project_dict(raw)
    proj = ProjectConfig.model_validate(migrated)
    for msg in proj.migration_warnings:
        warnings.warn(msg, UserWarning, stacklevel=2)
    return proj


class PhaseFlashSummary(BaseModel):
    """Properties of a single equilibrated phase."""

    phase_name: str
    mole_fraction: float
    mass_fraction: float | None = None
    density_kg_m3: float
    viscosity_pa_s: float
    molar_mass_kg_mol: float
    comp_mole_fractions: dict[str, float] = Field(default_factory=dict)


class FlashSummary(BaseModel):
    """Result of a live TP flash at inlet conditions."""

    success: bool = True
    error_message: str | None = None
    pressure_pa: float = 0.0
    temperature_k: float = 0.0
    n_phases: int = 0
    molar_mass_kg_mol: float = 0.0
    mixture_density_kg_m3: float = 0.0
    mixture_viscosity_pa_s: float = 0.0
    interfacial_tension_n_m: dict[str, float] = Field(default_factory=dict)
    phases: list[PhaseFlashSummary] = Field(default_factory=list)


class PhaseEnvelopeResult(BaseModel):
    """PT phase envelope curves extracted from NeqSim ThermodynamicOperations."""

    available: bool = False
    error_message: str | None = None
    note: str | None = None
    critical_temperature_k: float | None = None
    critical_pressure_pa: float | None = None
    segments: list[dict[str, object]] = Field(default_factory=list)


class PhasePathPointMargin(BaseModel):
    """Distance from one pipeline node (T, P) to the PT envelope curves."""

    distance_m: float
    temperature_k: float
    pressure_pa: float
    dew_dt_k: float | None = None
    dew_dp_pa: float | None = None
    bubble_dt_k: float | None = None
    bubble_dp_pa: float | None = None


class PhasePathAnalysis(BaseModel):
    """Operating PT path diagnostics relative to the phase envelope and flash trajectory."""

    envelope_available: bool = False
    min_dew_dt_k: float | None = None
    min_dew_dp_pa: float | None = None
    min_dew_node_distance_m: float | None = None
    min_bubble_dt_k: float | None = None
    min_bubble_dp_pa: float | None = None
    min_bubble_node_distance_m: float | None = None
    condensation_detected: bool = False
    evaporation_detected: bool = False
    events: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    node_margins: list[PhasePathPointMargin] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


class NodeProfilePoint(BaseModel):
    """One spatial node along the chained pipeline."""

    distance_m: float
    elevation_m: float
    section_index: int
    section_name: str
    section_type: str
    pressure_pa: float
    temperature_k: float
    liquid_holdup: float
    holdup_computed_outside_neqsim: bool = False
    holdup_note: str = ""
    flow_regime: str
    v_mix_m_s: float
    v_sg_m_s: float
    v_sl_m_s: float
    velocities_computed_outside_neqsim: bool = False
    rho_mix_kg_m3: float
    mu_mix_pa_s: float
    n_phases: int = 1
    phase_frac_gas: float = 0.0
    phase_frac_oil: float = 0.0
    phase_frac_aq: float = 0.0
    rho_gas_kg_m3: float | None = None
    rho_oil_kg_m3: float | None = None
    rho_aq_kg_m3: float | None = None
    mu_gas_pa_s: float | None = None
    mu_oil_pa_s: float | None = None
    mu_aq_pa_s: float | None = None
    phase_comp_x: dict[str, dict[str, float]] = Field(default_factory=dict)
    sound_speed_m_s: float | None = None
    mach_number: float | None = None
    flash_warning: str | None = None


class SectionResult(BaseModel):
    """Aggregated hydraulics and thermal summary for one pipeline section."""

    index: int
    name: str
    section_type: str
    length_m: float
    elevation_m: float
    diameter_m: float
    dp_total_pa: float
    dp_pct: float
    dp_friction_pa: float
    dp_gravity_pa: float
    dp_accel_pa: float
    dp_fitting_pa: float
    dp_decomp_computed_outside_neqsim: bool = True
    p_in_pa: float
    p_out_pa: float
    t_in_k: float
    t_out_k: float
    avg_holdup: float
    max_holdup: float
    dominant_regime: str
    v_mix_max_m_s: float
    v_sg_max_m_s: float
    v_sl_max_m_s: float
    v_erosional_m_s: float | None = None
    erosional_ratio: float | None = None
    erosional_computed_outside_neqsim: bool = False
    notes: list[str] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    """Validation check or engineering warning."""

    level: Literal["ok", "warning", "error"]
    category: str
    message: str


class SimulationResult(BaseModel):
    """Full result payload returned by the chained pipeline solver."""

    success: bool
    pipe_model: str
    eos: str
    error_message: str | None = None
    error_details: str | None = None
    inlet_pressure_pa: float = 0.0
    outlet_pressure_pa: float = 0.0
    total_dp_pa: float = 0.0
    inlet_temperature_k: float = 0.0
    outlet_temperature_k: float = 0.0
    total_length_m: float = 0.0
    total_elevation_m: float = 0.0
    mass_flow_kg_s: float = 0.0
    max_holdup: float = 0.0
    max_holdup_distance_m: float = 0.0
    dominant_flow_regime: str = "N/A"
    max_erosional_ratio: float | None = None
    max_mach_number: float | None = None
    single_phase_message: str | None = None
    sections: list[SectionResult] = Field(default_factory=list)
    nodes: list[NodeProfilePoint] = Field(default_factory=list)
    warnings: list[ValidationIssue] = Field(default_factory=list)
    outside_neqsim_notes: list[str] = Field(default_factory=list)
