"""Input validation checks and engineering warnings."""

from __future__ import annotations

import math

from core.results import ProjectConfig, SimulationResult, ValidationIssue
from core.standards import get_b318_location_factors

MIN_RELIABLE_DIAMETER_M = 0.025  # ~1 in
MAX_RELIABLE_DIAMETER_M = 0.90  # ~36 in
STEEP_ANGLE_DEG = 15.0


def validate_project(project: ProjectConfig) -> list[ValidationIssue]:
    """Validate project inputs prior to running simulation."""
    issues: list[ValidationIssue] = []

    # 1. Fluid composition checks
    comps = project.fluid.components
    active = [c for c in comps if c.amount > 0.0]
    tbp_active = [c for c in project.fluid.characterization.tbp_cuts if c.amount > 0.0]
    plus_frac = project.fluid.characterization.plus_fraction
    plus_amt = float(plus_frac.amount) if (plus_frac and plus_frac.amount > 0.0) else 0.0
    if not comps or any(not math.isfinite(c.amount) or c.amount < 0.0 for c in comps):
        if any(not math.isfinite(c.amount) for c in comps):
            issues.append(
                ValidationIssue(
                    level="error",
                    category="Fluid",
                    message="Fluid component amounts must be finite numbers (no NaN or Inf).",
                )
            )
    if not active and not tbp_active and plus_amt <= 0.0:
        issues.append(
            ValidationIssue(
                level="error",
                category="Fluid",
                message="Fluid must include at least one component or heavy fraction with a positive amount.",
            )
        )
    else:
        total = sum(c.amount for c in active) + sum(c.amount for c in tbp_active) + plus_amt
        n_active = len(active) + len(tbp_active) + (1 if plus_amt > 0.0 else 0)
        if project.fluid.basis in ("mol%", "mass%"):
            if abs(total - 100.0) > 1.0:
                issues.append(
                    ValidationIssue(
                        level="warning",
                        category="Fluid",
                        message=f"Composition sums to {total:.2f}% instead of 100%. Use Auto-Normalize or NeqSim will normalize internally.",
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        level="ok",
                        category="Fluid",
                        message=f"{n_active} active components/cuts ({total:.2f}% {project.fluid.basis}).",
                    )
                )
        else:
            issues.append(
                ValidationIssue(
                    level="ok",
                    category="Fluid",
                    message=f"{n_active} active components/cuts (relative flow sum = {total:.3g}).",
                )
            )

        # GERG-2008 check
        if project.fluid.eos == "GERG-2008":
            names_lower = {c.name.lower() for c in active}
            if any(x in names_lower for x in ("meg", "teg", "ethanol", "methanol", "r134a")):
                issues.append(
                    ValidationIssue(
                        level="warning",
                        category="Fluid",
                        message="GERG-2008 is designed for natural gas components; polar/chemical species may fail or revert to approximate behavior.",
                    )
                )

    # 2. Operating conditions checks
    cond = project.conditions
    if not math.isfinite(cond.inlet_pressure_pa) or cond.inlet_pressure_pa <= 0.0:
        issues.append(
            ValidationIssue(
                level="error",
                category="Conditions",
                message="Inlet pressure must be a finite number greater than 0 Pa.",
            )
        )
    if not math.isfinite(cond.inlet_temperature_k) or cond.inlet_temperature_k <= 0.0:
        issues.append(
            ValidationIssue(
                level="error",
                category="Conditions",
                message="Inlet temperature must be a finite number greater than 0 K.",
            )
        )
    if not math.isfinite(cond.flow_value) or cond.flow_value <= 0.0:
        issues.append(
            ValidationIssue(
                level="error",
                category="Conditions",
                message="Total flow rate must be a finite number greater than 0.",
            )
        )
    if cond.thermal_mode == "SPECIFIED_U" and (not math.isfinite(cond.u_value_w_m2k) or cond.u_value_w_m2k < 0.0):
        issues.append(
            ValidationIssue(
                level="error",
                category="Conditions",
                message="Overall heat transfer coefficient U cannot be negative.",
            )
        )
    if not math.isfinite(cond.erosional_c_factor) or cond.erosional_c_factor <= 0.0:
        issues.append(
            ValidationIssue(
                level="error",
                category="Conditions",
                message="API RP 14E erosional C-factor must be positive.",
            )
        )

    valid_b318_locs = set(get_b318_location_factors().keys())
    if project.design_basis.design_code == "ASME B31.8" and project.design_basis.location_class not in valid_b318_locs:
        issues.append(
            ValidationIssue(
                level="error",
                category="Mechanical",
                message=f"Invalid ASME B31.8 location class {project.design_basis.location_class!r} in Design Basis; valid options: {sorted(valid_b318_locs)}.",
            )
        )
    if (
        project.design_basis.design_code == "ASME B31.3"
        and project.design_basis.design_temperature_k > 310.93
        and project.design_basis.custom_allowable_stress_mpa is None
    ):
        issues.append(
            ValidationIssue(
                level="warning",
                category="Mechanical",
                message=(
                    f"ASME B31.3 design temperature ({project.design_basis.design_temperature_k - 273.15:.1f} C) exceeds ambient; "
                    "enter elevated-temperature S(T) from ASME B31.3 Table A-1 in custom allowable stress."
                ),
            )
        )

    if not any(i.level == "error" and i.category == "Conditions" for i in issues):
        issues.append(
            ValidationIssue(
                level="ok",
                category="Conditions",
                message="Inlet pressure, temperature, flow rate, and thermal settings are valid.",
            )
        )

    if cond.pipe_model == "TwoFluidPipe" and cond.thermal_mode == "ISOTHERMAL":
        issues.append(
            ValidationIssue(
                level="error",
                category="Model",
                message="TwoFluidPipe does not support ISOTHERMAL thermal mode cleanly in NeqSim 3.30.0 (it runs adiabatically); select ADIABATIC or SPECIFIED_U.",
            )
        )
    elif cond.pipe_model == "PipeGray" and cond.thermal_mode != "ISOTHERMAL":
        issues.append(
            ValidationIssue(
                level="error",
                category="Model",
                message="PipeGray runs isothermally in NeqSim 3.30.0 and ignores SPECIFIED_U / ADIABATIC heat-transfer settings; set Thermal Mode to ISOTHERMAL or select PipeBeggsAndBrills.",
            )
        )
    elif cond.pipe_model != "PipeBeggsAndBrills":
        issues.append(
            ValidationIssue(
                level="warning",
                category="Model",
                message=(
                    f"{cond.pipe_model} is marked Experimental in Multiphase Pipeline Studio: "
                    + (
                        "supports ADIABATIC and SPECIFIED_U energy modes."
                        if cond.pipe_model == "TwoFluidPipe"
                        else "thermal-mode settings (SPECIFIED_U / ADIABATIC) are ignored by this NeqSim model (it runs isothermally), and its correlation outputs can differ sharply from Beggs-Brill."
                    )
                ),
            )
        )

    # 3. Pipe section checks
    if not project.sections:
        issues.append(
            ValidationIssue(
                level="error",
                category="Pipe",
                message="Pipeline must contain at least one section.",
            )
        )
    else:
        pipe_errors = False
        for idx, sec in enumerate(project.sections, start=1):
            is_fitting = sec.section_type in ("Elbow 90 deg", "Generic fitting (K only)")
            if not math.isfinite(sec.diameter_m) or sec.diameter_m <= 0.0:
                issues.append(
                    ValidationIssue(
                        level="error",
                        category="Pipe",
                        message=f"Section {idx} ({sec.name}): inner diameter must be > 0.",
                    )
                )
                pipe_errors = True
            if (
                sec.od_m is not None
                and math.isfinite(sec.od_m)
                and math.isfinite(sec.wall_thickness_m)
                and 2.0 * sec.wall_thickness_m >= sec.od_m
            ):
                issues.append(
                    ValidationIssue(
                        level="error",
                        category="Pipe",
                        message=f"Section {idx} ({sec.name}): wall thickness must be strictly less than outer radius.",
                    )
                )
                pipe_errors = True
            if not is_fitting and (not math.isfinite(sec.length_m) or sec.length_m <= 0.0):
                issues.append(
                    ValidationIssue(
                        level="error",
                        category="Pipe",
                        message=f"Section {idx} ({sec.name}): pipe length must be > 0.",
                    )
                )
                pipe_errors = True
            if (
                not math.isfinite(sec.roughness_m)
                or not math.isfinite(sec.k_minor)
                or not math.isfinite(sec.wall_thickness_m)
                or sec.roughness_m < 0.0
                or sec.k_minor < 0.0
                or sec.wall_thickness_m < 0.0
            ):
                issues.append(
                    ValidationIssue(
                        level="error",
                        category="Pipe",
                        message=f"Section {idx} ({sec.name}): roughness, wall thickness, and K cannot be negative.",
                    )
                )
                pipe_errors = True
            if sec.location_class_override is not None and sec.location_class_override not in valid_b318_locs:
                issues.append(
                    ValidationIssue(
                        level="error",
                        category="Mechanical",
                        message=f"Section {idx} ({sec.name}): invalid location class override {sec.location_class_override!r}; valid options: {sorted(valid_b318_locs)}.",
                    )
                )
                pipe_errors = True
            if not is_fitting and sec.n_increments < 1:
                issues.append(
                    ValidationIssue(
                        level="error",
                        category="Pipe",
                        message=f"Section {idx} ({sec.name}): increments must be >= 1.",
                    )
                )
                pipe_errors = True
            if not is_fitting and (not math.isfinite(sec.elevation_m) or abs(sec.elevation_m) > sec.length_m + 1e-6):
                issues.append(
                    ValidationIssue(
                        level="error",
                        category="Pipe",
                        message=f"Section {idx} ({sec.name}): |elevation change| ({abs(sec.elevation_m):.2f} m) cannot exceed length ({sec.length_m:.2f} m).",
                    )
                )
                pipe_errors = True

            # Engineering correlation accuracy warnings
            if not is_fitting:
                if sec.diameter_m > 0 and sec.diameter_m < MIN_RELIABLE_DIAMETER_M:
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            category="Correlation",
                            message=f"Section {idx} ({sec.name}): diameter {sec.diameter_m*1000:.1f} mm is very small (< 25 mm); empirical correlation accuracy drops.",
                        )
                    )
                elif sec.diameter_m > MAX_RELIABLE_DIAMETER_M:
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            category="Correlation",
                            message=f"Section {idx} ({sec.name}): diameter {sec.diameter_m*1000:.0f} mm is very large (> 900 mm); empirical correlation accuracy drops.",
                        )
                    )
                eff_angle = _effective_angle_deg(sec.length_m, sec.elevation_m, sec.angle_deg)
                if sec.section_type in ("Vertical up", "Vertical down"):
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            category="Correlation",
                            message=f"Section {idx} ({sec.name}): vertical riser/downcomer ({sec.section_type}); Beggs-Brill empirical accuracy drops in steep/vertical flow.",
                        )
                    )
                elif abs(eff_angle) > STEEP_ANGLE_DEG:
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            category="Correlation",
                            message=f"Section {idx} ({sec.name}): steep inclination ({eff_angle:.1f} deg > 15 deg); empirical correlation accuracy drops.",
                        )
                    )

        if not pipe_errors:
            issues.append(
                ValidationIssue(
                    level="ok",
                    category="Pipe",
                    message=f"{len(project.sections)} pipeline sections validated.",
                )
            )

    return issues


def has_blocking_errors(issues: list[ValidationIssue]) -> bool:
    """Return True if any validation issue has level == 'error'."""
    return any(i.level == "error" for i in issues)


def append_post_run_warnings(result: SimulationResult) -> list[ValidationIssue]:
    """Generate engineering warnings from solved pipeline velocities, erosional ratio, and pressures."""
    post: list[ValidationIssue] = []

    if result.outlet_pressure_pa <= 101_325.0:
        post.append(
            ValidationIssue(
                level="warning",
                category="Hydraulics",
                message=f"Outlet pressure ({result.outlet_pressure_pa/1e5:.3f} bar) is at or below atmospheric (1.013 bar).",
            )
        )

    for sec in result.sections:
        if sec.dp_friction_pa < -1e-3:
            post.append(
                ValidationIssue(
                    level="warning",
                    category="Hydraulics",
                    message=(
                        f"Section {sec.index + 1} ({sec.name}): negative friction residual "
                        f"({sec.dp_friction_pa/1e5:.4f} bar) — slip gravity dP exceeds NeqSim total dP."
                    ),
                )
            )
        if sec.erosional_ratio is not None and sec.erosional_ratio > 1.0:
            post.append(
                ValidationIssue(
                    level="warning",
                    category="Erosion",
                    message=(
                        f"Section {sec.index + 1} ({sec.name}): erosional velocity ratio is "
                        f"{sec.erosional_ratio:.2f} (> 1.0), v_mix={sec.v_mix_max_m_s:.2f} m/s vs "
                        f"v_e={sec.v_erosional_m_s:.2f} m/s."
                    ),
                )
            )
        if sec.v_mix_max_m_s > 30.0:
            post.append(
                ValidationIssue(
                    level="warning",
                    category="Velocity",
                    message=f"Section {sec.index + 1} ({sec.name}): high mixture velocity ({sec.v_mix_max_m_s:.1f} m/s > 30 m/s).",
                )
            )

    if result.max_mach_number is not None:
        if result.max_mach_number >= 0.8:
            post.append(
                ValidationIssue(
                    level="warning",
                    category="Compressibility",
                    message=(
                        f"Near-sonic / choking risk: peak Mach number Ma = {result.max_mach_number:.2f} (>= 0.80, "
                        "using NeqSim mixture sound speed; actual two-phase acoustic speed may be lower). "
                        "Steady-state pipeline correlations are unreliable near choking."
                    ),
                )
            )
        elif result.max_mach_number >= 0.3:
            post.append(
                ValidationIssue(
                    level="warning",
                    category="Compressibility",
                    message=(
                        f"High compressibility regime: peak Mach number Ma = {result.max_mach_number:.2f} (>= 0.30, "
                        "using NeqSim mixture sound speed). Gas expansion and acceleration losses are significant."
                    ),
                )
            )

    if result.pipe_model == "TwoFluidPipe" and result.nodes:
        # Check coarse thermal discretization (first-order upwind cell balance)
        n_cells = max(len([n for n in result.nodes if n.section_index == s.index]) for s in result.sections) if result.sections else 0
        if 0 < n_cells < 40 and abs(result.outlet_temperature_k - result.inlet_temperature_k) > 2.0:
            post.append(
                ValidationIssue(
                    level="warning",
                    category="Mesh",
                    message=(
                        f"TwoFluidPipe coarse thermal mesh ({n_cells} nodes/section): first-order energy balance "
                        "can shift outlet T by > 0.5 C when doubling cells. Increase increments to >= 40 locally "
                        "for converged thermal profiles."
                    ),
                )
            )

    return post


def _effective_angle_deg(length_m: float, elevation_m: float, angle_deg: float) -> float:
    if length_m > 0:
        ratio = max(-1.0, min(1.0, elevation_m / length_m))
        return math.degrees(math.asin(ratio))
    return angle_deg
