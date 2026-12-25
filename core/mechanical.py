"""Mechanical pipe wall-thickness design (multi-section), MAOP, hydrotest & mass-based line pack.

All mechanical design equations execute outside NeqSim (`computed_outside_neqsim = True`),
except standard-conditions (15 C, 1.01325 bar) and node gas/liquid phase density flashes inside NeqSim.

Standards & Equations (indicative — verify against current code edition):
- ASME B31.3 (Process Piping): t = P*D / (2*(S*E*W + P*Y)), P_test = 1.5 * P * (S_test / S_design)
- ASME B31.8 (Gas Transmission): t = P*D / (2*S_SMYS*F*E*T)
- ASME B31.4 (Liquid Transportation): t = P*D / (2*0.72*E*S_SMYS)
- Mill tolerance: t_nom = (t_pressure + c) / (1 - mill_tol)
- Barlow hoop stress: sigma_h = P*D / (2*t_eff)
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from core.fluids import build_neqsim_fluid, get_jneqsim
from core.results import DesignBasisConfig, PipeSectionConfig, ProjectConfig, SimulationResult
from core.standards import (
    PipeCatalogEntry,
    get_b318_hydrotest_factors,
    get_b318_location_factors,
    get_b318_temp_derating,
    get_flanges_meta,
    get_material_grades,
    get_materials_meta,
    get_pipe_catalog,
    select_minimum_flange_class,
)
from core.units import STD_PRES_PA, STD_TEMP_K

STD_REF_P_PA = STD_PRES_PA
STD_REF_T_K = STD_TEMP_K


class MechanicalSectionRow(BaseModel):
    """Per-section mechanical design & pressure integrity check (SI units)."""

    section_index: int
    section_name: str
    section_type: str
    od_m: float
    current_wall_m: float
    current_id_m: float
    design_pressure_pa: float
    location_class: str
    corrosion_allowance_m: float
    design_factor_f: float
    temp_derating_t: float
    allowable_stress_mpa: float
    pressure_wall_m: float
    min_required_wall_m: float
    nominal_required_wall_m: float
    selected_schedule_label: str | None = None
    corroded_wall_m: float
    hoop_stress_mpa: float
    pct_smys_design: float
    maop_pa: float
    hydrotest_factor: float
    hydrotest_pressure_pa: float
    pct_smys_hydrotest: float
    steel_mass_per_m_kg: float
    steel_mass_kg: float
    internal_volume_m3: float
    passes_wall_check: bool
    passes_hydrotest_check: bool


class MechanicalDesignResult(BaseModel):
    """Multi-section mechanical wall calculation, governing metrics & mass-based line pack."""

    design_code: str
    material_grade: str
    location_class: str
    governing_section_name: str = ""
    od_m: float
    current_wall_m: float
    current_id_m: float
    smys_mpa: float
    allowable_stress_mpa: float
    design_factor_f: float
    temp_derating_t: float
    pressure_wall_m: float
    min_required_wall_m: float
    nominal_required_wall_m: float
    selected_schedule_label: str | None = None
    selected_wall_m: float | None = None
    selected_id_m: float | None = None
    corroded_wall_m: float
    hoop_stress_mpa: float
    pct_smys_design: float
    maop_pa: float
    hydrotest_factor: float
    hydrotest_pressure_pa: float
    pct_smys_hydrotest: float
    hydrotest_max_pct_smys: float = 90.0
    steel_mass_per_m_kg: float
    total_steel_mass_kg: float
    total_internal_volume_m3: float
    hydrotest_water_vol_m3: float
    gas_line_pack_actual_m3: float
    gas_line_pack_mass_kg: float = 0.0
    gas_line_pack_sm3: float
    liquid_line_pack_actual_m3: float = 0.0
    liquid_line_pack_mass_kg: float = 0.0
    liquid_line_pack_sm3: float = 0.0
    standard_ref_note: str = "Standard conditions: 15 C (288.15 K), 1.01325 bar (ISO 13443)"
    wall_matches_hydraulics: bool
    passes_wall_check: bool
    passes_hydrotest_check: bool = True
    sections: list[MechanicalSectionRow] = Field(default_factory=list)
    minimum_flange_class: str | None = None
    flange_rating_at_design_t_pa: float | None = None
    flange_ratings_table: list[dict[str, float | str | bool]] = Field(default_factory=list)
    flange_source_note: str = ""
    warnings: list[str] = Field(default_factory=list)
    code_source: str = ""
    edition_note: str = ""
    computed_outside_neqsim: bool = True


def _resolve_material_params(basis: DesignBasisConfig) -> tuple[float, float, float, float]:
    """Return (smys_mpa, allow_b313_mpa, density_kg_m3, y_factor)."""
    grades = get_material_grades()
    if basis.material_grade in grades:
        g = grades[basis.material_grade]
        smys = basis.custom_smys_mpa if basis.custom_smys_mpa else g.smys_mpa
        s_allow = basis.custom_allowable_stress_mpa if basis.custom_allowable_stress_mpa else g.allowable_stress_b313_mpa
        return smys, s_allow, g.density_kg_m3, g.y_factor_b313
    smys = basis.custom_smys_mpa or 358.5
    s_allow = basis.custom_allowable_stress_mpa or (0.60 * smys)
    return smys, s_allow, 7850.0, 0.4


def select_standard_wall_for_od(
    target_od_m: float,
    nominal_required_wall_m: float,
    schedule_standard: str = "ASME",
) -> PipeCatalogEntry | None:
    """Pick the thinnest standard wall thickness >= nominal_required_wall_m near target OD."""
    catalog = get_pipe_catalog(schedule_standard)
    od_mm = target_od_m * 1000.0
    same_od = [e for e in catalog if abs(e.od_mm - od_mm) <= 2.5]
    if not same_od and catalog:
        closest_od = min({e.od_mm for e in catalog}, key=lambda x: abs(x - od_mm))
        if abs(closest_od - od_mm) <= 10.0:
            same_od = [e for e in catalog if abs(e.od_mm - closest_od) < 0.1]
    passing = [e for e in same_od if e.wall_m >= nominal_required_wall_m - 1e-7]
    if not passing:
        return None
    return min(passing, key=lambda e: e.wall_m)


def _eval_section_mechanical(
    idx: int,
    sec: PipeSectionConfig,
    basis: DesignBasisConfig,
    smys_mpa: float,
    allow_b313_mpa: float,
    rho_steel: float,
    y_fac: float,
    loc_factors: dict[str, float],
    hyd_factors: dict[str, float],
    t_derate: float,
) -> tuple[MechanicalSectionRow, PipeCatalogEntry | None]:
    od_m = sec.od_m if sec.od_m is not None else (sec.diameter_m + 2.0 * sec.wall_thickness_m)
    wt_cur = sec.wall_thickness_m
    id_cur = sec.diameter_m

    p_des_pa = float(sec.design_pressure_override_pa) if sec.design_pressure_override_pa is not None else float(basis.design_pressure_pa)
    p_des_mpa = p_des_pa / 1e6
    loc_cls = sec.location_class_override if sec.location_class_override is not None else basis.location_class
    ca_m = float(sec.corrosion_allowance_override_m) if sec.corrosion_allowance_override_m is not None else float(basis.corrosion_allowance_m)
    e_joint = float(basis.weld_joint_factor)
    w_weld = 1.0

    if basis.design_code == "ASME B31.3":
        # ASME B31.3 Table A-1 specifies material-specific S(T) directly (do NOT borrow B31.8 Table 841.1.8).
        grades = get_material_grades()
        s_ambient = grades[basis.material_grade].allowable_stress_b313_mpa if basis.material_grade in grades else allow_b313_mpa
        s_eff_mpa = allow_b313_mpa
        t_derate = 1.0
        denom = 2.0 * (s_eff_mpa * e_joint * w_weld + p_des_mpa * y_fac)
        t_press_m = (p_des_mpa * od_m / denom) if denom > 0 else 0.0
        # ASME B31.3 para. 345.4.2: P_T = 1.5 * P * (S_T / S_design) when S_design(T) < S_ambient
        if basis.custom_allowable_stress_mpa is not None and s_ambient > s_eff_mpa > 0.0:
            hydro_fac = 1.50 * min(6.5, s_ambient / s_eff_mpa)
        else:
            hydro_fac = 1.50
        f_used = s_eff_mpa / smys_mpa
    elif basis.design_code == "ASME B31.4":
        f_used = 0.72
        s_eff_mpa = f_used * e_joint * smys_mpa
        t_press_m = (p_des_mpa * od_m / (2.0 * s_eff_mpa)) if s_eff_mpa > 0 else 0.0
        hydro_fac = 1.25
    else:
        # ASME B31.8 — strict location class validation (no silent fallback)
        if loc_cls not in loc_factors:
            raise ValueError(
                f"Unknown ASME B31.8 location class {loc_cls!r} on section {sec.name!r}. "
                f"Valid classes: {list(loc_factors.keys())}."
            )
        f_used = loc_factors[loc_cls]
        s_eff_mpa = smys_mpa * f_used * e_joint * t_derate
        t_press_m = (p_des_mpa * od_m / (2.0 * s_eff_mpa)) if s_eff_mpa > 0 else 0.0
        if loc_cls not in hyd_factors:
            raise ValueError(f"Missing hydrotest factor for location class {loc_cls!r}.")
        hydro_fac = hyd_factors[loc_cls]

    t_min_m = t_press_m + ca_m
    t_nom_m = t_min_m / max(1e-6, 1.0 - basis.mill_tolerance_frac)
    rec_entry = select_standard_wall_for_od(od_m, t_nom_m, basis.schedule_standard)

    t_corr_m = max(1e-6, wt_cur * (1.0 - basis.mill_tolerance_frac) - ca_m)
    if basis.design_code == "ASME B31.3":
        maop_mpa = (2.0 * s_eff_mpa * e_joint * w_weld * t_corr_m) / max(1e-6, od_m - 2.0 * y_fac * t_corr_m)
    else:
        maop_mpa = (2.0 * s_eff_mpa * t_corr_m) / max(1e-6, od_m)
    maop_pa = maop_mpa * 1e6

    hoop_des_mpa = (p_des_mpa * od_m) / (2.0 * t_corr_m)
    pct_smys_des = (hoop_des_mpa / smys_mpa) * 100.0
    p_hydro_pa = hydro_fac * p_des_pa
    hoop_hydro_mpa = ((p_hydro_pa / 1e6) * od_m) / (2.0 * max(1e-6, wt_cur))
    pct_smys_hydro = (hoop_hydro_mpa / smys_mpa) * 100.0

    a_steel = 0.25 * math.pi * max(0.0, od_m**2 - id_cur**2)
    steel_kg_m = a_steel * rho_steel
    steel_kg = steel_kg_m * sec.length_m
    vol_m3 = 0.25 * math.pi * (id_cur**2) * sec.length_m

    passes_wall = (wt_cur >= t_nom_m - 1e-6) and (maop_pa >= p_des_pa - 1.0)
    passes_hydro = pct_smys_hydro <= basis.hydrotest_max_pct_smys + 1e-6

    row = MechanicalSectionRow(
        section_index=idx,
        section_name=sec.name,
        section_type=sec.section_type,
        od_m=od_m,
        current_wall_m=wt_cur,
        current_id_m=id_cur,
        design_pressure_pa=p_des_pa,
        location_class=loc_cls,
        corrosion_allowance_m=ca_m,
        design_factor_f=f_used,
        temp_derating_t=t_derate if basis.design_code == "ASME B31.8" else 1.0,
        allowable_stress_mpa=s_eff_mpa,
        pressure_wall_m=t_press_m,
        min_required_wall_m=t_min_m,
        nominal_required_wall_m=t_nom_m,
        selected_schedule_label=rec_entry.label if rec_entry else None,
        corroded_wall_m=t_corr_m,
        hoop_stress_mpa=hoop_des_mpa,
        pct_smys_design=pct_smys_des,
        maop_pa=maop_pa,
        hydrotest_factor=hydro_fac,
        hydrotest_pressure_pa=p_hydro_pa,
        pct_smys_hydrotest=pct_smys_hydro,
        steel_mass_per_m_kg=steel_kg_m,
        steel_mass_kg=steel_kg,
        internal_volume_m3=vol_m3,
        passes_wall_check=passes_wall,
        passes_hydrotest_check=passes_hydro,
    )
    return row, rec_entry


def calculate_mechanical_design(
    project: ProjectConfig,
    sim_result: SimulationResult | None = None,
    reference_section_index: int = 0,
    compute_line_pack: bool = True,
) -> MechanicalDesignResult:
    """Evaluate multi-section ASME wall thickness, MAOP, hydrotest, steel mass, and mass-based line pack."""
    basis = project.design_basis
    pipe_secs = [
        (i, s)
        for i, s in enumerate(project.sections)
        if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)")
    ]
    if not pipe_secs:
        pipe_secs = [(0, PipeSectionConfig())]

    smys_mpa, allow_b313_mpa, rho_steel, y_fac = _resolve_material_params(basis)
    loc_factors = get_b318_location_factors()
    hyd_factors = get_b318_hydrotest_factors()
    t_derate = get_b318_temp_derating(basis.design_temperature_k)

    sec_rows: list[MechanicalSectionRow] = []
    rec_by_idx: dict[int, PipeCatalogEntry | None] = {}
    warnings: list[str] = []
    if basis.design_code == "ASME B31.3" and basis.design_temperature_k > 310.93 and basis.custom_allowable_stress_mpa is None:
        warnings.append(
            f"ASME B31.3 design temperature ({basis.design_temperature_k - 273.15:.1f} C) exceeds ambient (37.8 C); "
            "catalog stores baseline ambient S only — enter grade S(T) from ASME B31.3 Table A-1 via custom allowable stress."
        )

    for orig_idx, sec in pipe_secs:
        row, rec = _eval_section_mechanical(
            orig_idx, sec, basis, smys_mpa, allow_b313_mpa, rho_steel, y_fac, loc_factors, hyd_factors, t_derate
        )
        sec_rows.append(row)
        rec_by_idx[orig_idx] = rec
        if rec is None:
            warnings.append(
                f"Section '{sec.name}': no {basis.schedule_standard} wall near OD={row.od_m*1000:.1f} mm reaches required t_nom={row.nominal_required_wall_m*1000:.2f} mm."
            )
        if not row.passes_wall_check:
            warnings.append(
                f"Section '{sec.name}': installed wall ({row.current_wall_m*1000:.2f} mm) is below required nominal wall ({row.nominal_required_wall_m*1000:.2f} mm) for {basis.design_code}."
            )
        if not row.passes_hydrotest_check:
            warnings.append(
                f"Section '{sec.name}': hydrotest hoop stress reaches {row.pct_smys_hydrotest:.1f}% SMYS (> {basis.hydrotest_max_pct_smys:.1f}% SMYS limit)."
            )

    # Governing section (or explicitly requested section index)
    if reference_section_index > 0:
        gov_row = next((r for r in sec_rows if r.section_index == reference_section_index), sec_rows[0])
    else:
        gov_row = max(sec_rows, key=lambda r: (0 if r.passes_wall_check else 1, r.pct_smys_design, r.nominal_required_wall_m))
    gov_rec = rec_by_idx.get(gov_row.section_index)

    tot_steel_kg = sum(r.steel_mass_kg for r in sec_rows)
    tot_vol_m3 = sum(r.internal_volume_m3 for r in sec_rows)

    # Mass-based gas & liquid line pack (using node densities + NeqSim 15 C, 1.01325 bar flash)
    gas_act_m3 = 0.0
    gas_mass_kg = 0.0
    gas_sm3 = 0.0
    liq_act_m3 = 0.0
    liq_mass_kg = 0.0
    liq_sm3 = 0.0

    if compute_line_pack and tot_vol_m3 > 0.0 and any(c.amount > 0 for c in project.fluid.components):
        try:
            get_jneqsim()
            from neqsim.thermo import TPflash

            f_std = build_neqsim_fluid(project.fluid, STD_REF_T_K, STD_REF_P_PA)
            TPflash(f_std)
            f_std.initProperties()
            rho_g_std = float(f_std.getPhase("gas").getDensity("kg/m3")) if f_std.hasPhaseType("gas") else 0.0
            rho_l_std = 0.0
            if f_std.hasPhaseType("oil"):
                rho_l_std = float(f_std.getPhase("oil").getDensity("kg/m3"))
            elif f_std.hasPhaseType("aqueous"):
                rho_l_std = float(f_std.getPhase("aqueous").getDensity("kg/m3"))

            if sim_result is not None and sim_result.success and sim_result.nodes:
                nodes = sim_result.nodes
                sec_map = {s.index: s for s in sim_result.sections}
                for i in range(len(nodes) - 1):
                    n1, n2 = nodes[i], nodes[i + 1]
                    dl = max(0.0, n2.distance_m - n1.distance_m)
                    if dl <= 1e-9 or n2.section_index not in sec_map:
                        continue
                    d_s = sec_map[n2.section_index].diameter_m
                    dv = 0.25 * math.pi * (d_s**2) * dl
                    hl_mid = min(1.0, max(0.0, 0.5 * (n1.liquid_holdup + n2.liquid_holdup)))
                    dv_gas = dv * (1.0 - hl_mid)
                    dv_liq = dv * hl_mid

                    # Node gas density integrated mass-wise across the line
                    rg1 = n1.rho_gas_kg_m3 or 0.0
                    rg2 = n2.rho_gas_kg_m3 or rg1
                    rho_g_mid = 0.5 * (rg1 + rg2)
                    if rho_g_mid > 0.0:
                        gas_act_m3 += dv_gas
                        gas_mass_kg += dv_gas * rho_g_mid

                    # Node liquid density (volume-weighted oil + aqueous if two liquid phases coexist)
                    def _liq_rho(nd) -> float:
                        f_o = max(0.0, nd.phase_frac_oil)
                        f_a = max(0.0, nd.phase_frac_aq)
                        ro = nd.rho_oil_kg_m3 or 0.0
                        ra = nd.rho_aq_kg_m3 or 0.0
                        if (f_o + f_a) > 1e-9 and (ro > 0 or ra > 0):
                            return (f_o * ro + f_a * ra) / (f_o + f_a)
                        return ro or ra or 0.0

                    rl1 = _liq_rho(n1)
                    rl2 = _liq_rho(n2) or rl1
                    rho_l_mid = 0.5 * (rl1 + rl2)
                    if dv_liq > 1e-9 and rho_l_mid > 0.0:
                        liq_act_m3 += dv_liq
                        liq_mass_kg += dv_liq * rho_l_mid
            else:
                # Pre-run inlet flash estimate
                f_in = build_neqsim_fluid(project.fluid, project.conditions.inlet_temperature_k, project.conditions.inlet_pressure_pa)
                TPflash(f_in)
                f_in.initProperties()
                tot_v = max(1e-12, float(f_in.getVolume("m3")))
                if f_in.hasPhaseType("gas"):
                    gp = f_in.getPhase("gas")
                    vf_g = float(gp.getVolume("m3")) / tot_v
                    gas_act_m3 = tot_vol_m3 * vf_g
                    gas_mass_kg = gas_act_m3 * float(gp.getDensity("kg/m3"))
                for lph_name in ("oil", "aqueous"):
                    if f_in.hasPhaseType(lph_name):
                        lp = f_in.getPhase(lph_name)
                        dv_l = tot_vol_m3 * (float(lp.getVolume("m3")) / tot_v)
                        liq_act_m3 += dv_l
                        liq_mass_kg += dv_l * float(lp.getDensity("kg/m3"))

            if gas_mass_kg > 0.0 and rho_g_std > 0.0:
                gas_sm3 = gas_mass_kg / rho_g_std
            if liq_mass_kg > 0.0 and rho_l_std > 0.0:
                liq_sm3 = liq_mass_kg / rho_l_std
        except Exception as exc:
            warnings.append(f"Line pack calculation could not complete standard flash: {exc}")

    wall_matches = True if gov_rec is None else abs(gov_row.current_wall_m - gov_rec.wall_m) < 2e-4
    all_pass_wall = all(r.passes_wall_check for r in sec_rows)
    all_pass_hydro = all(r.passes_hydrotest_check for r in sec_rows)
    src, ed = get_materials_meta()

    max_des_p = max((r.design_pressure_pa for r in sec_rows), default=basis.design_pressure_pa)
    grades_map = get_material_grades()
    mat_family = grades_map[basis.material_grade].family if basis.material_grade in grades_map else "carbon_steel"
    fl_cls, fl_rat_pa, fl_rows = select_minimum_flange_class(max_des_p, basis.design_temperature_k)
    fl_src, fl_ed = get_flanges_meta()
    if mat_family != "carbon_steel":
        fl_cls = None
        fl_rat_pa = None
        warnings.append(
            f"ASME B16.5 flange rating table in this build covers Group 1.1 carbon steel only; "
            f"flange class NOT evaluated for {basis.material_grade} ({mat_family}). Verify against ASME B16.5 material group table."
        )
    elif fl_cls is None:
        warnings.append(
            f"Max design pressure ({max_des_p/1e5:.1f} bar) exceeds standard ASME B16.5 Class 2500 rating at {basis.design_temperature_k - 273.15:.0f} C."
        )
    warnings.append(
        "Note: Internal-pressure hoop checks only; offshore collapse, propagation buckling & on-bottom stability (DNV-ST-F101) are NOT covered."
    )

    return MechanicalDesignResult(
        design_code=basis.design_code,
        material_grade=basis.material_grade,
        location_class=gov_row.location_class,
        governing_section_name=gov_row.section_name,
        od_m=gov_row.od_m,
        current_wall_m=gov_row.current_wall_m,
        current_id_m=gov_row.current_id_m,
        smys_mpa=smys_mpa,
        allowable_stress_mpa=gov_row.allowable_stress_mpa,
        design_factor_f=gov_row.design_factor_f,
        temp_derating_t=gov_row.temp_derating_t,
        pressure_wall_m=gov_row.pressure_wall_m,
        min_required_wall_m=gov_row.min_required_wall_m,
        nominal_required_wall_m=gov_row.nominal_required_wall_m,
        selected_schedule_label=gov_rec.label if gov_rec else None,
        selected_wall_m=gov_rec.wall_m if gov_rec else None,
        selected_id_m=gov_rec.id_m if gov_rec else None,
        corroded_wall_m=gov_row.corroded_wall_m,
        hoop_stress_mpa=gov_row.hoop_stress_mpa,
        pct_smys_design=gov_row.pct_smys_design,
        maop_pa=gov_row.maop_pa,
        hydrotest_factor=gov_row.hydrotest_factor,
        hydrotest_pressure_pa=gov_row.hydrotest_pressure_pa,
        pct_smys_hydrotest=gov_row.pct_smys_hydrotest,
        hydrotest_max_pct_smys=basis.hydrotest_max_pct_smys,
        steel_mass_per_m_kg=gov_row.steel_mass_per_m_kg,
        total_steel_mass_kg=tot_steel_kg,
        total_internal_volume_m3=tot_vol_m3,
        hydrotest_water_vol_m3=tot_vol_m3,
        gas_line_pack_actual_m3=gas_act_m3,
        gas_line_pack_mass_kg=gas_mass_kg,
        gas_line_pack_sm3=gas_sm3,
        liquid_line_pack_actual_m3=liq_act_m3,
        liquid_line_pack_mass_kg=liq_mass_kg,
        liquid_line_pack_sm3=liq_sm3,
        wall_matches_hydraulics=wall_matches,
        passes_wall_check=all_pass_wall,
        passes_hydrotest_check=all_pass_hydro,
        sections=sec_rows,
        minimum_flange_class=fl_cls,
        flange_rating_at_design_t_pa=fl_rat_pa,
        flange_ratings_table=fl_rows,
        flange_source_note=f"{fl_src} — {fl_ed}".strip(" —"),
        warnings=warnings,
        code_source=src,
        edition_note=ed,
    )
