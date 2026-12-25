"""Slugging screening (Gregory-Scott, Brill et al. 1981, Boe), service velocity criteria & wax gate.

All calculations run outside NeqSim (`computed_outside_neqsim = True`) over NeqSim's solved profiles:
- Service-based velocity criteria: editable thresholds per gas / liquid / multiphase service from `DesignBasisConfig`.
- Hydrodynamic slug frequency: Gregory & Scott (1969, AIChE J. 15(6): 933-935; SI form per Zabaras 2000 SPEJ).
- Mean slug length: Brill, Schmidt, Coberly, Herring & Moore (1981, SPEJ 21(3): 363-378), computing L_s [ft] and converting * 0.3048 -> m.
- Severe slugging: Boe (1981) downhill-to-riser stability criterion using true liquid-phase density (oil or aqueous).
- Wax Appearance Temperature (WAT): explicitly unavailable without specialized wax fractions in NeqSim.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from core.inventory import compute_liquid_inventory
from core.results import ProjectConfig, SimulationResult
from core.units import G_ACCEL, M_PER_FT, M_PER_IN


class VelocityScreeningRow(BaseModel):
    """Per-section velocity and erosion/vibration screening metrics."""

    section_name: str
    section_type: str
    service_regime: str = "Multiphase"
    v_sg_max_m_s: float
    v_sl_max_m_s: float
    v_mix_min_m_s: float
    v_mix_max_m_s: float
    erosional_ratio_max: float | None = None
    rho_v2_max_pa: float
    status: str


class SevereSluggingPair(BaseModel):
    """Downhill-to-riser transition evaluated against the Boe (1981) severe-slugging criterion."""

    upstream_section: str
    riser_section: str
    riser_height_m: float
    liquid_density_used_kg_m3: float
    boe_pi_ss: float
    unstable_severe_slugging: bool
    note: str


class LiquidSurgeScreeningResult(BaseModel):
    """Single-phase liquid Joukowsky water-hammer surge screening (outside NeqSim)."""

    applicable: bool = False
    reason: str = ""
    fluid_density_kg_m3: float = 0.0
    bulk_modulus_gpa: float = 1.5
    wave_speed_a_m_s: float = 0.0
    critical_closure_time_s: float = 0.0
    valve_closure_time_s: float = 2.0
    delta_v_m_s: float = 0.0
    joukowsky_dp_pa: float = 0.0
    attenuated_dp_pa: float = 0.0
    is_rapid_closure: bool = False
    peak_pressure_pa: float = 0.0
    note: str = ""
    computed_outside_neqsim: bool = True


class SluggingAndVelocityResult(BaseModel):
    """Combined steady-state slugging, velocity envelope, pigging, and wax status."""

    available: bool = True
    unavailable_reason: str | None = None
    service_mode: str = "Multiphase"
    is_multiphase: bool = True
    has_intermittent_regime: bool = False
    est_slug_frequency_hz: float | None = None
    est_slug_length_m: float | None = None
    est_slug_length_rule_of_thumb_min_m: float | None = None
    est_slug_length_rule_of_thumb_max_m: float | None = None
    est_slug_liquid_vol_m3: float | None = None
    pigging_sweep_min_m3: float = 0.0
    pigging_sweep_max_m3: float = 0.0
    min_sweeping_velocity_ok: bool = True
    max_velocity_ok: bool = True
    max_erosional_ratio: float | None = None
    max_rho_v2_pa: float = 0.0
    velocity_rows: list[VelocityScreeningRow] = Field(default_factory=list)
    severe_slug_pairs: list[SevereSluggingPair] = Field(default_factory=list)
    wax_available: bool = False
    wax_unavailable_reason: str = (
        "NeqSim 3.30.0 getWaxCharacterisation() returns None unless specialized wax characterization fractions "
        "are supplied; Wax Appearance Temperature (WAT) calculation is omitted rather than estimated."
    )
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    computed_outside_neqsim: bool = True


def compute_gregory_scott_frequency_hz(v_sl_m_s: float, v_m_m_s: float, diameter_m: float) -> float:
    """Gregory & Scott (1969, AIChE J. 15:933) / Zabaras (2000) SI horizontal slug frequency (Hz).

    f_s = 0.0226 * [ (v_sL / (g * D)) * (19.75 / v_m + v_m) ]^1.2  with v_sL, v_m in m/s, D in m.
    """
    vm = max(0.2, float(v_m_m_s))
    vsl = max(1e-5, float(v_sl_m_s))
    d = max(0.005, float(diameter_m))
    term = (vsl / (G_ACCEL * d)) * (19.75 / vm + vm)
    return 0.0226 * (term**1.2)


def compute_brill_1981_slug_length_m(v_m_m_s: float, diameter_m: float) -> float:
    """Brill et al. (1981, SPEJ 21:363) mean slug length converted from ft to m.

    ln(L_s [ft]) = -2.663 + 5.441 * sqrt(ln(d [in])) + 0.059 * ln(v_m [ft/s]); L_s [m] = 0.3048 * exp(...)
    Valid for moderate/large diameters (d_in >= ~1.5 in); smaller pipes clamp ln(d_in) safely.
    """
    d_in = max(1.1, float(diameter_m) / M_PER_IN)
    vm_ft_s = max(0.5, float(v_m_m_s) / M_PER_FT)
    ln_ls_ft = -2.663 + 5.441 * math.sqrt(max(0.01, math.log(d_in))) + 0.059 * math.log(vm_ft_s)
    ls_ft = math.exp(ln_ls_ft)
    return ls_ft * M_PER_FT


compute_scott_shoham_brill_length_m = compute_brill_1981_slug_length_m


def compute_slugging_and_velocity(
    project: ProjectConfig,
    sim_result: SimulationResult | None = None,
) -> SluggingAndVelocityResult:
    """Evaluate service velocity criteria, slugging correlations, Boe severe slugging, and wax status."""
    if sim_result is None or not sim_result.success or not sim_result.nodes:
        return SluggingAndVelocityResult(
            available=False,
            unavailable_reason="Run a pipeline hydraulic simulation first to evaluate velocities and slugging.",
        )

    vc = project.design_basis.velocity_criteria
    is_multi = any(n.n_phases >= 2 or (0.001 < n.liquid_holdup < 0.999) for n in sim_result.nodes)
    is_liq = (not is_multi) and all(n.liquid_holdup >= 0.99 for n in sim_result.nodes)
    if is_multi:
        svc_lbl = "Multiphase"
        v_min_lim, v_max_lim = vc.multiphase_min_m_s, vc.multiphase_max_m_s
    elif is_liq:
        svc_lbl = "Single-Phase Liquid"
        v_min_lim, v_max_lim = vc.liquid_min_m_s, vc.liquid_max_m_s
    else:
        svc_lbl = "Single-Phase Gas"
        v_min_lim, v_max_lim = vc.gas_min_m_s, vc.gas_max_m_s

    vel_rows: list[VelocityScreeningRow] = []
    warnings: list[str] = []
    max_er: float | None = None
    max_rv2 = 0.0
    min_sweep_ok = True
    max_vel_ok = True

    for sec in sim_result.sections:
        if sec.length_m <= 0:
            continue
        sec_nodes = [n for n in sim_result.nodes if n.section_index == sec.index]
        if not sec_nodes:
            continue
        v_sg_max = max(n.v_sg_m_s for n in sec_nodes)
        v_sl_max = max(n.v_sl_m_s for n in sec_nodes)
        v_m_min = min(n.v_mix_m_s for n in sec_nodes)
        v_m_max = max(n.v_mix_m_s for n in sec_nodes)
        rv2 = max(n.rho_mix_kg_m3 * (n.v_mix_m_s**2) for n in sec_nodes)
        max_rv2 = max(max_rv2, rv2)
        er = sec.erosional_ratio
        if er is not None:
            max_er = er if max_er is None else max(max_er, er)

        flags: list[str] = []
        if er is not None and er > vc.max_erosional_ratio:
            flags.append(f"v/v_e={er:.2f} > {vc.max_erosional_ratio:.2f}")
        elif er is not None and er > 0.8 * vc.max_erosional_ratio:
            flags.append(f"v/v_e={er:.2f} > 80% limit")
        if v_m_min < v_min_lim:
            flags.append(f"v_min={v_m_min:.2f} < {v_min_lim:.1f} m/s ({svc_lbl} min)")
            min_sweep_ok = False
        if v_m_max > v_max_lim:
            flags.append(f"v_max={v_m_max:.2f} > {v_max_lim:.1f} m/s ({svc_lbl} max)")
            max_vel_ok = False
        if rv2 > vc.max_rho_v2_pa:
            flags.append(f"rho*v^2={rv2/1000:.0f} kPa (> {vc.max_rho_v2_pa/1000:.0f} kPa FIV)")

        vel_rows.append(
            VelocityScreeningRow(
                section_name=sec.name,
                section_type=sec.section_type,
                service_regime=svc_lbl,
                v_sg_max_m_s=v_sg_max,
                v_sl_max_m_s=v_sl_max,
                v_mix_min_m_s=v_m_min,
                v_mix_max_m_s=v_m_max,
                erosional_ratio_max=er,
                rho_v2_max_pa=rv2,
                status="; ".join(flags) if flags else "Within criteria",
            )
        )

    if not min_sweep_ok:
        warnings.append(f"Minimum velocity fell below {svc_lbl} limit ({v_min_lim:.1f} m/s): liquid accumulation / dropout risk.")
    if not max_vel_ok:
        warnings.append(f"Peak velocity exceeded {svc_lbl} limit ({v_max_lim:.1f} m/s): noise/vibration/erosion risk.")
    if max_er is not None and max_er > vc.max_erosional_ratio:
        warnings.append(f"Peak erosional velocity ratio v/v_e = {max_er:.2f} exceeds {vc.max_erosional_ratio:.2f} (API RP 14E).")

    # Hydrodynamic slugging correlation on Intermittent/Slug nodes
    slug_nodes = [
        n for n in sim_result.nodes if "INTERMITTENT" in n.flow_regime.upper() or "SLUG" in n.flow_regime.upper()
    ]
    has_slug = len(slug_nodes) > 0
    f_s_hz: float | None = None
    l_s_m: float | None = None
    rot_min: float | None = None
    rot_max: float | None = None
    v_slug_m3: float | None = None
    if has_slug:
        ref_n = max(slug_nodes, key=lambda n: n.v_sl_m_s)
        sec_ref = next((s for s in sim_result.sections if s.index == ref_n.section_index), None)
        d_m = sec_ref.diameter_m if sec_ref else 0.15
        f_s_hz = compute_gregory_scott_frequency_hz(ref_n.v_sl_m_s, ref_n.v_mix_m_s, d_m)
        l_s_m = compute_brill_1981_slug_length_m(ref_n.v_mix_m_s, d_m)
        rot_min, rot_max = 12.0 * d_m, 30.0 * d_m
        v_slug_m3 = 0.25 * math.pi * (d_m**2) * l_s_m * max(0.25, ref_n.liquid_holdup)

    # Boe (1981) severe-slugging screen at downhill-to-riser transitions using true liquid-phase density
    # Merge consecutive downhill segments into one flowline and consecutive uphill segments into one riser.
    severe_pairs: list[SevereSluggingPair] = []
    pipe_secs = [s for s in sim_result.sections if s.length_m > 0]

    def _slope_dir(elev: float) -> str:
        if elev < -1e-3:
            return "down"
        if elev > 1e-3:
            return "up"
        return "flat"

    grouped: list[tuple[str, list[Any]]] = []
    for sec in pipe_secs:
        d = _slope_dir(sec.elevation_m)
        # Merge short flat spool sections (<= 50 m) into the preceding downhill flowline
        # so a brief tie-in spool does not hide severe-slugging susceptibility.
        if d == "flat" and sec.length_m <= 50.0 and grouped and grouped[-1][0] == "down":
            grouped[-1][1].append(sec)
        elif grouped and grouped[-1][0] == d:
            grouped[-1][1].append(sec)
        else:
            grouped.append((d, [sec]))

    for i in range(len(grouped) - 1):
        d_up, up_secs = grouped[i]
        d_riser, riser_secs = grouped[i + 1]
        if d_up != "down" or d_riser != "up":
            continue
        down_elev = sum(s.elevation_m for s in up_secs)
        riser_elev = sum(s.elevation_m for s in riser_secs)
        if down_elev < -0.5 and riser_elev > 2.0:
            riser_idxs = {s.index for s in riser_secs}
            up_idxs = {s.index for s in up_secs}
            riser_nodes = [n for n in sim_result.nodes if n.section_index in riser_idxs]
            up_nodes = [n for n in sim_result.nodes if n.section_index in up_idxs]
            if not riser_nodes or not up_nodes:
                continue
            n_base = riser_nodes[0]
            p_base = max(1e4, n_base.pressure_pa)
            # Proper liquid-phase density selection: oil -> aqueous (for water-gas) -> warn if absent
            if n_base.rho_oil_kg_m3 and n_base.rho_oil_kg_m3 > 100.0:
                rho_l = float(n_base.rho_oil_kg_m3)
            elif n_base.rho_aq_kg_m3 and n_base.rho_aq_kg_m3 > 100.0:
                rho_l = float(n_base.rho_aq_kg_m3)
            else:
                rho_l = max(500.0, float(n_base.rho_mix_kg_m3))

            v_sg = max(1e-3, n_base.v_sg_m_s)
            v_sl = max(1e-4, n_base.v_sl_m_s)
            raw_l_down = sum(s.length_m for s in up_secs)
            l_down = max(1.0, raw_l_down)
            avg_hl_down = sum(s.avg_holdup * s.length_m for s in up_secs) / max(1e-6, raw_l_down)
            hl_up = min(0.95, max(0.05, avg_hl_down))
            pi_ss = (p_base * v_sg) / max(1.0, rho_l * G_ACCEL * l_down * (1.0 - hl_up) * v_sl)
            unstable = pi_ss < 1.0
            up_name = up_secs[0].name if len(up_secs) == 1 else f"{up_secs[0].name}..{up_secs[-1].name} ({len(up_secs)} segs)"
            riser_name = riser_secs[0].name if len(riser_secs) == 1 else f"{riser_secs[0].name}..{riser_secs[-1].name} ({len(riser_secs)} segs)"
            severe_pairs.append(
                SevereSluggingPair(
                    upstream_section=up_name,
                    riser_section=riser_name,
                    riser_height_m=riser_elev,
                    liquid_density_used_kg_m3=rho_l,
                    boe_pi_ss=pi_ss,
                    unstable_severe_slugging=unstable,
                    note="Boe Pi_ss < 1.0 indicates potential terrain/riser-base severe slugging at this bend."
                    if unstable
                    else "Boe Pi_ss >= 1.0 suggests continuous gas penetration across riser base.",
                )
            )
            if unstable:
                warnings.append(
                    f"Severe slugging risk at '{up_name}' -> '{riser_name}' (Boe Pi_ss = {pi_ss:.2f} < 1.0)."
                )

    inv = compute_liquid_inventory(sim_result)
    notes = [
        "Gregory-Scott (1969, SI / Zabaras 2000) slug frequency and Brill et al. (1981) mean slug length (ft -> m converted) computed outside NeqSim.",
        "Steady-state simulations cannot resolve transient slug-front dynamics; verify unstable risers in a transient multiphase simulator.",
    ]

    return SluggingAndVelocityResult(
        available=True,
        service_mode=svc_lbl,
        is_multiphase=is_multi,
        has_intermittent_regime=has_slug,
        est_slug_frequency_hz=f_s_hz,
        est_slug_length_m=l_s_m,
        est_slug_length_rule_of_thumb_min_m=rot_min,
        est_slug_length_rule_of_thumb_max_m=rot_max,
        est_slug_liquid_vol_m3=v_slug_m3,
        pigging_sweep_min_m3=inv.pigging_sweep_min_m3,
        pigging_sweep_max_m3=inv.pigging_sweep_max_m3,
        min_sweeping_velocity_ok=min_sweep_ok,
        max_velocity_ok=max_vel_ok,
        max_erosional_ratio=max_er,
        max_rho_v2_pa=max_rv2,
        velocity_rows=vel_rows,
        severe_slug_pairs=severe_pairs,
        warnings=warnings,
        notes=notes,
    )


def compute_liquid_surge_screening(
    project: ProjectConfig,
    sim_result: SimulationResult | None,
    valve_closure_time_s: float = 2.0,
    fluid_bulk_modulus_gpa: float | None = None,
) -> LiquidSurgeScreeningResult:
    """Screening-level Joukowsky dP = rho*a*dv check for single-phase liquid lines (outside NeqSim)."""
    if sim_result is None or not sim_result.success or not sim_result.nodes:
        return LiquidSurgeScreeningResult(applicable=False, reason="Run simulation first to screen liquid surge.")

    pipe_nodes = [n for n in sim_result.nodes if n.flow_regime != "FITTING"] or sim_result.nodes
    max_gas = max(n.phase_frac_gas for n in pipe_nodes)
    min_hl = min(n.liquid_holdup for n in pipe_nodes)
    if max_gas > 0.01 or min_hl < 0.99:
        return LiquidSurgeScreeningResult(
            applicable=False,
            reason="Pipeline contains a free gas phase; Joukowsky incompressible liquid surge screening applies to single-phase liquid lines only.",
        )

    pipe_secs = [s for s in project.sections if s.section_type not in ("Elbow 90 deg", "Generic fitting (K only)") and s.length_m > 0]
    if not pipe_secs:
        return LiquidSurgeScreeningResult(applicable=False, reason="No pipe sections found.")

    tot_len = sum(s.length_m for s in pipe_secs)
    ref_sec = pipe_secs[0]
    d_m = max(1e-3, ref_sec.diameter_m)
    wt_m = max(1e-4, ref_sec.wall_thickness_m)
    rho_l = sum(n.rho_mix_kg_m3 for n in pipe_nodes) / len(pipe_nodes)
    dv = max((n.v_mix_m_s for n in pipe_nodes), default=0.0)

    avg_aq = sum(n.phase_frac_aq for n in pipe_nodes) / len(pipe_nodes)
    k_gpa = float(fluid_bulk_modulus_gpa) if fluid_bulk_modulus_gpa is not None else (2.15 if avg_aq > 0.5 else 1.40)
    k_pa = max(0.2, k_gpa) * 1e9
    e_steel_pa = 207.0e9
    denom_elast = 1.0 + (k_pa * d_m) / (e_steel_pa * wt_m)
    wave_a = math.sqrt((k_pa / max(100.0, rho_l)) / denom_elast)
    t_crit = (2.0 * tot_len) / max(1.0, wave_a)
    t_close = max(0.05, float(valve_closure_time_s))

    dp_jouk = rho_l * wave_a * dv
    is_rapid = t_close <= t_crit
    dp_eff = dp_jouk if is_rapid else dp_jouk * (t_crit / t_close)
    p_peak = max((n.pressure_pa for n in pipe_nodes), default=sim_result.inlet_pressure_pa) + dp_eff

    return LiquidSurgeScreeningResult(
        applicable=True,
        fluid_density_kg_m3=rho_l,
        bulk_modulus_gpa=k_gpa,
        wave_speed_a_m_s=wave_a,
        critical_closure_time_s=t_crit,
        valve_closure_time_s=t_close,
        delta_v_m_s=dv,
        joukowsky_dp_pa=dp_jouk,
        attenuated_dp_pa=dp_eff,
        is_rapid_closure=is_rapid,
        peak_pressure_pa=p_peak,
        note=(
            f"Screening (outside NeqSim): wave speed a={wave_a:.0f} m/s, 2L/a={t_crit:.2f} s; "
            f"{'rapid' if is_rapid else 'slow'} closure gives dP_surge={dp_eff/1e5:.2f} bar "
            f"(peak={p_peak/1e5:.2f} bar)."
        ),
    )
