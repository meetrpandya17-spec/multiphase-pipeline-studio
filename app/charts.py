"""Interactive Plotly chart builders using unified 'workbench' engineering theme."""

from __future__ import annotations

import math

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.chart_theme import (
    PHASE_STYLES,
    SERIES_PALETTE,
    apply_workbench_layout,
    prepare_fig_for_export,
)
from core.cases import OperatingCasesEnvelope
from core.cooldown import CooldownResult
from core.corrosion import CorrosionResult
from core.flow_map import compute_flow_map_boundaries, extract_section_flow_map_points
from core.hydrates import HydrateAnalysisResult
from core.measured import MeasuredComparisonResult
from core.mechanical import MechanicalDesignResult
from core.pipeline import resolve_section_geometry
from core.results import PhaseEnvelopeResult, PipeSectionConfig, SimulationResult
from core.scenarios import SavedScenario
from core.sensitivity import SweepResult, TornadoResult
from core.sizing import HeatmapResult, SizingStudyResult
from core.thermal import MultilayerThermalResult
from core.uncertainty import UncertaintyResult
from core.units import (
    UnitPreferences,
    length_from_si,
    pressure_from_si,
    temp_delta_from_si,
    temperature_from_si,
)

__all__ = [
    "prepare_fig_for_export",
    "humanize_regime",
    "build_phase_envelope_figure",
    "build_elevation_sketch_figure",
    "build_pipeline_schematic_figure",
    "build_pipeline_profile_figure",
    "build_flow_regime_strip_figure",
    "build_pressure_waterfall_figure",
    "build_dp_decomposition_bar_figure",
    "build_phase_fractions_figure",
    "build_phase_density_figure",
    "build_phase_viscosity_figure",
    "build_composition_profile_figure",
    "build_flow_pattern_map_figure",
    "build_tornado_figure",
    "build_sweep_figure",
    "build_uncertainty_pressure_band_figure",
    "build_uncertainty_dp_histogram_figure",
    "build_scenario_overlay_figure",
    "build_measured_overlay_figure",
    "build_measured_parity_figure",
    "build_mechanical_design_figure",
    "build_thermal_resistance_figure",
    "build_sizing_candidates_figure",
    "build_sizing_heatmap_figure",
    "build_operating_cases_overlay_figure",
    "build_hydrate_subcooling_profile_figure",
    "build_cooldown_figure",
    "build_corrosion_profile_figure",
]

HOLDUP_COLORSCALE = [
    [0.0, "#1F78B4"],
    [0.35, "#007A5A"],
    [0.70, "#C86400"],
    [1.0, "#B91C1C"],
]

REGIME_LABELS = {
    "SEGREGATED": "Stratified",
    "STRATIFIED": "Stratified",
    "INTERMITTENT": "Slug / Intermittent",
    "SLUG": "Slug / Intermittent",
    "DISTRIBUTED": "Annular / Distributed",
    "ANNULAR": "Annular / Distributed",
    "BUBBLE": "Annular / Distributed",
    "TRANSITION": "Transition",
    "SINGLE_PHASE": "Single-phase",
    "FITTING": "Fitting",
}

REGIME_COLORS = {
    "Stratified": "#1F78B4",
    "Slug / Intermittent": "#C86400",
    "Annular / Distributed": "#007A5A",
    "Transition": "#7B3294",
    "Single-phase": "#4B5563",
    "Fitting": "#B91C1C",
}

SECTION_TYPE_COLORS = {
    "Horizontal": "#005A9E",
    "Inclined": "#007A5A",
    "Vertical up": "#B91C1C",
    "Vertical down": "#7B3294",
    "Elbow 90 deg": "#C86400",
    "Generic fitting (K only)": "#7B3294",
}


def humanize_regime(raw_regime: str) -> str:
    """Map NeqSim enum string to plain-English flow regime label."""
    key = raw_regime.strip().upper()
    return REGIME_LABELS.get(key, raw_regime.replace("_", " ").title())


def _apply_template(
    fig: go.Figure,
    pal: dict[str, str],
    title: str = "",
    height: int = 340,
    show_legend: bool = True,
    bottom_margin: int = 74,
    legend_y: float = -0.22,
) -> go.Figure:
    del title  # Workbench panel headers supply titles cleanly outside the canvas
    return apply_workbench_layout(
        fig,
        pal,
        height=height,
        show_legend=show_legend,
        bottom_margin=bottom_margin,
        legend_y=legend_y,
    )


def _section_boundary_indices(result: SimulationResult) -> list[int]:
    if not result.nodes:
        return []
    indices = [0]
    for i in range(1, len(result.nodes)):
        if result.nodes[i].section_index != result.nodes[i - 1].section_index:
            indices.append(i)
    if (len(result.nodes) - 1) not in indices:
        indices.append(len(result.nodes) - 1)
    return indices


def _section_boundary_distances(result: SimulationResult, units: UnitPreferences) -> list[tuple[float, str, str]]:
    bounds: list[tuple[float, str, str]] = []
    cum_d = 0.0
    for sec in result.sections:
        if sec.length_m <= 0.0:
            bounds.append((length_from_si(cum_d, units.length), sec.section_type, sec.name))
        else:
            cum_d += sec.length_m
            bounds.append((length_from_si(cum_d, units.length), sec.section_type, sec.name))
    return bounds


def build_phase_envelope_figure(
    env: PhaseEnvelopeResult,
    inlet_t_k: float,
    inlet_p_pa: float,
    units: UnitPreferences,
    pal: dict[str, str],
    result: SimulationResult | None = None,
    log_pressure: bool = True,
    hydrate_analysis: HydrateAnalysisResult | None = None,
) -> go.Figure:
    """PT phase envelope with Dew/Bubble branches, labeled critical/criconden points, and P-T path."""
    fig = go.Figure()
    t_u = units.temperature
    p_u = units.pressure
    l_u = units.length

    all_t_k: list[float] = []
    all_p_bar: list[float] = []
    seg_styles = [
        ("#005A9E", "solid"),
        ("#C86400", "dash"),
        ("#007A5A", "dashdot"),
        ("#1F78B4", "dot"),
    ]

    for idx, seg in enumerate(env.segments):
        ts_k = [float(t) for t in seg["temperatures_k"]]  # type: ignore[arg-type]
        ps_pa = [float(p) for p in seg["pressures_pa"]]  # type: ignore[arg-type]
        all_t_k.extend(ts_k)
        all_p_bar.extend([p / 1e5 for p in ps_pa])
        col, dash = seg_styles[idx % len(seg_styles)]
        fig.add_trace(
            go.Scatter(
                x=[temperature_from_si(t, t_u) for t in ts_k],
                y=[pressure_from_si(p, p_u) for p in ps_pa],
                mode="lines",
                name=str(seg["label"]).title(),
                line=dict(width=1.8, dash=dash, color=col),
            )
        )

    # Label Cricondentherm and Cricondenbar when dew/bubble branches form a closed envelope loop
    env_t_k: list[float] = []
    env_p_bar: list[float] = []
    has_bubble = False
    has_nonwater_dew = False
    for seg in env.segments:
        lbl_u = str(seg["label"]).upper()
        if "BUBBLE" in lbl_u:
            has_bubble = True
        if "DEW" in lbl_u and "WATER" not in lbl_u:
            has_nonwater_dew = True
        if "VAPOR PRESSURE" not in lbl_u and "WATER DEW" not in lbl_u:
            env_t_k.extend(float(t) for t in seg["temperatures_k"])  # type: ignore[arg-type]
            env_p_bar.extend(float(p) / 1e5 for p in seg["pressures_pa"])  # type: ignore[arg-type]

    if env_t_k and env_p_bar and (has_bubble or (has_nonwater_dew and len(env.segments) >= 2)):
        max_t_i = max(range(len(env_t_k)), key=lambda i: env_t_k[i])
        max_p_i = max(range(len(env_p_bar)), key=lambda i: env_p_bar[i])
        ct_x = temperature_from_si(env_t_k[max_t_i], t_u)
        ct_y = pressure_from_si(env_p_bar[max_t_i] * 1e5, p_u)
        cb_x = temperature_from_si(env_t_k[max_p_i], t_u)
        cb_y = pressure_from_si(env_p_bar[max_p_i] * 1e5, p_u)
        fig.add_trace(
            go.Scatter(
                x=[ct_x, cb_x],
                y=[ct_y, cb_y],
                mode="markers+text",
                name="Cricondentherm / Cricondenbar",
                text=["CT", "CB"],
                textposition=["middle right", "top center"],
                textfont=dict(size=10, color=pal["text"]),
                marker=dict(size=7, symbol="x", color=pal["axis_line"]),
            )
        )

    # Critical point if reported in env metadata
    crit_t = getattr(env, "critical_temperature_k", None)
    crit_p = getattr(env, "critical_pressure_pa", None)
    if crit_t and crit_p and crit_p > 0:
        fig.add_trace(
            go.Scatter(
                x=[temperature_from_si(crit_t, t_u)],
                y=[pressure_from_si(crit_p, p_u)],
                mode="markers+text",
                name="Critical Point",
                text=["CP"],
                textposition="top left",
                textfont=dict(size=10, color="#B91C1C"),
                marker=dict(size=8, symbol="star", color="#B91C1C"),
            )
        )

    if result is not None and result.nodes:
        path_t_k = [n.temperature_k for n in result.nodes]
        path_p_pa = [n.pressure_pa for n in result.nodes]
        all_t_k.extend(path_t_k)
        all_p_bar.extend([p / 1e5 for p in path_p_pa if p > 0])
        fig.add_trace(
            go.Scatter(
                x=[temperature_from_si(t, t_u) for t in path_t_k],
                y=[pressure_from_si(p, p_u) for p in path_p_pa],
                mode="lines+markers",
                name="Operating Path",
                line=dict(width=2.0, color="#B91C1C"),
                marker=dict(size=4.5, color="#B91C1C", symbol="circle"),
                customdata=[[length_from_si(n.distance_m, l_u), n.liquid_holdup] for n in result.nodes],
                hovertemplate=(
                    f"Distance: %{{customdata[0]:.1f}} {l_u}<br>"
                    f"T: %{{x:.2f}} {t_u}<br>P: %{{y:.2f}} {p_u}<br>"
                    "HL: %{customdata[1]:.3f}<extra>Operating Path</extra>"
                ),
            )
        )
        t_out_d = temperature_from_si(result.nodes[-1].temperature_k, t_u)
        p_out_d = pressure_from_si(result.nodes[-1].pressure_pa, p_u)
        fig.add_trace(
            go.Scatter(
                x=[t_out_d], y=[p_out_d], mode="markers+text", name="Outlet",
                text=["Out"], textposition="bottom left",
                textfont=dict(size=10, color="#7B3294"),
                marker=dict(size=8, symbol="square", color="#7B3294"),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[temperature_from_si(inlet_t_k, t_u)],
            y=[pressure_from_si(inlet_p_pa, p_u)],
            mode="markers+text",
            name="Inlet",
            text=["In"],
            textposition="top right",
            textfont=dict(size=10, color="#B91C1C"),
            marker=dict(size=8, symbol="diamond", color="#B91C1C"),
        )
    )
    if result is not None and len(result.nodes) >= 2:
        t0 = temperature_from_si(result.nodes[0].temperature_k, t_u)
        p0 = pressure_from_si(result.nodes[0].pressure_pa, p_u)
        t1 = temperature_from_si(result.nodes[-1].temperature_k, t_u)
        p1 = pressure_from_si(result.nodes[-1].pressure_pa, p_u)
        if (abs(t1 - t0) + abs(p1 - p0)) > 1e-6:
            fig.add_annotation(
                x=t1, y=p1, ax=t0, ay=p0,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.4, arrowcolor="#B91C1C",
            )

    if hydrate_analysis is not None and hydrate_analysis.available:
        if hydrate_analysis.curve_uninhibited:
            ht_k = [pt.temperature_k for pt in hydrate_analysis.curve_uninhibited]
            hp_pa = [pt.pressure_pa for pt in hydrate_analysis.curve_uninhibited]
            all_t_k.extend(ht_k)
            all_p_bar.extend([p / 1e5 for p in hp_pa])
            fig.add_trace(
                go.Scatter(
                    x=[temperature_from_si(t, t_u) for t in ht_k],
                    y=[pressure_from_si(p, p_u) for p in hp_pa],
                    mode="lines",
                    name="Hydrate Equilibrium (CPA)",
                    line=dict(width=2.2, color="#7B3294", dash="solid"),
                )
            )
            if hydrate_analysis.curve_with_salt:
                st_k = [pt.temperature_k for pt in hydrate_analysis.curve_with_salt]
                sp_pa = [pt.pressure_pa for pt in hydrate_analysis.curve_with_salt]
                fig.add_trace(
                    go.Scatter(
                        x=[temperature_from_si(t, t_u) for t in st_k],
                        y=[pressure_from_si(p, p_u) for p in sp_pa],
                        mode="lines",
                        name="Hydrate Eq. (with Salt)",
                        line=dict(width=1.8, color="#7B3294", dash="dot"),
                    )
                )
        has_env_water_dew = any("WATER DEW" in str(seg["label"]).upper() for seg in env.segments)
        if not has_env_water_dew and getattr(hydrate_analysis, "water_dew_point_curve", None):
            wt_k = [pt.temperature_k for pt in hydrate_analysis.water_dew_point_curve]
            wp_pa = [pt.pressure_pa for pt in hydrate_analysis.water_dew_point_curve]
            all_t_k.extend(wt_k)
            all_p_bar.extend([p / 1e5 for p in wp_pa])
            fig.add_trace(
                go.Scatter(
                    x=[temperature_from_si(t, t_u) for t in wt_k],
                    y=[pressure_from_si(p, p_u) for p in wp_pa],
                    mode="lines",
                    name="Water Dew Point (CPA)",
                    line=dict(width=1.8, color="#007A5A", dash="dash"),
                )
            )

    _apply_template(fig, pal, height=390, show_legend=True, bottom_margin=92, legend_y=-0.24)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text=f"Temperature, {t_u}")
    if log_pressure:
        fig.update_yaxes(title_text=f"Pressure, {p_u}", type="log", dtick=1, minor=dict(showgrid=True, gridcolor=pal["grid"]))
    else:
        fig.update_yaxes(title_text=f"Pressure, {p_u}", type="linear")

    if all_t_k:
        t_min_k = min(min(all_t_k), inlet_t_k) - 20.0
        t_max_k = max(max(all_t_k), inlet_t_k) + 20.0
        fig.update_xaxes(range=[temperature_from_si(t_min_k, t_u), temperature_from_si(t_max_k, t_u)])
    if all_p_bar:
        p_lo = max(1.0, min(min(all_p_bar), inlet_p_pa / 1e5) * 0.9)
        p_hi = max(max(all_p_bar), inlet_p_pa / 1e5) * 1.25
        if log_pressure:
            fig.update_yaxes(range=[math.log10(pressure_from_si(p_lo * 1e5, p_u)), math.log10(pressure_from_si(p_hi * 1e5, p_u))])
        else:
            fig.update_yaxes(range=[0.0, pressure_from_si(p_hi * 1e5, p_u)])
    return fig


def build_elevation_sketch_figure(
    sections: list[PipeSectionConfig],
    units: UnitPreferences,
    pal: dict[str, str],
) -> go.Figure:
    """Clean CAD-style elevation vs horizontal distance profile colored by section type."""
    fig = go.Figure()
    l_u = units.length
    cum_d = 0.0
    cum_z = 0.0

    for idx, sec in enumerate(sections):
        length_m, elev_m, _ = resolve_section_geometry(sec)
        if length_m <= 0.0:
            fig.add_trace(
                go.Scatter(
                    x=[length_from_si(cum_d, l_u)],
                    y=[length_from_si(cum_z, l_u)],
                    mode="markers",
                    name=f"{idx + 1}. {sec.name}",
                    marker=dict(size=8, symbol="diamond", color=SECTION_TYPE_COLORS.get(sec.section_type, "#B91C1C")),
                    hovertemplate=f"{sec.name} ({sec.section_type})<br>K = {sec.k_minor:.3g}<extra></extra>",
                )
            )
            continue

        dx = math.sqrt(max(0.0, length_m ** 2 - elev_m ** 2))
        d0, z0 = cum_d, cum_z
        cum_d += dx
        cum_z += elev_m
        fig.add_trace(
            go.Scatter(
                x=[length_from_si(d0, l_u), length_from_si(cum_d, l_u)],
                y=[length_from_si(z0, l_u), length_from_si(cum_z, l_u)],
                mode="lines+markers",
                name=f"{idx + 1}. {sec.name}",
                line=dict(width=2.0, color=SECTION_TYPE_COLORS.get(sec.section_type, "#005A9E")),
                marker=dict(size=5),
            )
        )

    _apply_template(fig, pal, height=300, show_legend=True, bottom_margin=80, legend_y=-0.26)
    fig.update_xaxes(title_text=f"Horizontal Distance, {l_u}")
    fig.update_yaxes(title_text=f"Elevation, {l_u}")
    return fig


def build_pipeline_schematic_figure(
    result: SimulationResult,
    units: UnitPreferences,
    pal: dict[str, str],
) -> go.Figure:
    """Engineering flowsheet elevation schematic with holdup color encoding, P/T stream tags, and fitting nodes."""
    fig = go.Figure()
    l_u = units.length
    p_u = units.pressure
    t_u = units.temperature
    nodes = result.nodes
    if not nodes:
        return _apply_template(fig, pal, height=280, show_legend=False)

    diams = {s.index: s.diameter_m for s in result.sections}
    d_vals = [d for d in diams.values() if d > 0]
    d_min, d_max = (min(d_vals), max(d_vals)) if d_vals else (0.1, 0.2)

    def _lw(d_m: float) -> float:
        return 4.0 if d_max <= d_min else 3.0 + 5.0 * ((d_m - d_min) / (d_max - d_min))

    def _hl_col(hl: float) -> str:
        t = max(0.0, min(1.0, hl))
        for i in range(len(HOLDUP_COLORSCALE) - 1):
            p0, c0 = HOLDUP_COLORSCALE[i]
            p1, c1 = HOLDUP_COLORSCALE[i + 1]
            if p0 <= t <= p1:
                u = (t - p0) / max(1e-9, p1 - p0)
                r = int(int(c0[1:3], 16) + u * (int(c1[1:3], 16) - int(c0[1:3], 16)))
                g = int(int(c0[3:5], 16) + u * (int(c1[3:5], 16) - int(c0[3:5], 16)))
                b = int(int(c0[5:7], 16) + u * (int(c1[5:7], 16) - int(c0[5:7], 16)))
                return f"rgb({r},{g},{b})"
        return HOLDUP_COLORSCALE[-1][1]

    for i in range(len(nodes) - 1):
        a, b = nodes[i], nodes[i + 1]
        if b.distance_m <= a.distance_m and abs(b.elevation_m - a.elevation_m) < 1e-6:
            continue
        hl_avg = 0.5 * (a.liquid_holdup + b.liquid_holdup)
        d_m = diams.get(b.section_index, 0.15)
        fig.add_trace(
            go.Scatter(
                x=[length_from_si(a.distance_m, l_u), length_from_si(b.distance_m, l_u)],
                y=[length_from_si(a.elevation_m, l_u), length_from_si(b.elevation_m, l_u)],
                mode="lines",
                line=dict(width=_lw(d_m), color=_hl_col(hl_avg)),
                showlegend=False,
                hovertemplate=f"{b.section_name}<br>ID: {d_m*1000:.0f} mm<br>HL: {hl_avg:.3f}<extra></extra>",
            )
        )

    # Invisible colorbar carrier
    fig.add_trace(
        go.Scatter(
            x=[length_from_si(nodes[0].distance_m, l_u)],
            y=[length_from_si(nodes[0].elevation_m, l_u)],
            mode="markers",
            showlegend=False,
            marker=dict(
                size=0.1, opacity=0, color=[0.0], cmin=0.0, cmax=1.0,
                colorscale=HOLDUP_COLORSCALE,
                colorbar=dict(title=dict(text="Holdup, -", font=dict(size=10.5)), tickfont=dict(size=10), thickness=12, len=0.85),
            ),
            hoverinfo="skip",
        )
    )

    fit_nodes = [n for n in nodes if n.flow_regime == "FITTING"]
    if fit_nodes:
        fig.add_trace(
            go.Scatter(
                x=[length_from_si(n.distance_m, l_u) for n in fit_nodes],
                y=[length_from_si(n.elevation_m, l_u) for n in fit_nodes],
                mode="markers",
                name="Fitting / Elbow",
                marker=dict(size=8, symbol="diamond", color="#B91C1C", line=dict(width=1, color=pal["paper_bg"])),
            )
        )
        for fn in fit_nodes:
            fig.add_annotation(
                x=length_from_si(fn.distance_m, l_u),
                y=length_from_si(fn.elevation_m, l_u),
                text=fn.section_name,
                showarrow=True, arrowhead=0, arrowcolor=pal["axis_line"], ax=0, ay=-22,
                font=dict(size=10, color=pal["text"]), bgcolor=pal["surface"], bordercolor=pal["border"], borderwidth=1,
            )

    # Inlet & Outlet stream tags
    n_in, n_out = nodes[0], nodes[-1]
    fig.add_annotation(
        x=length_from_si(n_in.distance_m, l_u),
        y=length_from_si(n_in.elevation_m, l_u),
        text=f"Feed: {pressure_from_si(n_in.pressure_pa, p_u):.1f} {p_u}, {temperature_from_si(n_in.temperature_k, t_u):.1f} {t_u}",
        showarrow=True, arrowhead=2, ax=42, ay=-24,
        font=dict(size=10, color=pal["text"]), bgcolor=pal["surface"], bordercolor=pal["accent"], borderwidth=1,
    )
    fig.add_annotation(
        x=length_from_si(n_out.distance_m, l_u),
        y=length_from_si(n_out.elevation_m, l_u),
        text=f"Out: {pressure_from_si(n_out.pressure_pa, p_u):.1f} {p_u}, {temperature_from_si(n_out.temperature_k, t_u):.1f} {t_u}",
        showarrow=True, arrowhead=2, ax=-48, ay=-22,
        font=dict(size=10, color=pal["text"]), bgcolor=pal["surface"], bordercolor=pal["ok"], borderwidth=1,
    )

    _apply_template(fig, pal, height=300, show_legend=bool(fit_nodes), bottom_margin=72 if fit_nodes else 48, legend_y=-0.26)
    ys_all = [length_from_si(n.elevation_m, l_u) for n in nodes]
    y_min, y_max = min(ys_all), max(ys_all)
    span = max(1.0, y_max - y_min)
    fig.update_yaxes(range=[y_min - 0.14 * span, y_max + 0.30 * span], title_text=f"Elevation, {l_u}")
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    return fig


def build_pipeline_profile_figure(
    result: SimulationResult,
    units: UnitPreferences,
    pal: dict[str, str],
    absolute_holdup_axis: bool = False,
) -> go.Figure:
    """5-track stacked profile: Elevation, Pressure, Temperature, Liquid Holdup, Mixture Velocity."""
    l_u = units.length
    p_u = units.pressure
    t_u = units.temperature
    nodes = result.nodes

    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.042,
        row_heights=[0.17, 0.21, 0.20, 0.21, 0.21],
    )
    if not nodes:
        return _apply_template(fig, pal, height=680, show_legend=False)

    xs = [length_from_si(n.distance_m, l_u) for n in nodes]
    zs = [length_from_si(n.elevation_m, l_u) for n in nodes]
    ps = [pressure_from_si(n.pressure_pa, p_u) for n in nodes]
    ts = [temperature_from_si(n.temperature_k, t_u) for n in nodes]
    hls = [n.liquid_holdup for n in nodes]
    vs = [n.v_mix_m_s for n in nodes]

    b_idx = _section_boundary_indices(result)
    b_x = [xs[i] for i in b_idx]

    # Row 1: Elevation
    fig.add_trace(go.Scatter(x=xs, y=zs, mode="lines", name=f"Elevation, {l_u}", line=dict(width=1.5, color="#4B5563")), row=1, col=1)
    # Row 2: Pressure
    fig.add_trace(go.Scatter(x=xs, y=ps, mode="lines", name=f"Pressure, {p_u}", line=dict(width=1.6, color="#005A9E")), row=2, col=1)
    fig.add_trace(go.Scatter(x=b_x, y=[ps[i] for i in b_idx], mode="markers", showlegend=False, marker=dict(size=5, color="#005A9E"), hoverinfo="skip"), row=2, col=1)
    # Row 3: Temperature
    fig.add_trace(go.Scatter(x=xs, y=ts, mode="lines", name=f"Temperature, {t_u}", line=dict(width=1.6, dash="dash", color="#C86400")), row=3, col=1)
    # Row 4: Holdup (meaningful fill)
    fig.add_trace(go.Scatter(x=xs, y=hls, mode="lines", name="Liquid Holdup, -", line=dict(width=1.6, color="#007A5A"), fill="tozeroy", fillcolor="rgba(0, 122, 90, 0.16)"), row=4, col=1)
    pipe_only = [(i, n) for i, n in enumerate(nodes) if n.flow_regime != "FITTING"] or list(enumerate(nodes))
    max_i, _ = max(pipe_only, key=lambda pair: pair[1].liquid_holdup)
    fig.add_trace(go.Scatter(x=[xs[max_i]], y=[hls[max_i]], mode="markers", showlegend=False, marker=dict(size=6, color="#B91C1C"), hoverinfo="skip"), row=4, col=1)
    fig.add_annotation(
        x=xs[max_i], y=hls[max_i], text=f"max {hls[max_i]:.3f}", showarrow=True, arrowhead=1, ax=0, ay=-20,
        font=dict(size=10, color=pal["text"]), bgcolor=pal["surface"], bordercolor=pal["border"], borderwidth=1, row=4, col=1,
    )
    # Row 5: Mixture velocity
    fig.add_trace(go.Scatter(x=xs, y=vs, mode="lines", name="Velocity v_mix, m/s", line=dict(width=1.6, dash="dot", color="#7B3294")), row=5, col=1)

    cum_prev = 0.0
    total_len_disp = max(xs[-1] - xs[0], 1e-6) if xs else 1.0
    for sec in result.sections:
        sec_len_disp = length_from_si(sec.length_m, l_u)
        if sec.length_m <= 0.0:
            fig.add_vline(x=cum_prev, line_dash="dot", line_color="#B91C1C", line_width=1.0, opacity=0.65)
            continue
        x_end = cum_prev + sec_len_disp
        fig.add_vline(x=x_end, line_dash="dash", line_color=pal["border_strong"], line_width=1.0, opacity=0.65)
        if sec_len_disp / total_len_disp >= 0.06:
            fig.add_annotation(
                x=0.5 * (cum_prev + x_end),
                y=1.02,
                xref="x",
                yref="paper",
                text=sec.name[:18],
                showarrow=False,
                font=dict(size=9.5, color=pal["muted"]),
                xanchor="center",
            )
        cum_prev = x_end

    _apply_template(fig, pal, height=700, show_legend=True, bottom_margin=72, legend_y=-0.09)
    fig.update_layout(margin=dict(t=26))
    fig.update_yaxes(title_text=f"Elev, {l_u}", row=1, col=1)
    fig.update_yaxes(title_text=f"P, {p_u}", row=2, col=1)
    fig.update_yaxes(title_text=f"T, {t_u}", row=3, col=1)
    if absolute_holdup_axis:
        fig.update_yaxes(title_text="Holdup, -", range=[0.0, 1.05], row=4, col=1)
    else:
        hl_max = max(hls) if hls else 0.1
        fig.update_yaxes(title_text="Holdup, -", range=[0.0, max(0.05, hl_max * 1.28)], row=4, col=1)
    fig.update_yaxes(title_text="v_mix, m/s", row=5, col=1)
    fig.update_xaxes(title_text=f"Distance, {l_u}", row=5, col=1)
    return fig


def build_flow_regime_strip_figure(
    result: SimulationResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    l_u = units.length
    fig = go.Figure()
    nodes = result.nodes
    if len(nodes) < 2:
        return _apply_template(fig, pal, height=180, show_legend=False)

    runs: list[tuple[float, float, str]] = []
    for i in range(len(nodes) - 1):
        x0 = length_from_si(nodes[i].distance_m, l_u)
        x1 = length_from_si(nodes[i + 1].distance_m, l_u)
        if x1 <= x0:
            continue
        reg = humanize_regime(nodes[i].flow_regime)
        if runs and runs[-1][2] == reg and abs(runs[-1][1] - x0) < 1e-6:
            runs[-1] = (runs[-1][0], x1, reg)
        else:
            runs.append((x0, x1, reg))

    seen: set[str] = set()
    for x0, x1, reg in runs:
        color = REGIME_COLORS.get(reg, "#4B5563")
        show = reg not in seen
        seen.add(reg)
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, x1, x0, x0], y=[0.0, 0.0, 1.0, 1.0, 0.0],
                mode="lines", fill="toself", fillcolor=color, line=dict(width=0, color=color),
                name=reg, showlegend=show, hoveron="fills",
                hovertemplate=f"{reg}<br>{x0:.1f}-{x1:.1f} {l_u}<extra></extra>",
            )
        )

    _apply_template(fig, pal, height=190, show_legend=True, bottom_margin=72, legend_y=-0.52)
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    fig.update_yaxes(visible=False, range=[0.0, 1.05])
    return fig


def build_pressure_waterfall_figure(
    result: SimulationResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    p_u = units.pressure
    p_in = pressure_from_si(result.inlet_pressure_pa, p_u)
    p_out = pressure_from_si(result.outlet_pressure_pa, p_u)

    xs = ["Inlet"] + [f"{s.index + 1}. {s.name[:14]}" for s in result.sections] + ["Outlet"]
    measures = ["absolute"] + ["relative"] * len(result.sections) + ["total"]
    ys = [p_in] + [-pressure_from_si(s.dp_total_pa, p_u) for s in result.sections] + [p_out]
    texts = [f"{p_in:.2f}"] + [f"{-pressure_from_si(s.dp_total_pa, p_u):+.2f}" for s in result.sections] + [f"{p_out:.2f}"]

    fig = go.Figure(
        go.Waterfall(
            x=xs, y=ys, measure=measures, text=texts, textposition="outside",
            textfont=dict(size=10),
            connector=dict(line=dict(color=pal["axis_line"], width=1.0, dash="dot")),
            increasing=dict(marker=dict(color="#007A5A")),
            decreasing=dict(marker=dict(color="#B91C1C")),
            totals=dict(marker=dict(color="#005A9E")),
        )
    )
    _apply_template(fig, pal, height=340, show_legend=False, bottom_margin=56)
    fig.update_xaxes(title_text="Pipeline Stage")
    fig.update_yaxes(title_text=f"Pressure, {p_u}")
    return fig


def build_dp_decomposition_bar_figure(
    result: SimulationResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    p_u = units.pressure
    labels = [f"{s.index + 1}. {s.name[:16]}" for s in result.sections]
    tot_dp = abs(result.total_dp_pa) if abs(result.total_dp_pa) > 1e-6 else 1.0

    def _pct_text(vals_pa: list[float]) -> list[str]:
        return [f"{(v / tot_dp * 100.0):.0f}%" if abs(v / tot_dp * 100.0) >= 6.0 else "" for v in vals_pa]

    terms = [
        ("Friction (residual) +", [s.dp_friction_pa for s in result.sections], "#005A9E"),
        ("Gravity +", [s.dp_gravity_pa for s in result.sections], "#007A5A"),
        ("Acceleration +", [s.dp_accel_pa for s in result.sections], "#7B3294"),
        ("Fitting +", [s.dp_fitting_pa for s in result.sections], "#C86400"),
    ]
    fig = go.Figure()
    for name, vals_pa, color in terms:
        fig.add_trace(
            go.Bar(
                name=name, y=labels, x=[pressure_from_si(v, p_u) for v in vals_pa],
                orientation="h", text=_pct_text(vals_pa), textposition="inside", marker_color=color,
            )
        )
    fig.update_layout(barmode="relative")
    _apply_template(fig, pal, height=340, show_legend=True, bottom_margin=80, legend_y=-0.26)
    fig.update_xaxes(title_text=f"Pressure Drop, {p_u}")
    fig.update_yaxes(title_text="Section", autorange="reversed")
    return fig


def build_phase_fractions_figure(result: SimulationResult, units: UnitPreferences, pal: dict[str, str]) -> go.Figure:
    l_u = units.length
    xs = [length_from_si(n.distance_m, l_u) for n in result.nodes]
    fig = go.Figure()
    for key, label, field in [("gas", "Gas", "phase_frac_gas"), ("oil", "Oil / Condensate", "phase_frac_oil"), ("aqueous", "Aqueous", "phase_frac_aq")]:
        st_p = PHASE_STYLES[key]
        fig.add_trace(go.Scatter(x=xs, y=[getattr(n, field) for n in result.nodes], name=label, line=dict(width=1.6, dash=st_p["dash"], color=st_p["color"])))
    _apply_template(fig, pal, height=320, show_legend=True, bottom_margin=72, legend_y=-0.24)
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    fig.update_yaxes(title_text="Mole Fraction, -", range=[-0.02, 1.05])
    return fig


def build_phase_density_figure(result: SimulationResult, units: UnitPreferences, pal: dict[str, str]) -> go.Figure:
    l_u = units.length
    xs = [length_from_si(n.distance_m, l_u) for n in result.nodes]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[n.rho_mix_kg_m3 for n in result.nodes], name="Mixture", line=dict(width=2.0, color=pal["text"])))
    for key, label, field in [("gas", "Gas", "rho_gas_kg_m3"), ("oil", "Oil", "rho_oil_kg_m3"), ("aqueous", "Aqueous", "rho_aq_kg_m3")]:
        vals = [getattr(n, field) for n in result.nodes]
        if any(v is not None for v in vals):
            st_p = PHASE_STYLES[key]
            fig.add_trace(go.Scatter(x=xs, y=vals, name=label, line=dict(width=1.5, dash=st_p["dash"], color=st_p["color"])))
    _apply_template(fig, pal, height=320, show_legend=True, bottom_margin=72, legend_y=-0.24)
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    fig.update_yaxes(title_text="Density, kg/m3")
    return fig


def build_phase_viscosity_figure(result: SimulationResult, units: UnitPreferences, pal: dict[str, str]) -> go.Figure:
    l_u = units.length
    xs = [length_from_si(n.distance_m, l_u) for n in result.nodes]
    fig = go.Figure()
    all_vals: list[float] = []

    def _add(vals: list[float | None], name: str, key: str, width: float = 1.6) -> None:
        valid = [v for v in vals if v is not None and v > 0]
        if valid:
            all_vals.extend(valid)
            st_p = PHASE_STYLES[key]
            col = pal["text"] if key == "mixture" else st_p["color"]
            fig.add_trace(go.Scatter(x=xs, y=vals, name=name, line=dict(width=width, dash=st_p["dash"], color=col)))

    _add([n.mu_mix_pa_s for n in result.nodes], "Mixture", "mixture", width=2.0)
    _add([n.mu_gas_pa_s for n in result.nodes], "Gas", "gas")
    _add([n.mu_oil_pa_s for n in result.nodes], "Oil", "oil")
    _add([n.mu_aq_pa_s for n in result.nodes], "Aqueous", "aqueous")

    use_log = bool(all_vals and (max(all_vals) / min(all_vals) > 10.0))
    _apply_template(fig, pal, height=320, show_legend=True, bottom_margin=72, legend_y=-0.24)
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    fig.update_yaxes(
        title_text="Viscosity, Pa.s" + (" (log)" if use_log else ""),
        type="log" if use_log else "linear",
        minor=dict(showgrid=use_log, gridcolor=pal["grid"]),
    )
    return fig


def build_composition_profile_figure(
    result: SimulationResult,
    component_name: str,
    units: UnitPreferences,
    pal: dict[str, str],
) -> go.Figure:
    l_u = units.length
    xs = [length_from_si(n.distance_m, l_u) for n in result.nodes]
    b_idx = _section_boundary_indices(result)
    b_x = [xs[i] for i in b_idx]

    phase_keys: list[str] = []
    for n in result.nodes:
        for pk in n.phase_comp_x:
            if pk not in phase_keys:
                phase_keys.append(pk)

    fig = go.Figure()
    for pk in phase_keys:
        ys = [n.phase_comp_x.get(pk, {}).get(component_name, None) for n in result.nodes]
        st_p = PHASE_STYLES.get(pk, PHASE_STYLES["gas"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"{pk.title()} phase", line=dict(width=1.6, dash=st_p["dash"], color=st_p["color"]), connectgaps=False))
        fig.add_trace(go.Scatter(x=b_x, y=[ys[i] for i in b_idx], mode="markers", showlegend=False, marker=dict(size=5, symbol=st_p["symbol"], color=st_p["color"]), hoverinfo="skip"))

    _apply_template(fig, pal, height=340, show_legend=True, bottom_margin=72, legend_y=-0.22)
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    fig.update_yaxes(title_text=f"Mole Fraction ({component_name}), -", range=[-0.02, 1.05])
    return fig


def build_flow_pattern_map_figure(result: SimulationResult, pal: dict[str, str]) -> go.Figure:
    """Beggs-Brill (1973) flow-pattern map with lightly shaded regions, L1-L4 boundaries, and leader-line labels."""
    fig = go.Figure()
    boundaries = compute_flow_map_boundaries()
    b_styles = {
        "L1": ("dash", "#005A9E", "L1 (316*lambda^0.302)"),
        "L2": ("solid", "#7B3294", "L2 (9.25e-4*lambda^-2.47)"),
        "L3": ("dashdot", "#C86400", "L3 (0.10*lambda^-1.45)"),
        "L4": ("dot", "#007A5A", "L4 (0.50*lambda^-6.74)"),
    }
    for key, (xs, ys) in boundaries.items():
        dash, col, label = b_styles[key]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=label, line=dict(width=1.5, dash=dash, color=col), hoverinfo="skip"))

    # Lightly shaded background zone indicator under L1/L2
    l2_xs, l2_ys = boundaries["L2"]
    fig.add_trace(
        go.Scatter(
            x=l2_xs, y=l2_ys, mode="lines", line=dict(width=0),
            fill="tozeroy", fillcolor="rgba(31, 120, 180, 0.05)",
            showlegend=False, hoverinfo="skip",
        )
    )

    map_analysis = extract_section_flow_map_points(result)
    all_fr = [pt.plot_froude for pt in map_analysis.points]

    clusters: list[list[object]] = []
    for pt in map_analysis.points:
        placed = False
        for grp in clusters:
            ref = grp[0]
            if (
                abs(math.log10(max(pt.plot_lambda_l, 1e-6) / max(ref.plot_lambda_l, 1e-6))) < 0.08
                and abs(math.log10(max(pt.plot_froude, 1e-6) / max(ref.plot_froude, 1e-6))) < 0.10
            ):
                grp.append(pt)
                placed = True
                break
        if not placed:
            clusters.append([pt])

    plotted_regimes: set[str] = set()
    leader_offsets = [(26, -24), (-30, -24), (28, 22), (-30, 22)]
    for c_idx, grp in enumerate(clusters):
        pt = grp[0]
        disp_reg = humanize_regime(pt.neqsim_regime)
        col = REGIME_COLORS.get(disp_reg, "#4B5563")
        show_leg = disp_reg not in plotted_regimes
        plotted_regimes.add(disp_reg)
        lbl = ", ".join(f"S{g.section_index + 1}" for g in grp)
        fig.add_trace(
            go.Scatter(
                x=[pt.plot_lambda_l], y=[pt.plot_froude], mode="markers",
                name=disp_reg, legendgroup=disp_reg, showlegend=show_leg,
                marker=dict(size=9, color=col, line=dict(width=1, color=pal["paper_bg"]), symbol="circle" if not pt.is_single_phase else "diamond-open"),
            )
        )
        ax_off, ay_off = leader_offsets[c_idx % len(leader_offsets)]
        fig.add_annotation(
            x=math.log10(max(pt.plot_lambda_l, 1e-6)),
            y=math.log10(max(pt.plot_froude, 1e-6)),
            xref="x", yref="y",
            text=f"{lbl} ({disp_reg})",
            showarrow=True, arrowhead=1, arrowwidth=1, arrowcolor=pal["axis_line"],
            ax=ax_off, ay=ay_off,
            font=dict(size=10, color=pal["text"]), bgcolor=pal["surface"], bordercolor=pal["border"], borderwidth=1,
        )

    for lx, ly, ltxt in [
        (math.log10(0.03), math.log10(0.04), "Segregated"),
        (math.log10(0.18), math.log10(0.25), "Transition"),
        (math.log10(0.12), math.log10(15.0), "Intermittent"),
        (math.log10(0.008), math.log10(500.0), "Distributed"),
    ]:
        fig.add_annotation(x=lx, y=ly, xref="x", yref="y", text=ltxt, showarrow=False, font=dict(size=10.5, color=pal["muted"]))

    y_min = min([-2.5] + [math.log10(max(fr, 1e-4)) - 0.5 for fr in all_fr])
    y_max = max([3.5] + [math.log10(max(fr, 1e-4)) + 0.5 for fr in all_fr])
    _apply_template(fig, pal, height=400, show_legend=True, bottom_margin=96, legend_y=-0.24)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="No-slip Liquid Volume Fraction lambda_L, -", type="log", dtick=1, range=[-4.0, 0.05], minor=dict(showgrid=True, gridcolor=pal["grid"]))
    fig.update_yaxes(title_text="Mixture Froude Number N_FR, -", type="log", dtick=1, range=[y_min, y_max], minor=dict(showgrid=True, gridcolor=pal["grid"]))
    return fig


def build_tornado_figure(tornado: TornadoResult, units: UnitPreferences, pal: dict[str, str]) -> go.Figure:
    """Sorted horizontal diverging tornado chart with low/high delta value labels."""
    p_u = units.pressure
    bars = sorted([b for b in tornado.bars if b.available], key=lambda b: b.swing_pa, reverse=True)
    bars_rev = list(reversed(bars))
    pct = int(round(tornado.delta_frac * 100))

    y_names = [b.parameter for b in bars_rev]
    low_deltas = [pressure_from_si(b.low_delta_pa, p_u) for b in bars_rev]
    high_deltas = [pressure_from_si(b.high_delta_pa, p_u) for b in bars_rev]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=y_names, x=low_deltas, orientation="h", name=f"-{pct}% input",
            text=[f"{v:+.2f}" for v in low_deltas], textposition="outside",
            marker_color="#1F78B4",
        )
    )
    fig.add_trace(
        go.Bar(
            y=y_names, x=high_deltas, orientation="h", name=f"+{pct}% input",
            text=[f"{v:+.2f}" for v in high_deltas], textposition="outside",
            marker_color="#B91C1C",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_color=pal["axis_line"])
    all_x = low_deltas + high_deltas + [0.0]
    lo_x = min(all_x)
    hi_x = max(all_x)
    span = max(0.5, hi_x - lo_x)
    _apply_template(fig, pal, height=max(310, 68 + 42 * len(bars_rev)), show_legend=True, bottom_margin=72, legend_y=-0.22)
    fig.update_layout(barmode="overlay", hovermode="y unified", margin=dict(r=48))
    fig.update_xaxes(title_text=f"Change in Total dP, {p_u}", range=[lo_x - 0.18 * span, hi_x + 0.18 * span])
    fig.update_yaxes(title_text="")
    return fig


def build_sweep_figure(
    sweep: SweepResult, x_label: str, x_vals_disp: list[float], units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    p_u = units.pressure
    valid_idx = [i for i, pt in enumerate(sweep.points) if pt.success and pt.dp_pa is not None]
    xs = [x_vals_disp[i] for i in valid_idx]
    dps = [pressure_from_si(sweep.points[i].dp_pa or 0.0, p_u) for i in valid_idx]
    ers = [sweep.points[i].max_erosional_ratio for i in valid_idx]
    hls = [sweep.points[i].max_holdup or 0.0 for i in valid_idx]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.54, 0.46])
    fig.add_trace(go.Scatter(x=xs, y=dps, mode="lines+markers", name=f"Total dP, {p_u}", line=dict(width=1.8, color="#005A9E"), marker=dict(size=6)), row=1, col=1)
    if any(er is not None for er in ers):
        fig.add_trace(go.Scatter(x=xs, y=ers, mode="lines+markers", name="Max v/v_e", line=dict(width=1.6, dash="dash", color="#B91C1C"), marker=dict(size=5, symbol="square")), row=2, col=1)
        fig.add_hline(y=1.0, line_dash="dash", line_color="#B91C1C", row=2, col=1)
    fig.add_trace(go.Scatter(x=xs, y=hls, mode="lines+markers", name="Max Holdup", line=dict(width=1.6, dash="dot", color="#007A5A"), marker=dict(size=5, symbol="triangle-up")), row=2, col=1)

    _apply_template(fig, pal, height=400, show_legend=True, bottom_margin=74, legend_y=-0.20)
    fig.update_xaxes(title_text=x_label, row=2, col=1)
    fig.update_yaxes(title_text=f"Total dP, {p_u}", row=1, col=1)
    fig.update_yaxes(title_text="v/v_e & Holdup, -", row=2, col=1)
    return fig


def build_uncertainty_pressure_band_figure(unc: UncertaintyResult, units: UnitPreferences, pal: dict[str, str]) -> go.Figure:
    l_u = units.length
    p_u = units.pressure
    xs = [length_from_si(d, l_u) for d in unc.distances_m]
    p10 = [pressure_from_si(p, p_u) for p in unc.p10_pressure_pa]
    p50 = [pressure_from_si(p, p_u) for p in unc.p50_pressure_pa]
    p90 = [pressure_from_si(p, p_u) for p in unc.p90_pressure_pa]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=p90, mode="lines", name="P90", line=dict(width=1.2, dash="dash", color="#1F78B4")))
    fig.add_trace(go.Scatter(x=xs, y=p10, mode="lines", name="P10-P90 Band", fill="tonexty", fillcolor="rgba(31, 120, 180, 0.16)", line=dict(width=1.2, dash="dash", color="#1F78B4")))
    fig.add_trace(go.Scatter(x=xs, y=p50, mode="lines", name="P50 (Median)", line=dict(width=1.8, color="#005A9E")))
    _apply_template(fig, pal, height=340, show_legend=True, bottom_margin=74, legend_y=-0.24)
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    fig.update_yaxes(title_text=f"Pressure, {p_u}")
    return fig


def build_uncertainty_dp_histogram_figure(unc: UncertaintyResult, units: UnitPreferences, pal: dict[str, str]) -> go.Figure:
    p_u = units.pressure
    vals = [pressure_from_si(dp, p_u) for dp in unc.dp_samples_pa]
    p10 = pressure_from_si(unc.dp_p10_pa, p_u)
    p50 = pressure_from_si(unc.dp_p50_pa, p_u)
    p90 = pressure_from_si(unc.dp_p90_pa, p_u)

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=vals, nbinsx=min(20, max(6, len(vals) // 2)), name="Samples", marker_color="#005A9E", opacity=0.78))
    for val, lbl, col, dsh in [
        (p10, f"P10: {p10:.2f} {p_u}", "#007A5A", "dot"),
        (p50, f"P50: {p50:.2f} {p_u}", "#C86400", "solid"),
        (p90, f"P90: {p90:.2f} {p_u}", "#B91C1C", "dash"),
    ]:
        fig.add_vline(x=val, line_width=1.6, line_dash=dsh, line_color=col)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=lbl, line=dict(width=1.8, dash=dsh, color=col)))
    _apply_template(fig, pal, height=340, show_legend=True, bottom_margin=74, legend_y=-0.24)
    fig.update_xaxes(title_text=f"Total dP, {p_u}")
    fig.update_yaxes(title_text="Sample Count, -")
    return fig


def build_scenario_overlay_figure(scenarios: list[SavedScenario], units: UnitPreferences, pal: dict[str, str]) -> go.Figure:
    l_u = units.length
    p_u = units.pressure
    t_u = units.temperature

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.36, 0.32, 0.32])
    for idx, sc in enumerate(scenarios):
        col, dash, _ = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
        xs = [length_from_si(n.distance_m, l_u) for n in sc.result.nodes]
        ps = [pressure_from_si(n.pressure_pa, p_u) for n in sc.result.nodes]
        ts = [temperature_from_si(n.temperature_k, t_u) for n in sc.result.nodes]
        hls = [n.liquid_holdup for n in sc.result.nodes]
        fig.add_trace(go.Scatter(x=xs, y=ps, mode="lines", name=sc.name, legendgroup=sc.name, line=dict(width=1.6, dash=dash, color=col)), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=ts, mode="lines", name=sc.name, legendgroup=sc.name, showlegend=False, line=dict(width=1.6, dash=dash, color=col)), row=2, col=1)
        fig.add_trace(go.Scatter(x=xs, y=hls, mode="lines", name=sc.name, legendgroup=sc.name, showlegend=False, line=dict(width=1.6, dash=dash, color=col)), row=3, col=1)

    _apply_template(fig, pal, height=520, show_legend=True, bottom_margin=72, legend_y=-0.14)
    fig.update_yaxes(title_text=f"P, {p_u}", row=1, col=1)
    fig.update_yaxes(title_text=f"T, {t_u}", row=2, col=1)
    fig.update_yaxes(title_text="Holdup, -", row=3, col=1)
    fig.update_xaxes(title_text=f"Distance, {l_u}", row=3, col=1)
    return fig


def build_measured_overlay_figure(
    comp: MeasuredComparisonResult, result: SimulationResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    l_u = units.length
    p_u = units.pressure
    t_u = units.temperature

    has_hl = any(pt.meas_holdup is not None for pt in comp.points)
    n_rows = 3 if has_hl else 2
    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    xs_sim = [length_from_si(n.distance_m, l_u) for n in result.nodes]
    ps_sim = [pressure_from_si(n.pressure_pa, p_u) for n in result.nodes]
    ts_sim = [temperature_from_si(n.temperature_k, t_u) for n in result.nodes]
    hls_sim = [n.liquid_holdup for n in result.nodes]

    fig.add_trace(go.Scatter(x=xs_sim, y=ps_sim, mode="lines", name="Simulated", line=dict(width=1.6, color="#005A9E")), row=1, col=1)
    fig.add_trace(go.Scatter(x=xs_sim, y=ts_sim, mode="lines", name="Simulated", showlegend=False, line=dict(width=1.6, color="#005A9E")), row=2, col=1)
    if has_hl:
        fig.add_trace(go.Scatter(x=xs_sim, y=hls_sim, mode="lines", name="Simulated", showlegend=False, line=dict(width=1.6, color="#005A9E")), row=3, col=1)

    p_pts = [pt for pt in comp.points if pt.meas_pressure_pa is not None]
    if p_pts:
        fig.add_trace(go.Scatter(x=[length_from_si(pt.distance_m, l_u) for pt in p_pts], y=[pressure_from_si(pt.meas_pressure_pa or 0.0, p_u) for pt in p_pts], mode="markers", name="Measured", marker=dict(size=7, symbol="diamond", color="#B91C1C")), row=1, col=1)
    t_pts = [pt for pt in comp.points if pt.meas_temperature_k is not None]
    if t_pts:
        fig.add_trace(go.Scatter(x=[length_from_si(pt.distance_m, l_u) for pt in t_pts], y=[temperature_from_si(pt.meas_temperature_k or 0.0, t_u) for pt in t_pts], mode="markers", name="Measured", showlegend=not p_pts, marker=dict(size=7, symbol="diamond", color="#B91C1C")), row=2, col=1)
    if has_hl:
        hl_pts = [pt for pt in comp.points if pt.meas_holdup is not None]
        fig.add_trace(go.Scatter(x=[length_from_si(pt.distance_m, l_u) for pt in hl_pts], y=[pt.meas_holdup for pt in hl_pts], mode="markers", name="Measured", showlegend=(not p_pts and not t_pts), marker=dict(size=7, symbol="diamond", color="#B91C1C")), row=3, col=1)

    _apply_template(fig, pal, height=460 if has_hl else 380, show_legend=True, bottom_margin=72, legend_y=-0.16 if has_hl else -0.20)
    fig.update_yaxes(title_text=f"P, {p_u}", row=1, col=1)
    fig.update_yaxes(title_text=f"T, {t_u}", row=2, col=1)
    if has_hl:
        fig.update_yaxes(title_text="Holdup, -", row=3, col=1)
    fig.update_xaxes(title_text=f"Distance, {l_u}", row=n_rows, col=1)
    return fig


def build_measured_parity_figure(
    comp: MeasuredComparisonResult, units: UnitPreferences, pal: dict[str, str], quantity: str = "pressure"
) -> go.Figure:
    """Parity plot with equal axes, 1:1 line, +/-10/20/30% bands, and metrics summary box."""
    p_u = units.pressure
    t_u = units.temperature
    metrics_obj = None
    unit_conv = 1.0

    if quantity == "temperature":
        pts = [(temperature_from_si(pt.meas_temperature_k, t_u), temperature_from_si(pt.sim_temperature_k, t_u)) for pt in comp.points if pt.meas_temperature_k is not None]
        unit_lbl = t_u
        metrics_obj = comp.metrics.get("temperature")
        unit_conv = temp_delta_from_si(1.0, t_u)
    elif quantity == "holdup":
        pts = [(pt.meas_holdup, pt.sim_holdup) for pt in comp.points if pt.meas_holdup is not None]
        unit_lbl = "-"
        metrics_obj = comp.metrics.get("holdup")
    else:
        pts = [(pressure_from_si(pt.meas_pressure_pa, p_u), pressure_from_si(pt.sim_pressure_pa, p_u)) for pt in comp.points if pt.meas_pressure_pa is not None]
        unit_lbl = p_u
        metrics_obj = comp.metrics.get("pressure")
        unit_conv = pressure_from_si(1.0, p_u)

    fig = go.Figure()
    if pts:
        mx = [a for a, _ in pts if a is not None]
        my = [b for _, b in pts]
        lo = min(min(mx), min(my))
        hi = max(max(mx), max(my))
        span = max(hi - lo, abs(lo) * 0.1, 1e-6)
        a_min, a_max = lo - 0.10 * span, hi + 0.10 * span

        fig.add_trace(go.Scatter(x=[a_min, a_max], y=[a_min, a_max], mode="lines", name="1:1 Exact", line=dict(width=1.6, dash="solid", color=pal["axis_line"])))
        fig.add_trace(go.Scatter(x=[a_min, a_max], y=[a_min * 1.1, a_max * 1.1], mode="lines", name="+10%", showlegend=False, line=dict(width=1.1, dash="dot", color="#005A9E")))
        fig.add_trace(go.Scatter(x=[a_min, a_max], y=[a_min * 0.9, a_max * 0.9], mode="lines", name="+/-10%", line=dict(width=1.1, dash="dot", color="#005A9E")))
        for pct, dsh, col in [(0.20, "dash", "#C86400"), (0.30, "dashdot", "#B91C1C")]:
            fig.add_shape(type="line", x0=a_min, y0=a_min * (1 + pct), x1=a_max, y1=a_max * (1 + pct), line=dict(width=1.0, dash=dsh, color=col))
            fig.add_shape(type="line", x0=a_min, y0=a_min * (1 - pct), x1=a_max, y1=a_max * (1 - pct), line=dict(width=1.0, dash=dsh, color=col))
        fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", name="Stations", marker=dict(size=7, color="#005A9E", symbol="circle")))
        fig.update_xaxes(range=[a_min, a_max])
        fig.update_yaxes(range=[a_min, a_max], scaleanchor="x", scaleratio=1)

    if metrics_obj is not None:
        mape_txt = f"{metrics_obj.mape_pct:.2f}%" if metrics_obj.mape_pct is not None else "N/A"
        fig.add_annotation(
            x=0.03, y=0.96, xref="paper", yref="paper", xanchor="left", yanchor="top", align="left",
            text=f"N = {metrics_obj.count}<br>Bias: {metrics_obj.bias * unit_conv:+.3f} {unit_lbl}<br>RMSE: {metrics_obj.rmse * unit_conv:.3f} {unit_lbl}<br>MAPE: {mape_txt}",
            showarrow=False, font=dict(size=10, color=pal["text"]),
            bgcolor=pal["surface"], bordercolor=pal["border"], borderwidth=1,
        )

    _apply_template(fig, pal, height=380, show_legend=True, bottom_margin=78, legend_y=-0.22)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text=f"Measured, {unit_lbl}")
    fig.update_yaxes(title_text=f"Simulated, {unit_lbl}")
    return fig


def build_mechanical_design_figure(
    mech: MechanicalDesignResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    """Two-panel ASME wall-thickness buildup and % SMYS hoop-stress utilization chart."""
    del units
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.18,
        subplot_titles=("Wall Thickness, mm", "Hoop Stress, % SMYS"),
    )
    t_press = mech.pressure_wall_m * 1000.0
    t_corr = max(0.0, mech.min_required_wall_m - mech.pressure_wall_m) * 1000.0
    t_mill = max(0.0, mech.nominal_required_wall_m - mech.min_required_wall_m) * 1000.0
    t_inst = mech.current_wall_m * 1000.0

    fig.add_trace(
        go.Bar(name="Pressure wall", x=["Required WT"], y=[t_press], marker_color="#005A9E", text=[f"{t_press:.2f}"], textposition="inside"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(name="Corrosion allow.", x=["Required WT"], y=[t_corr], marker_color="#C86400", text=[f"{t_corr:.2f}" if t_corr > 0 else ""], textposition="inside"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(name="Mill tol.", x=["Required WT"], y=[t_mill], marker_color="#7B3294", text=[f"{t_mill:.2f}" if t_mill > 0 else ""], textposition="inside"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(name="Installed WT", x=["Installed WT"], y=[t_inst], marker_color="#007A5A", text=[f"{t_inst:.2f}"], textposition="outside"),
        row=1, col=1,
    )
    fig.update_layout(barmode="stack")

    ht_cap = float(getattr(mech, "hydrotest_max_pct_smys", 90.0))
    design_cap = 100.0 * mech.design_factor_f
    fig.add_trace(
        go.Bar(
            name="% SMYS",
            x=["Design", "Hydrotest"],
            y=[mech.pct_smys_design, mech.pct_smys_hydrotest],
            marker_color=[
                "#005A9E" if mech.pct_smys_design <= design_cap + 1e-6 else "#B91C1C",
                "#007A5A" if mech.pct_smys_hydrotest <= ht_cap + 1e-6 else "#B91C1C",
            ],
            text=[f"{mech.pct_smys_design:.1f}%", f"{mech.pct_smys_hydrotest:.1f}%"],
            textposition="outside",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig.add_hline(
        y=design_cap, line_dash="dash", line_color="#C86400",
        annotation_text=f"Design ({design_cap:.0f}%)", annotation_position="top left",
        annotation_font=dict(size=9.5, color="#C86400"),
        row=1, col=2,
    )
    fig.add_hline(
        y=ht_cap, line_dash="dot", line_color="#B91C1C",
        annotation_text=f"Hydrotest ({ht_cap:.0f}%)", annotation_position="top right",
        annotation_font=dict(size=9.5, color="#B91C1C"),
        row=1, col=2,
    )

    _apply_template(fig, pal, height=350, show_legend=True, bottom_margin=76, legend_y=-0.22)
    fig.update_layout(margin=dict(t=56, r=30))
    fig.update_yaxes(title_text="Thickness, mm", range=[0.0, max(t_inst, t_press + t_corr + t_mill, 1.0) * 1.24], row=1, col=1)
    fig.update_yaxes(title_text="% SMYS", range=[0.0, max(ht_cap, design_cap, mech.pct_smys_design, mech.pct_smys_hydrotest, 10.0) * 1.22], row=1, col=2)
    return fig


def build_thermal_resistance_figure(thermal: MultilayerThermalResult, pal: dict[str, str]) -> go.Figure:
    """Horizontal breakdown of cylindrical radial thermal resistance (K*m/W)."""
    items = list(reversed(thermal.resistances))
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=[r.layer for r in items],
            x=[r.r_per_m_km_w for r in items],
            orientation="h",
            marker_color="#005A9E",
            text=[f"{r.r_per_m_km_w:.4f} ({r.share_pct:.1f}%)" for r in items],
            textposition="outside",
            showlegend=False,
        )
    )
    max_r = max((r.r_per_m_km_w for r in items), default=0.0)
    _apply_template(fig, pal, height=max(260, 60 + 36 * len(items)), show_legend=False, bottom_margin=52)
    fig.update_layout(margin=dict(r=48))
    fig.update_xaxes(title_text="Thermal resistance per unit length, K*m/W", range=[0.0, max_r * 1.42] if max_r > 0 else None)
    fig.update_yaxes(title_text="")
    return fig


def build_sizing_candidates_figure(
    study: SizingStudyResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    """Coupled mechanical-hydraulic sizing curve: dP, velocity, and steel mass vs NPS."""
    p_u = units.pressure
    cands = [c for c in study.candidates if c.success and c.dp_pa is not None]
    labels = [c.nps for c in cands]
    dps = [pressure_from_si(c.dp_pa or 0.0, p_u) for c in cands]
    vmaxs = [c.v_mix_max_m_s or 0.0 for c in cands]
    masses_t = [c.steel_mass_kg / 1000.0 for c in cands]
    colors = ["#007A5A" if c.recommended else ("#005A9E" if c.passes_all else "#B91C1C") for c in cands]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
        row_heights=[0.52, 0.48],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    if cands:
        fig.add_trace(
            go.Bar(name=f"Total dP, {p_u}", x=labels, y=dps, marker_color=colors, text=[f"{v:.2f}" for v in dps], textposition="outside", showlegend=False),
            row=1, col=1,
        )
        for lbl_c, col_c in (("Recommended", "#007A5A"), ("Passes limits", "#005A9E"), ("Exceeds limit", "#B91C1C")):
            fig.add_trace(go.Bar(name=lbl_c, x=[None], y=[None], marker_color=col_c), row=1, col=1)
        dp_lim = pressure_from_si(study.constraints.max_dp_pa, p_u)
        fig.add_hline(y=dp_lim, line_dash="dash", line_color="#B91C1C", annotation_text=f"Max dP = {dp_lim:.2f} {p_u}", row=1, col=1)

        fig.add_trace(
            go.Scatter(name="Max v_mix, m/s", x=labels, y=vmaxs, mode="lines+markers", line=dict(width=1.8, color="#005A9E"), marker=dict(size=6)),
            row=2, col=1, secondary_y=False,
        )
        fig.add_hline(y=study.constraints.max_velocity_m_s, line_dash="dash", line_color="#C86400", row=2, col=1)
        fig.add_trace(
            go.Scatter(name="Steel mass, t", x=labels, y=masses_t, mode="lines+markers", line=dict(width=1.6, dash="dot", color="#7B3294"), marker=dict(size=6, symbol="diamond")),
            row=2, col=1, secondary_y=True,
        )

    _apply_template(fig, pal, height=430, show_legend=True, bottom_margin=78, legend_y=-0.18)
    fig.update_yaxes(title_text=f"Total dP, {p_u}", row=1, col=1)
    fig.update_yaxes(title_text="Max v_mix, m/s", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Steel mass, t", row=2, col=1, secondary_y=True, showgrid=False)
    fig.update_xaxes(title_text="Nominal Pipe Size", row=2, col=1)
    return fig


def build_sizing_heatmap_figure(
    heatmap: HeatmapResult, units: UnitPreferences, pal: dict[str, str], metric: str = "dp"
) -> go.Figure:
    """2D Diameter x Flow matrix heatmap with base operating design point overlay."""
    p_u = units.pressure
    if metric == "erosional":
        z_grid = heatmap.erosional_grid
        cbar_title = "Max v/v_e, -"
        z_fmt = "%{z:.2f}"
    else:
        z_grid = [
            [pressure_from_si(v, p_u) if v is not None else None for v in row]
            for row in heatmap.dp_pa_grid
        ]
        cbar_title = f"Total dP, {p_u}"
        z_fmt = "%{z:.2f}"

    fig = go.Figure()
    if heatmap.nps_labels and heatmap.flow_values:
        x_lbls = [f"{q:.2f}" for q in heatmap.flow_values]
        fig.add_trace(
            go.Heatmap(
                z=z_grid,
                x=x_lbls,
                y=heatmap.nps_labels,
                colorscale=HOLDUP_COLORSCALE,
                colorbar=dict(title=cbar_title),
                hovertemplate=f"Flow: %{{x}} {heatmap.flow_unit}<br>Size: %{{y}}<br>{cbar_title}: {z_fmt}<extra></extra>",
            )
        )
    _apply_template(fig, pal, height=380, show_legend=False, bottom_margin=56)
    fig.update_xaxes(title_text=f"Flow rate, {heatmap.flow_unit}")
    fig.update_yaxes(title_text="Nominal pipe size")
    return fig


def build_operating_cases_overlay_figure(
    envelope: OperatingCasesEnvelope, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    """Overlay pressure and temperature profiles across all solved operating cases."""
    l_u = units.length
    p_u = units.pressure
    t_u = units.temperature

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.52, 0.48])
    for idx, row in enumerate(envelope.rows):
        if not row.success or row.result is None or not row.result.nodes:
            continue
        col, dash, _sym = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
        x_vals = [length_from_si(n.distance_m, l_u) for n in row.result.nodes]
        p_vals = [pressure_from_si(n.pressure_pa, p_u) for n in row.result.nodes]
        t_vals = [temperature_from_si(n.temperature_k, t_u) for n in row.result.nodes]
        fig.add_trace(
            go.Scatter(x=x_vals, y=p_vals, mode="lines", name=row.name, legendgroup=row.name, line=dict(width=1.8, color=col, dash=dash)),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=x_vals, y=t_vals, mode="lines", name=row.name, legendgroup=row.name, showlegend=False, line=dict(width=1.8, color=col, dash=dash)),
            row=2, col=1,
        )

    _apply_template(fig, pal, height=430, show_legend=True, bottom_margin=76, legend_y=-0.18)
    fig.update_yaxes(title_text=f"Pressure, {p_u}", row=1, col=1)
    fig.update_yaxes(title_text=f"Temperature, {t_u}", row=2, col=1)
    fig.update_xaxes(title_text=f"Distance, {l_u}", row=2, col=1)
    return fig


def build_hydrate_subcooling_profile_figure(
    hyd: HydrateAnalysisResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    """Fluid T(s), Uninhibited T_hyd(s) & Water Dew Point T_wdp(s) along pipe distance."""
    l_u = units.length
    t_u = units.temperature
    xs = [length_from_si(r.distance_m, l_u) for r in hyd.node_risks]
    t_fl = [temperature_from_si(r.temperature_k, t_u) for r in hyd.node_risks]
    t_hy = [temperature_from_si(r.t_hyd_uninhibited_k, t_u) if r.t_hyd_uninhibited_k is not None else None for r in hyd.node_risks]
    t_wdp = [temperature_from_si(r.water_dew_point_k, t_u) if r.water_dew_point_k is not None else None for r in hyd.node_risks]

    fig = go.Figure()
    if xs:
        fig.add_trace(
            go.Scatter(x=xs, y=t_fl, mode="lines", name=f"Fluid T, {t_u}", line=dict(width=2.0, color="#005A9E"))
        )
        if any(v is not None for v in t_hy):
            fig.add_trace(
                go.Scatter(
                    x=xs, y=t_hy, mode="lines", name=f"Uninhibited T_hyd, {t_u}",
                    line=dict(width=1.8, dash="dash", color="#7B3294"),
                )
            )
        if any(v is not None for v in t_wdp):
            fig.add_trace(
                go.Scatter(
                    x=xs, y=t_wdp, mode="lines", name=f"Water Dew Point, {t_u}",
                    line=dict(width=1.8, dash="dot", color="#007A5A"),
                )
            )
    _apply_template(fig, pal, height=340, show_legend=True, bottom_margin=72, legend_y=-0.22)
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    fig.update_yaxes(title_text=f"Temperature, {t_u}")
    return fig


def build_cooldown_figure(
    cd: CooldownResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    """Transient shut-in lumped thermal-capacitance cooldown curve vs T_hyd."""
    t_u = units.temperature
    temps = [temperature_from_si(t, t_u) for t in cd.temperatures_k]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cd.times_hours, y=temps, mode="lines",
            name=f"{cd.section_name} Fluid T, {t_u}",
            line=dict(width=2.0, color="#005A9E"),
        )
    )
    if cd.t_hydrate_k is not None:
        th_d = temperature_from_si(cd.t_hydrate_k, t_u)
        tm_d = temperature_from_si(cd.t_hydrate_k + cd.hydrate_margin_k, t_u)
        fig.add_hline(y=th_d, line_dash="dash", line_color="#B91C1C", annotation_text=f"T_hyd = {th_d:.1f} {t_u}")
        fig.add_hline(y=tm_d, line_dash="dot", line_color="#C86400", annotation_text=f"T_hyd + margin = {tm_d:.1f} {t_u}")
    x_max = max(cd.times_hours) if cd.times_hours else 48.0
    if cd.time_to_margin_hours is not None and cd.time_to_margin_hours > 0.0:
        fig.add_vline(
            x=cd.time_to_margin_hours,
            line_dash="dashdot",
            line_color="#C86400",
            annotation_text=f"No-touch {cd.time_to_margin_hours:.1f} h",
            annotation_position="top right",
        )
        # Auto-range x axis around the active cooldown event instead of squashing into 48 h
        x_max = min(x_max, max(4.0, cd.time_to_margin_hours * 2.2))
    _apply_template(fig, pal, height=350, show_legend=True, bottom_margin=72, legend_y=-0.22)
    fig.update_xaxes(title_text="Shut-in elapsed time, h", range=[0.0, x_max])
    fig.update_yaxes(title_text=f"Temperature, {t_u}")
    return fig


def build_corrosion_profile_figure(
    corr: CorrosionResult, units: UnitPreferences, pal: dict[str, str]
) -> go.Figure:
    """de Waard-Milliams (1995) uninhibited/inhibited CO2 corrosion rate & f_CO2 profile."""
    l_u = units.length
    xs = [length_from_si(n.distance_m, l_u) for n in corr.nodes]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if corr.nodes:
        fig.add_trace(
            go.Scatter(
                x=xs, y=[n.cr_uninhibited_mm_yr for n in corr.nodes], mode="lines+markers",
                name="Uninhibited CR, mm/yr", line=dict(width=1.8, color="#B91C1C"), marker=dict(size=5),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=xs, y=[n.cr_inhibited_mm_yr for n in corr.nodes], mode="lines+markers",
                name="Inhibited CR, mm/yr", line=dict(width=1.8, dash="dash", color="#007A5A"), marker=dict(size=5, symbol="square"),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=xs, y=[n.co2_fugacity_bar for n in corr.nodes], mode="lines",
                name="f_CO2, bar", line=dict(width=1.4, dash="dot", color="#005A9E"),
            ),
            secondary_y=True,
        )
    _apply_template(fig, pal, height=350, show_legend=True, bottom_margin=72, legend_y=-0.22)
    fig.update_xaxes(title_text=f"Distance, {l_u}")
    fig.update_yaxes(title_text="Corrosion rate, mm/yr", secondary_y=False)
    fig.update_yaxes(title_text="CO2 fugacity, bar", secondary_y=True, showgrid=False)
    return fig
