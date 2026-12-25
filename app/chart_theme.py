"""Unified 'workbench' Plotly template, phase styles, and print-safe color tokens."""

from __future__ import annotations

import copy
import plotly.graph_objects as go
import plotly.io as pio

from app.theme import OKABE_ITO, PHASE_PALETTE, TYPOGRAPHY, get_theme_palette

# Print-safe + B/W distinguishable line dash and marker assignments per phase
PHASE_STYLES = {
    "gas": {"color": PHASE_PALETTE["gas"], "dash": "solid", "symbol": "circle"},
    "oil": {"color": PHASE_PALETTE["oil"], "dash": "dash", "symbol": "square"},
    "aqueous": {"color": PHASE_PALETTE["aqueous"], "dash": "dashdot", "symbol": "triangle-up"},
    "mixture": {"color": PHASE_PALETTE["mixture"], "dash": "solid", "symbol": "diamond"},
}

SERIES_PALETTE = [
    ("#005A9E", "solid", "circle"),
    ("#B91C1C", "dash", "square"),
    ("#007A5A", "dashdot", "triangle-up"),
    ("#C86400", "dot", "diamond"),
    ("#7B3294", "longdash", "cross"),
    ("#4B5563", "longdashdot", "x"),
]


def register_workbench_template(dark_mode: bool = False) -> str:
    """Register and return the named Plotly template ('workbench' or 'workbench_dark')."""
    pal = get_theme_palette(dark_mode)
    tpl_name = "workbench_dark" if dark_mode else "workbench"
    font_fam = TYPOGRAPHY["font_family"]

    base = go.layout.Template(
        layout=go.Layout(
            font=dict(family=font_fam, size=11, color=pal["text"]),
            paper_bgcolor=pal["paper_bg"],
            plot_bgcolor=pal["plot_bg"],
            colorway=[s[0] for s in SERIES_PALETTE],
            hovermode="x unified",
            hoverlabel=dict(
                bgcolor=pal["surface"],
                bordercolor=pal["border_strong"],
                font=dict(family=font_fam, size=11, color=pal["text"]),
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.20,
                xanchor="left",
                x=0.0,
                bgcolor=pal["surface"],
                bordercolor=pal["border"],
                borderwidth=1,
                font=dict(family=font_fam, size=10.5, color=pal["text"]),
            ),
            xaxis=dict(
                showline=True,
                mirror=True,
                linewidth=1,
                linecolor=pal["axis_line"],
                ticks="outside",
                ticklen=4,
                tickwidth=1,
                tickcolor=pal["axis_line"],
                showgrid=True,
                gridcolor=pal["grid"],
                gridwidth=0.7,
                zeroline=False,
                tickfont=dict(family=font_fam, size=10.5, color=pal["text"]),
                title_font=dict(family=font_fam, size=11, color=pal["text"]),
            ),
            yaxis=dict(
                showline=True,
                mirror=True,
                linewidth=1,
                linecolor=pal["axis_line"],
                ticks="outside",
                ticklen=4,
                tickwidth=1,
                tickcolor=pal["axis_line"],
                showgrid=True,
                gridcolor=pal["grid"],
                gridwidth=0.7,
                zeroline=False,
                tickfont=dict(family=font_fam, size=10.5, color=pal["text"]),
                title_font=dict(family=font_fam, size=11, color=pal["text"]),
            ),
        )
    )
    pio.templates[tpl_name] = base
    return tpl_name


def apply_workbench_layout(
    fig: go.Figure,
    pal: dict[str, str],
    height: int = 340,
    show_legend: bool = True,
    bottom_margin: int = 74,
    legend_y: float = -0.22,
    top_margin: int = 20,
) -> go.Figure:
    """Apply 'workbench' template to any Plotly figure with boxed axes and zero in-figure title."""
    dark_mode = pal.get("plotly_template") == "plotly_dark"
    tpl_name = register_workbench_template(dark_mode=dark_mode)
    fig.update_layout(
        template=tpl_name,
        title=None,
        height=height,
        paper_bgcolor=pal["paper_bg"],
        plot_bgcolor=pal["plot_bg"],
        margin=dict(l=58, r=18, t=top_margin, b=bottom_margin if show_legend else 46),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="left",
            x=0.0,
            bgcolor=pal["surface"],
            bordercolor=pal["border"],
            borderwidth=1,
            font=dict(size=10.5, color=pal["text"]),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(
        showline=True,
        mirror=True,
        linewidth=1,
        linecolor=pal["axis_line"],
        ticks="outside",
        ticklen=4,
        showgrid=True,
        gridcolor=pal["grid"],
        zeroline=False,
        tickfont=dict(size=10.5, color=pal["text"]),
        title_font=dict(size=11, color=pal["text"]),
    )
    fig.update_yaxes(
        showline=True,
        mirror=True,
        linewidth=1,
        linecolor=pal["axis_line"],
        ticks="outside",
        ticklen=4,
        showgrid=True,
        gridcolor=pal["grid"],
        zeroline=False,
        tickfont=dict(size=10.5, color=pal["text"]),
        title_font=dict(size=11, color=pal["text"]),
    )
    return fig


def prepare_fig_for_export(fig: go.Figure) -> go.Figure:
    """Return high-contrast white-paper copy formatted cleanly for 300-dpi PNG/SVG export."""
    light_pal = get_theme_palette(dark_mode=False)
    tpl_name = register_workbench_template(dark_mode=False)
    exp = copy.deepcopy(fig)
    exp.update_layout(
        template=tpl_name,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(size=11, color=light_pal["text"], family=TYPOGRAPHY["font_family"]),
    )
    exp.update_xaxes(
        linecolor=light_pal["axis_line"],
        gridcolor=light_pal["grid"],
        tickfont=dict(color=light_pal["text"]),
        title_font=dict(color=light_pal["text"]),
    )
    exp.update_yaxes(
        linecolor=light_pal["axis_line"],
        gridcolor=light_pal["grid"],
        tickfont=dict(color=light_pal["text"]),
        title_font=dict(color=light_pal["text"]),
    )
    return exp


def get_chart_config(filename: str = "workbench_chart") -> dict[str, object]:
    """Minimal engineering modebar config (zoom, pan, reset, 300-dpi PNG download, no Plotly logo)."""
    return {
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
        "toImageButtonOptions": {
            "format": "png",
            "filename": filename,
            "width": 1000,
            "height": 420,
            "scale": 3,
        },
    }


__all__ = [
    "OKABE_ITO",
    "PHASE_STYLES",
    "SERIES_PALETTE",
    "register_workbench_template",
    "apply_workbench_layout",
    "prepare_fig_for_export",
    "get_chart_config",
]
