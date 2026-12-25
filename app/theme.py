"""Single source of truth for Engineering Workbench design tokens and color semantics."""

from __future__ import annotations

# High-contrast, print-safe & color-blind-safe Okabe-Ito-derived technical palette
OKABE_ITO = {
    "blue": "#005A9E",       # Primary steel/accent blue (gas / primary series)
    "orange": "#C86400",     # Amber-orange (hydrocarbon liquid / oil)
    "green": "#007A5A",      # Deep teal-green (aqueous phase / OK state)
    "sky": "#1F78B4",        # Secondary process blue (gas trace)
    "purple": "#7B3294",     # Transition / secondary model
    "vermilion": "#B91C1C",  # Error / vertical / alert
    "yellow": "#B45309",     # Warning amber
    "slate": "#4B5563",      # Single-phase / neutral reference
}

# Fixed phase and series colors shared across every Plotly chart (light & dark consistent)
PHASE_PALETTE = {
    "gas": "#005A9E",        # Deep technical blue (solid)
    "oil": "#C86400",        # Burnt amber (dashed)
    "aqueous": "#007A5A",    # Teal-green (dash-dot)
    "mixture": "#1A1A1A",    # Black / near-black reference
}

TYPOGRAPHY = {
    "font_family": '"Segoe UI", Tahoma, Arial, sans-serif',
    "mono_family": 'Consolas, "Courier New", monospace',
    "base_size_px": 12,
    "table_size_px": 11,
    "header_size_px": 12,
    "title_size_px": 14,
}

SPACING = {
    "radius_px": 2,
    "border_px": 1,
    "row_height_px": 24,
    "panel_pad_px": 8,
}


def get_theme_palette(dark_mode: bool) -> dict[str, str]:
    """Return high-contrast (>= 4.5:1) Engineering Workbench tokens for light or dark mode."""
    if dark_mode:
        return {
            "bg": "#1B1F24",
            "panel": "#22272E",
            "surface": "#272D36",
            "surface_alt": "#2E3540",
            "header_bg": "#2B3A4D",
            "header_text": "#F0F4F8",
            "border": "#444C56",
            "border_strong": "#5D6673",
            "text": "#E6EDF3",
            "muted": "#9CA3AF",
            "accent": "#3B9AE1",
            "accent_hover": "#2B84C7",
            "accent_text": "#FFFFFF",
            "accent_soft": "rgba(59, 154, 225, 0.16)",
            # HYSYS-style value semantics
            "val_user": "#6CB6FF",
            "val_calc": "#E6EDF3",
            "val_default": "#9CA3AF",
            "val_err": "#F87171",
            # Status semantics
            "ok": "#2EA043",
            "warn": "#D29922",
            "err": "#F85149",
            "neutral": "#6E7681",
            # Chart surfaces
            "grid": "rgba(230, 237, 243, 0.10)",
            "axis_line": "#768390",
            "plotly_template": "plotly_dark",
            "paper_bg": "#22272E",
            "plot_bg": "#1B1F24",
        }
    return {
        "bg": "#EDEDED",
        "panel": "#F3F3F3",
        "surface": "#FFFFFF",
        "surface_alt": "#F7F7F7",
        "header_bg": "#D9DFE6",
        "header_text": "#1A1A1A",
        "border": "#BFBFBF",
        "border_strong": "#8C8C8C",
        "text": "#1A1A1A",
        "muted": "#525252",
        "accent": "#005A9E",
        "accent_hover": "#004578",
        "accent_text": "#FFFFFF",
        "accent_soft": "rgba(0, 90, 158, 0.08)",
        # HYSYS-style value semantics (high contrast >= 4.5:1 on #FFFFFF)
        "val_user": "#004B8D",
        "val_calc": "#1A1A1A",
        "val_default": "#595959",
        "val_err": "#B91C1C",
        # Status semantics
        "ok": "#15803D",
        "warn": "#B45309",
        "err": "#B91C1C",
        "neutral": "#737373",
        # Chart surfaces
        "grid": "#E2E2E2",
        "axis_line": "#404040",
        "plotly_template": "plotly_white",
        "paper_bg": "#FFFFFF",
        "plot_bg": "#FFFFFF",
    }
