"""Engineering Workbench CSS injection consuming tokens from app/theme.py."""

from __future__ import annotations

import html
import streamlit as st

from app.theme import OKABE_ITO, TYPOGRAPHY, get_theme_palette

__all__ = [
    "OKABE_ITO",
    "get_theme_palette",
    "apply_custom_css",
    "render_status_chip",
    "render_kpi_card",
]


def apply_custom_css(dark_mode: bool) -> dict[str, str]:
    """Inject flat, high-density Process Simulator Workbench CSS (0-2px radius, no shadows)."""
    pal = get_theme_palette(dark_mode)
    font_fam = TYPOGRAPHY["font_family"]
    st.markdown(
        f"""
        <style>
        :root {{
            --primary-color: {pal['accent']};
            --background-color: {pal['bg']};
            --secondary-background-color: {pal['surface']};
            --text-color: {pal['text']};
        }}
        /* Hide Streamlit default top chrome, Deploy button, and footer */
        #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
        [data-testid="stStatusWidget"] {{
            visibility: hidden !important;
            height: 0 !important;
        }}
        header[data-testid="stHeader"] {{
            height: 0 !important;
            min-height: 0 !important;
            padding: 0 !important;
            border: none !important;
            background: transparent !important;
        }}

        html, body, .stApp, [class*="css"] {{
            font-family: {font_fam} !important;
            font-size: 12px !important;
            color: {pal['text']};
            font-variant-numeric: tabular-nums;
        }}
        .stApp {{
            background-color: {pal['bg']} !important;
        }}

        /* Dense main workspace padding — zero horizontal overflow */
        .block-container {{
            padding: 0.45rem 0.9rem 0.65rem 0.9rem !important;
            max-width: 100% !important;
        }}
        div[data-testid="stVerticalBlock"] {{
            gap: 0.35rem !important;
        }}

        /* Left navigator tree panel */
        section[data-testid="stSidebar"] {{
            background-color: {pal['panel']} !important;
            border-right: 1px solid {pal['border']} !important;
            min-width: 238px !important;
            max-width: 256px !important;
        }}
        section[data-testid="stSidebar"] > div {{
            padding: 0.45rem 0.55rem !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            min-height: 25px !important;
            height: 25px !important;
            padding: 2px 7px !important;
            font-size: 11.5px !important;
            font-weight: 500 !important;
            border-radius: 2px !important;
            box-shadow: none !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            color: {pal['text']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button:hover {{
            background-color: {pal['accent_soft']} !important;
            border-color: {pal['border']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{
            background-color: {pal['accent']} !important;
            border-color: {pal['accent']} !important;
            color: {pal['accent_text']} !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] *,
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] * {{
            color: {pal['accent_text']} !important;
        }}

        /* Global flat 0-2px border radius and zero box-shadows */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stPopover"] button,
        [data-testid="stPopoverButton"],
        .stTextInput > div > div,
        .stNumberInput > div > div,
        .stSelectbox > div > div,
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"],
        .stExpander,
        [data-testid="stDataFrame"],
        [data-testid="stAlert"] {{
            border-radius: 2px !important;
            box-shadow: none !important;
        }}

        /* Dense standard buttons & popovers */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stPopoverButton"] {{
            min-height: 26px !important;
            height: auto !important;
            padding: 3px 10px !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            background-color: {pal['surface']} !important;
            color: {pal['text']} !important;
            border: 1px solid {pal['border']} !important;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stPopoverButton"]:hover {{
            background-color: {pal['header_bg']} !important;
            border-color: {pal['border_strong']} !important;
        }}
        .stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {{
            background-color: {pal['accent']} !important;
            color: {pal['accent_text']} !important;
            border: 1px solid {pal['accent']} !important;
        }}
        .stButton > button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover {{
            background-color: {pal['accent_hover']} !important;
        }}
        .stButton > button[kind="primary"] *,
        button[data-testid="stBaseButton-primary"] * {{
            color: {pal['accent_text']} !important;
        }}

        /* Dense inputs (24-26px row cadence) & HYSYS-style blue input text */
        input, textarea {{
            font-size: 12px !important;
            color: {pal['val_user']} !important;
            font-variant-numeric: tabular-nums !important;
        }}
        input[disabled], input[readonly] {{
            color: {pal['val_calc']} !important;
            -webkit-text-fill-color: {pal['val_calc']} !important;
            background-color: {pal['surface_alt']} !important;
        }}
        .stNumberInput input, .stTextInput input {{
            padding: 2px 6px !important;
            min-height: 24px !important;
            height: 24px !important;
            background-color: {pal['surface']} !important;
        }}
        div[data-baseweb="input"] {{
            min-height: 26px !important;
            background-color: {pal['surface']} !important;
            border: 1px solid {pal['border']} !important;
        }}
        div[data-baseweb="select"] > div {{
            min-height: 26px !important;
            background-color: {pal['surface']} !important;
            border: 1px solid {pal['border']} !important;
            font-size: 12px !important;
        }}
        .stNumberInput button {{
            min-height: 24px !important;
            height: 24px !important;
            padding: 0 5px !important;
            border-radius: 0 !important;
        }}

        /* Typography & headings */
        h1, h2, h3, h4 {{
            font-family: {font_fam} !important;
            color: {pal['text']} !important;
            margin: 0.15rem 0 !important;
            padding: 0 !important;
            font-weight: 600 !important;
        }}
        h2 {{ font-size: 14px !important; }}
        h3 {{ font-size: 13px !important; }}
        h4 {{ font-size: 12px !important; }}
        p, li, label, .stCaption, small {{
            font-size: 12px !important;
        }}
        .stCaption {{ color: {pal['muted']} !important; }}

        /* Dataframes / tables: 11px tabular numerals */
        [data-testid="stDataFrame"] {{
            border: 1px solid {pal['border']} !important;
            font-size: 11px !important;
        }}

        /* Tabs inside pages: flat workbench underline tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 2px !important;
            border-bottom: 1px solid {pal['border']} !important;
            background: {pal['panel']};
            padding: 2px 4px 0 4px;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-size: 12px !important;
            font-weight: 500 !important;
            padding: 4px 10px !important;
            border-radius: 2px 2px 0 0 !important;
            background: transparent !important;
            color: {pal['muted']} !important;
            border: 1px solid transparent !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: {pal['surface']} !important;
            color: {pal['accent']} !important;
            border-color: {pal['border']} {pal['border']} {pal['surface']} {pal['border']} !important;
            font-weight: 600 !important;
        }}

        /* Workbench structural blocks */
        .wb-titlebar {{
            background: {pal['header_bg']};
            border: 1px solid {pal['border']};
            border-radius: 2px;
            padding: 4px 10px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
            position: relative;
            z-index: 1;
        }}
        .wb-title-left {{
            font-size: 13px;
            font-weight: 700;
            color: {pal['header_text']};
        }}
        .wb-title-meta {{
            font-size: 11px;
            color: {pal['muted']};
        }}
        .wb-sec-hdr {{
            background: {pal['header_bg']};
            border: 1px solid {pal['border']};
            border-left: 3px solid {pal['accent']};
            border-radius: 2px;
            padding: 3px 8px;
            margin: 6px 0 5px 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .wb-sec-hdr-title {{
            font-size: 12px;
            font-weight: 700;
            color: {pal['header_text']};
        }}
        .wb-sec-hdr-sub {{
            font-size: 11px;
            color: {pal['muted']};
        }}
        .wb-nav-group {{
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {pal['muted']};
            margin: 7px 0 2px 2px;
            border-bottom: 1px solid {pal['border']};
            padding-bottom: 1px;
        }}
        .wb-key-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
            background: {pal['surface']};
            border: 1px solid {pal['border']};
            border-radius: 2px;
            padding: 5px 10px;
            margin: 4px 0 6px 0;
            font-size: 11.5px;
        }}
        .wb-key-item strong {{
            color: {pal['muted']};
            font-weight: 600;
            margin-right: 4px;
        }}
        .wb-key-item span {{
            color: {pal['val_calc']};
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }}
        .wb-prop-lbl {{
            font-size: 12px;
            line-height: 24px;
            color: {pal['text']};
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .wb-prop-req {{
            color: {pal['err']};
            font-weight: 700;
            margin-left: 2px;
        }}
        .wb-prop-unit {{
            font-size: 11px;
            line-height: 24px;
            color: {pal['muted']};
            background: {pal['surface_alt']};
            border: 1px solid {pal['border']};
            border-radius: 2px;
            padding: 0 6px;
            text-align: center;
            white-space: nowrap;
        }}
        .wb-prop-err {{
            font-size: 11px;
            color: {pal['err']};
            border-left: 2px solid {pal['err']};
            padding-left: 6px;
            margin: 1px 0 4px 0;
        }}
        .wb-legend {{
            font-size: 11px;
            color: {pal['muted']};
            background: {pal['panel']};
            border: 1px solid {pal['border']};
            border-radius: 2px;
            padding: 3px 8px;
            margin-top: 8px;
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
        }}
        .wb-dock {{
            background: {pal['surface']};
            border: 1px solid {pal['border']};
            border-radius: 2px;
            padding: 4px 8px;
            margin-top: 8px;
            font-family: Consolas, "Courier New", monospace;
            font-size: 11px;
            max-height: 118px;
            overflow-y: auto;
        }}
        .wb-dock-row {{
            padding: 1px 0;
            border-bottom: 1px solid {pal['surface_alt']};
        }}
        .wb-statusbar {{
            background: {pal['header_bg']};
            border: 1px solid {pal['border']};
            border-radius: 2px;
            padding: 3px 8px;
            margin-top: 4px;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 10px;
            font-size: 11px;
            color: {pal['header_text']};
        }}
        .wb-badge {{
            display: inline-block;
            border: 1px solid {pal['border']};
            background: {pal['surface']};
            padding: 1px 6px;
            border-radius: 2px;
            font-size: 11px;
            font-weight: 600;
        }}
        .mps-footnote {{
            font-size: 11px;
            color: {pal['muted']};
            margin-top: 3px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return pal


def render_status_chip(label: str, tone: str, pal: dict[str, str]) -> None:
    """Render flat 2px workbench status indicator."""
    tone_color = {
        "ok": pal["ok"],
        "warn": pal["warn"],
        "err": pal["err"],
        "accent": pal["accent"],
    }.get(tone, pal["muted"])
    st.markdown(
        f'<span class="wb-badge" style="border-left:3px solid {tone_color};color:{pal["text"]};">'
        f'{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Backwards-compatible flat dense readout cell (no shadows or 12px cards)."""
    st.markdown(
        f'<div class="wb-badge" style="display:block;padding:4px 8px;">'
        f'<div style="font-size:10.5px;color:#525252;text-transform:uppercase;">{html.escape(label)}</div>'
        f'<div style="font-size:12.5px;font-weight:700;">{html.escape(value)}</div>'
        f'<div style="font-size:10.5px;color:#525252;">{html.escape(subtext)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
