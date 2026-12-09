"""سیستم طراحی یکپارچه، فونت محلی Vazirmatn و قوانین چیدمان راست‌به‌چپ (RTL) برای Streamlit."""

from __future__ import annotations

import base64
from functools import lru_cache

import streamlit as st

from config.settings import FONT_FILES, UI_THEME


@lru_cache(maxsize=4)
def _font_base64(path_str: str) -> str:
    with open(path_str, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def inject_rtl_persian_css() -> None:
    """تزریق فونت محلی Vazirmatn و استایل جامع راست‌به‌چپ (RTL) بدون وابستگی به CDN خارجی."""
    reg_b64 = _font_base64(str(FONT_FILES["regular"])) if FONT_FILES["regular"].exists() else ""
    bold_b64 = _font_base64(str(FONT_FILES["bold"])) if FONT_FILES["bold"].exists() else reg_b64
    med_b64 = _font_base64(str(FONT_FILES["medium"])) if FONT_FILES["medium"].exists() else reg_b64

    font_faces = ""
    if reg_b64:
        font_faces += f"""
        @font-face {{
            font-family: 'VazirmatnLocal';
            src: url(data:font/ttf;base64,{reg_b64}) format('truetype');
            font-weight: 400;
            font-style: normal;
            font-display: swap;
        }}
        """
    if med_b64:
        font_faces += f"""
        @font-face {{
            font-family: 'VazirmatnLocal';
            src: url(data:font/ttf;base64,{med_b64}) format('truetype');
            font-weight: 500;
            font-style: normal;
            font-display: swap;
        }}
        """
    if bold_b64:
        font_faces += f"""
        @font-face {{
            font-family: 'VazirmatnLocal';
            src: url(data:font/ttf;base64,{bold_b64}) format('truetype');
            font-weight: 700;
            font-style: normal;
            font-display: swap;
        }}
        """

    css = f"""
    <style>
    {font_faces}

    :root {{
        --bg-primary: {UI_THEME["bg_primary"]};
        --bg-secondary: {UI_THEME["bg_secondary"]};
        --navy: {UI_THEME["navy"]};
        --deep-blue: {UI_THEME["deep_blue"]};
        --royal-blue: {UI_THEME["royal_blue"]};
        --cyan: {UI_THEME["cyan"]};
        --cyan-light: {UI_THEME["cyan_light"]};
        --border: {UI_THEME["border"]};
        --text-primary: {UI_THEME["text_primary"]};
        --text-secondary: {UI_THEME["text_secondary"]};
    }}

    html, body, .stApp {{
        direction: rtl !important;
        text-align: right !important;
        font-family: 'VazirmatnLocal', Tahoma, Arial, sans-serif !important;
        background-color: var(--bg-primary) !important;
        color: var(--text-primary) !important;
    }}

    /* Global typography enforcement (preserve Material icon fonts and math/code) */
    .stApp *:not(.katex):not(.katex *):not(code):not(pre):not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not(.material-symbols-outlined):not(.material-icons) {{
        font-family: 'VazirmatnLocal', Tahoma, Arial, sans-serif !important;
    }}

    [data-testid="stIconMaterial"], .material-symbols-rounded, .material-symbols-outlined {{
        font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', sans-serif !important;
        direction: ltr !important;
    }}

    /* Clean expander styling without icon/text collision */
    [data-testid="stExpander"] summary {{
        direction: rtl !important;
        text-align: right !important;
        gap: 0.5rem !important;
    }}

    /* Sidebar positioning & unified aesthetic */
    section[data-testid="stSidebar"] {{
        direction: rtl !important;
        text-align: right !important;
        background: linear-gradient(180deg, #0B2545 0%, #134074 100%) !important;
        color: #FFFFFF !important;
        min-width: 290px !important;
        max-width: 310px !important;
        border-left: 1px solid rgba(255, 255, 255, 0.12) !important;
    }}

    section[data-testid="stSidebar"] * {{
        color: #F8FAFC !important;
        text-align: right !important;
    }}

    /* Main container consistent padding and max-width */
    .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1380px !important;
    }}

    /* Keep Plotly SVG/Canvas elements LTR internally so coordinates never invert */
    .js-plotly-plot, .plotly, .stPlotlyChart {{
        direction: ltr !important;
    }}

    /* Buttons consistency */
    .stButton > button, .stDownloadButton > button {{
        width: 100% !important;
        min-height: 42px !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        border: 1px solid var(--border) !important;
        transition: all 0.2s ease !important;
        direction: rtl !important;
    }}

    .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #134074 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
    }}

    .stButton > button[kind="primary"]:hover {{
        background: linear-gradient(135deg, #0B2545 0%, #134074 100%) !important;
        box-shadow: 0 4px 14px rgba(29, 78, 216, 0.25) !important;
    }}

    /* Sidebar nav buttons */
    section[data-testid="stSidebar"] .stButton > button {{
        background: rgba(255, 255, 255, 0.08) !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        color: #FFFFFF !important;
        justify-content: flex-start !important;
        text-align: right !important;
        padding: 0.55rem 0.9rem !important;
        margin-bottom: 2px !important;
    }}

    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #0EA5E9 0%, #1D4ED8 100%) !important;
        border: 1px solid #38BDF8 !important;
        box-shadow: 0 3px 10px rgba(14, 165, 233, 0.35) !important;
    }}

    /* Form controls RTL */
    .stSelectbox label, .stTextInput label, .stNumberInput label,
    .stSlider label, .stCheckbox label, .stRadio label, .stMultiSelect label {{
        direction: rtl !important;
        text-align: right !important;
        width: 100% !important;
        font-weight: 500 !important;
        color: var(--navy) !important;
    }}

    .stSelectbox > div > div, .stTextInput input, .stNumberInput input {{
        border-radius: 9px !important;
        border-color: var(--border) !important;
        min-height: 40px !important;
    }}

    /* Tabs RTL */
    .stTabs [data-baseweb="tab-list"] {{
        direction: rtl !important;
        gap: 8px !important;
        border-bottom: 2px solid var(--border) !important;
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0 !important;
        padding: 8px 16px !important;
        font-weight: 600 !important;
        color: var(--text-secondary) !important;
    }}

    .stTabs [aria-selected="true"] {{
        background-color: var(--cyan-light) !important;
        color: var(--navy) !important;
        border-bottom: 3px solid var(--royal-blue) !important;
    }}

    /* Dataframes & Tables */
    [data-testid="stDataFrame"], table {{
        direction: rtl !important;
        text-align: right !important;
        border-radius: 10px !important;
    }}

    th, td {{
        text-align: right !important;
    }}

    /* Custom Dashboard Cards */
    .bmi-hero {{
        background: linear-gradient(135deg, #0B2545 0%, #134074 55%, #1D4ED8 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.65rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(11, 37, 69, 0.14);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }}

    .bmi-hero h1 {{
        margin: 0;
        font-size: 1.45rem;
        font-weight: 700;
        color: #FFFFFF !important;
    }}

    .bmi-hero p {{
        margin: 0.3rem 0 0 0;
        font-size: 0.92rem;
        color: #E0F2FE !important;
    }}

    .bmi-badge {{
        background: rgba(14, 165, 233, 0.25);
        border: 1px solid rgba(125, 211, 252, 0.5);
        color: #E0F2FE;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        white-space: nowrap;
    }}

    .bmi-kpi-card {{
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-top: 4px solid var(--royal-blue);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        height: 100%;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}

    .bmi-kpi-title {{
        font-size: 0.84rem;
        color: var(--text-secondary);
        font-weight: 500;
    }}

    .bmi-kpi-value {{
        font-size: 1.45rem;
        font-weight: 700;
        color: var(--navy);
        margin: 0.25rem 0;
        direction: ltr;
        text-align: right;
        unicode-bidi: isolate;
    }}

    .bmi-kpi-sub {{
        font-size: 0.78rem;
        color: #0284C7;
        font-weight: 500;
    }}

    .bmi-panel {{
        background: var(--bg-secondary);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }}

    .bmi-panel-title {{
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--navy);
        margin-bottom: 0.5rem;
        border-bottom: 1px solid var(--border);
        padding-bottom: 0.4rem;
    }}

    .bmi-disclaimer {{
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-right: 4px solid #D97706;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        color: #92400E;
        font-size: 0.86rem;
        margin-top: 0.75rem;
    }}

    .ltr-num {{
        direction: ltr;
        unicode-bidi: isolate;
        display: inline-block;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
