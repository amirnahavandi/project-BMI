"""کامپوننت‌های گرافیکی و نمودارهای قابل استفاده مجدد برای رابط فارسی."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from config.settings import UI_THEME


def render_page_header(title_fa: str, subtitle_fa: str, badge: str = "") -> None:
    """نمایش هدر یکپارچه صفحات در بالای محتوای اصلی."""
    badge_html = f'<div class="bmi-badge">{badge}</div>' if badge else ""
    st.markdown(
        f"""
        <div class="bmi-hero">
            <div>
                <h1>{title_fa}</h1>
                <p>{subtitle_fa}</p>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: List[Dict[str, str]]) -> None:
    """رندر ردیف کارت‌های شاخص (KPI) با ارتفاع و حاشیه یکسان."""
    cols = st.columns(len(cards))
    accents = [UI_THEME["royal_blue"], UI_THEME["cyan"], UI_THEME["deep_blue"], UI_THEME["success"]]
    for idx, (col, card) in enumerate(zip(cols, cards)):
        color = card.get("accent", accents[idx % len(accents)])
        with col:
            st.markdown(
                f"""
                <div class="bmi-kpi-card" style="border-top-color: {color};">
                    <div class="bmi-kpi-title">{card['title']}</div>
                    <div class="bmi-kpi-value">{card['value']}</div>
                    <div class="bmi-kpi-sub">{card.get('sub', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_info_panel(title_fa: str, body_html: str) -> None:
    """نمایش پنل اطلاعاتی با استایل ثابت."""
    compact_body = "\n".join(line.lstrip() for line in body_html.splitlines() if line.strip())
    html_str = (
        f'<div class="bmi-panel">'
        f'<div class="bmi-panel-title">{title_fa}</div>'
        f'<div>{compact_body}</div>'
        f'</div>'
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_disclaimer(text_fa: str) -> None:
    """نمایش هشدار محدودیت‌های علمی و غیربالینی بودن نتایج."""
    st.markdown(f'<div class="bmi-disclaimer">⚠️ {text_fa}</div>', unsafe_allow_html=True)


def apply_plotly_theme(fig: go.Figure, title_fa: str, x_title: str, y_title: str, height: int = 360) -> go.Figure:
    """اعمال تم علمی یکپارچه و خوانا روی نمودارهای Plotly."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title_fa, x=0.5, xanchor="center", y=0.96, font=dict(size=14, color=UI_THEME["navy"])),
        xaxis_title=dict(text=x_title, font=dict(size=12, color=UI_THEME["navy"])),
        yaxis_title=dict(text=y_title, font=dict(size=12, color=UI_THEME["navy"])),
        height=height,
        margin=dict(l=58, r=32, t=72, b=52),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="VazirmatnLocal, Tahoma, Arial", size=12, color=UI_THEME["text_primary"]),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=1.13,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=UI_THEME["text_primary"]),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, tickfont=dict(color="#334155"))
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, tickfont=dict(color="#334155"))
    return fig


def plot_signal_comparison(
    time_axis: np.ndarray,
    raw_sig: np.ndarray,
    clean_sig: np.ndarray,
    title_fa: str,
    y_unit: str = "Amplitude",
    r_peaks: Optional[np.ndarray] = None,
    max_points: int = 3600,
) -> go.Figure:
    """نمودار تعاملی مقایسه سیگنال خام و پردازش‌شده با قابلیت نمایش قله‌های R."""
    n = min(len(time_axis), max_points)
    t_v = time_axis[:n]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_v,
            y=raw_sig[:n],
            mode="lines",
            name="سیگنال خام (Raw)",
            line=dict(color="#94A3B8", width=1.2),
            opacity=0.8,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t_v,
            y=clean_sig[:n],
            mode="lines",
            name="سیگنال پردازش‌شده (Clean)",
            line=dict(color="#1D4ED8", width=1.8),
        )
    )
    if r_peaks is not None and len(r_peaks) > 0:
        valid_pks = r_peaks[r_peaks < n]
        if len(valid_pks) > 0:
            fig.add_trace(
                go.Scatter(
                    x=time_axis[valid_pks],
                    y=clean_sig[valid_pks],
                    mode="markers",
                    name="قله‌های R",
                    marker=dict(color="#DC2626", size=8, symbol="circle"),
                )
            )
    return apply_plotly_theme(fig, title_fa, "زمان (ثانیه)", f"دامنه ({y_unit})", height=370)


def plot_psd_comparison(
    psd_raw: Tuple[np.ndarray, np.ndarray],
    psd_clean: Tuple[np.ndarray, np.ndarray],
    max_freq_hz: float = 65.0,
    title_fa: str = "مقایسه چگالی طیف توان (PSD)",
) -> go.Figure:
    """نمودار لگاریتمی مقایسه طیف توان قبل و بعد از فیلترگذاری."""
    f_r, p_r = psd_raw
    f_c, p_c = psd_clean
    m_r = f_r <= max_freq_hz
    m_c = f_c <= max_freq_hz

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=f_r[m_r],
            y=np.maximum(p_r[m_r], 1e-12),
            mode="lines",
            name="طیف خام",
            line=dict(color="#94A3B8", width=1.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=f_c[m_c],
            y=np.maximum(p_c[m_c], 1e-12),
            mode="lines",
            name="طیف فیلترشده",
            line=dict(color="#0EA5E9", width=2.0),
        )
    )
    fig = apply_plotly_theme(fig, title_fa, "فرکانس (Hz)", "چگالی طیف توان (Log)", height=330)
    fig.update_yaxes(type="log")
    return fig


def plot_confusion_matrix(cm: List[List[int]], classes: Sequence[str], title_fa: str) -> go.Figure:
    """نمایش ماتریس درهم‌ریختگی به صورت نقشه حرارتی."""
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=list(classes),
            y=list(classes),
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            showscale=True,
        )
    )
    return apply_plotly_theme(fig, title_fa, "برچسب پیش‌بینی‌شده", "برچسب واقعی", height=320)
