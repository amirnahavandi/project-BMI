"""صفحات داشبورد اصلی و تنظیمات و درباره پروژه."""

from __future__ import annotations

import html
import platform
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    APP_SUBTITLE,
    APP_TITLE,
    APP_VERSION,
    BASE_DIR,
    FONT_FILES,
    RAW_ECG_DIR,
    RAW_EEG_DIR,
    RAW_EMG_DIR,
    load_author_profile,
    save_author_profile,
)
from config.signal_config import MODALITY_SPECS
from core.analysis_engine import get_models_status_summary, load_analysis_history
from core.dataset_manager import scan_datasets
from ui.components import (
    apply_plotly_theme,
    render_disclaimer,
    render_info_panel,
    render_kpi_row,
    render_page_header,
)


def render_dashboard_page() -> None:
    """داشبورد اصلی پلتفرم BioSignal Intelligence."""
    render_page_header(
        f"داشبورد اصلی — {APP_TITLE}",
        APP_SUBTITLE,
        badge=f"نسخه {APP_VERSION} | فارسی RTL",
    )

    datasets = scan_datasets()
    raw_count = sum(1 for d in datasets if d.source_folder == "raw")
    sample_count = sum(1 for d in datasets if d.source_folder == "sample")
    models_status = get_models_status_summary()
    trained_modalities = sum(
        1 for m in models_status.values() if m["ml_available"] or m["dl_available"]
    )
    history = load_analysis_history()

    render_kpi_row(
        [
            {
                "title": "کل دیتاست‌های شناسایی‌شده",
                "value": str(len(datasets)),
                "sub": f"خام: {raw_count} | نمونه: {sample_count}",
            },
            {
                "title": "مدالیته‌های دارای مدل آموزش‌دیده",
                "value": f"{trained_modalities} / 3",
                "sub": "مدل‌های مستقل ECG، EEG و EMG",
            },
            {
                "title": "تحلیل‌های ثبت‌شده اخیر",
                "value": str(len(history)),
                "sub": "ثبت‌شده در تاریخچه سامانه",
            },
            {
                "title": "وضعیت هسته پردازش",
                "value": "آماده",
                "sub": "WFDB + MNE + NeuroKit2 + PyTorch",
            },
        ]
    )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Quick navigation buttons
    st.subheader("دسترسی سریع به ماژول‌ها")
    q1, q2, q3, q4, q5 = st.columns(5)
    if q1.button("❤️ تحلیل ECG", type="primary", width="stretch"):
        st.session_state["current_page"] = "ecg"
        st.rerun()
    if q2.button("🧠 تحلیل EEG", type="primary", width="stretch"):
        st.session_state["current_page"] = "eeg"
        st.rerun()
    if q3.button("💪 تحلیل EMG", type="primary", width="stretch"):
        st.session_state["current_page"] = "emg"
        st.rerun()
    if q4.button("🗂️ مدیریت دیتاست‌ها", width="stretch"):
        st.session_state["current_page"] = "datasets"
        st.rerun()
    if q5.button("⚙️ پایپ‌لاین ۱۱ مرحله‌ای", width="stretch"):
        st.session_state["current_page"] = "pipeline"
        st.rerun()

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    col_l, col_r = st.columns([1.2, 1.0])

    with col_l:
        # Performance summary chart across modalities
        rows = []
        for mod, info in models_status.items():
            for mk, mv in info.get("ml_metrics", {}).items():
                rows.append({"مدالیته": mod, "مدل": mk.upper(), "F1-Macro": mv.get("f1_macro", 0.0)})
            if info.get("dl_available"):
                dlm = info["dl_metrics"]
                rows.append({"مدالیته": mod, "مدل": "1D-CNN", "F1-Macro": dlm.get("f1_macro", 0.0)})

        if rows:
            df_perf = pd.DataFrame(rows)
            fig = go.Figure()
            colors_map = {"RANDOM_FOREST": "#1D4ED8", "SVM": "#0EA5E9", "GRADIENT_BOOSTING": "#134074", "1D-CNN": "#059669"}
            for model_name in df_perf["مدل"].unique():
                sub = df_perf[df_perf["مدل"] == model_name]
                fig.add_trace(
                    go.Bar(
                        x=sub["مدالیته"],
                        y=sub["F1-Macro"],
                        name=model_name,
                        marker_color=colors_map.get(model_name, "#64748B"),
                    )
                )
            fig.update_layout(barmode="group", yaxis_range=[0, 1.08])
            fig = apply_plotly_theme(fig, "خلاصه عملکرد مدل‌های آموزش‌دیده (امتیاز F1-Macro)", "مدالیته سیگنال", "امتیاز F1-Macro (0–1)", height=350)
            st.plotly_chart(fig, width="stretch")
        else:
            render_info_panel(
                "وضعیت مدل‌های هوش مصنوعی",
                "هنوز هیچ مدلی آموزش داده نشده است. به صفحه «مدل‌های هوش مصنوعی» بروید و مدل‌های ECG، EEG و EMG را به صورت مستقل آموزش دهید.",
            )

    with col_r:
        # Dataset counts by modality
        mod_counts = {m: sum(1 for d in datasets if d.modality == m) for m in ("ECG", "EEG", "EMG")}
        fig_ds = go.Figure(
            data=[
                go.Bar(
                    x=list(mod_counts.keys()),
                    y=list(mod_counts.values()),
                    marker_color=["#DC2626", "#1D4ED8", "#059669"],
                    text=list(mod_counts.values()),
                    textposition="auto",
                )
            ]
        )
        fig_ds = apply_plotly_theme(fig_ds, "تعداد دیتاست‌های موجود به تفکیک مدالیته", "نوع سیگنال", "تعداد فایل/رکورد", height=350)
        st.plotly_chart(fig_ds, width="stretch")

    st.subheader("تاریخچه تحلیل‌های اخیر")
    if history:
        df_hist = pd.DataFrame(history[:10]).rename(
            columns={
                "timestamp": "زمان اجرا",
                "modality": "مدالیته",
                "dataset_name": "نام دیتاست",
                "channel": "کانال",
                "quality_score": "امتیاز کیفیت",
                "ml_prediction": "خروجی ML",
                "dl_prediction": "خروجی 1D-CNN",
            }
        )
        st.dataframe(df_hist, width="stretch", hide_index=True)
    else:
        st.info("هنوز تحلیلی اجرا نشده است. از منوی کناری یکی از صفحات ECG، EEG یا EMG را انتخاب نمایید.")

    render_disclaimer(
        "سامانه BioSignal Intelligence یک پلتفرم پژوهشی و آموزشی مهندسی پزشکی است. نتایج استخراج‌شده و امتیازات اطمینان مدل‌ها جایگزین تشخیص بالینی پزشک متخصص نیستند."
    )


def render_settings_about_page() -> None:
    """صفحه تنظیمات، معرفی توسعه‌دهنده، مشخصات محیط اجرایی و درباره پروژه."""
    render_page_header(
        "تنظیمات و درباره پروژه",
        "معرفی سازنده، لینک گیت‌هاب، مشخصات فنی محیط و استانداردهای پردازش سیگنال",
        badge="Project BMI",
    )

    profile = load_author_profile()
    name_esc = html.escape(profile["author_name"] or "-")
    role_esc = html.escape(profile["role_fa"] or "-")
    uni_esc = html.escape(profile["university"] or "-")
    course_esc = html.escape(profile["course"] or "-")
    notes_esc = html.escape(profile["notes_fa"] or "")
    gh_url = profile["github_url"].strip()
    gh_html = (
        f'<a href="{html.escape(gh_url)}" target="_blank" style="color:#1D4ED8; font-weight:600;">{html.escape(gh_url)}</a>'
        if gh_url.startswith(("http://", "https://"))
        else html.escape(gh_url or "-")
    )
    extra_links = []
    if profile.get("email"):
        em = html.escape(profile["email"].strip())
        extra_links.append(f"<li><b>ایمیل:</b> <a href='mailto:{em}' style='color:#1D4ED8;'>{em}</a></li>")
    if profile.get("linkedin_url") and profile["linkedin_url"].strip().startswith(("http://", "https://")):
        li = html.escape(profile["linkedin_url"].strip())
        extra_links.append(f"<li><b>لینکدین:</b> <a href='{li}' target='_blank' style='color:#1D4ED8;'>{li}</a></li>")

    items_html = [
        f"<li><b>نام و نام خانوادگی:</b> {name_esc}</li>",
        f"<li><b>سمت / عنوان:</b> {role_esc}</li>",
        f"<li><b>دانشگاه / درس:</b> {uni_esc} — {course_esc}</li>",
        f"<li><b>حساب گیت‌هاب (GitHub):</b> <span class='ltr-num'>{gh_html}</span></li>",
        *extra_links,
    ]
    if notes_esc:
        items_html.append(f"<li><b>توضیحات:</b> {notes_esc}</li>")

    render_info_panel(
        "👨‍💻 معرفی توسعه‌دهنده و ارتباطات پروژه",
        f"<ul style='margin:0; padding-right:1.2rem;'>{''.join(items_html)}</ul>",
    )

    with st.expander("✏️ ویرایش نام، مشخصات و لینک گیت‌هاب", expanded=False):
        with st.form("author_profile_form"):
            fc1, fc2 = st.columns(2)
            in_name = fc1.text_input("نام و نام خانوادگی", value=profile["author_name"])
            in_role = fc2.text_input("عنوان / نقش", value=profile["role_fa"])
            in_uni = fc1.text_input("نام دانشگاه / دانشکده", value=profile["university"])
            in_course = fc2.text_input("نام درس / پروژه", value=profile["course"])
            in_gh = fc1.text_input("لینک اکانت گیت‌هاب (GitHub URL)", value=profile["github_url"], placeholder="https://github.com/username")
            in_email = fc2.text_input("ایمیل (اختیاری)", value=profile["email"], placeholder="you@example.com")
            in_li = fc1.text_input("لینک لینکدین (اختیاری)", value=profile["linkedin_url"], placeholder="https://linkedin.com/in/username")
            in_notes = fc2.text_input("توضیح کوتاه", value=profile["notes_fa"])
            if st.form_submit_button("💾 ذخیره مشخصات توسعه‌دهنده", type="primary", width="stretch"):
                save_author_profile(
                    {
                        "author_name": in_name,
                        "role_fa": in_role,
                        "university": in_uni,
                        "course": in_course,
                        "github_url": in_gh,
                        "email": in_email,
                        "linkedin_url": in_li,
                        "notes_fa": in_notes,
                    }
                )
                st.success("مشخصات با موفقیت ذخیره شد!")
                st.rerun()

    c1, c2 = st.columns(2)
    with c1:
        font_ok = all(p.exists() for p in FONT_FILES.values())
        render_info_panel(
            "وضعیت فنی سامانه و فونت محلی",
            f"""
            <ul>
                <li><b>نسخه پایتون:</b> <span class='ltr-num'>{sys.version.split()[0]}</span></li>
                <li><b>سیستم‌عامل:</b> <span class='ltr-num'>{platform.system()} {platform.release()}</span></li>
                <li><b>مسیر اصلی پروژه:</b> <span class='ltr-num'>{BASE_DIR}</span></li>
                <li><b>وضعیت فونت محلی Vazirmatn:</b> {'موجود و فعال (آفلاین)' if font_ok else 'ناقص'}</li>
                <li><b>دستور اجرای ویندوز:</b> <code class='ltr-num'>python -m streamlit run app.py</code></li>
            </ul>
            """,
        )
    with c2:
        render_info_panel(
            "مسیرهای استاندارد قرارگیری دیتاست‌های واقعی",
            f"""
            <ul>
                <li><b>ECG (MIT-BIH / WFDB / CSV):</b><br/><code class='ltr-num'>{RAW_ECG_DIR}</code></li>
                <li><b>EEG (CHB-MIT / EDF / CSV):</b><br/><code class='ltr-num'>{RAW_EEG_DIR}</code></li>
                <li><b>EMG (UCI / TXT / CSV / ARFF):</b><br/><code class='ltr-num'>{RAW_EMG_DIR}</code></li>
            </ul>
            """,
        )

    st.subheader("پارامترهای پیش‌فرض علمی مدالیته‌ها")
    rows = []
    for mod, spec in MODALITY_SPECS.items():
        rows.append(
            {
                "مدالیته": mod,
                "نام کامل": spec.persian_name,
                "واحد استاندارد": spec.unit,
                "نرخ نمونه‌برداری مرجع (Hz)": spec.default_fs,
                "باند فیلتر میان‌گذر (Hz)": f"{spec.bandpass_hz[0]} – {spec.bandpass_hz[1]}",
                "فرکانس ناچ (Hz)": spec.notch_hz,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    render_info_panel(
        "مراجع علمی معتبر پروژه",
        """
        <ol>
            <li>Goldberger AL et al., <i>PhysioBank, PhysioToolkit, and PhysioNet</i>, Circulation 101(23):e215-e220 (2000).</li>
            <li>Moody GB, Mark RG. <i>The impact of the MIT-BIH Arrhythmia Database</i>, IEEE Eng Med Biol Mag (2001).</li>
            <li>Shoeb AH. <i>Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment</i>, MIT / CHB-MIT (2009).</li>
            <li>Lobov S et al., <i>Latent Factors Limiting the Performance of sEMG-Interfaces</i>, UCI EMG Data for Gestures (2018).</li>
        </ol>
        """,
    )
    render_disclaimer("تمام الگوریتم‌ها و مدل‌های هوش مصنوعی این پروژه صرفاً برای اهداف علمی، آموزشی و ارزیابی پژوهشی طراحی شده‌اند.")
