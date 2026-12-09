"""صفحات تخصصی تحلیل ECG، EEG، EMG و پایپ‌لاین ۱۱ مرحله‌ای پردازش سیگنال."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.analysis_engine import run_full_11_stage_pipeline
from core.dataset_manager import scan_datasets
from core.preprocessing_engine import FilterConfig
from core.signal_loader import LoadedSignal, inspect_tabular_columns, load_signal_file
from modules.ecg.analysis import analyze_ecg
from modules.ecg.classification import classify_ecg_signal
from modules.ecg.preprocessing import default_ecg_filter_config
from modules.eeg.analysis import analyze_eeg
from modules.eeg.classification import classify_eeg_signal
from modules.eeg.preprocessing import default_eeg_filter_config
from modules.emg.analysis import analyze_emg
from modules.emg.classification import classify_emg_signal
from modules.emg.preprocessing import default_emg_filter_config
from modules.reporting.pdf_generator import generate_persian_pdf_report
from ui.components import (
    apply_plotly_theme,
    plot_psd_comparison,
    plot_signal_comparison,
    render_disclaimer,
    render_info_panel,
    render_kpi_row,
    render_page_header,
)


def _select_and_load_signal(modality: str, key_prefix: str) -> Optional[LoadedSignal]:
    """ویجت یکپارچه انتخاب دیتاست، ستون‌های CSV در صورت نیاز و بارگذاری سیگنال."""
    mod = modality.upper()
    datasets = [d for d in scan_datasets(mod) if d.is_valid_bundle]
    if not datasets:
        st.warning(f"هیچ دیتاست معتبری برای {mod} یافت نشد. از صفحه «مدیریت دیتاست‌ها» فایل اضافه کنید.")
        return None

    options = {
        f"[{ 'نمونه' if d.source_folder == 'sample' else 'خام واقعی' }] {d.name} ({d.file_format} - {d.size_kb} KB)": d
        for d in datasets
    }
    selected_label = st.selectbox("انتخاب دیتاست / فایل سیگنال:", list(options.keys()), key=f"{key_prefix}_ds")
    ds_item = options[selected_label]

    kwargs: Dict[str, Any] = {}
    ext = "." + ds_item.file_format.lower().split()[0]
    if ext in {".csv", ".txt", ".arff"}:
        info = inspect_tabular_columns(ds_item.file_path)
        with st.expander("تنظیمات ستون‌ها و نرخ نمونه‌برداری (CSV/TXT)", expanded=(info["inferred_fs"] is None)):
            c1, c2, c3, c4 = st.columns(4)
            time_opts = ["(ندارد)"] + info["columns"]
            def_t = info["time_candidates"][0] if info["time_candidates"] else "(ندارد)"
            t_sel = c1.selectbox("ستون زمان", time_opts, index=time_opts.index(def_t), key=f"{key_prefix}_tcol")
            sig_sel = c2.multiselect(
                "ستون‌های سیگنال",
                info["numeric_columns"],
                default=info["signal_candidates"][:4] or info["numeric_columns"][:1],
                key=f"{key_prefix}_scol",
            )
            lbl_opts = ["(ندارد)"] + info["columns"]
            def_l = info["label_candidates"][0] if info["label_candidates"] else "(ندارد)"
            l_sel = c3.selectbox("ستون برچسب", lbl_opts, index=lbl_opts.index(def_l), key=f"{key_prefix}_lcol")
            default_fs = float(info["inferred_fs"]) if info["inferred_fs"] else (360.0 if mod == "ECG" else 256.0 if mod == "EEG" else 200.0)
            fs_input = c4.number_input(
                "نرخ نمونه‌برداری (Hz)",
                min_value=1.0,
                max_value=20000.0,
                value=default_fs,
                step=1.0,
                key=f"{key_prefix}_fs",
            )
            kwargs = {
                "time_col": None if t_sel == "(ندارد)" else t_sel,
                "signal_cols": sig_sel or None,
                "label_col": None if l_sel == "(ندارد)" else l_sel,
                "user_fs": fs_input if info["inferred_fs"] is None or abs(fs_input - info["inferred_fs"]) > 0.01 else None,
            }

    try:
        loaded = load_signal_file(ds_item.file_path, mod, **kwargs)
    except Exception as exc:
        st.error(f"خطا در بارگذاری فایل: {exc}")
        return None

    for w in loaded.warnings:
        st.warning(w)
    return loaded


def _render_filter_controls(modality: str, fs: float, key_prefix: str) -> FilterConfig:
    """کنترل‌های تعاملی تنظیم فیلترهای دیجیتال متناسب با مدالیته."""
    mod = modality.upper()
    base_cfg = (
        default_ecg_filter_config(fs)
        if mod == "ECG"
        else default_eeg_filter_config(fs)
        if mod == "EEG"
        else default_emg_filter_config(fs)
    )
    nyq = 0.5 * fs
    with st.expander("تنظیمات فیلترگذاری و پیش‌پردازش دیجیتال", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        rm_base = c1.checkbox("حذف رانش خط پایه", value=base_cfg.remove_baseline, key=f"{key_prefix}_rb")
        use_notch = c2.checkbox("فیلتر ناچ برق شهر", value=base_cfg.apply_notch, key=f"{key_prefix}_un")
        notch_hz = c2.selectbox(
            "فرکانس برق شهر (Hz)",
            [50.0, 60.0],
            index=0 if base_cfg.notch_hz == 50.0 else 1,
            key=f"{key_prefix}_nhz",
        )
        bp_low = c3.number_input(
            "حد پایین میان‌گذر (Hz)",
            min_value=0.05,
            max_value=float(max(1.0, nyq * 0.6)),
            value=float(base_cfg.bandpass_low_hz),
            key=f"{key_prefix}_bpl",
        )
        bp_high = c4.number_input(
            "حد بالا میان‌گذر (Hz)",
            min_value=float(bp_low + 0.5),
            max_value=float(max(bp_low + 1.0, nyq * 0.96)),
            value=float(min(base_cfg.bandpass_high_hz, nyq * 0.95)),
            key=f"{key_prefix}_bph",
        )
        rm_art = c1.checkbox("کاهش آرتیفکت ناگهانی (MAD)", value=base_cfg.remove_artifacts, key=f"{key_prefix}_art")
        norm_opt = c3.selectbox("نرمال‌سازی دامنه", ["none", "zscore", "minmax"], index=0, key=f"{key_prefix}_norm")

    return FilterConfig(
        remove_baseline=rm_base,
        baseline_cutoff_hz=base_cfg.baseline_cutoff_hz,
        apply_notch=use_notch and (nyq > notch_hz + 1.0),
        notch_hz=float(notch_hz),
        apply_bandpass=True,
        bandpass_low_hz=float(bp_low),
        bandpass_high_hz=float(bp_high),
        remove_artifacts=rm_art,
        artifact_z_thresh=base_cfg.artifact_z_thresh,
        normalize=(norm_opt != "none"),
        norm_method=norm_opt,
    )


def _render_ai_and_xai_section(ml_cls: Dict[str, Any], dl_cls: Dict[str, Any], key_prefix: str) -> None:
    """نمایش یکپارچه نتایج طبقه‌بندی ML و 1D-CNN همراه با نمودارهای XAI."""
    st.subheader("نتایج طبقه‌بندی هوشمند و توضیح‌پذیری (Explainable AI)")
    c_ml, c_dl = st.columns(2)

    with c_ml:
        if ml_cls.get("available"):
            render_info_panel(
                f"یادگیری ماشین — {ml_cls['model_name_fa']}",
                f"""
                <p><b>الگوی شناسایی‌شده:</b> {ml_cls['predicted_label_fa']}</p>
                <p><b>اطمینان آماری مدل:</b> <span class='ltr-num'>{ml_cls['confidence'] * 100:.1f}%</span> |
                   <b>زمان استنتاج:</b> <span class='ltr-num'>{ml_cls['inference_time_ms']} ms</span></p>
                <p>{ml_cls['xai']['summary_fa']}</p>
                """,
            )
            top_feats = ml_cls["xai"].get("top_features", [])
            if top_feats:
                df_f = pd.DataFrame(top_feats)
                fig_imp = go.Figure(
                    go.Bar(
                        x=df_f["importance"][::-1],
                        y=df_f["label_fa"][::-1],
                        orientation="h",
                        marker_color="#1D4ED8",
                    )
                )
                fig_imp = apply_plotly_theme(fig_imp, f"مهم‌ترین ویژگی‌ها ({ml_cls['xai']['method']})", "اهمیت نسبی", "ویژگی", height=300)
                st.plotly_chart(fig_imp, width="stretch", key=f"{key_prefix}_ml_imp")
        else:
            st.info(ml_cls.get("reason_fa", "مدل ML آموزش داده نشده است."))

    with c_dl:
        if dl_cls.get("available"):
            render_info_panel(
                f"یادگیری عمیق — {dl_cls['model_name_fa']}",
                f"""
                <p><b>الگوی شناسایی‌شده:</b> {dl_cls['predicted_label_fa']}</p>
                <p><b>اطمینان آماری مدل:</b> <span class='ltr-num'>{dl_cls['confidence'] * 100:.1f}%</span> |
                   <b>زمان استنتاج:</b> <span class='ltr-num'>{dl_cls['inference_time_ms']} ms</span></p>
                <p>{dl_cls['xai']['summary_fa']}</p>
                """,
            )
            xai_dl = dl_cls["xai"]
            fig_ig = go.Figure()
            fig_ig.add_trace(
                go.Scatter(
                    x=xai_dl["time_axis"],
                    y=xai_dl["signal_normalized"],
                    name="سیگنال نرمال‌شده",
                    line=dict(color="#134074", width=1.6),
                )
            )
            fig_ig.add_trace(
                go.Scatter(
                    x=xai_dl["time_axis"],
                    y=xai_dl["saliency_norm"],
                    name="اهمیت Integrated Gradients",
                    fill="tozeroy",
                    line=dict(color="#0EA5E9", width=1.2),
                    opacity=0.45,
                )
            )
            fig_ig = apply_plotly_theme(fig_ig, "نقشه برجستگی زمانی 1D-CNN (Integrated Gradients)", "زمان پنجره (ثانیه)", "دامنه / اهمیت", height=300)
            st.plotly_chart(fig_ig, width="stretch", key=f"{key_prefix}_dl_ig")
        else:
            st.info(dl_cls.get("reason_fa", "مدل 1D-CNN آموزش داده نشده است."))


def _save_latest_analysis_and_pdf_button(loaded: LoadedSignal, analysis: Dict[str, Any], ml_cls: Dict[str, Any], dl_cls: Dict[str, Any], key_prefix: str) -> None:
    """ذخیره نتیجه تحلیل در Session State و دکمه صدور فوری گزارش PDF."""
    payload = {"analysis": analysis, "ml_classification": ml_cls, "dl_classification": dl_cls}
    st.session_state["latest_analysis"] = payload
    st.session_state["latest_dataset_info"] = {
        "dataset_name": loaded.dataset_name,
        "file_format": loaded.file_format,
    }
    if st.button("📄 تولید گزارش تحلیلی PDF از همین تحلیل", key=f"{key_prefix}_pdf_btn"):
        pdf_path = generate_persian_pdf_report(payload, st.session_state["latest_dataset_info"])
        st.success(f"گزارش PDF با موفقیت در مسیر {pdf_path.name} ایجاد شد.")
        st.download_button(
            label="⬇️ دانلود فایل PDF گزارش",
            data=pdf_path.read_bytes(),
            file_name=pdf_path.name,
            mime="application/pdf",
            key=f"{key_prefix}_pdf_dl",
        )


def render_ecg_page() -> None:
    """صفحه تخصصی تحلیل سیگنال الکتروکاردیوگرام (ECG)."""
    render_page_header("تحلیل سیگنال ECG", "تشخیص قله‌های R، تحلیل فواصل RR، استخراج ویژگی و طبقه‌بندی آریتمی", badge="Electrocardiography")
    loaded = _select_and_load_signal("ECG", "ecg")
    if loaded is None:
        return

    c1, c2 = st.columns([1.2, 1.0])
    ch_sel = c1.selectbox("کانال مورد بررسی:", loaded.channel_names, key="ecg_ch")
    ml_key = c2.selectbox("مدل یادگیری ماشین:", ["random_forest", "svm", "gradient_boosting"], key="ecg_mlk")
    fs = loaded.sampling_frequency or 360.0
    f_cfg = _render_filter_controls("ECG", fs, "ecg")

    res = analyze_ecg(loaded, channel=ch_sel, filter_cfg=f_cfg)
    feats = res["features"]
    ml_cls = classify_ecg_signal(res["clean_signal"], fs, model_key=ml_key)
    dl_cls = classify_ecg_signal(res["clean_signal"], fs, model_key="cnn_1d")

    render_kpi_row(
        [
            {"title": "ضربان قلب تخمینی", "value": f"{feats['heart_rate_bpm']} BPM", "sub": f"تعداد ضربان: {feats['beat_count']}"},
            {"title": "میانگین فاصله RR", "value": f"{feats['mean_rr_ms']} ms", "sub": f"SDNN: {feats['sdnn_ms']} ms"},
            {"title": "پهنای کمپلکس QRS", "value": f"{feats['qrs_duration_ms']} ms", "sub": f"RMSSD: {feats['rmssd_ms']} ms"},
            {"title": "امتیاز کیفیت سیگنال", "value": f"{res['validation'].quality_score}/100", "sub": res["validation"].quality_label_fa},
        ]
    )

    tab1, tab2, tab3, tab4 = st.tabs(["📈 شکل موج و قله‌های R", "📊 طیف و توزیع RR", "🧬 ویژگی‌ها و یافته‌ها", "🤖 هوش مصنوعی و XAI"])
    with tab1:
        st.plotly_chart(
            plot_signal_comparison(res["time_axis"], res["raw_signal"], res["clean_signal"], f"مقایسه ECG خام و فیلترشده (کانال {ch_sel}) و قله‌های R", "mV", r_peaks=res["r_peaks"]),
            width="stretch",
        )
    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(plot_psd_comparison(res["psd_raw"], res["psd_clean"], max_freq_hz=min(65.0, fs * 0.49)), width="stretch")
        with col_b:
            rr = res["rr_intervals_ms"]
            fig_rr = go.Figure(go.Histogram(x=rr, nbinsx=15, marker_color="#1D4ED8"))
            fig_rr = apply_plotly_theme(fig_rr, "توزیع فواصل RR (میلی‌ثانیه)", "فاصله RR (ms)", "تعداد", height=330)
            st.plotly_chart(fig_rr, width="stretch")
    with tab3:
        df_f = pd.DataFrame(
            [{"ویژگی": res["feature_labels_fa"].get(k, k), "مقدار": v} for k, v in feats.items()]
        )
        st.dataframe(df_f, width="stretch", hide_index=True)
        for obs in res["findings_fa"]:
            st.markdown(f"- {obs}")
    with tab4:
        _render_ai_and_xai_section(ml_cls, dl_cls, "ecg")

    _save_latest_analysis_and_pdf_button(loaded, res, ml_cls, dl_cls, "ecg")
    render_disclaimer(res["disclaimer_fa"])


def render_eeg_page() -> None:
    """صفحه تخصصی تحلیل سیگنال الکتروانسفالوگرام (EEG)."""
    render_page_header("تحلیل سیگنال EEG", "تجزیه باندهای مغزی Delta تا Gamma، تحلیل زمان-فرکانس و ارزیابی چندکاناله", badge="Electroencephalography")
    loaded = _select_and_load_signal("EEG", "eeg")
    if loaded is None:
        return

    c1, c2 = st.columns([1.2, 1.0])
    ch_sel = c1.selectbox("کانال EEG مورد بررسی:", loaded.channel_names, key="eeg_ch")
    ml_key = c2.selectbox("مدل یادگیری ماشین:", ["random_forest", "svm", "gradient_boosting"], key="eeg_mlk")
    fs = loaded.sampling_frequency or 256.0
    f_cfg = _render_filter_controls("EEG", fs, "eeg")

    res = analyze_eeg(loaded, channel=ch_sel, filter_cfg=f_cfg)
    feats = res["features"]
    ml_cls = classify_eeg_signal(res["clean_signal"], fs, model_key=ml_key)
    dl_cls = classify_eeg_signal(res["clean_signal"], fs, model_key="cnn_1d")

    render_kpi_row(
        [
            {"title": "باند فرکانسی غالب", "value": res["dominant_band"], "sub": f"سهم: {res['rel_powers'][res['dominant_band']]}%"},
            {"title": "توان نسبی Alpha", "value": f"{feats['alpha_rel_pct']}%", "sub": f"نسبت Alpha/Theta: {feats['alpha_theta_ratio']}"},
            {"title": "آنتروپی طیفی", "value": str(feats["spectral_entropy"]), "sub": f"تحرک هیورث: {feats['hjorth_mobility']}"},
            {"title": "امتیاز کیفیت سیگنال", "value": f"{res['validation'].quality_score}/100", "sub": f"تعداد کانال: {loaded.n_channels}"},
        ]
    )

    tab1, tab2, tab3, tab4 = st.tabs(["📈 شکل موج و باندها", "🌈 طیف زمان-فرکانس", "🧠 مقایسه چندکاناله و ویژگی‌ها", "🤖 هوش مصنوعی و XAI"])
    with tab1:
        st.plotly_chart(
            plot_signal_comparison(res["time_axis"], res["raw_signal"], res["clean_signal"], f"سیگنال EEG خام و فیلترشده (کانال {ch_sel})", "µV"),
            width="stretch",
        )
        bands = list(res["rel_powers"].keys())
        vals = list(res["rel_powers"].values())
        fig_b = go.Figure(go.Bar(x=bands, y=vals, marker_color=["#0B2545", "#134074", "#1D4ED8", "#0EA5E9", "#38BDF8"], text=[f"{v}%" for v in vals], textposition="auto"))
        fig_b = apply_plotly_theme(fig_b, "توزیع توان نسبی باندهای فرکانسی مغز (%)", "باند فرکانسی", "سهم توان (%)", height=320)
        st.plotly_chart(fig_b, width="stretch")
    with tab2:
        c_psd, c_stft = st.columns(2)
        with c_psd:
            st.plotly_chart(plot_psd_comparison(res["psd_raw"], res["psd_clean"], max_freq_hz=min(48.0, fs * 0.49)), width="stretch")
        with c_stft:
            t_tf, f_tf, tf_pwr = res["spectrogram"]
            fig_tf = go.Figure(
                go.Heatmap(
                    x=t_tf,
                    y=f_tf,
                    z=10.0 * np.log10(np.maximum(tf_pwr, 1e-12)),
                    colorscale="Viridis",
                )
            )
            fig_tf = apply_plotly_theme(fig_tf, "طیف زمان-فرکانس (STFT Spectrogram - dB)", "زمان (ثانیه)", "فرکانس (Hz)", height=330)
            st.plotly_chart(fig_tf, width="stretch")
    with tab3:
        if res["channel_summaries"]:
            st.markdown("**خلاصه چندکاناله EEG:**")
            st.dataframe(pd.DataFrame(res["channel_summaries"]), width="stretch", hide_index=True)
        if res["annotations"]:
            st.markdown("**برچسب‌ها / رویدادهای ثبت‌شده در فایل:**")
            st.dataframe(pd.DataFrame(res["annotations"]), width="stretch", hide_index=True)
        df_f = pd.DataFrame([{"ویژگی": res["feature_labels_fa"].get(k, k), "مقدار": v} for k, v in feats.items()])
        st.dataframe(df_f, width="stretch", hide_index=True)
    with tab4:
        _render_ai_and_xai_section(ml_cls, dl_cls, "eeg")

    _save_latest_analysis_and_pdf_button(loaded, res, ml_cls, dl_cls, "eeg")
    render_disclaimer(res["disclaimer_fa"])


def render_emg_page() -> None:
    """صفحه تخصصی تحلیل سیگنال الکترومیوگرام (EMG)."""
    render_page_header("تحلیل سیگنال EMG", "فیلترگذاری، یکسوسازی، استخراج پوش عضلانی و طبقه‌بندی فعالیت‌های حرکتی", badge="Electromyography")
    loaded = _select_and_load_signal("EMG", "emg")
    if loaded is None:
        return

    c1, c2 = st.columns([1.2, 1.0])
    ch_sel = c1.selectbox("کانال عضله مورد بررسی:", loaded.channel_names, key="emg_ch")
    ml_key = c2.selectbox("مدل یادگیری ماشین:", ["random_forest", "svm", "gradient_boosting"], key="emg_mlk")
    fs = loaded.sampling_frequency or 200.0
    f_cfg = _render_filter_controls("EMG", fs, "emg")

    res = analyze_emg(loaded, channel=ch_sel, filter_cfg=f_cfg)
    feats = res["features"]
    ml_cls = classify_emg_signal(res["clean_signal"], fs, model_key=ml_key)
    dl_cls = classify_emg_signal(res["clean_signal"], fs, model_key="cnn_1d")

    render_kpi_row(
        [
            {"title": "مقدار مؤثر (RMS)", "value": str(feats["rms"]), "sub": f"MAV: {feats['mav']}"},
            {"title": "زمان فعالیت فعال عضله", "value": f"{feats['active_contraction_pct']}%", "sub": f"IEMG: {feats['iemg']}"},
            {"title": "فرکانس میانه طیف (MDF)", "value": f"{feats['median_frequency_hz']} Hz", "sub": f"MNF: {feats['mean_frequency_hz']} Hz"},
            {"title": "امتیاز کیفیت سیگنال", "value": f"{res['validation'].quality_score}/100", "sub": res["validation"].quality_label_fa},
        ]
    )

    tab1, tab2, tab3, tab4 = st.tabs(["📈 شکل موج و پوش عضلانی", "📊 طیف توان و کانال‌ها", "🧬 ویژگی‌های استخراج‌شده", "🤖 هوش مصنوعی و XAI"])
    with tab1:
        st.plotly_chart(
            plot_signal_comparison(res["time_axis"], res["raw_signal"], res["clean_signal"], f"مقایسه EMG خام و فیلترشده (کانال {ch_sel})", "mV"),
            width="stretch",
        )
        n = min(len(res["time_axis"]), 3600)
        fig_env = go.Figure()
        fig_env.add_trace(go.Scatter(x=res["time_axis"][:n], y=res["rectified_signal"][:n], name="سیگنال یکسوشده |EMG|", line=dict(color="#94A3B8", width=1.0)))
        fig_env.add_trace(go.Scatter(x=res["time_axis"][:n], y=res["envelope_signal"][:n], name="پوش خطی عضله (Envelope)", line=dict(color="#DC2626", width=2.2)))
        fig_env = apply_plotly_theme(fig_env, "یکسوسازی تمام‌موج و پوش خطی انقباض عضلانی", "زمان (ثانیه)", "دامنه یکسوشده", height=320)
        st.plotly_chart(fig_env, width="stretch")
    with tab2:
        c_a, c_b = st.columns(2)
        with c_a:
            st.plotly_chart(plot_psd_comparison(res["psd_raw"], res["psd_clean"], max_freq_hz=min(480.0, fs * 0.49)), width="stretch")
        with c_b:
            df_ch = pd.DataFrame(res["channel_rms"])
            fig_ch = go.Figure(go.Bar(x=df_ch["channel"], y=df_ch["rms"], marker_color="#059669"))
            fig_ch = apply_plotly_theme(fig_ch, "مقایسه سطح فعالیت (RMS) در کانال‌های عضلانی", "کانال", "RMS", height=330)
            st.plotly_chart(fig_ch, width="stretch")
    with tab3:
        df_f = pd.DataFrame([{"ویژگی": res["feature_labels_fa"].get(k, k), "مقدار": v} for k, v in feats.items()])
        st.dataframe(df_f, width="stretch", hide_index=True)
        for obs in res["findings_fa"]:
            st.markdown(f"- {obs}")
    with tab4:
        _render_ai_and_xai_section(ml_cls, dl_cls, "emg")

    _save_latest_analysis_and_pdf_button(loaded, res, ml_cls, dl_cls, "emg")
    render_disclaimer(res["disclaimer_fa"])


def render_pipeline_page() -> None:
    """صفحه اختصاصی پایپ‌لاین ۱۱ مرحله‌ای پردازش سیگنال با مقایسه گام‌به‌گام."""
    render_page_header(
        "پردازش سیگنال — پایپ‌لاین ۱۱ مرحله‌ای",
        "مشاهده تمام مراحل از دریافت سیگنال تا تولید گزارش همراه با خروجی‌های میانی و کنترل فیلترها",
        badge="11-Stage Visual Pipeline",
    )

    c1, c2 = st.columns([1.0, 1.5])
    mod = c1.selectbox("انتخاب نوع سیگنال:", ["ECG", "EEG", "EMG"], key="pipe_mod")
    datasets = [d for d in scan_datasets(mod) if d.is_valid_bundle]
    if not datasets:
        st.warning(f"دیتاستی برای {mod} یافت نشد.")
        return

    ds_map = {f"{d.name} ({d.file_format})": d for d in datasets}
    sel_ds = c2.selectbox("انتخاب فایل سیگنال:", list(ds_map.keys()), key="pipe_ds")
    ds_item = ds_map[sel_ds]

    loaded = load_signal_file(ds_item.file_path, mod)
    fs = loaded.sampling_frequency or (360.0 if mod == "ECG" else 256.0 if mod == "EEG" else 200.0)
    f_cfg = _render_filter_controls(mod, fs, "pipe")
    ch_sel = st.selectbox("کانال ورودی پایپ‌لاین:", loaded.channel_names, key="pipe_ch")

    pipe_out = run_full_11_stage_pipeline(loaded, channel=ch_sel, filter_cfg=f_cfg)
    stages = pipe_out["pipeline_stages"]
    st.session_state["latest_analysis"] = pipe_out
    st.session_state["latest_dataset_info"] = {"dataset_name": loaded.dataset_name, "file_format": loaded.file_format}

    # Overview table of all 11 stages
    overview = [{"مرحله": s["stage_num"], "عنوان مرحله": s["title_fa"], "الگوریتم": s["algorithm"], "وضعیت": s["status"]} for s in stages]
    st.dataframe(pd.DataFrame(overview), width="stretch", hide_index=True)

    stage_idx = st.slider("انتخاب شماره مرحله برای مشاهده جزئیات ورودی/خروجی:", 1, 11, 4, key="pipe_stage_slider")
    st_info = stages[stage_idx - 1]
    render_info_panel(
        f"مرحله {st_info['stage_num']}: {st_info['title_fa']} ({st_info['status']})",
        f"<p><b>الگوریتم:</b> <span class='ltr-num'>{st_info['algorithm']}</span></p><p>{st_info['explanation_fa']}</p>",
    )

    m_cols = st.columns(max(1, len(st_info["metrics"])))
    for col, (mk, mv) in zip(m_cols, st_info["metrics"].items()):
        col.metric(label=str(mk), value=str(mv))

    t_axis = pipe_out["analysis"]["time_axis"]
    st.plotly_chart(
        plot_signal_comparison(
            t_axis,
            st_info["input_signal"],
            st_info["output_signal"],
            f"مقایسه ورودی و خروجی مرحله {st_info['stage_num']} ({st_info['title_fa']})",
            y_unit="Amplitude",
        ),
        width="stretch",
    )
