"""صفحات مدیریت دیتاست‌ها، آموزش مدل‌های هوش مصنوعی، ارزیابی عملکرد و گزارش‌های تحلیلی."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import RAW_ECG_DIR, RAW_EEG_DIR, RAW_EMG_DIR, REPORTS_DIR
from core.analysis_engine import get_models_status_summary, run_full_11_stage_pipeline
from core.dataset_manager import (
    delete_dataset_bundle,
    download_physionet_chbmit_record,
    download_physionet_mitdb_record,
    load_manifest,
    scan_datasets,
)
from core.signal_loader import inspect_tabular_columns, load_signal_file
from core.signal_validator import validate_signal
from modules.deep_learning.cnn_1d import train_1d_cnn
from modules.machine_learning.dataset_builder import build_labeled_windows
from modules.machine_learning.trainer import train_ml_models
from modules.reporting.pdf_generator import generate_persian_pdf_report
from ui.components import (
    apply_plotly_theme,
    plot_confusion_matrix,
    render_disclaimer,
    render_info_panel,
    render_page_header,
)


def render_datasets_page() -> None:
    """صفحه مدیریت دیتاست‌ها: پویش پوشه‌ها، راهنمای دانلود، دانلود خودکار اختیاری و واردکننده CSV."""
    render_page_header(
        "مدیریت دیتاست‌ها",
        "شناسایی خودکار فرمت‌های WFDB، EDF/BDF، CSV/TXT/ARFF، بررسی کیفیت و راهنمای دریافت دیتاست‌های رسمی",
        badge="Dataset Manager",
    )

    tab_scan, tab_download, tab_csv = st.tabs(["📂 دیتاست‌های موجود، بازرسی و حذف", "🌐 دیتاست‌های رسمی و دانلود", "📥 واردکردن / آپلود دیتاست"])

    with tab_scan:
        mod_filter = st.selectbox("فیلتر مدالیته:", ["همه", "ECG", "EEG", "EMG"], key="ds_mod_f")
        items = scan_datasets(None if mod_filter == "همه" else mod_filter)
        if items:
            df_ds = pd.DataFrame(
                [
                    {
                        "نام": d.name,
                        "مدالیته": d.modality,
                        "منبع": "نمونه (Sample)" if d.source_folder == "sample" else "خام کاربر (Raw)",
                        "فرمت": d.file_format,
                        "حجم (KB)": d.size_kb,
                        "فایل‌های مرتبط": ", ".join(d.associated_files),
                        "وضعیت": "معتبر" if d.is_valid_bundle else "نیازمند بررسی",
                        "توضیحات": d.bundle_notes,
                    }
                    for d in items
                ]
            )
            st.dataframe(df_ds, width="stretch", hide_index=True)

            valid_items = [d for d in items if d.is_valid_bundle]
            if valid_items:
                sel_name = st.selectbox("انتخاب دیتاست برای بازرسی علمی:", [f"{d.modality} | {d.name} ({d.file_format})" for d in valid_items], key="ds_inspect_sel")
                idx = [f"{d.modality} | {d.name} ({d.file_format})" for d in valid_items].index(sel_name)
                chosen = valid_items[idx]
                if st.button("🔍 بازرسی متادیتا و اعتبارسنجی کیفیت", type="primary", key="ds_inspect_btn"):
                    sig = load_signal_file(chosen.file_path, chosen.modality)
                    val = validate_signal(sig)
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("تعداد کانال", sig.n_channels)
                    c2.metric("نرخ نمونه‌برداری (Hz)", sig.sampling_frequency or "نامشخص")
                    c3.metric("مدت زمان (ثانیه)", round(sig.duration_sec or 0.0, 2))
                    c4.metric("امتیاز کیفیت", f"{val.quality_score}/100")
                    st.write(f"**تعداد کل نمونه‌ها:** {sig.n_samples} | **مقادیر گمشده:** {val.missing_count} | **SNR تخمینی:** {val.estimated_snr_db} dB")
                    if sig.annotations:
                        st.markdown("**برچسب‌های شناسایی‌شده:**")
                        st.dataframe(pd.DataFrame(sig.annotations[:20]), width="stretch", hide_index=True)
                    if val.issues_fa:
                        for iss in val.issues_fa:
                            st.warning(iss)
                    preview_df = pd.DataFrame(sig.signals[:200], columns=sig.channel_names)
                    st.dataframe(preview_df.head(15), width="stretch")

            st.divider()
            st.subheader("🗑️ حذف دیتاست")
            del_labels = [
                f"[{'نمونه' if d.source_folder == 'sample' else 'خام'}] {d.modality} | {d.name} ({d.file_format})"
                for d in items
            ]
            del_sel = st.selectbox("انتخاب دیتاست برای حذف از سامانه:", del_labels, key="ds_delete_sel")
            del_target = items[del_labels.index(del_sel)]
            st.caption(f"فایل‌های مرتبطی که حذف می‌شوند: {', '.join(f for f in del_target.associated_files if not f.endswith('-summary.txt'))}")
            confirm_del = st.checkbox("تأیید می‌کنم که این دیتاست به صورت دائمی حذف شود.", key="ds_delete_confirm")
            if st.button("🗑️ حذف دیتاست انتخاب‌شده", key="ds_delete_btn", disabled=not confirm_del):
                removed = delete_dataset_bundle(del_target)
                st.success(f"فایل‌های زیر با موفقیت حذف شدند: {', '.join(removed)}")
                st.rerun()
        else:
            st.info("هیچ دیتاستی یافت نشد.")

    with tab_download:
        manifest = load_manifest()
        for entry in manifest.get("datasets", []):
            render_info_panel(
                f"{entry['signal_type']} — {entry['name_fa']} ({entry['name']})",
                f"""
                <p><b>نشانی رسمی:</b> <a href="{entry['source_url']}" target="_blank">{entry['source_url']}</a></p>
                <p><b>فرمت‌های واقعی:</b> <span class='ltr-num'>{', '.join(entry['file_formats'])}</span> |
                   <b>نرخ نمونه‌برداری:</b> <span class='ltr-num'>{entry['sampling_frequency_hz']} Hz</span> |
                   <b>تعداد کانال:</b> <span class='ltr-num'>{entry['num_channels']}</span></p>
                <p><b>مجوز:</b> {entry['license']}</p>
                <p><b>مسیر قرارگیری در پروژه:</b> <code class='ltr-num'>{entry['local_directory']}</code></p>
                <p>{entry['notes_fa']}</p>
                """,
            )

        st.subheader("دریافت خودکار اختیاری نمونه واقعی از PhysioNet")
        c1, c2 = st.columns(2)
        with c1:
            rec_id = st.selectbox("انتخاب شماره رکورد MIT-BIH (ECG):", ["100", "101", "103", "105", "118"], key="dl_mit_rec")
            if st.button("⬇️ دانلود رکورد واقعی MIT-BIH", key="dl_mit_btn"):
                pbar = st.progress(0.0, text="در حال شروع دانلود...")
                res = download_physionet_mitdb_record(rec_id, progress_cb=lambda p, m: pbar.progress(p, text=m))
                if res["status"] in {"downloaded", "exists"}:
                    st.success(res["message_fa"])
                else:
                    st.error(res["message_fa"])
        with c2:
            if st.button("⬇️ دانلود رکورد واقعی CHB-MIT (chb01_03.edf)", key="dl_chb_btn"):
                pbar2 = st.progress(0.0, text="در حال ارتباط با PhysioNet...")
                res2 = download_physionet_chbmit_record(progress_cb=lambda p, m: pbar2.progress(p, text=m))
                if res2["status"] in {"downloaded", "exists"}:
                    st.success(res2["message_fa"])
                else:
                    st.error(res2["message_fa"])

        render_info_panel(
            "راهنمای گام‌به‌گام قرارگیری دستی فایل‌ها در ویندوز",
            f"""
            <ol>
                <li>برای ECG (مانند MIT-BIH): فایل‌های هم‌نام <code class='ltr-num'>.hea</code>، <code class='ltr-num'>.dat</code> و <code class='ltr-num'>.atr</code> را در <code class='ltr-num'>{RAW_ECG_DIR}</code> قرار دهید.</li>
                <li>برای EEG (مانند CHB-MIT): فایل‌های <code class='ltr-num'>.edf</code> همراه با <code class='ltr-num'>summary.txt</code> یا <code class='ltr-num'>.seizures</code> را در <code class='ltr-num'>{RAW_EEG_DIR}</code> کپی کنید.</li>
                <li>برای EMG (مانند UCI EMG Gestures): فایل‌های <code class='ltr-num'>.txt</code> یا <code class='ltr-num'>.csv</code> استخراج‌شده از آرشیو زیپ را در <code class='ltr-num'>{RAW_EMG_DIR}</code> بگذارید.</li>
            </ol>
            """,
        )

    with tab_csv:
        st.markdown(
            "می‌توانید فایل‌های **CSV / TXT / ARFF** و همچنین فایل‌های استاندارد **EDF / BDF** یا مجموعه فایل‌های **WFDB (.hea, .dat, .atr)** را مستقیماً آپلود و در `datasets/raw/` ذخیره کنید:"
        )
        mod_csv = st.selectbox("مدالیته دیتاست:", ["ECG", "EEG", "EMG"], key="csv_mod")
        uploaded_files = st.file_uploader(
            "انتخاب فایل یا فایل‌های دیتاست (برای WFDB هر دو/سه فایل .hea، .dat، .atr را هم‌زمان انتخاب کنید)",
            type=["csv", "txt", "arff", "edf", "bdf", "hea", "dat", "atr"],
            accept_multiple_files=True,
            key="csv_up",
        )
        if uploaded_files:
            target_dir = RAW_ECG_DIR if mod_csv == "ECG" else RAW_EEG_DIR if mod_csv == "EEG" else RAW_EMG_DIR
            target_dir.mkdir(parents=True, exist_ok=True)
            first_ext = Path(uploaded_files[0].name).suffix.lower()

            if len(uploaded_files) == 1 and first_ext in {".csv", ".txt", ".arff"}:
                uploaded = uploaded_files[0]
                with tempfile.NamedTemporaryFile(delete=False, suffix=first_ext) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name
                info = inspect_tabular_columns(tmp_path)
                st.markdown("**پیش‌نمایش ۱۰ سطر اول فایل:**")
                st.dataframe(info["preview_df"], width="stretch")
                c1, c2, c3, c4 = st.columns(4)
                t_col = c1.selectbox("ستون زمان:", ["(ندارد)"] + info["columns"], key="up_t")
                s_cols = c2.multiselect("ستون‌های سیگنال:", info["numeric_columns"], default=info["signal_candidates"][:2], key="up_s")
                l_col = c3.selectbox("ستون برچسب:", ["(ندارد)"] + info["columns"], key="up_l")
                fs_val = c4.number_input(
                    "نرخ نمونه‌برداری (Hz):",
                    min_value=1.0,
                    max_value=20000.0,
                    value=float(info["inferred_fs"]) if info["inferred_fs"] else 250.0,
                    key="up_fs",
                )
                if st.button("✅ اعتبارسنجی و ذخیره در datasets/raw/", type="primary", key="up_save"):
                    dest = target_dir / uploaded.name
                    dest.write_bytes(uploaded.getvalue())
                    sig = load_signal_file(
                        dest,
                        mod_csv,
                        time_col=None if t_col == "(ندارد)" else t_col,
                        signal_cols=s_cols or None,
                        label_col=None if l_col == "(ندارد)" else l_col,
                        user_fs=fs_val,
                    )
                    val = validate_signal(sig)
                    st.success(f"فایل در {dest.name} ذخیره شد. امتیاز کیفیت: {val.quality_score}/100 ({val.quality_label_fa})")
            else:
                st.write("**فایل‌های انتخاب‌شده برای ذخیره:**", [f.name for f in uploaded_files])
                if st.button("✅ ذخیره فایل‌ها و اعتبارسنجی در datasets/raw/", type="primary", key="up_save_multi"):
                    saved_paths: list[Path] = []
                    for uf in uploaded_files:
                        dest = target_dir / uf.name
                        dest.write_bytes(uf.getvalue())
                        saved_paths.append(dest)
                    # Try loading primary readable file (.hea or .edf/.bdf or tabular)
                    primary = next(
                        (p for p in saved_paths if p.suffix.lower() in {".hea", ".edf", ".bdf", ".csv", ".txt", ".arff"}),
                        saved_paths[0],
                    )
                    try:
                        sig = load_signal_file(primary, mod_csv)
                        val = validate_signal(sig)
                        st.success(
                            f"تعداد {len(saved_paths)} فایل ذخیره شد و رکورد {primary.name} اعتبارسنجی گردید. امتیاز کیفیت: {val.quality_score}/100"
                        )
                    except Exception as exc:
                        st.warning(f"فایل‌ها ذخیره شدند اما بررسی خودکار با هشدار مواجه شد: {exc}")


def render_ai_models_page() -> None:
    """صفحه آموزش مستقل مدل‌های ML (RF, SVM, GB) و DL (1D-CNN PyTorch) برای هر مدالیته."""
    render_page_header(
        "مدل‌های هوش مصنوعی (ML و 1D-CNN)",
        "آموزش مستقل مدل‌های یادگیری ماشین و شبکه عصبی کانولوشنی یک‌بعدی برای ECG، EEG و EMG بدون نشت داده",
        badge="Hybrid AI Engine",
    )

    c1, c2 = st.columns([1.0, 1.5])
    mod = c1.selectbox("انتخاب مدالیته جهت آموزش مدل اختصاصی:", ["ECG", "EEG", "EMG"], key="train_mod")
    datasets = [d for d in scan_datasets(mod) if d.is_valid_bundle]
    if not datasets:
        st.warning("دیتاست معتبری یافت نشد.")
        return

    ds_map = {f"[{'نمونه' if d.source_folder == 'sample' else 'خام'}] {d.name} ({d.file_format})": d for d in datasets}
    sel_ds = c2.selectbox("انتخاب دیتاست برچسب‌دار برای آموزش:", list(ds_map.keys()), key="train_ds")
    ds_item = ds_map[sel_ds]

    p1, p2, p3 = st.columns(3)
    def_win = 2.0 if mod in {"ECG", "EEG"} else 0.5
    win_sec = p1.number_input("طول پنجره زمانی (ثانیه):", min_value=0.25, max_value=10.0, value=def_win, step=0.25, key="tr_win")
    overlap = p2.slider("همپوشانی پنجره‌ها (Overlap):", 0.0, 0.75, 0.5, step=0.25, key="tr_ov")
    epochs = p3.slider("تعداد دور آموزش 1D-CNN (Epochs):", 10, 60, 30, step=5, key="tr_ep")

    if st.button("🚀 شروع آموزش مدل‌های ML و 1D-CNN", type="primary", key="train_go"):
        try:
            with st.spinner("در حال بارگذاری، بخش‌بندی ضد نشت داده و آموزش مدل‌ها..."):
                loaded = load_signal_file(ds_item.file_path, mod)
                prep_ds = build_labeled_windows(loaded, window_sec=float(win_sec), overlap=float(overlap))
                ml_res = train_ml_models(prep_ds)
                dl_res = train_1d_cnn(prep_ds, epochs=int(epochs))

            st.success(
                f"آموزش مدل‌های {mod} با موفقیت انجام شد! استراتژی تقسیم: {ml_res['split_strategy']} | تعداد کل پنجره‌ها: {ml_res['n_windows']}"
            )
            st.write("**توزیع کلاس‌ها:**", prep_ds.class_counts)

            rows = []
            for mk, mv in ml_res["models"].items():
                rows.append(
                    {
                        "مدل": mv["model_name_fa"],
                        "Accuracy": mv["accuracy"],
                        "Precision": mv["precision_macro"],
                        "Recall": mv["recall_macro"],
                        "F1-Macro": mv["f1_macro"],
                        "ROC-AUC": mv["roc_auc"],
                        "زمان آموزش (s)": mv["train_time_sec"],
                    }
                )
            rows.append(
                {
                    "مدل": dl_res["model_name_fa"],
                    "Accuracy": dl_res["accuracy"],
                    "Precision": dl_res["precision_macro"],
                    "Recall": dl_res["recall_macro"],
                    "F1-Macro": dl_res["f1_macro"],
                    "ROC-AUC": dl_res["roc_auc"],
                    "زمان آموزش (s)": dl_res["train_time_sec"],
                }
            )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"امکان آموزش روی این فایل وجود نداشت: {exc}")

    render_disclaimer("دقت‌های گزارش‌شده مربوط به ارزیابی بر روی داده‌های آزمون همین دیتاست است و به صورت مستقل برای هر مدالیته ذخیره می‌شود.")


def render_evaluation_page() -> None:
    """صفحه مقایسه و ارزیابی عملکرد مدل‌های آموزش‌دیده."""
    render_page_header(
        "ارزیابی عملکرد مدل‌ها",
        "مقایسه معیارهای Accuracy، Precision، Recall، F1-Score، ROC-AUC و ماتریس درهم‌ریختگی",
        badge="Model Evaluation",
    )

    summary = get_models_status_summary()
    mod = st.selectbox("انتخاب مدالیته برای مشاهده نتایج ارزیابی:", ["ECG", "EEG", "EMG"], key="eval_mod")
    info = summary[mod]

    if not info["ml_available"] and not info["dl_available"]:
        st.warning(f"هنوز مدلی برای {mod} آموزش داده نشده است. لطفاً ابتدا در صفحه «مدل‌های هوش مصنوعی» آموزش را اجرا کنید.")
        return

    all_models = dict(info.get("ml_metrics", {}))
    if info.get("dl_available"):
        all_models["cnn_1d"] = info["dl_metrics"]

    rows = []
    for mk, mv in all_models.items():
        rows.append(
            {
                "کلید مدل": mk,
                "نام مدل": mv.get("model_name_fa", mk),
                "استراتژی تقسیم": mv.get("split_strategy", "-"),
                "نمونه آموزش": mv.get("n_train", 0),
                "نمونه آزمون": mv.get("n_test", 0),
                "Accuracy": mv.get("accuracy", 0.0),
                "Precision (Macro)": mv.get("precision_macro", 0.0),
                "Recall (Macro)": mv.get("recall_macro", 0.0),
                "F1-Macro": mv.get("f1_macro", 0.0),
                "ROC-AUC": mv.get("roc_auc", "-"),
                "زمان آموزش (s)": mv.get("train_time_sec", 0.0),
                "زمان استنتاج (ms)": mv.get("inference_time_ms_per_sample", 0.0),
            }
        )
    df_eval = pd.DataFrame(rows)
    st.dataframe(df_eval, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_bar = go.Figure()
        for metric_col, clr in [("Accuracy", "#1D4ED8"), ("Precision (Macro)", "#0EA5E9"), ("Recall (Macro)", "#134074"), ("F1-Macro", "#059669")]:
            fig_bar.add_trace(go.Bar(x=df_eval["کلید مدل"], y=df_eval[metric_col], name=metric_col, marker_color=clr))
        fig_bar.update_layout(barmode="group", yaxis_range=[0, 1.08])
        fig_bar = apply_plotly_theme(fig_bar, f"مقایسه معیارهای عملکرد مدل‌ها ({mod})", "مدل", "مقدار (0–1)", height=350)
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        sel_m = st.selectbox("انتخاب مدل برای ماتریس درهم‌ریختگی:", list(all_models.keys()), key="eval_cm_sel")
        mv = all_models[sel_m]
        st.plotly_chart(
            plot_confusion_matrix(mv["confusion_matrix"], mv["classes"], f"ماتریس درهم‌ریختگی — {mv.get('model_name_fa', sel_m)}"),
            width="stretch",
        )

    if info.get("dl_available") and info["dl_metrics"].get("loss_history"):
        loss_h = info["dl_metrics"]["loss_history"]
        fig_loss = go.Figure(go.Scatter(x=list(range(1, len(loss_h) + 1)), y=loss_h, mode="lines+markers", line=dict(color="#DC2626", width=2)))
        fig_loss = apply_plotly_theme(fig_loss, f"منحنی کاهش خطای آموزش 1D-CNN ({mod})", "دوره آموزش (Epoch)", "Cross-Entropy Loss", height=290)
        st.plotly_chart(fig_loss, width="stretch")


def render_reports_page() -> None:
    """صفحه تولید و دانلود گزارش‌های تحلیلی PDF فارسی."""
    render_page_header(
        "گزارش‌های تحلیلی (PDF فارسی)",
        "تولید گزارش جامع شامل نمودارهای سیگنال، ویژگی‌ها، نتایج هوش مصنوعی، XAI و محدودیت‌های علمی",
        badge="ReportLab Persian PDF",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("تولید گزارش از تحلیل جدید")
        mod = st.selectbox("مدالیته:", ["ECG", "EEG", "EMG"], key="rep_mod")
        datasets = [d for d in scan_datasets(mod) if d.is_valid_bundle]
        if datasets:
            ds_map = {f"{d.name} ({d.file_format})": d for d in datasets}
            sel_ds = st.selectbox("دیتاست:", list(ds_map.keys()), key="rep_ds")
            if st.button("📄 اجرای تحلیل و تولید PDF فارسی", type="primary", key="rep_gen_btn"):
                with st.spinner("در حال تحلیل سیگنال و ساخت فایل PDF فارسی..."):
                    ds_item = ds_map[sel_ds]
                    loaded = load_signal_file(ds_item.file_path, mod)
                    pipe_out = run_full_11_stage_pipeline(loaded)
                    pdf_path = generate_persian_pdf_report(
                        pipe_out,
                        {"dataset_name": loaded.dataset_name, "file_format": loaded.file_format},
                    )
                st.success(f"گزارش با موفقیت تولید شد: {pdf_path.name}")
                st.download_button(
                    "⬇️ دانلود گزارش جدید",
                    data=pdf_path.read_bytes(),
                    file_name=pdf_path.name,
                    mime="application/pdf",
                    key="rep_dl_new",
                )

    with c2:
        st.subheader("فهرست گزارش‌های PDF ذخیره‌شده")
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        pdfs = sorted(REPORTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
        if pdfs:
            for idx, p in enumerate(pdfs[:10]):
                col_a, col_b = st.columns([2.2, 1.0])
                col_a.write(f"📄 **{p.name}** ({round(p.stat().st_size / 1024.0, 1)} KB)")
                col_b.download_button(
                    "دانلود",
                    data=p.read_bytes(),
                    file_name=p.name,
                    mime="application/pdf",
                    key=f"rep_hist_dl_{idx}",
                )
        else:
            st.info("هنوز گزارشی در پوشه reports/ ذخیره نشده است.")
