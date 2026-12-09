"""موتور تولید گزارش تحلیلی PDF فارسی با فونت محلی Vazirmatn و نمودارهای علمی."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config.settings import APP_TITLE, FONT_FILES, REPORTS_DIR
from modules.reporting.persian_text import fa_mpl, fa_shape, get_matplotlib_font


_FONTS_REGISTERED = False


def _register_persian_fonts() -> tuple[str, str]:
    global _FONTS_REGISTERED
    if not _FONTS_REGISTERED:
        reg_path = FONT_FILES["regular"]
        bold_path = FONT_FILES["bold"]
        if reg_path.exists():
            pdfmetrics.registerFont(TTFont("Vazir", str(reg_path)))
        if bold_path.exists():
            pdfmetrics.registerFont(TTFont("VazirBold", str(bold_path)))
        _FONTS_REGISTERED = True
    reg_name = "Vazir" if "Vazir" in pdfmetrics.getRegisteredFontNames() else "Helvetica"
    bold_name = "VazirBold" if "VazirBold" in pdfmetrics.getRegisteredFontNames() else reg_name
    return reg_name, bold_name


def _build_signal_plot_png(analysis: Dict[str, Any]) -> bytes:
    """ایجاد نمودار مقایسه سیگنال خام و پردازش‌شده به همراه طیف توان (PSD) برای درج در PDF."""
    font_prop = get_matplotlib_font()
    t = np.asarray(analysis["time_axis"], dtype=np.float64)
    raw = np.asarray(analysis["raw_signal"], dtype=np.float64)
    clean = np.asarray(analysis["clean_signal"], dtype=np.float64)
    fs = analysis["sampling_frequency"]

    # Show up to first 10 seconds for clear waveform readability
    max_n = min(len(t), int(fs * 10.0))
    t_v = t[:max_n]
    raw_v = raw[:max_n]
    clean_v = clean[:max_n]

    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.6), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    axes[0].plot(t_v, raw_v, color="#94A3B8", linewidth=0.8, alpha=0.85, label="Raw Signal")
    axes[0].plot(t_v, clean_v, color="#1D4ED8", linewidth=1.1, label="Processed Signal")
    axes[0].set_title(
        fa_mpl(f"مقایسه سیگنال خام و پردازش‌شده ({analysis['modality']} - کانال {analysis['channel_name']})"),
        fontproperties=font_prop,
        fontsize=10,
        color="#0B2545",
        pad=6,
    )
    axes[0].set_xlabel(fa_mpl("زمان (ثانیه)"), fontproperties=font_prop, fontsize=8.5)
    axes[0].set_ylabel(fa_mpl("دامنه"), fontproperties=font_prop, fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8)

    f_raw, p_raw = analysis["psd_raw"]
    f_cln, p_cln = analysis["psd_clean"]
    max_f = min(60.0 if analysis["modality"] != "EMG" else min(500.0, fs * 0.49), float(f_cln[-1]) if len(f_cln) else 50.0)
    m_raw = f_raw <= max_f
    m_cln = f_cln <= max_f
    axes[1].semilogy(f_raw[m_raw], np.maximum(p_raw[m_raw], 1e-12), color="#94A3B8", linewidth=0.9, label="Raw PSD")
    axes[1].semilogy(f_cln[m_cln], np.maximum(p_cln[m_cln], 1e-12), color="#0EA5E9", linewidth=1.2, label="Filtered PSD")
    axes[1].set_title(fa_mpl("مقایسه چگالی طیف توان (PSD - Welch)"), fontproperties=font_prop, fontsize=10, color="#0B2545", pad=6)
    axes[1].set_xlabel(fa_mpl("فرکانس (Hz)"), fontproperties=font_prop, fontsize=8.5)
    axes[1].set_ylabel("PSD", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=8)

    plt.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _wrap_persian_lines(text: str, max_chars: int = 82) -> List[str]:
    """شکستن خطوط بلند فارسی پیش از شکل‌دهی RTL برای جلوگیری از بهم‌ریختگی ترتیب خطوط."""
    words = text.split()
    lines: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for w in words:
        if cur_len + len(w) + (1 if cur else 0) > max_chars and cur:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += len(w) + (1 if len(cur) > 1 else 0)
    if cur:
        lines.append(" ".join(cur))
    return lines


def generate_persian_pdf_report(
    pipeline_output: Dict[str, Any],
    dataset_info: Dict[str, Any],
    output_filename: Optional[str] = None,
) -> Path:
    """تولید گزارش تحلیلی PDF کامل و ذخیره در پوشه reports/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    reg_font, bold_font = _register_persian_fonts()

    analysis = pipeline_output["analysis"]
    ml_cls = pipeline_output.get("ml_classification", {})
    dl_cls = pipeline_output.get("dl_classification", {})
    val = analysis["validation"]

    if output_filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"report_{analysis['modality'].lower()}_{ts}.pdf"
    out_path = REPORTS_DIR / output_filename

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
    )

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "FaTitle",
        parent=styles["Normal"],
        fontName=bold_font,
        fontSize=15,
        leading=22,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#FFFFFF"),
    )
    style_sub = ParagraphStyle(
        "FaSub",
        parent=styles["Normal"],
        fontName=reg_font,
        fontSize=9.5,
        leading=15,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#E0F2FE"),
    )
    style_h2 = ParagraphStyle(
        "FaH2",
        parent=styles["Normal"],
        fontName=bold_font,
        fontSize=11.5,
        leading=18,
        alignment=TA_RIGHT,
        textColor=colors.HexColor("#0B2545"),
        spaceBefore=8,
        spaceAfter=4,
    )
    style_body = ParagraphStyle(
        "FaBody",
        parent=styles["Normal"],
        fontName=reg_font,
        fontSize=9.5,
        leading=16,
        alignment=TA_RIGHT,
        textColor=colors.HexColor("#1E293B"),
    )
    style_cell = ParagraphStyle(
        "FaCell",
        parent=styles["Normal"],
        fontName=reg_font,
        fontSize=8.5,
        leading=13,
        alignment=TA_RIGHT,
        textColor=colors.HexColor("#0F172A"),
    )
    style_cell_hdr = ParagraphStyle(
        "FaCellHdr",
        parent=styles["Normal"],
        fontName=bold_font,
        fontSize=9,
        leading=14,
        alignment=TA_RIGHT,
        textColor=colors.HexColor("#FFFFFF"),
    )

    def p_fa(text: str, st: ParagraphStyle = style_body) -> Paragraph:
        wrapped = _wrap_persian_lines(text, max_chars=84)
        html = "<br/>".join(fa_shape(line) for line in wrapped)
        return Paragraph(html, st)

    story: List[Any] = []

    # Header banner table
    banner_data = [
        [Paragraph(fa_shape(f"گزارش تحلیلی پردازش سیگنال زیست‌پزشکی — {APP_TITLE}"), style_title)],
        [
            Paragraph(
                fa_shape(
                    f"تاریخ تولید: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  مدالیته: {analysis['modality']}"
                ),
                style_sub,
            )
        ],
    ]
    banner = Table(banner_data, colWidths=[18 * cm])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0B2545")),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.35 * cm))

    # 1. Dataset Metadata & Signal Quality
    story.append(p_fa("۱. مشخصات دیتاست و ارزیابی کیفیت سیگنال", style_h2))
    meta_rows = [
        [
            Paragraph(fa_shape("مقدار"), style_cell_hdr),
            Paragraph(fa_shape("مشخصه"), style_cell_hdr),
        ],
        [Paragraph(fa_shape(str(dataset_info.get("dataset_name", "-"))), style_cell), Paragraph(fa_shape("نام دیتاست"), style_cell)],
        [Paragraph(fa_shape(str(dataset_info.get("file_format", "-"))), style_cell), Paragraph(fa_shape("فرمت فایل"), style_cell)],
        [Paragraph(fa_shape(f"{analysis['sampling_frequency']} Hz"), style_cell), Paragraph(fa_shape("نرخ نمونه‌برداری"), style_cell)],
        [Paragraph(fa_shape(str(analysis["channel_name"])), style_cell), Paragraph(fa_shape("کانال تحلیل‌شده"), style_cell)],
        [Paragraph(fa_shape(f"{val.quality_score}/100 ({val.quality_label_fa})"), style_cell), Paragraph(fa_shape("امتیاز کیفیت سیگنال"), style_cell)],
        [Paragraph(fa_shape(f"{val.estimated_snr_db} dB"), style_cell), Paragraph(fa_shape("نسبت سیگنال به نویز تخمینی (SNR)"), style_cell)],
    ]
    meta_tbl = Table(meta_rows, colWidths=[11.0 * cm, 7.0 * cm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#134074")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F4F7FB")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 0.3 * cm))

    # 2. Signal Waveform & PSD Plot
    story.append(p_fa("۲. نمودار سیگنال خام، سیگنال پردازش‌شده و طیف توان", style_h2))
    png_bytes = _build_signal_plot_png(analysis)
    img_buf = io.BytesIO(png_bytes)
    story.append(RLImage(img_buf, width=17.6 * cm, height=10.9 * cm))
    story.append(Spacer(1, 0.25 * cm))

    # 3. Processing Configuration
    story.append(p_fa("۳. مراحل پیش‌پردازش اعمال‌شده", style_h2))
    for st in analysis["preprocessing_stages"]:
        story.append(p_fa(f"• {st['title_fa']}: {st['algorithm']}"))

    # 4. Extracted Features Table
    story.append(p_fa("۴. ویژگی‌های کمی استخراج‌شده", style_h2))
    feat_rows = [
        [
            Paragraph(fa_shape("مقدار عددی"), style_cell_hdr),
            Paragraph(fa_shape("نام ویژگی"), style_cell_hdr),
        ]
    ]
    labels_map = analysis.get("feature_labels_fa", {})
    for k, v in analysis["features"].items():
        feat_rows.append(
            [
                Paragraph(fa_shape(str(v)), style_cell),
                Paragraph(fa_shape(labels_map.get(k, k)), style_cell),
            ]
        )
    feat_tbl = Table(feat_rows, colWidths=[6.5 * cm, 11.5 * cm])
    feat_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(feat_tbl)
    story.append(Spacer(1, 0.3 * cm))

    # 5. AI Classification & Explainability
    story.append(p_fa("۵. نتایج طبقه‌بندی هوش مصنوعی و توضیح‌پذیری (XAI)", style_h2))
    if ml_cls.get("available"):
        story.append(
            p_fa(
                f"مدل یادگیری ماشین ({ml_cls['model_name_fa']}): کلاس پیش‌بینی‌شده = {ml_cls['predicted_label_fa']} | اطمینان آماری = {ml_cls['confidence'] * 100:.1f}%"
            )
        )
        if ml_cls.get("xai"):
            story.append(p_fa(f"توضیح‌پذیری ML: {ml_cls['xai']['summary_fa']}"))
    else:
        story.append(p_fa(f"مدل یادگیری ماشین: {ml_cls.get('reason_fa', 'آموزش داده نشده است.')}"))

    if dl_cls.get("available"):
        story.append(
            p_fa(
                f"مدل یادگیری عمیق (1D-CNN PyTorch): کلاس پیش‌بینی‌شده = {dl_cls['predicted_label_fa']} | اطمینان آماری = {dl_cls['confidence'] * 100:.1f}%"
            )
        )
        if dl_cls.get("xai"):
            story.append(p_fa(f"توضیح‌پذیری 1D-CNN: {dl_cls['xai']['summary_fa']}"))
    else:
        story.append(p_fa(f"مدل یادگیری عمیق: {dl_cls.get('reason_fa', 'آموزش داده نشده است.')}"))

    # 6. Scientific Interpretation & Limitations
    story.append(p_fa("۶. تفسیر علمی و محدودیت‌ها", style_h2))
    for f_txt in analysis.get("findings_fa", []):
        story.append(p_fa(f"• {f_txt}"))
    story.append(p_fa(f"محدودیت‌های پژوهشی: {analysis.get('disclaimer_fa', '')}"))
    story.append(
        p_fa(
            "مراجع: (1) Goldberger et al., PhysioBank/PhysioNet, Circulation 2000; "
            "(2) Moody & Mark, MIT-BIH Arrhythmia Database; "
            "(3) Shoeb, CHB-MIT Scalp EEG Database; "
            "(4) Lobov et al., UCI EMG Data for Gestures."
        )
    )

    doc.build(story)
    return out_path
