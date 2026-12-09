"""تحلیل جامع سیگنال ECG و ارزیابی الگوهای ریتم و کیفیت."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from core.preprocessing_engine import FilterConfig, compute_psd
from core.signal_loader import LoadedSignal
from core.signal_validator import repair_non_finite, validate_signal
from modules.ecg.feature_extraction import extract_ecg_features
from modules.ecg.preprocessing import default_ecg_filter_config, preprocess_ecg


FEATURE_LABELS_FA: Dict[str, str] = {
    "beat_count": "تعداد ضربان‌های تشخیص‌داده‌شده",
    "heart_rate_bpm": "ضربان قلب تخمینی (BPM)",
    "mean_rr_ms": "میانگین فاصله RR (ms)",
    "sdnn_ms": "انحراف معیار فواصل RR / SDNN (ms)",
    "rmssd_ms": "ریشه میانگین مربعات تفاضل RR / RMSSD (ms)",
    "pnn50_pct": "درصد تغییرات RR بیش از ۵۰ms (pNN50 %)",
    "qrs_duration_ms": "پهنای تخمینی کمپلکس QRS (ms)",
    "mean_r_amplitude": "میانگین دامنه قله R",
    "std_r_amplitude": "انحراف معیار دامنه قله R",
    "signal_rms": "مقدار مؤثر سیگنال (RMS)",
    "signal_std": "انحراف معیار سیگنال",
    "signal_skewness": "چولگی آماری (Skewness)",
    "signal_kurtosis": "کشیدگی آماری (Kurtosis)",
    "qrs_energy_ratio": "نسبت انرژی باند QRS (5–15 Hz)",
    "zero_crossings": "تعداد عبور از صفر",
}


def analyze_ecg(
    loaded: LoadedSignal,
    channel: str | int = 0,
    filter_cfg: Optional[FilterConfig] = None,
) -> Dict[str, Any]:
    """اجرای کامل تحلیل سیگنال ECG از اعتبارسنجی تا استخراج ویژگی و تفسیر پژوهشی."""
    validation = validate_signal(loaded)
    fs = loaded.sampling_frequency or 360.0
    raw_all = repair_non_finite(loaded.signals)
    ch_idx = loaded.channel_names.index(channel) if isinstance(channel, str) and channel in loaded.channel_names else int(channel) if isinstance(channel, int) else 0
    ch_name = loaded.channel_names[ch_idx] if ch_idx < len(loaded.channel_names) else "CH1"
    raw_sig = raw_all[:, ch_idx]

    if filter_cfg is None:
        filter_cfg = default_ecg_filter_config(fs)

    prep = preprocess_ecg(raw_sig, fs, filter_cfg)
    clean_sig = prep["processed"]

    feat_out = extract_ecg_features(clean_sig, fs)
    features = feat_out["features"]
    r_peaks = feat_out["r_peaks"]
    rr_ms = feat_out["rr_intervals_ms"]

    freqs_raw, psd_raw = compute_psd(raw_sig, fs)
    freqs_clean, psd_clean = compute_psd(clean_sig, fs)

    # Research signal pattern observations (explicitly non-diagnostic)
    findings_fa: List[str] = []
    hr = features["heart_rate_bpm"]
    sdnn = features["sdnn_ms"]
    qrs = features["qrs_duration_ms"]

    if hr > 0:
        if hr < 60:
            findings_fa.append(f"میانگین نرخ ضربان قلب ({hr:.1f} BPM) کمتر از محدوده ۶۰ BPM است (الگوی کندضربانی/برادیکاردی در بازه مشاهده‌شده).")
        elif hr > 100:
            findings_fa.append(f"میانگین نرخ ضربان قلب ({hr:.1f} BPM) بالاتر از ۱۰۰ BPM است (الگوی تندضربانی/تاکیکاردی در بازه مشاهده‌شده).")
        else:
            findings_fa.append(f"میانگین نرخ ضربان قلب ({hr:.1f} BPM) در محدوده معمول استراحت (۶۰ تا ۱۰۰ BPM) قرار دارد.")

    if sdnn > 120:
        findings_fa.append(f"تغییرپذیری فواصل RR بالاست (SDNN = {sdnn:.1f} ms) که می‌تواند نشان‌دهنده بی‌نظمی ریتم یا ضربان‌های نابجا در پنجره ثبت‌شده باشد.")
    elif sdnn > 0:
        findings_fa.append(f"پایداری فواصل RR مناسب است (SDNN = {sdnn:.1f} ms).")

    if qrs > 120:
        findings_fa.append(f"پهنای تخمینی QRS ({qrs:.1f} ms) بیشتر از ۱۲۰ میلی‌ثانیه اندازه‌گیری شده است.")

    if not findings_fa:
        findings_fa.append("تعداد ضربان‌های شناسایی‌شده برای تحلیل الگوهای ریتم کافی نیست.")

    return {
        "modality": "ECG",
        "channel_name": ch_name,
        "sampling_frequency": fs,
        "validation": validation,
        "raw_signal": raw_sig,
        "clean_signal": clean_sig,
        "time_axis": loaded.time_axis if loaded.time_axis is not None else np.arange(len(raw_sig)) / fs,
        "preprocessing_stages": prep["stages"],
        "r_peaks": r_peaks,
        "rr_intervals_ms": rr_ms,
        "features": features,
        "feature_labels_fa": FEATURE_LABELS_FA,
        "psd_raw": (freqs_raw, psd_raw),
        "psd_clean": (freqs_clean, psd_clean),
        "findings_fa": findings_fa,
        "annotations": loaded.annotations,
        "disclaimer_fa": "توجه علمی: شاخص‌های استخراج‌شده صرفاً بیانگر ویژگی‌های کمی سیگنال در بازه بررسی‌شده هستند و جایگزین تشخیص بالینی پزشک متخصص نیستند.",
    }
