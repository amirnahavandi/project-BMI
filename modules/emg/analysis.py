"""تحلیل جامع فعالیت عضلانی و ارزیابی سیگنال EMG."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from core.preprocessing_engine import FilterConfig, compute_psd
from core.signal_loader import LoadedSignal
from core.signal_validator import repair_non_finite, validate_signal
from modules.emg.feature_extraction import extract_emg_features
from modules.emg.preprocessing import default_emg_filter_config, preprocess_emg


EMG_FEATURE_LABELS_FA: Dict[str, str] = {
    "rms": "مقدار مؤثر (RMS)",
    "mav": "میانگین مقدار مطلق (MAV)",
    "iemg": "انتگرال EMG (IEMG)",
    "waveform_length": "طول موج تجمعی (Waveform Length)",
    "variance": "واریانس سیگنال (Variance)",
    "zero_crossings": "تعداد عبور از صفر (ZC)",
    "slope_sign_changes": "تغییرات علامت شیب (SSC)",
    "mean_frequency_hz": "فرکانس میانگین طیف (MNF - Hz)",
    "median_frequency_hz": "فرکانس میانه طیف (MDF - Hz)",
    "total_power": "توان کل طیف فرکانسی",
    "active_contraction_pct": "درصد زمان فعالیت/انقباض عضلانی (%)",
    "signal_skewness": "چولگی آماری (Skewness)",
    "signal_kurtosis": "کشیدگی آماری (Kurtosis)",
}


def analyze_emg(
    loaded: LoadedSignal,
    channel: str | int = 0,
    filter_cfg: Optional[FilterConfig] = None,
) -> Dict[str, Any]:
    """اجرای تحلیل کامل EMG شامل پیش‌پردازش، یکسوسازی، پوش و ویژگی‌های طیفی."""
    validation = validate_signal(loaded)
    fs = loaded.sampling_frequency or 200.0
    raw_all = repair_non_finite(loaded.signals)
    ch_idx = loaded.channel_names.index(channel) if isinstance(channel, str) and channel in loaded.channel_names else int(channel) if isinstance(channel, int) else 0
    ch_name = loaded.channel_names[ch_idx] if ch_idx < len(loaded.channel_names) else "CH1"
    raw_sig = raw_all[:, ch_idx]

    if filter_cfg is None:
        filter_cfg = default_emg_filter_config(fs)

    prep = preprocess_emg(raw_sig, fs, filter_cfg)
    clean_sig = prep["processed"]
    rectified = prep["rectified"]
    envelope = prep["envelope"]

    feat_out = extract_emg_features(clean_sig, fs, envelope=envelope)
    features = feat_out["features"]
    freqs_raw, psd_raw = compute_psd(raw_sig, fs)

    # Multi-channel RMS comparison
    channel_rms: List[Dict[str, Any]] = []
    for idx in range(min(loaded.n_channels, 8)):
        c_clean = preprocess_emg(raw_all[:, idx], fs, filter_cfg)["processed"]
        channel_rms.append(
            {
                "channel": loaded.channel_names[idx],
                "rms": round(float(np.sqrt(np.mean(c_clean ** 2))), 5),
                "mav": round(float(np.mean(np.abs(c_clean))), 5),
            }
        )

    findings_fa: List[str] = [
        f"شاخص RMS در کانال {ch_name} برابر {features['rms']:.4f} و MAV برابر {features['mav']:.4f} اندازه‌گیری شد.",
        f"فرکانس میانه (MDF) برابر {features['median_frequency_hz']:.1f} Hz و فرکانس میانگین (MNF) برابر {features['mean_frequency_hz']:.1f} Hz است.",
        f"بر اساس پوش خطی، در حدود {features['active_contraction_pct']:.1f}% از بازه زمانی، عضله در وضعیت انقباض فعال بالای آستانه پایه بوده است.",
    ]

    return {
        "modality": "EMG",
        "channel_name": ch_name,
        "sampling_frequency": fs,
        "validation": validation,
        "raw_signal": raw_sig,
        "clean_signal": clean_sig,
        "rectified_signal": rectified,
        "envelope_signal": envelope,
        "time_axis": loaded.time_axis if loaded.time_axis is not None else np.arange(len(raw_sig)) / fs,
        "preprocessing_stages": prep["stages"],
        "features": features,
        "feature_labels_fa": EMG_FEATURE_LABELS_FA,
        "psd_raw": (freqs_raw, psd_raw),
        "psd_clean": feat_out["psd"],
        "channel_rms": channel_rms,
        "findings_fa": findings_fa,
        "annotations": loaded.annotations,
        "disclaimer_fa": "توجه علمی: شاخص‌های استخراج‌شده صرفاً فعالیت الکتریکی سطحی و حرکات برچسب‌گذاری‌شده را توصیف می‌کنند و برای تشخیص بیماری‌های عصبی-عضلانی بدون دیتاست بالینی معتبر به کار نمی‌روند.",
    }
