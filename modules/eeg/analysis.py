"""تحلیل چندکاناله و طیفی سیگنال EEG."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from config.signal_config import EEG_BAND_LABELS_FA
from core.preprocessing_engine import FilterConfig, compute_psd
from core.signal_loader import LoadedSignal
from core.signal_validator import repair_non_finite, validate_signal
from modules.eeg.feature_extraction import extract_eeg_features
from modules.eeg.preprocessing import default_eeg_filter_config, preprocess_eeg


EEG_FEATURE_LABELS_FA: Dict[str, str] = {
    "total_power": "توان کل طیف (0.5–45 Hz)",
    "delta_abs": "توان مطلق باند دلتا (Delta)",
    "theta_abs": "توان مطلق باند تتا (Theta)",
    "alpha_abs": "توان مطلق باند آلفا (Alpha)",
    "beta_abs": "توان مطلق باند بتا (Beta)",
    "gamma_abs": "توان مطلق باند گاما (Gamma)",
    "delta_rel_pct": "توان نسبی دلتا (%)",
    "theta_rel_pct": "توان نسبی تتا (%)",
    "alpha_rel_pct": "توان نسبی آلفا (%)",
    "beta_rel_pct": "توان نسبی بتا (%)",
    "gamma_rel_pct": "توان نسبی گاما (%)",
    "alpha_theta_ratio": "نسبت آلفا به تتا (Alpha/Theta)",
    "spectral_entropy": "آنتروپی طیفی (Spectral Entropy)",
    "hjorth_activity": "فعالیت هیورث (Hjorth Activity)",
    "hjorth_mobility": "تحرک هیورث (Hjorth Mobility)",
    "hjorth_complexity": "پیچیدگی هیورث (Hjorth Complexity)",
    "signal_rms": "مقدار مؤثر سیگنال (RMS)",
    "signal_std": "انحراف معیار سیگنال",
    "signal_skewness": "چولگی آماری (Skewness)",
    "signal_kurtosis": "کشیدگی آماری (Kurtosis)",
}


def analyze_eeg(
    loaded: LoadedSignal,
    channel: str | int = 0,
    filter_cfg: Optional[FilterConfig] = None,
) -> Dict[str, Any]:
    """تحلیل کامل یک کانال اصلی به همراه خلاصه چندکاناله EEG."""
    validation = validate_signal(loaded)
    fs = loaded.sampling_frequency or 256.0
    raw_all = repair_non_finite(loaded.signals)
    ch_idx = loaded.channel_names.index(channel) if isinstance(channel, str) and channel in loaded.channel_names else int(channel) if isinstance(channel, int) else 0
    ch_name = loaded.channel_names[ch_idx] if ch_idx < len(loaded.channel_names) else "CH1"
    raw_sig = raw_all[:, ch_idx]

    if filter_cfg is None:
        filter_cfg = default_eeg_filter_config(fs)

    prep = preprocess_eeg(raw_sig, fs, filter_cfg)
    clean_sig = prep["processed"]
    feat_out = extract_eeg_features(clean_sig, fs)

    # Multi-channel summary (up to first 8 channels for quick inspection)
    channel_summaries: List[Dict[str, Any]] = []
    for idx in range(min(loaded.n_channels, 8)):
        c_raw = raw_all[:, idx]
        c_prep = preprocess_eeg(c_raw, fs, filter_cfg)["processed"]
        c_feat = extract_eeg_features(c_prep, fs)
        channel_summaries.append(
            {
                "channel": loaded.channel_names[idx],
                "dominant_band": c_feat["dominant_band"],
                "alpha_rel_pct": c_feat["rel_powers"]["Alpha"],
                "delta_rel_pct": c_feat["rel_powers"]["Delta"],
                "rms": c_feat["features"]["signal_rms"],
            }
        )

    freqs_raw, psd_raw = compute_psd(raw_sig, fs)
    dom_band = feat_out["dominant_band"]
    dom_pct = feat_out["rel_powers"][dom_band]

    findings_fa: List[str] = [
        f"باند فرکانسی غالب در کانال {ch_name}: {EEG_BAND_LABELS_FA.get(dom_band, dom_band)} با سهم {dom_pct:.1f}% از توان کل.",
        f"آنتروپی طیفی برابر {feat_out['features']['spectral_entropy']:.3f} محاسبه شد (مقادیر پایین‌تر بیانگر ریتمیک‌تر یا منظم‌تر بودن فعالیت فرکانسی است).",
    ]
    seizure_annots = [a for a in loaded.annotations if "seizure" in str(a.get("symbol", "")).lower()]
    if seizure_annots:
        findings_fa.append(
            f"تعداد {len(seizure_annots)} بازه برچسب‌گذاری‌شده مرتبط با رویدادهای تشنجی در متادیتای فایل شناسایی شد."
        )

    return {
        "modality": "EEG",
        "channel_name": ch_name,
        "sampling_frequency": fs,
        "validation": validation,
        "raw_signal": raw_sig,
        "clean_signal": clean_sig,
        "time_axis": loaded.time_axis if loaded.time_axis is not None else np.arange(len(raw_sig)) / fs,
        "preprocessing_stages": prep["stages"],
        "features": feat_out["features"],
        "feature_labels_fa": EEG_FEATURE_LABELS_FA,
        "abs_powers": feat_out["abs_powers"],
        "rel_powers": feat_out["rel_powers"],
        "dominant_band": dom_band,
        "psd_raw": (freqs_raw, psd_raw),
        "psd_clean": feat_out["psd"],
        "spectrogram": feat_out["spectrogram"],
        "channel_summaries": channel_summaries,
        "findings_fa": findings_fa,
        "annotations": loaded.annotations,
        "disclaimer_fa": "توجه علمی: تحلیل باندهای فرکانسی و طبقه‌بندی بخش‌های EEG صرفاً جنبه پژوهشی دارد و به منزله تشخیص بالینی تشنج یا اختلال عصبی نیست.",
    }
