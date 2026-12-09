"""اعتبارسنجی علمی و ارزیابی کیفیت داده‌های سیگنال زیست‌پزشکی."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from config.signal_config import MODALITY_SPECS
from core.signal_loader import LoadedSignal


@dataclass
class ValidationReport:
    """نتیجه اعتبارسنجی کیفیت سیگنال."""

    is_valid: bool
    quality_score: float  # 0 to 100
    quality_label_fa: str
    missing_count: int
    missing_ratio: float
    inf_count: int
    flatline_channels: List[str]
    saturated_channels: List[str]
    estimated_snr_db: float
    fs_valid: bool
    nyquist_hz: float
    issues_fa: List[str] = field(default_factory=list)
    recommendations_fa: List[str] = field(default_factory=list)


def validate_signal(loaded: LoadedSignal) -> ValidationReport:
    """بررسی جامع سلامت داده، نرخ نمونه‌برداری، مقادیر گمشده، اشباع و نسبت سیگنال به نویز."""
    signals = loaded.signals
    issues: List[str] = []
    recs: List[str] = []

    if signals.size == 0 or loaded.n_samples < 10:
        return ValidationReport(
            is_valid=False,
            quality_score=0.0,
            quality_label_fa="نامعتبر",
            missing_count=0,
            missing_ratio=1.0,
            inf_count=0,
            flatline_channels=[],
            saturated_channels=[],
            estimated_snr_db=0.0,
            fs_valid=False,
            nyquist_hz=0.0,
            issues_fa=["طول سیگنال برای پردازش کافی نیست (کمتر از ۱۰ نمونه)."],
            recommendations_fa=["فایل کامل‌تری انتخاب کنید."],
        )

    nan_mask = np.isnan(signals)
    inf_mask = np.isinf(signals)
    missing_count = int(np.sum(nan_mask))
    inf_count = int(np.sum(inf_mask))
    missing_ratio = float(missing_count / signals.size)

    fs = loaded.sampling_frequency
    fs_valid = fs is not None and fs > 0
    nyquist = float(fs / 2.0) if fs_valid else 0.0

    spec = MODALITY_SPECS.get(loaded.modality.upper())
    if not fs_valid:
        issues.append("نرخ نمونه‌برداری مشخص نیست؛ فیلترهای فرکانسی بدون نرخ نمونه‌برداری قابل اعمال نیستند.")
        recs.append("نرخ نمونه‌برداری واقعی دستگاه ثبت را در فرم بارگذاری وارد کنید.")
    elif spec and nyquist <= spec.bandpass_hz[1]:
        issues.append(
            f"فرکانس نایکوئیست ({nyquist:.1f} Hz) کمتر از حد بالای فیلتر استاندارد ({spec.bandpass_hz[1]:.1f} Hz) است؛ فیلتر به صورت تطبیقی محدود می‌شود."
        )

    if missing_count > 0:
        issues.append(f"تعداد {missing_count} مقدار گمشده (NaN) در سیگنال شناسایی شد ({missing_ratio * 100:.2f}%).")
        recs.append("درون‌یابی خطی خودکار پیش از فیلترگذاری اعمال می‌شود.")

    if inf_count > 0:
        issues.append(f"تعداد {inf_count} مقدار بی‌نهایت (Inf) در سیگنال وجود دارد.")

    flatline_channels: List[str] = []
    saturated_channels: List[str] = []
    snr_estimates: List[float] = []

    for idx, ch_name in enumerate(loaded.channel_names):
        col = signals[:, idx]
        finite_col = col[np.isfinite(col)]
        if finite_col.size < 5:
            flatline_channels.append(ch_name)
            continue
        std = float(np.std(finite_col))
        if std < 1e-9:
            flatline_channels.append(ch_name)
            continue

        # Check flatline/clipping ratio via repeated consecutive identical values
        diffs = np.abs(np.diff(finite_col))
        zero_diff_ratio = float(np.mean(diffs < 1e-12))
        if zero_diff_ratio > 0.35:
            saturated_channels.append(ch_name)

        # Rough SNR estimate using high-frequency second-difference noise proxy
        noise_proxy = np.std(np.diff(finite_col, n=2)) / np.sqrt(6.0)
        if noise_proxy > 1e-12:
            snr_db = 20.0 * np.log10(std / noise_proxy)
            snr_estimates.append(float(np.clip(snr_db, -10.0, 60.0)))

    if flatline_channels:
        issues.append(f"کانال‌های بدون تغییر (خط صاف): {', '.join(flatline_channels)}")
        recs.append("کانال‌های خط صاف را از تحلیل حذف کنید یا اتصال الکترود را بررسی نمایید.")

    if saturated_channels:
        issues.append(f"احتمال اشباع یا قطع موقت در کانال‌ها: {', '.join(saturated_channels)}")

    avg_snr = float(np.mean(snr_estimates)) if snr_estimates else 10.0

    score = 100.0
    score -= min(40.0, missing_ratio * 200.0)
    score -= 25.0 if not fs_valid else 0.0
    score -= min(25.0, len(flatline_channels) * 12.0)
    score -= min(15.0, len(saturated_channels) * 7.5)
    if avg_snr < 5.0:
        score -= 15.0
    elif avg_snr < 12.0:
        score -= 7.0
    score = float(np.clip(score, 0.0, 100.0))

    if score >= 80.0:
        label_fa = "مطلوب (عالی)"
    elif score >= 60.0:
        label_fa = "قابل قبول (نیازمند پیش‌پردازش)"
    elif score >= 35.0:
        label_fa = "ضعیف (نویز یا نقص بالا)"
    else:
        label_fa = "بحرانی / نامعتبر"

    is_valid = fs_valid and loaded.n_samples >= 20 and len(flatline_channels) < loaded.n_channels

    return ValidationReport(
        is_valid=is_valid,
        quality_score=round(score, 1),
        quality_label_fa=label_fa,
        missing_count=missing_count,
        missing_ratio=round(missing_ratio, 6),
        inf_count=inf_count,
        flatline_channels=flatline_channels,
        saturated_channels=saturated_channels,
        estimated_snr_db=round(avg_snr, 2),
        fs_valid=fs_valid,
        nyquist_hz=round(nyquist, 2),
        issues_fa=issues,
        recommendations_fa=recs,
    )


def repair_non_finite(signals: np.ndarray) -> np.ndarray:
    """ترمیم مقادیر NaN و Inf با درون‌یابی خطی در هر کانال."""
    out = np.array(signals, dtype=np.float64, copy=True)
    for ch in range(out.shape[1]):
        col = out[:, ch]
        bad = ~np.isfinite(col)
        if np.all(bad):
            out[:, ch] = 0.0
        elif np.any(bad):
            good_idx = np.flatnonzero(~bad)
            bad_idx = np.flatnonzero(bad)
            col[bad_idx] = np.interp(bad_idx, good_idx, col[good_idx])
            out[:, ch] = col
    return out
