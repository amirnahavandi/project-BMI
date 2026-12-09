"""پیش‌پردازش تخصصی سیگنال الکتروانسفالوگرام (EEG)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from config.signal_config import EEG_SPEC
from core.preprocessing_engine import FilterConfig, run_preprocessing_steps


def default_eeg_filter_config(fs: float, notch_hz: float = 60.0) -> FilterConfig:
    """ایجاد پیکربندی استاندارد فیلتر EEG متناسب با نرخ نمونه‌برداری."""
    nyq = 0.5 * fs
    high_cut = min(EEG_SPEC.bandpass_hz[1], nyq * 0.92)
    return FilterConfig(
        remove_baseline=True,
        baseline_cutoff_hz=0.5,
        apply_notch=nyq > (notch_hz + 2.0),
        notch_hz=notch_hz,
        notch_q=30.0,
        apply_bandpass=True,
        bandpass_low_hz=0.5,
        bandpass_high_hz=round(high_cut, 2),
        bandpass_order=4,
        remove_artifacts=True,
        artifact_z_thresh=5.5,
        normalize=False,
        norm_method="none",
    )


def preprocess_eeg(
    raw_signal: np.ndarray,
    fs: float,
    cfg: Optional[FilterConfig] = None,
) -> Dict[str, Any]:
    """اجرای پایپ‌لاین پیش‌پردازش EEG با مستندسازی مراحل."""
    if cfg is None:
        cfg = default_eeg_filter_config(fs)

    result = run_preprocessing_steps(raw_signal, fs, cfg)
    explanations = {
        "raw": "سیگنال خام نوار مغزی (EEG) ثبت‌شده از الکترودهای پوستی که شامل آرتیفکت پلک زدن، رانش آهسته و تداخل برق شهر است.",
        "baseline": "حذف رانش آهسته خط پایه (کمتر از ۰.۵ هرتز) ناشی از تعریق و امپدانس الکترود.",
        "notch": f"تضعیف تداخل فرکانس شبکه برق ({cfg.notch_hz:.0f} هرتز) با فیلتر ناچ باریک.",
        "bandpass": "حفظ باندهای استاندارد مغزی (Delta تا Gamma) در محدوده ۰.۵ تا ۴۵ هرتز و حذف نویزهای فرکانس بالا.",
        "artifact": "کاهش جهش‌های آرتیفکتی ناگهانی (حرکت سر یا الکترود) با آستانه‌گذاری مقاوم MAD.",
        "normalize": "هم‌مقیاس‌سازی کانال برای مقایسه یا ورود به شبکه‌های عصبی.",
    }
    for st in result["stages"]:
        st["description_fa"] = explanations.get(st["step_key"], "")

    return result
