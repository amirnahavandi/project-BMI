"""پیش‌پردازش تخصصی سیگنال الکتروکاردیوگرام (ECG)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from config.signal_config import ECG_SPEC
from core.preprocessing_engine import FilterConfig, run_preprocessing_steps


def default_ecg_filter_config(fs: float) -> FilterConfig:
    """ایجاد پیکربندی استاندارد علمی فیلتر ECG متناسب با نرخ نمونه‌برداری."""
    nyq = 0.5 * fs
    high_cut = min(ECG_SPEC.bandpass_hz[1], nyq * 0.92)
    return FilterConfig(
        remove_baseline=True,
        baseline_cutoff_hz=0.5,
        apply_notch=nyq > 52.0,
        notch_hz=50.0,
        notch_q=30.0,
        apply_bandpass=True,
        bandpass_low_hz=0.5,
        bandpass_high_hz=round(high_cut, 2),
        bandpass_order=4,
        remove_artifacts=True,
        artifact_z_thresh=6.0,
        normalize=False,
        norm_method="none",
    )


def preprocess_ecg(
    raw_signal: np.ndarray,
    fs: float,
    cfg: Optional[FilterConfig] = None,
) -> Dict[str, Any]:
    """اجرای پایپ‌لاین پیش‌پردازش ECG همراه با گزارش مراحل و توضیحات علمی."""
    if cfg is None:
        cfg = default_ecg_filter_config(fs)

    result = run_preprocessing_steps(raw_signal, fs, cfg)
    explanations = {
        "raw": "سیگنال خام ثبت‌شده از لیدهای قلبی که ممکن است دارای رانش خط پایه (Baseline Wander)، تداخل برق شهر و نویز عضلانی باشد.",
        "baseline": "فیلتر بالاگذر (۰.۵ هرتز) نوسانات آهسته ناشی از تنفس و جابه‌جایی الکترود را بدون تغییر شکل موج QRS حذف می‌کند.",
        "notch": f"فیلتر ناچ ({cfg.notch_hz:.0f} هرتز) تداخل سینوسی شبکه برق شهری را به طور انتخابی تضعیف می‌نماید.",
        "bandpass": "فیلتر میان‌گذر (۰.۵ تا ۴۰ هرتز) انرژی اصلی امواج P، کمپلکس QRS و T را حفظ کرده و نویز فرکانس بالای عضلانی را حذف می‌کند.",
        "artifact": "کاهش جهش‌های ضربه‌ای ناگهانی ناشی از حرکت بیمار با آستانه‌گذاری مقاوم MAD.",
        "normalize": "هم‌مقیاس‌سازی دامنه سیگنال برای آماده‌سازی جهت ورود به مدل‌های هوش مصنوعی.",
    }
    for st in result["stages"]:
        st["description_fa"] = explanations.get(st["step_key"], "")

    return result
