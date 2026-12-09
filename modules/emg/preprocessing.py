"""پیش‌پردازش تخصصی سیگنال الکترومیوگرام (EMG)، یکسوسازی و استخراج پوش عضلانی."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy import signal as sp_signal

from config.signal_config import EMG_SPEC
from core.preprocessing_engine import FilterConfig, compute_signal_stats, run_preprocessing_steps


def default_emg_filter_config(fs: float) -> FilterConfig:
    """ایجاد پیکربندی فیلتر EMG با سازگاری دقیق به فرکانس نایکوئیست (مثلاً ۲۰۰ هرتز MYO یا ۱۰۰۰ هرتز Delsys)."""
    nyq = 0.5 * fs
    low_cut = min(EMG_SPEC.bandpass_hz[0], nyq * 0.25)
    high_cut = min(EMG_SPEC.bandpass_hz[1], nyq * 0.92)
    return FilterConfig(
        remove_baseline=True,
        baseline_cutoff_hz=min(10.0, nyq * 0.15),
        apply_notch=nyq > 52.0,
        notch_hz=50.0,
        notch_q=30.0,
        apply_bandpass=True,
        bandpass_low_hz=round(max(5.0, low_cut), 2),
        bandpass_high_hz=round(high_cut, 2),
        bandpass_order=4,
        remove_artifacts=True,
        artifact_z_thresh=6.0,
        normalize=False,
        norm_method="none",
    )


def compute_rectified_and_envelope(
    clean_emg: np.ndarray,
    fs: float,
    envelope_cutoff_hz: float = 6.0,
) -> Dict[str, np.ndarray]:
    """یکسوسازی تمام‌موج (Full-Wave Rectification) و استخراج پوش خطی (Linear Envelope)."""
    rectified = np.abs(clean_emg)
    nyq = 0.5 * fs
    eff_cut = min(envelope_cutoff_hz, nyq * 0.8)
    if eff_cut > 0.2 and rectified.size > 24:
        sos = sp_signal.butter(2, eff_cut / nyq, btype="lowpass", output="sos")
        envelope = np.maximum(0.0, sp_signal.sosfiltfilt(sos, rectified))
    else:
        envelope = rectified.copy()
    return {"rectified": rectified, "envelope": envelope}


def preprocess_emg(
    raw_signal: np.ndarray,
    fs: float,
    cfg: Optional[FilterConfig] = None,
) -> Dict[str, Any]:
    """اجرای پایپ‌لاین پیش‌پردازش EMG شامل فیلتر، یکسوسازی و استخراج پوش."""
    if cfg is None:
        cfg = default_emg_filter_config(fs)

    result = run_preprocessing_steps(raw_signal, fs, cfg)
    clean = result["processed"]
    env_out = compute_rectified_and_envelope(clean, fs)

    explanations = {
        "raw": "سیگنال خام فعالیت الکتریکی عضله (EMG) که دارای افست DC، آرتیفکت حرکتی فرکانس پایین و تداخل برق شهر است.",
        "baseline": "حذف افست DC و آرتیفکت حرکتی کند (Motion Artifact) در فرکانس‌های بسیار پایین.",
        "notch": f"حذف تداخل سینوسی برق شهر ({cfg.notch_hz:.0f} هرتز).",
        "bandpass": f"فیلتر میان‌گذر ({result['effective_band_hz'][0]}–{result['effective_band_hz'][1]} هرتز) جهت حفظ طیف انرژی پتانسیل عمل واحدهای حرکتی.",
        "artifact": "تعدیل جهش‌های غیرعادی اتصال الکترود با روش مقاوم MAD.",
        "normalize": "هم‌مقیاس‌سازی دامنه برای مقایسه چندکاناله.",
    }
    for st in result["stages"]:
        st["description_fa"] = explanations.get(st["step_key"], "")

    result["stages"].append(
        {
            "step_key": "rectified",
            "title_fa": "یکسوسازی تمام‌موج (Full-Wave Rectification)",
            "algorithm": "Absolute Value |x(t)|",
            "signal": env_out["rectified"],
            "stats": compute_signal_stats(env_out["rectified"]),
            "enabled": True,
            "description_fa": "تبدیل مقادیر منفی سیگنال دوقطبی EMG به مثبت برای محاسبه انرژی و پوش انقباض.",
        }
    )
    result["stages"].append(
        {
            "step_key": "envelope",
            "title_fa": "استخراج پوش خطی عضله (Linear Envelope)",
            "algorithm": "Low-Pass Butterworth (6 Hz)",
            "signal": env_out["envelope"],
            "stats": compute_signal_stats(env_out["envelope"]),
            "enabled": True,
            "description_fa": "فیلتر پایین‌گذر روی سیگنال یکسوشده برای نمایش روند زمانی شدت انقباض عضلانی.",
        }
    )
    result["rectified"] = env_out["rectified"]
    result["envelope"] = env_out["envelope"]
    return result
