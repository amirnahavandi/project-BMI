"""موتور عمومی پیش‌پردازش دیجیتال سیگنال‌های زیست‌پزشکی."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal


@dataclass
class FilterConfig:
    """تنظیمات فیلترگذاری دیجیتال."""

    remove_baseline: bool = True
    baseline_cutoff_hz: float = 0.5
    apply_notch: bool = True
    notch_hz: float = 50.0
    notch_q: float = 30.0
    apply_bandpass: bool = True
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    bandpass_order: int = 4
    remove_artifacts: bool = True
    artifact_z_thresh: float = 5.0
    normalize: bool = True
    norm_method: str = "zscore"  # "zscore" | "minmax" | "none"


def compute_signal_stats(sig: np.ndarray) -> Dict[str, float]:
    """محاسبه آمار توصیفی یک کانال سیگنال."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "rms": 0.0, "ptp": 0.0}
    return {
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr)), 5),
        "min": round(float(np.min(arr)), 5),
        "max": round(float(np.max(arr)), 5),
        "rms": round(float(np.sqrt(np.mean(arr ** 2))), 5),
        "ptp": round(float(np.ptp(arr)), 5),
    }


def apply_baseline_removal(sig: np.ndarray, fs: float, cutoff_hz: float = 0.5) -> np.ndarray:
    """حذف رانش خط پایه با فیلتر بالاگذر باترورث فاز-صفر (filtfilt)."""
    nyq = 0.5 * fs
    if cutoff_hz <= 0 or cutoff_hz >= nyq * 0.9 or sig.size < 24:
        return sig - np.median(sig)
    sos = sp_signal.butter(2, cutoff_hz / nyq, btype="highpass", output="sos")
    return sp_signal.sosfiltfilt(sos, sig)


def apply_notch_filter(sig: np.ndarray, fs: float, notch_hz: float = 50.0, q: float = 30.0) -> np.ndarray:
    """حذف تداخل برق شهر (50/60 Hz) با فیلتر ناچ IIR بدون اعوجاج فاز."""
    nyq = 0.5 * fs
    if notch_hz <= 0 or notch_hz >= nyq * 0.98 or sig.size < 24:
        return sig
    b, a = sp_signal.iirnotch(notch_hz / nyq, q)
    return sp_signal.filtfilt(b, a, sig)


def apply_bandpass_filter(
    sig: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """اعمال فیلتر میان‌گذر باترورث با سازگاری خودکار با فرکانس نایکوئیست."""
    nyq = 0.5 * fs
    effective_low = max(0.05, min(low_hz, nyq * 0.85))
    effective_high = min(high_hz, nyq * 0.95)
    if effective_low >= effective_high or sig.size < 24:
        return sig.copy(), (effective_low, effective_high)
    sos = sp_signal.butter(order, [effective_low / nyq, effective_high / nyq], btype="bandpass", output="sos")
    filtered = sp_signal.sosfiltfilt(sos, sig)
    return filtered, (round(effective_low, 2), round(effective_high, 2))


def suppress_motion_artifacts(sig: np.ndarray, z_thresh: float = 5.0) -> Tuple[np.ndarray, int]:
    """کاهش آرتیفکت‌های ضربه‌ای ناگهانی با کلیپینگ مبتنی بر MAD (مقاوم در برابر داده‌های پرت)."""
    arr = np.array(sig, dtype=np.float64, copy=True)
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    scale = 1.4826 * mad
    if scale < 1e-12:
        return arr, 0
    z_scores = np.abs(arr - med) / scale
    outliers = z_scores > z_thresh
    count = int(np.sum(outliers))
    if count > 0:
        upper = med + z_thresh * scale
        lower = med - z_thresh * scale
        arr = np.clip(arr, lower, upper)
    return arr, count


def normalize_signal(sig: np.ndarray, method: str = "zscore") -> np.ndarray:
    """نرمال‌سازی دامنه سیگنال."""
    arr = np.asarray(sig, dtype=np.float64)
    if method == "none":
        return arr.copy()
    if method == "minmax":
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx - mn < 1e-12:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)
    # Default: zscore
    std = float(np.std(arr))
    if std < 1e-12:
        return arr - np.mean(arr)
    return (arr - np.mean(arr)) / std


def compute_psd(sig: np.ndarray, fs: float, nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """محاسبه چگالی طیف توان (PSD) با روش Welch."""
    arr = np.asarray(sig, dtype=np.float64)
    if nperseg is None:
        nperseg = min(len(arr), max(64, int(fs * 2)))
    freqs, psd = sp_signal.welch(arr, fs=fs, nperseg=nperseg)
    return freqs, psd


def run_preprocessing_steps(
    raw_sig: np.ndarray,
    fs: float,
    cfg: FilterConfig,
) -> Dict[str, Any]:
    """اجرای گام‌به‌گام پیش‌پردازش و ثبت خروجی‌های میانی هر مرحله."""
    stages: List[Dict[str, Any]] = []
    current = np.asarray(raw_sig, dtype=np.float64).copy()

    stages.append(
        {
            "step_key": "raw",
            "title_fa": "سیگنال خام اولیه",
            "algorithm": "Raw Acquisition",
            "signal": current.copy(),
            "stats": compute_signal_stats(current),
            "enabled": True,
        }
    )

    if cfg.remove_baseline:
        current = apply_baseline_removal(current, fs, cfg.baseline_cutoff_hz)
        stages.append(
            {
                "step_key": "baseline",
                "title_fa": "حذف رانش خط پایه (Baseline Wander)",
                "algorithm": f"Zero-Phase Butterworth High-Pass ({cfg.baseline_cutoff_hz} Hz)",
                "signal": current.copy(),
                "stats": compute_signal_stats(current),
                "enabled": True,
            }
        )

    if cfg.apply_notch:
        current = apply_notch_filter(current, fs, cfg.notch_hz, cfg.notch_q)
        stages.append(
            {
                "step_key": "notch",
                "title_fa": "حذف تداخل برق شهر (Notch Filter)",
                "algorithm": f"IIR Notch Filter ({cfg.notch_hz} Hz, Q={cfg.notch_q})",
                "signal": current.copy(),
                "stats": compute_signal_stats(current),
                "enabled": True,
            }
        )

    effective_band = (cfg.bandpass_low_hz, cfg.bandpass_high_hz)
    if cfg.apply_bandpass:
        current, effective_band = apply_bandpass_filter(
            current, fs, cfg.bandpass_low_hz, cfg.bandpass_high_hz, cfg.bandpass_order
        )
        stages.append(
            {
                "step_key": "bandpass",
                "title_fa": "فیلتر میان‌گذر دیجیتال (Band-Pass)",
                "algorithm": f"Butterworth Band-Pass Order {cfg.bandpass_order} ({effective_band[0]}–{effective_band[1]} Hz)",
                "signal": current.copy(),
                "stats": compute_signal_stats(current),
                "enabled": True,
            }
        )

    artifact_count = 0
    if cfg.remove_artifacts:
        current, artifact_count = suppress_motion_artifacts(current, cfg.artifact_z_thresh)
        stages.append(
            {
                "step_key": "artifact",
                "title_fa": "کاهش آرتیفکت‌های ناگهانی",
                "algorithm": f"Robust MAD Clipping (Z > {cfg.artifact_z_thresh}, اصلاح‌شده: {artifact_count} نمونه)",
                "signal": current.copy(),
                "stats": compute_signal_stats(current),
                "enabled": True,
            }
        )

    if cfg.normalize and cfg.norm_method != "none":
        current = normalize_signal(current, cfg.norm_method)
        stages.append(
            {
                "step_key": "normalize",
                "title_fa": "نرمال‌سازی دامنه",
                "algorithm": f"Amplitude Normalization ({cfg.norm_method})",
                "signal": current.copy(),
                "stats": compute_signal_stats(current),
                "enabled": True,
            }
        )

    return {
        "processed": current,
        "stages": stages,
        "effective_band_hz": effective_band,
        "artifact_samples_clipped": artifact_count,
    }
