"""استخراج ویژگی‌های باند فرکانسی، زمان-فرکانس و آماری از سیگنال EEG."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew

from config.signal_config import EEG_BANDS


def compute_hjorth_parameters(sig: np.ndarray) -> Tuple[float, float, float]:
    """محاسبه پارامترهای هیورث (Activity، Mobility، Complexity)."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.size < 4:
        return 0.0, 0.0, 0.0
    d1 = np.diff(arr)
    d2 = np.diff(d1)
    var0 = float(np.var(arr))
    var1 = float(np.var(d1))
    var2 = float(np.var(d2))
    activity = var0
    mobility = float(np.sqrt(var1 / var0)) if var0 > 1e-15 else 0.0
    mob_d1 = float(np.sqrt(var2 / var1)) if var1 > 1e-15 else 0.0
    complexity = float(mob_d1 / mobility) if mobility > 1e-15 else 0.0
    return activity, mobility, complexity


def extract_eeg_features(eeg_signal: np.ndarray, fs: float) -> Dict[str, Any]:
    """استخراج توان مطلق و نسبی باندهای Delta/Theta/Alpha/Beta/Gamma، طیف زمان-فرکانس و ویژگی‌های آماری."""
    sig = np.asarray(eeg_signal, dtype=np.float64)
    nperseg = min(len(sig), max(64, int(fs * 2)))
    freqs, psd = sp_signal.welch(sig, fs=fs, nperseg=nperseg)

    nyq = 0.5 * fs
    total_mask = (freqs >= 0.5) & (freqs <= min(45.0, nyq * 0.98))
    total_power = float(np.trapezoid(psd[total_mask], freqs[total_mask])) if np.any(total_mask) else 1e-12
    total_power = max(total_power, 1e-12)

    abs_powers: Dict[str, float] = {}
    rel_powers: Dict[str, float] = {}
    for band_name, (f_low, f_high) in EEG_BANDS.items():
        eff_high = min(f_high, nyq * 0.98)
        if f_low >= eff_high:
            p_abs = 0.0
        else:
            mask = (freqs >= f_low) & (freqs <= eff_high)
            p_abs = float(np.trapezoid(psd[mask], freqs[mask])) if np.sum(mask) >= 2 else 0.0
        abs_powers[band_name] = round(p_abs, 4)
        rel_powers[band_name] = round((p_abs / total_power) * 100.0, 2)

    # Spectral entropy
    psd_norm = psd[total_mask]
    psd_sum = float(np.sum(psd_norm))
    if psd_sum > 1e-15 and psd_norm.size > 1:
        p_dist = psd_norm / psd_sum
        p_dist = p_dist[p_dist > 0]
        spec_entropy = float(-np.sum(p_dist * np.log2(p_dist)) / np.log2(len(psd_norm)))
    else:
        spec_entropy = 0.0

    activity, mobility, complexity = compute_hjorth_parameters(sig)
    dominant_band = max(rel_powers.items(), key=lambda kv: kv[1])[0]

    # STFT spectrogram for time-frequency visualization
    stft_nperseg = min(len(sig), max(32, int(fs * 1.0)))
    f_tf, t_tf, zxx = sp_signal.stft(sig, fs=fs, nperseg=stft_nperseg, noverlap=stft_nperseg // 2)
    freq_limit_mask = f_tf <= min(45.0, nyq)
    tf_power = np.abs(zxx[freq_limit_mask, :]) ** 2
    f_tf = f_tf[freq_limit_mask]

    features: Dict[str, Any] = {
        "total_power": round(total_power, 4),
        "delta_abs": abs_powers["Delta"],
        "theta_abs": abs_powers["Theta"],
        "alpha_abs": abs_powers["Alpha"],
        "beta_abs": abs_powers["Beta"],
        "gamma_abs": abs_powers["Gamma"],
        "delta_rel_pct": rel_powers["Delta"],
        "theta_rel_pct": rel_powers["Theta"],
        "alpha_rel_pct": rel_powers["Alpha"],
        "beta_rel_pct": rel_powers["Beta"],
        "gamma_rel_pct": rel_powers["Gamma"],
        "alpha_theta_ratio": round(abs_powers["Alpha"] / max(abs_powers["Theta"], 1e-9), 4),
        "spectral_entropy": round(spec_entropy, 4),
        "hjorth_activity": round(activity, 4),
        "hjorth_mobility": round(mobility, 4),
        "hjorth_complexity": round(complexity, 4),
        "signal_rms": round(float(np.sqrt(np.mean(sig ** 2))), 4),
        "signal_std": round(float(np.std(sig)), 4),
        "signal_skewness": round(float(skew(sig)) if sig.size > 3 else 0.0, 4),
        "signal_kurtosis": round(float(kurtosis(sig)) if sig.size > 3 else 0.0, 4),
    }

    return {
        "features": features,
        "abs_powers": abs_powers,
        "rel_powers": rel_powers,
        "dominant_band": dominant_band,
        "psd": (freqs, psd),
        "spectrogram": (t_tf, f_tf, tf_power),
    }


def extract_eeg_window_features(window: np.ndarray, fs: float) -> Dict[str, float]:
    """استخراج بردار ویژگی عددی یک پنجره EEG برای مدل‌های یادگیری ماشین."""
    res = extract_eeg_features(window, fs)
    return {k: float(v) for k, v in res["features"].items()}
