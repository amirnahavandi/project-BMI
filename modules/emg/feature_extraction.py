"""استخراج ویژگی‌های حوزه زمان و فرکانس از سیگنال EMG."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew


def extract_emg_features(clean_emg: np.ndarray, fs: float, envelope: np.ndarray | None = None) -> Dict[str, Any]:
    """استخراج شاخص‌های استاندارد EMG: RMS، MAV، IEMG، WL، ZC، SSC، MDF و MNF."""
    sig = np.asarray(clean_emg, dtype=np.float64)
    if sig.size < 4:
        return {"features": {}, "psd": (np.array([]), np.array([]))}

    abs_sig = np.abs(sig)
    rms = float(np.sqrt(np.mean(sig ** 2)))
    mav = float(np.mean(abs_sig))
    iemg = float(np.sum(abs_sig))
    waveform_length = float(np.sum(np.abs(np.diff(sig))))
    variance = float(np.var(sig))

    # Zero Crossings with small noise deadband
    thresh = 0.01 * float(np.std(sig))
    s1 = sig[:-1]
    s2 = sig[1:]
    zc = int(np.sum(((s1 * s2) < 0) & (np.abs(s1 - s2) >= thresh)))

    # Slope Sign Changes
    d1 = sig[1:-1] - sig[:-2]
    d2 = sig[1:-1] - sig[2:]
    ssc = int(np.sum(((d1 * d2) > 0) & ((np.abs(d1) >= thresh) | (np.abs(d2) >= thresh))))

    # Frequency domain features (MNF, MDF, Total Power)
    nperseg = min(len(sig), max(64, int(fs)))
    freqs, psd = sp_signal.welch(sig, fs=fs, nperseg=nperseg)
    psd_sum = float(np.sum(psd))
    if psd_sum > 1e-15:
        mean_freq = float(np.sum(freqs * psd) / psd_sum)
        cum_psd = np.cumsum(psd)
        med_idx = int(np.searchsorted(cum_psd, 0.5 * cum_psd[-1]))
        median_freq = float(freqs[min(med_idx, len(freqs) - 1)])
        total_power = float(np.trapezoid(psd, freqs))
    else:
        mean_freq = 0.0
        median_freq = 0.0
        total_power = 0.0

    # Muscle activation ratio via envelope threshold
    if envelope is None:
        envelope = abs_sig
    env_thresh = max(float(np.median(envelope)) * 1.5, float(np.mean(envelope)) * 0.75)
    active_ratio_pct = float(np.mean(envelope > env_thresh) * 100.0) if envelope.size else 0.0

    features = {
        "rms": round(rms, 5),
        "mav": round(mav, 5),
        "iemg": round(iemg, 3),
        "waveform_length": round(waveform_length, 3),
        "variance": round(variance, 6),
        "zero_crossings": zc,
        "slope_sign_changes": ssc,
        "mean_frequency_hz": round(mean_freq, 2),
        "median_frequency_hz": round(median_freq, 2),
        "total_power": round(total_power, 5),
        "active_contraction_pct": round(active_ratio_pct, 2),
        "signal_skewness": round(float(skew(sig)), 4),
        "signal_kurtosis": round(float(kurtosis(sig)), 4),
    }

    return {
        "features": features,
        "psd": (freqs, psd),
        "activation_threshold": round(env_thresh, 5),
    }


def extract_emg_window_features(window: np.ndarray, fs: float) -> Dict[str, float]:
    """استخراج بردار ویژگی عددی یک پنجره EMG برای یادگیری ماشین."""
    res = extract_emg_features(window, fs)
    return {k: float(v) for k, v in res["features"].items()}
