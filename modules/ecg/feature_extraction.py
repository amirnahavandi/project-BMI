"""استخراج ویژگی‌های زمانی، مرفولوژیک و آماری از سیگنال ECG."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew


def detect_r_peaks(ecg_signal: np.ndarray, fs: float) -> np.ndarray:
    """تشخیص قله‌های R با NeuroKit2 و روش پشتیبان Pan-Tompkins ساده‌شده."""
    sig = np.asarray(ecg_signal, dtype=np.float64)
    if sig.size < int(fs * 0.8):
        return np.array([], dtype=int)

    try:
        import neurokit2 as nk

        _, info = nk.ecg_peaks(sig, sampling_rate=int(round(fs)), method="neurokit")
        peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
        if peaks.size >= 2:
            return peaks
    except Exception:
        pass

    # Fallback: derivative + squared envelope + find_peaks
    nyq = 0.5 * fs
    low = min(5.0, nyq * 0.4)
    high = min(15.0, nyq * 0.9)
    if low < high and sig.size > 24:
        sos = sp_signal.butter(2, [low / nyq, high / nyq], btype="bandpass", output="sos")
        qrs = sp_signal.sosfiltfilt(sos, sig)
    else:
        qrs = sig - np.mean(sig)

    energy = np.convolve(qrs ** 2, np.ones(max(3, int(0.12 * fs))) / max(3, int(0.12 * fs)), mode="same")
    min_dist = max(1, int(0.32 * fs))
    prom = max(1e-9, float(np.std(energy)) * 0.5)
    peaks, _ = sp_signal.find_peaks(energy, distance=min_dist, prominence=prom)
    # Refine each peak to local maximum of |sig|
    win = max(1, int(0.06 * fs))
    refined = []
    for pk in peaks:
        s = max(0, pk - win)
        e = min(len(sig), pk + win + 1)
        refined.append(int(s + np.argmax(np.abs(sig[s:e]))))
    return np.unique(np.asarray(refined, dtype=int))


def estimate_qrs_duration_ms(ecg_signal: np.ndarray, r_peaks: np.ndarray, fs: float) -> float:
    """تخمین میانگین پهنای کمپلکس QRS بر حسب میلی‌ثانیه."""
    if r_peaks.size == 0 or fs <= 0:
        return 0.0
    half_win = int(0.08 * fs)
    durations_ms: List[float] = []
    for pk in r_peaks:
        s = max(0, pk - half_win)
        e = min(len(ecg_signal), pk + half_win + 1)
        seg = np.abs(ecg_signal[s:e] - np.median(ecg_signal[s:e]))
        if seg.size < 3:
            continue
        peak_val = float(np.max(seg))
        if peak_val < 1e-9:
            continue
        above = np.where(seg >= 0.2 * peak_val)[0]
        if above.size >= 2:
            width_samples = int(above[-1] - above[0] + 1)
            durations_ms.append(width_samples * 1000.0 / fs)
    return round(float(np.median(durations_ms)), 2) if durations_ms else 0.0


def extract_ecg_features(ecg_signal: np.ndarray, fs: float) -> Dict[str, Any]:
    """استخراج مجموعه جامع ویژگی‌های ECG شامل قله‌های R، فواصل RR، HRV، QRS و آمار سیگنال."""
    sig = np.asarray(ecg_signal, dtype=np.float64)
    r_peaks = detect_r_peaks(sig, fs)

    if r_peaks.size >= 2:
        rr_sec = np.diff(r_peaks) / fs
        # Filter physiologically plausible RR intervals (0.25s - 2.5s)
        valid_rr = rr_sec[(rr_sec >= 0.25) & (rr_sec <= 2.5)]
        if valid_rr.size == 0:
            valid_rr = rr_sec
        rr_ms = valid_rr * 1000.0
        mean_rr_ms = float(np.mean(rr_ms))
        sdnn_ms = float(np.std(rr_ms, ddof=1)) if rr_ms.size > 1 else 0.0
        rmssd_ms = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2))) if rr_ms.size > 1 else 0.0
        nn50 = int(np.sum(np.abs(np.diff(rr_ms)) > 50.0)) if rr_ms.size > 1 else 0
        pnn50 = float(nn50 / max(1, rr_ms.size - 1) * 100.0)
        heart_rate_bpm = float(60000.0 / mean_rr_ms) if mean_rr_ms > 0 else 0.0
    else:
        rr_ms = np.array([], dtype=np.float64)
        mean_rr_ms = 0.0
        sdnn_ms = 0.0
        rmssd_ms = 0.0
        pnn50 = 0.0
        heart_rate_bpm = 0.0

    qrs_ms = estimate_qrs_duration_ms(sig, r_peaks, fs)
    r_amps = sig[r_peaks] if r_peaks.size > 0 else np.array([0.0])

    # Spectral energy ratio (QRS band 5-15 Hz vs total 0.5-40 Hz)
    freqs, psd = sp_signal.welch(sig, fs=fs, nperseg=min(len(sig), max(64, int(fs * 2))))
    qrs_mask = (freqs >= 5.0) & (freqs <= 15.0)
    tot_mask = (freqs >= 0.5) & (freqs <= min(40.0, 0.49 * fs))
    tot_power = float(np.trapezoid(psd[tot_mask], freqs[tot_mask])) if np.any(tot_mask) else 1e-12
    qrs_power = float(np.trapezoid(psd[qrs_mask], freqs[qrs_mask])) if np.any(qrs_mask) else 0.0
    qrs_energy_ratio = float(qrs_power / max(tot_power, 1e-12))

    zero_crossings = int(np.sum(np.diff(np.signbit(sig - np.mean(sig)))))
    features = {
        "beat_count": int(r_peaks.size),
        "heart_rate_bpm": round(heart_rate_bpm, 2),
        "mean_rr_ms": round(mean_rr_ms, 2),
        "sdnn_ms": round(sdnn_ms, 2),
        "rmssd_ms": round(rmssd_ms, 2),
        "pnn50_pct": round(pnn50, 2),
        "qrs_duration_ms": round(qrs_ms, 2),
        "mean_r_amplitude": round(float(np.mean(r_amps)), 4),
        "std_r_amplitude": round(float(np.std(r_amps)), 4),
        "signal_rms": round(float(np.sqrt(np.mean(sig ** 2))), 4),
        "signal_std": round(float(np.std(sig)), 4),
        "signal_skewness": round(float(skew(sig)) if sig.size > 3 else 0.0, 4),
        "signal_kurtosis": round(float(kurtosis(sig)) if sig.size > 3 else 0.0, 4),
        "qrs_energy_ratio": round(qrs_energy_ratio, 4),
        "zero_crossings": zero_crossings,
    }

    return {
        "features": features,
        "r_peaks": r_peaks,
        "rr_intervals_ms": rr_ms,
    }


def extract_ecg_window_features(window: np.ndarray, fs: float) -> Dict[str, float]:
    """استخراج بردار ویژگی عددی برای یک پنجره زمانی جهت آموزش یا پیش‌بینی ML."""
    res = extract_ecg_features(window, fs)
    return {k: float(v) for k, v in res["features"].items()}
