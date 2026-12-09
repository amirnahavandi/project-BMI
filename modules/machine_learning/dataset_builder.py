"""ساخت پنجره‌های برچسب‌دار بدون نشت داده برای آموزش و ارزیابی مدل‌های ECG، EEG و EMG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.signal_loader import LoadedSignal
from core.signal_validator import repair_non_finite
from modules.ecg.feature_extraction import extract_ecg_window_features
from modules.ecg.preprocessing import preprocess_ecg
from modules.eeg.feature_extraction import extract_eeg_window_features
from modules.eeg.preprocessing import preprocess_eeg
from modules.emg.feature_extraction import extract_emg_window_features
from modules.emg.preprocessing import preprocess_emg


@dataclass
class PreparedModalityDataset:
    """مجموعه پنجره‌های آماده‌شده برای آموزش ML و 1D-CNN در یک مدالیته مشخص."""

    modality: str
    feature_df: pd.DataFrame
    windows: np.ndarray  # shape: (n_windows, window_len)
    labels: np.ndarray  # string labels
    groups: np.ndarray  # contiguous block or subject IDs to reduce temporal leakage
    fs: float
    window_sec: float
    class_counts: Dict[str, int]


def _preprocess_for_modality(sig: np.ndarray, fs: float, modality: str) -> np.ndarray:
    m = modality.upper()
    if m == "ECG":
        return preprocess_ecg(sig, fs)["processed"]
    if m == "EEG":
        return preprocess_eeg(sig, fs)["processed"]
    if m == "EMG":
        return preprocess_emg(sig, fs)["processed"]
    raise ValueError(f"مدالیته نامعتبر است: {modality}")


def _extract_window_features_for_modality(win: np.ndarray, fs: float, modality: str) -> Dict[str, float]:
    m = modality.upper()
    if m == "ECG":
        return extract_ecg_window_features(win, fs)
    if m == "EEG":
        return extract_eeg_window_features(win, fs)
    if m == "EMG":
        return extract_emg_window_features(win, fs)
    raise ValueError(f"مدالیته نامعتبر است: {modality}")


def build_labeled_windows(
    loaded: LoadedSignal,
    channel: str | int = 0,
    window_sec: Optional[float] = None,
    overlap: float = 0.5,
    subject_id: Optional[str] = None,
) -> PreparedModalityDataset:
    """تولید پنجره‌های برچسب‌دار از سیگنال واقعی بدون تداخل مرز کلاس‌ها."""
    mod = loaded.modality.upper()
    fs = loaded.sampling_frequency
    if not fs or fs <= 0:
        raise ValueError("نرخ نمونه‌برداری برای بخش‌بندی پنجره‌ها مشخص نیست.")

    if window_sec is None:
        window_sec = 2.0 if mod == "ECG" else (2.0 if mod == "EEG" else 0.5)

    win_len = max(32, int(round(window_sec * fs)))
    step = max(8, int(round(win_len * (1.0 - overlap))))

    raw_all = repair_non_finite(loaded.signals)
    ch_idx = loaded.channel_names.index(channel) if isinstance(channel, str) and channel in loaded.channel_names else int(channel) if isinstance(channel, int) else 0
    clean_sig = _preprocess_for_modality(raw_all[:, ch_idx], fs, mod)

    windows: List[np.ndarray] = []
    feat_rows: List[Dict[str, float]] = []
    labels: List[str] = []
    groups: List[str] = []

    # Case 1: WFDB beat annotations (ECG)
    beat_annots = [a for a in loaded.annotations if "sample" in a and "symbol" in a]
    if mod == "ECG" and beat_annots and loaded.labels is None:
        half_w = win_len // 2
        for idx, ann in enumerate(beat_annots):
            sym = str(ann["symbol"])
            if sym in {"+", "~", "|", "Q"}:
                continue
            center = int(ann["sample"])
            s = center - half_w
            e = s + win_len
            if s < 0 or e > len(clean_sig):
                continue
            w = clean_sig[s:e]
            windows.append(w)
            feat_rows.append(_extract_window_features_for_modality(w, fs, mod))
            labels.append(sym)
            # Group into temporal blocks of ~10 beats so adjacent beats stay in same split if no subject_id
            groups.append(subject_id if subject_id else f"blk_{idx // 10}")

    # Case 2: Interval annotations (EDF / CHB-MIT Seizure / Non-Seizure)
    elif any("start_sec" in a and "end_sec" in a for a in loaded.annotations):
        sample_labels = np.array(["Non-Seizure" if mod == "EEG" else "Background"] * len(clean_sig), dtype=object)
        for ann in loaded.annotations:
            if "start_sec" in ann and "end_sec" in ann:
                s_idx = max(0, int(round(float(ann["start_sec"]) * fs)))
                e_idx = min(len(clean_sig), int(round(float(ann["end_sec"]) * fs)))
                if e_idx > s_idx:
                    sample_labels[s_idx:e_idx] = str(ann["symbol"])
        _slice_contiguous_labeled_blocks(
            clean_sig, sample_labels, win_len, step, fs, mod, subject_id, windows, feat_rows, labels, groups
        )

    # Case 3: Per-sample label column (CSV / TXT / UCI EMG)
    elif loaded.labels is not None and len(loaded.labels) == len(clean_sig):
        sample_labels = np.asarray(loaded.labels).astype(str)
        _slice_contiguous_labeled_blocks(
            clean_sig, sample_labels, win_len, step, fs, mod, subject_id, windows, feat_rows, labels, groups
        )
    else:
        raise ValueError(
            "دیتاست انتخاب‌شده فاقد برچسب‌های مرجع (Label/Annotation) برای آموزش مدل نظارت‌شده است."
        )

    if len(windows) < 6:
        raise ValueError(
            f"تعداد پنجره‌های برچسب‌دار کافی نیست ({len(windows)} پنجره). طول داده یا اندازه پنجره را بررسی کنید."
        )

    feature_df = pd.DataFrame(feat_rows).fillna(0.0)
    y_arr = np.asarray(labels, dtype=str)
    unique, counts = np.unique(y_arr, return_counts=True)
    if len(unique) < 2:
        raise ValueError(
            f"برای آموزش طبقه‌بند حداقل ۲ کلاس متمایز لازم است؛ در داده فعلی فقط کلاس '{unique[0]}' یافت شد."
        )

    return PreparedModalityDataset(
        modality=mod,
        feature_df=feature_df,
        windows=np.asarray(windows, dtype=np.float32),
        labels=y_arr,
        groups=np.asarray(groups, dtype=str),
        fs=fs,
        window_sec=window_sec,
        class_counts={str(u): int(c) for u, c in zip(unique, counts)},
    )


def _slice_contiguous_labeled_blocks(
    clean_sig: np.ndarray,
    sample_labels: np.ndarray,
    win_len: int,
    step: int,
    fs: float,
    mod: str,
    subject_id: Optional[str],
    windows: List[np.ndarray],
    feat_rows: List[Dict[str, float]],
    labels: List[str],
    groups: List[str],
) -> None:
    """برش پنجره‌ها فقط در درون بازه‌های هم‌برچسب (جلوگیری از نشت بین دو کلاس)."""
    n = len(clean_sig)
    start = 0
    block_idx = 0
    while start < n:
        lbl = str(sample_labels[start])
        end = start + 1
        while end < n and str(sample_labels[end]) == lbl:
            end += 1

        # Skip unmarked class "0" in UCI EMG Gestures when labeled classes exist
        if not (mod == "EMG" and lbl in {"0", "0.0"}):
            block_len = end - start
            if block_len >= win_len:
                # Split long contiguous blocks into sub-blocks to allow group-wise splitting without leakage
                pos = start
                while pos + win_len <= end:
                    w = clean_sig[pos : pos + win_len]
                    windows.append(w)
                    feat_rows.append(_extract_window_features_for_modality(w, fs, mod))
                    labels.append(lbl)
                    sub_blk = (pos - start) // max(win_len * 2, 1)
                    groups.append(subject_id if subject_id else f"blk_{block_idx}_{sub_blk}")
                    pos += step
        block_idx += 1
        start = end
