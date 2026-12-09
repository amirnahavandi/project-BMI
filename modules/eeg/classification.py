"""طبقه‌بندی بخش‌های سیگنال EEG (مانند بخش‌های عادی در برابر رویدادهای تشنجی CHB-MIT)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from modules.eeg.analysis import EEG_FEATURE_LABELS_FA
from modules.eeg.feature_extraction import extract_eeg_window_features
from modules.machine_learning.classifier_bridge import classify_segment

EEG_CLASS_LABELS_FA: Dict[str, str] = {
    "Non-Seizure": "الگوی پایه / غیرتشنجی (Non-Seizure)",
    "Seizure": "الگوی هم‌خوان با رویداد برچسب‌خورده تشنجی (Seizure Segment)",
}


def classify_eeg_signal(
    clean_signal: np.ndarray,
    fs: float,
    model_key: str = "random_forest",
) -> Dict[str, Any]:
    """طبقه‌بندی یک پنجره EEG با مدل مستقل آموزش‌دیده EEG."""
    return classify_segment(
        modality="EEG",
        clean_signal=clean_signal,
        fs=fs,
        extract_features_fn=extract_eeg_window_features,
        feature_labels_fa=EEG_FEATURE_LABELS_FA,
        class_descriptions_fa=EEG_CLASS_LABELS_FA,
        model_key=model_key,
    )
