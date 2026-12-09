"""طبقه‌بندی الگوهای ریتم و ضربان ECG با مدل‌های ML و 1D-CNN."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from config.signal_config import MIT_BIH_BEAT_DESCRIPTIONS_FA
from modules.ecg.analysis import FEATURE_LABELS_FA
from modules.ecg.feature_extraction import extract_ecg_window_features
from modules.machine_learning.classifier_bridge import classify_segment


def classify_ecg_signal(
    clean_signal: np.ndarray,
    fs: float,
    model_key: str = "random_forest",
) -> Dict[str, Any]:
    """طبقه‌بندی بخش یا ضربان ECG با مدل مستقل آموزش‌دیده ECG."""
    return classify_segment(
        modality="ECG",
        clean_signal=clean_signal,
        fs=fs,
        extract_features_fn=extract_ecg_window_features,
        feature_labels_fa=FEATURE_LABELS_FA,
        class_descriptions_fa=MIT_BIH_BEAT_DESCRIPTIONS_FA,
        model_key=model_key,
    )
