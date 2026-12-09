"""طبقه‌بندی فعالیت‌ها و حرکات عضلانی EMG با مدل‌های ML و 1D-CNN."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from modules.emg.analysis import EMG_FEATURE_LABELS_FA
from modules.emg.feature_extraction import extract_emg_window_features
from modules.machine_learning.classifier_bridge import classify_segment

EMG_GESTURE_LABELS_FA: Dict[str, str] = {
    "1": "دست در حالت استراحت (Rest)",
    "2": "مشت کردن دست (Fist Contraction)",
    "3": "خم شدن مچ دست (Wrist Flexion)",
    "4": "باز شدن مچ دست (Wrist Extension)",
    "5": "انحراف رادیال مچ (Radial Deviation)",
    "6": "انحراف اولنار مچ (Ulnar Deviation)",
    "7": "کف دست باز (Extended Palm)",
    "Normal": "فعالیت فیزیکی عادی",
    "Aggressive": "فعالیت فیزیکی پرتنش / تهاجمی",
}


def classify_emg_signal(
    clean_signal: np.ndarray,
    fs: float,
    model_key: str = "random_forest",
) -> Dict[str, Any]:
    """طبقه‌بندی پنجره EMG با مدل مستقل آموزش‌دیده EMG."""
    return classify_segment(
        modality="EMG",
        clean_signal=clean_signal,
        fs=fs,
        extract_features_fn=extract_emg_window_features,
        feature_labels_fa=EMG_FEATURE_LABELS_FA,
        class_descriptions_fa=EMG_GESTURE_LABELS_FA,
        model_key=model_key,
    )
