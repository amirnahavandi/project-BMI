"""رابط مشترک طبقه‌بندی و توضیح‌پذیری برای مدالیته‌های ECG، EEG و EMG."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np

from modules.deep_learning.cnn_1d import load_1d_cnn, predict_with_1d_cnn
from modules.explainability.explainer import (
    explain_1d_cnn_integrated_gradients,
    explain_ml_prediction,
)
from modules.machine_learning.trainer import load_ml_artifact, predict_with_ml


def classify_segment(
    modality: str,
    clean_signal: np.ndarray,
    fs: float,
    extract_features_fn: Callable[[np.ndarray, float], Dict[str, float]],
    feature_labels_fa: Dict[str, str],
    class_descriptions_fa: Optional[Dict[str, str]] = None,
    model_key: str = "random_forest",
) -> Dict[str, Any]:
    """اجرای استنتاج ML یا 1D-CNN روی یک بخش سیگنال به همراه خروجی XAI."""
    mod = modality.upper()
    window = clean_signal[: min(len(clean_signal), int(fs * 2.0))]

    if model_key == "cnn_1d":
        if load_1d_cnn(mod) is None:
            return {
                "available": False,
                "reason_fa": f"مدل 1D-CNN برای {mod} هنوز آموزش داده نشده است. از صفحه «مدل‌های هوش مصنوعی» مدل را روی دیتاست برچسب‌دار آموزش دهید.",
            }
        pred = predict_with_1d_cnn(mod, window)
        xai = explain_1d_cnn_integrated_gradients(mod, window, fs)
    else:
        if load_ml_artifact(mod, model_key) is None:
            return {
                "available": False,
                "reason_fa": f"مدل {model_key} برای {mod} هنوز آموزش داده نشده است. از صفحه «مدل‌های هوش مصنوعی» مدل را آموزش دهید.",
            }
        feats = extract_features_fn(window, fs)
        pred = predict_with_ml(mod, model_key, feats)
        xai = explain_ml_prediction(mod, model_key, feats, feature_labels_fa=feature_labels_fa)

    cls_code = pred["predicted_class"]
    cls_desc = class_descriptions_fa.get(cls_code, cls_code) if class_descriptions_fa else cls_code

    return {
        "available": True,
        "modality": mod,
        "predicted_class": cls_code,
        "predicted_label_fa": cls_desc,
        "confidence": pred["confidence"],
        "probabilities": pred["probabilities"],
        "inference_time_ms": pred["inference_time_ms"],
        "model_key": pred["model_key"],
        "model_name_fa": pred["model_name_fa"],
        "xai": xai,
        "disclaimer_fa": "درصد اطمینان مدل نشانگر شباهت آماری الگو به داده‌های آموزشی است و به معنای احتمال قطعی بیماری بالینی نیست.",
    }
