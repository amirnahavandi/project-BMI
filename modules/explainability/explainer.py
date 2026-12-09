"""روش‌های توضیح‌پذیری مدل‌های یادگیری ماشین (SHAP و Feature Importance) و یادگیری عمیق (Integrated Gradients و Saliency)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch

from modules.deep_learning.cnn_1d import Signal1DCNN, _apply_standardizer, load_1d_cnn
from modules.machine_learning.trainer import load_ml_artifact


def explain_ml_prediction(
    modality: str,
    model_key: str,
    feature_dict: Dict[str, float],
    feature_labels_fa: Optional[Dict[str, str]] = None,
    top_k: int = 8,
) -> Dict[str, Any]:
    """توضیح پیش‌بینی مدل ML با استفاده از SHAP (در صورت پشتیبانی) و اهمیت ویژگی‌ها."""
    artifact = load_ml_artifact(modality, model_key)
    if artifact is None:
        raise FileNotFoundError(f"مدل {model_key} برای {modality} یافت نشد.")

    feature_names: List[str] = artifact["feature_names"]
    pipe = artifact["pipeline"]
    le = artifact["label_encoder"]
    x_raw = np.array([[float(feature_dict.get(f, 0.0)) for f in feature_names]], dtype=np.float64)

    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]
    x_scaled = scaler.transform(x_raw)
    pred_idx = int(clf.predict(x_scaled)[0])
    pred_label = str(le.inverse_transform([pred_idx])[0])

    # 1. Global / Local Feature Importance
    global_importance: Dict[str, float] = {}
    if hasattr(clf, "feature_importances_"):
        imp = np.asarray(clf.feature_importances_, dtype=np.float64)
        global_importance = {f: round(float(v), 5) for f, v in zip(feature_names, imp)}
    else:
        # Fallback for SVM: standardized absolute deviation magnitude
        abs_z = np.abs(x_scaled[0])
        tot = float(np.sum(abs_z)) + 1e-12
        global_importance = {f: round(float(v / tot), 5) for f, v in zip(feature_names, abs_z)}

    # 2. Local attribution with SHAP
    local_contributions: Dict[str, float] = {}
    method_used = "Feature Importance"
    try:
        import shap

        if model_key == "random_forest" or (model_key == "gradient_boosting" and len(le.classes_) == 2):
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(x_scaled)
            if isinstance(shap_vals, list):
                vals = np.asarray(shap_vals[pred_idx][0], dtype=np.float64)
            else:
                arr = np.asarray(shap_vals, dtype=np.float64)
                vals = arr[0, :, pred_idx] if arr.ndim == 3 else arr[0]
            local_contributions = {f: round(float(v), 5) for f, v in zip(feature_names, vals)}
            method_used = "SHAP TreeExplainer"
        else:
            # Kernel-free local sensitivity using standardized feature contribution weighted by importance
            vals = x_scaled[0] * np.array([global_importance[f] for f in feature_names])
            local_contributions = {f: round(float(v), 5) for f, v in zip(feature_names, vals)}
            method_used = "Weighted Feature Attribution"
    except Exception:
        vals = x_scaled[0] * np.array([global_importance[f] for f in feature_names])
        local_contributions = {f: round(float(v), 5) for f, v in zip(feature_names, vals)}

    # Rank top features
    ranked = sorted(
        feature_names,
        key=lambda f: abs(local_contributions.get(f, 0.0)) + global_importance.get(f, 0.0),
        reverse=True,
    )[:top_k]

    top_items = []
    for fname in ranked:
        lbl = feature_labels_fa.get(fname, fname) if feature_labels_fa else fname
        top_items.append(
            {
                "feature": fname,
                "label_fa": lbl,
                "value": round(float(feature_dict.get(fname, 0.0)), 4),
                "importance": global_importance.get(fname, 0.0),
                "attribution": local_contributions.get(fname, 0.0),
            }
        )

    top_names_fa = "، ".join(item["label_fa"] for item in top_items[:3])
    summary_fa = (
        f"مدل با روش {method_used} نمونه را در کلاس «{pred_label}» قرار داد. "
        f"بیشترین اثرگذاری مربوط به ویژگی‌های {top_names_fa} بوده است."
    )

    return {
        "method": method_used,
        "predicted_class": pred_label,
        "top_features": top_items,
        "summary_fa": summary_fa,
        "limitations_fa": "مقادیر توضیح‌پذیری نشان‌دهنده همبستگی آماری ویژگی‌ها با خروجی مدل بر روی داده‌های آموزشی است و نباید به عنوان علت‌یابی قطعی بالینی تفسیر شود.",
    }


def explain_1d_cnn_integrated_gradients(
    modality: str,
    window: np.ndarray,
    fs: float,
    steps: int = 24,
) -> Dict[str, Any]:
    """محاسبه Integrated Gradients و نقشه برجستگی (Saliency) روی سیگنال برای مدل 1D-CNN."""
    ckpt = load_1d_cnn(modality)
    if ckpt is None:
        raise FileNotFoundError(f"مدل 1D-CNN برای {modality} یافت نشد.")

    model: Signal1DCNN = ckpt["model"]
    classes: List[str] = ckpt["classes"]
    target_len = int(ckpt["window_len"])

    arr = np.asarray(window, dtype=np.float32)
    if len(arr) != target_len:
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, target_len)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    norm_w = _apply_standardizer(
        arr[np.newaxis, :],
        float(ckpt.get("scaler_mean", 0.0)),
        float(ckpt.get("scaler_std", 1.0)),
    )[:, np.newaxis, :]
    x_input = torch.from_numpy(norm_w)
    baseline = torch.zeros_like(x_input)

    model.eval()
    with torch.no_grad():
        logits = model(x_input)
        probs = torch.softmax(logits, dim=1).numpy()[0]
        target_idx = int(np.argmax(probs))

    # Integrated Gradients: average gradients along straight-line path baseline -> x_input
    alphas = torch.linspace(0.0, 1.0, steps=steps).view(-1, 1, 1)
    scaled_inputs = baseline + alphas * (x_input - baseline)
    scaled_inputs.requires_grad_(True)

    out = model(scaled_inputs)
    target_scores = out[:, target_idx].sum()
    model.zero_grad()
    target_scores.backward()

    grads = scaled_inputs.grad.detach()
    avg_grads = grads.mean(dim=0, keepdim=True)
    ig = ((x_input - baseline) * avg_grads).squeeze().numpy()
    saliency = np.abs(ig)
    max_sal = float(np.max(saliency))
    if max_sal > 1e-12:
        saliency_norm = saliency / max_sal
    else:
        saliency_norm = saliency

    # Identify top important time segments
    seg_len = max(1, target_len // 10)
    seg_scores = []
    duration_sec = len(window) / fs if fs > 0 else target_len / 100.0
    for i in range(0, target_len, seg_len):
        end_i = min(target_len, i + seg_len)
        score = float(np.mean(saliency_norm[i:end_i]))
        t_start = (i / target_len) * duration_sec
        t_end = (end_i / target_len) * duration_sec
        seg_scores.append(
            {
                "t_start_sec": round(t_start, 3),
                "t_end_sec": round(t_end, 3),
                "importance": round(score, 4),
            }
        )
    top_segments = sorted(seg_scores, key=lambda d: d["importance"], reverse=True)[:3]

    seg_desc = "، ".join(f"{s['t_start_sec']}–{s['t_end_sec']} ثانیه" for s in top_segments)
    return {
        "method": "Integrated Gradients (1D-CNN)",
        "predicted_class": classes[target_idx],
        "confidence": round(float(probs[target_idx]), 4),
        "signal_normalized": norm_w[0, 0],
        "attributions": ig,
        "saliency_norm": saliency_norm,
        "time_axis": np.linspace(0.0, duration_sec, target_len),
        "top_segments": top_segments,
        "summary_fa": (
            f"شبکه 1D-CNN بر اساس روش Integrated Gradients بیشترین تمرکز را روی بازه‌های زمانی {seg_desc} "
            f"برای طبقه‌بندی الگو به عنوان «{classes[target_idx]}» داشته است."
        ),
        "limitations_fa": "نقشه برجستگی نقاط حساس سیگنال را برای مدل عصبی نمایش می‌دهد و به تنهایی نشانه قطعی آسیب پاتولوژیک نیست.",
    }
