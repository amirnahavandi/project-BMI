"""آموزش، ارزیابی و ذخیره‌سازی مدل‌های یادگیری ماشین (Random Forest، SVM، Gradient Boosting)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from config.settings import MODELS_DIR, RANDOM_SEED
from modules.machine_learning.dataset_builder import PreparedModalityDataset


ML_MODEL_LABELS_FA: Dict[str, str] = {
    "random_forest": "جنگل تصادفی (Random Forest)",
    "svm": "ماشین بردار پشتیبان (SVM - RBF)",
    "gradient_boosting": "تقویت گرادیان (Gradient Boosting)",
}


def get_modality_model_dir(modality: str) -> Path:
    d = MODELS_DIR / modality.lower()
    d.mkdir(parents=True, exist_ok=True)
    return d


def split_dataset_no_leakage(
    dataset: PreparedModalityDataset,
    test_size: float = 0.25,
    random_state: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """تقسیم مجموعه داده به آموزش و آزمون با رعایت گروه‌بندی (جلوگیری از نشت زمانی/آزمودنی)."""
    y = dataset.labels
    groups = dataset.groups
    n = len(y)
    unique_groups = np.unique(groups)

    # Try group-aware split when every class appears in multiple groups
    if len(unique_groups) >= 4:
        gss = GroupShuffleSplit(n_splits=5, test_size=test_size, random_state=random_state)
        for train_idx, test_idx in gss.split(np.zeros(n), y, groups):
            if len(np.unique(y[train_idx])) == len(np.unique(y)) and len(np.unique(y[test_idx])) == len(np.unique(y)):
                return train_idx, test_idx, "Group-Wise Split (ضد نشت زمانی/آزمودنی)"

    # Fallback: StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(sss.split(np.zeros(n), y))
    return train_idx, test_idx, "Stratified Split"


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    classes: List[str],
    train_time_sec: float,
    infer_time_ms: float,
) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()

    roc_auc: Optional[float] = None
    if y_prob is not None and len(classes) >= 2:
        try:
            if len(classes) == 2:
                roc_auc = round(float(roc_auc_score(y_true, y_prob[:, 1])), 4)
            else:
                roc_auc = round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")), 4)
        except Exception:
            roc_auc = None

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "f1_macro": round(f1_mac, 4),
        "f1_weighted": round(f1_w, 4),
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classes": classes,
        "train_time_sec": round(train_time_sec, 4),
        "inference_time_ms_per_sample": round(infer_time_ms, 4),
    }


def train_ml_models(
    dataset: PreparedModalityDataset,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """آموزش مستقل ۳ مدل Random Forest، SVM و Gradient Boosting برای یک مدالیته."""
    X = dataset.feature_df.to_numpy(dtype=np.float64)
    feature_names = list(dataset.feature_df.columns)
    le = LabelEncoder()
    y = le.fit_transform(dataset.labels)
    classes = [str(c) for c in le.classes_]

    train_idx, test_idx, split_strategy = split_dataset_no_leakage(dataset, test_size=0.25, random_state=random_state)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    min_class_cnt = int(np.min(np.bincount(y_train)))
    if min_class_cnt >= 2:
        svm_clf = CalibratedClassifierCV(
            SVC(kernel="rbf", C=2.0, class_weight="balanced", random_state=random_state),
            cv=min(3, min_class_cnt),
            ensemble=False,
        )
    else:
        svm_clf = SVC(kernel="rbf", C=2.0, probability=True, class_weight="balanced", random_state=random_state)

    models_spec = {
        "random_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=10,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", svm_clf),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        learning_rate=0.08,
                        max_depth=3,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    model_dir = get_modality_model_dir(dataset.modality)
    results: Dict[str, Any] = {}
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    for model_key, pipe in models_spec.items():
        t0 = time.perf_counter()
        if model_key == "gradient_boosting":
            pipe.fit(X_train, y_train, clf__sample_weight=sample_weights)
        else:
            pipe.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        infer_ms = ((time.perf_counter() - t1) / max(1, len(X_test))) * 1000.0
        y_prob = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

        metrics = _compute_metrics(y_test, y_pred, y_prob, classes, train_sec, infer_ms)
        metrics["model_key"] = model_key
        metrics["model_name_fa"] = ML_MODEL_LABELS_FA[model_key]
        metrics["split_strategy"] = split_strategy
        metrics["n_train"] = int(len(X_train))
        metrics["n_test"] = int(len(X_test))

        artifact = {
            "pipeline": pipe,
            "label_encoder": le,
            "feature_names": feature_names,
            "modality": dataset.modality,
            "fs": dataset.fs,
            "window_sec": dataset.window_sec,
            "metrics": metrics,
        }
        artifact_path = model_dir / f"ml_{model_key}.joblib"
        joblib.dump(artifact, artifact_path)
        metrics["artifact_path"] = str(artifact_path)
        results[model_key] = metrics

    summary_path = model_dir / "ml_evaluation_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "modality": dataset.modality,
        "split_strategy": split_strategy,
        "classes": classes,
        "feature_names": feature_names,
        "n_windows": int(len(y)),
        "models": results,
    }


def load_ml_artifact(modality: str, model_key: str) -> Optional[Dict[str, Any]]:
    """بارگذاری ایمن مدل ذخیره‌شده یادگیری ماشین برای مدالیته مشخص."""
    p = get_modality_model_dir(modality) / f"ml_{model_key}.joblib"
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception:
        return None


def predict_with_ml(
    modality: str,
    model_key: str,
    feature_dict: Dict[str, float],
) -> Dict[str, Any]:
    """پیش‌بینی الگو روی یک پنجره یا سیگنال با مدل آموزش‌دیده."""
    artifact = load_ml_artifact(modality, model_key)
    if artifact is None:
        raise FileNotFoundError(f"مدل {model_key} برای {modality} هنوز آموزش داده نشده است.")

    feature_names: List[str] = artifact["feature_names"]
    x_vec = np.array([[float(feature_dict.get(f, 0.0)) for f in feature_names]], dtype=np.float64)
    pipe: Pipeline = artifact["pipeline"]
    le: LabelEncoder = artifact["label_encoder"]

    t0 = time.perf_counter()
    pred_idx = int(pipe.predict(x_vec)[0])
    infer_ms = (time.perf_counter() - t0) * 1000.0
    probs = pipe.predict_proba(x_vec)[0] if hasattr(pipe, "predict_proba") else None
    pred_label = str(le.inverse_transform([pred_idx])[0])
    confidence = float(np.max(probs)) if probs is not None else 1.0

    prob_map = (
        {str(cls): round(float(pr), 4) for cls, pr in zip(le.classes_, probs)}
        if probs is not None
        else {pred_label: 1.0}
    )

    return {
        "predicted_class": pred_label,
        "confidence": round(confidence, 4),
        "probabilities": prob_map,
        "inference_time_ms": round(infer_ms, 3),
        "model_key": model_key,
        "model_name_fa": ML_MODEL_LABELS_FA.get(model_key, model_key),
    }
