"""معماری، آموزش و استنتاج شبکه عصبی کانولوشنی یک‌بعدی (1D-CNN) با PyTorch."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from config.settings import RANDOM_SEED
from modules.machine_learning.dataset_builder import PreparedModalityDataset
from modules.machine_learning.trainer import (
    _compute_metrics,
    get_modality_model_dir,
    split_dataset_no_leakage,
)


class Signal1DCNN(nn.Module):
    """شبکه 1D-CNN اختصاصی برای طبقه‌بندی پنجره‌های سیگنال زیست‌پزشکی."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        return self.classifier(z)


def _fit_standardizer(train_windows: np.ndarray) -> tuple[float, float]:
    """محاسبه میانگین و انحراف معیار سراسری فقط از مجموعه آموزش (حفظ اطلاعات دامنه بدون نشت داده)."""
    mean = float(np.mean(train_windows))
    std = float(np.std(train_windows))
    if std < 1e-6:
        std = 1.0
    return mean, std


def _apply_standardizer(windows: np.ndarray, mean: float, std: float) -> np.ndarray:
    """اعمال استانداردسازی با پارامترهای مجموعه آموزش."""
    return ((windows - mean) / max(std, 1e-6)).astype(np.float32)


def train_1d_cnn(
    dataset: PreparedModalityDataset,
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 1e-3,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """آموزش مدل مستقل PyTorch 1D-CNN برای مدالیته مشخص و ذخیره چک‌پوینت."""
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    le = LabelEncoder()
    y_all = le.fit_transform(dataset.labels)
    classes = [str(c) for c in le.classes_]

    train_idx, test_idx, split_strategy = split_dataset_no_leakage(dataset, test_size=0.25, random_state=random_state)
    scaler_mean, scaler_std = _fit_standardizer(dataset.windows[train_idx])
    X_all = _apply_standardizer(dataset.windows, scaler_mean, scaler_std)[:, np.newaxis, :]  # (N, 1, L)
    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]

    device = torch.device("cpu")
    model = Signal1DCNN(num_classes=len(classes)).to(device)

    present_classes = np.unique(y_train)
    weights_present = compute_class_weight("balanced", classes=present_classes, y=y_train)
    full_weights = np.ones(len(classes), dtype=np.float32)
    for cls_i, w in zip(present_classes, weights_present):
        full_weights[int(cls_i)] = float(w)

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(full_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)

    history_loss: List[float] = []
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        ep_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item()) * len(xb)
        history_loss.append(round(ep_loss / max(1, len(train_ds)), 4))
    train_sec = time.perf_counter() - t0

    model.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        x_test_t = torch.from_numpy(X_test).to(device)
        logits_test = model(x_test_t)
        probs_test = torch.softmax(logits_test, dim=1).cpu().numpy()
        y_pred = np.argmax(probs_test, axis=1)
    infer_ms = ((time.perf_counter() - t1) / max(1, len(X_test))) * 1000.0

    metrics = _compute_metrics(y_test, y_pred, probs_test, classes, train_sec, infer_ms)
    metrics["model_key"] = "cnn_1d"
    metrics["model_name_fa"] = "شبکه عصبی کانولوشنی یک‌بعدی (1D-CNN PyTorch)"
    metrics["split_strategy"] = split_strategy
    metrics["n_train"] = int(len(X_train))
    metrics["n_test"] = int(len(X_test))
    metrics["epochs"] = epochs
    metrics["loss_history"] = history_loss

    model_dir = get_modality_model_dir(dataset.modality)
    ckpt_path = model_dir / "cnn1d_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "modality": dataset.modality,
            "window_len": int(X_all.shape[2]),
            "fs": float(dataset.fs),
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "metrics": metrics,
        },
        ckpt_path,
    )
    metrics["artifact_path"] = str(ckpt_path)

    summary_path = model_dir / "dl_evaluation_summary.json"
    summary_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    return metrics


def load_1d_cnn(modality: str) -> Optional[Dict[str, Any]]:
    """بارگذاری مدل 1D-CNN آموزش‌دیده برای یک مدالیته."""
    ckpt_path = get_modality_model_dir(modality) / "cnn1d_model.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Signal1DCNN(num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    ckpt["model"] = model
    return ckpt


def predict_with_1d_cnn(modality: str, window: np.ndarray) -> Dict[str, Any]:
    """استنتاج روی یک پنجره سیگنال با مدل 1D-CNN."""
    ckpt = load_1d_cnn(modality)
    if ckpt is None:
        raise FileNotFoundError(f"مدل 1D-CNN برای {modality} هنوز آموزش داده نشده است.")

    target_len = int(ckpt["window_len"])
    arr = np.asarray(window, dtype=np.float32)
    if len(arr) != target_len:
        # Resample linearly to match trained window length
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, target_len)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    norm_w = _apply_standardizer(
        arr[np.newaxis, :],
        float(ckpt.get("scaler_mean", 0.0)),
        float(ckpt.get("scaler_std", 1.0)),
    )[:, np.newaxis, :]
    x_t = torch.from_numpy(norm_w)
    model: Signal1DCNN = ckpt["model"]
    classes: List[str] = ckpt["classes"]

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x_t)
        probs = torch.softmax(logits, dim=1).numpy()[0]
    infer_ms = (time.perf_counter() - t0) * 1000.0
    pred_idx = int(np.argmax(probs))

    return {
        "predicted_class": classes[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
        "inference_time_ms": round(infer_ms, 3),
        "model_key": "cnn_1d",
        "model_name_fa": "شبکه عصبی کانولوشنی یک‌بعدی (1D-CNN PyTorch)",
        "normalized_input": norm_w[0, 0],
    }
