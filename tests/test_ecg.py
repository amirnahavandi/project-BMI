"""تست‌های خودکار ماژول ECG (پیش‌پردازش، استخراج ویژگی، ML و 1D-CNN)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dataset_manager import ensure_sample_datasets, scan_datasets
from core.signal_loader import load_signal_file
from modules.deep_learning.cnn_1d import train_1d_cnn
from modules.ecg.analysis import analyze_ecg
from modules.ecg.classification import classify_ecg_signal
from modules.ecg.feature_extraction import extract_ecg_features
from modules.ecg.preprocessing import preprocess_ecg
from modules.machine_learning.dataset_builder import build_labeled_windows
from modules.machine_learning.trainer import train_ml_models


def test_ecg_processing_and_features() -> None:
    ensure_sample_datasets()
    ecg_ds = [d for d in scan_datasets("ECG") if d.source_folder == "sample"][0]
    loaded = load_signal_file(ecg_ds.file_path, "ECG")
    res = analyze_ecg(loaded)

    assert res["validation"].is_valid
    assert len(res["preprocessing_stages"]) >= 4
    assert res["features"]["beat_count"] >= 10
    assert 40.0 <= res["features"]["heart_rate_bpm"] <= 180.0
    assert res["features"]["qrs_duration_ms"] > 0.0

    prep = preprocess_ecg(loaded.get_channel(0), loaded.sampling_frequency)
    feats = extract_ecg_features(prep["processed"], loaded.sampling_frequency)
    assert len(feats["r_peaks"]) >= 10


def test_ecg_ml_dl_and_xai() -> None:
    ensure_sample_datasets()
    ecg_ds = [d for d in scan_datasets("ECG") if d.source_folder == "sample"][0]
    loaded = load_signal_file(ecg_ds.file_path, "ECG")
    ds = build_labeled_windows(loaded)
    ml_res = train_ml_models(ds)
    dl_res = train_1d_cnn(ds, epochs=15)

    assert ml_res["models"]["random_forest"]["accuracy"] >= 0.5
    assert "confusion_matrix" in dl_res

    res = analyze_ecg(loaded)
    cls_ml = classify_ecg_signal(res["clean_signal"], res["sampling_frequency"], model_key="random_forest")
    cls_dl = classify_ecg_signal(res["clean_signal"], res["sampling_frequency"], model_key="cnn_1d")
    assert cls_ml["available"] and len(cls_ml["xai"]["top_features"]) > 0
    assert cls_dl["available"] and len(cls_dl["xai"]["saliency_norm"]) > 0
