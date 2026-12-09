"""تست‌های خودکار ماژول EMG (یکسوسازی، پوش عضلانی، RMS/MAV/MDF و طبقه‌بندی)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dataset_manager import ensure_sample_datasets, scan_datasets
from core.signal_loader import load_signal_file
from modules.deep_learning.cnn_1d import train_1d_cnn
from modules.emg.analysis import analyze_emg
from modules.emg.classification import classify_emg_signal
from modules.machine_learning.dataset_builder import build_labeled_windows
from modules.machine_learning.trainer import train_ml_models


def test_emg_envelope_and_features() -> None:
    ensure_sample_datasets()
    emg_ds = [d for d in scan_datasets("EMG") if d.source_folder == "sample"][0]
    loaded = load_signal_file(emg_ds.file_path, "EMG")
    res = analyze_emg(loaded)

    assert res["features"]["rms"] > 0
    assert res["features"]["mav"] > 0
    assert res["features"]["median_frequency_hz"] > 0
    assert len(res["envelope_signal"]) == len(res["raw_signal"])
    assert (res["rectified_signal"] >= 0).all()


def test_emg_ml_dl_and_xai() -> None:
    ensure_sample_datasets()
    emg_ds = [d for d in scan_datasets("EMG") if d.source_folder == "sample"][0]
    loaded = load_signal_file(emg_ds.file_path, "EMG")
    ds = build_labeled_windows(loaded)
    ml_res = train_ml_models(ds)
    dl_res = train_1d_cnn(ds, epochs=25)

    assert ml_res["models"]["random_forest"]["accuracy"] >= 0.6
    assert dl_res["accuracy"] >= 0.6

    res = analyze_emg(loaded)
    cls_ml = classify_emg_signal(res["clean_signal"], res["sampling_frequency"], model_key="random_forest")
    cls_dl = classify_emg_signal(res["clean_signal"], res["sampling_frequency"], model_key="cnn_1d")
    assert cls_ml["available"] and cls_dl["available"]
