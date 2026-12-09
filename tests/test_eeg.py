"""تست‌های خودکار ماژول EEG (باندهای فرکانسی، طیف زمان-فرکانس، ML و 1D-CNN)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dataset_manager import ensure_sample_datasets, scan_datasets
from core.signal_loader import load_signal_file
from modules.deep_learning.cnn_1d import train_1d_cnn
from modules.eeg.analysis import analyze_eeg
from modules.eeg.classification import classify_eeg_signal
from modules.machine_learning.dataset_builder import build_labeled_windows
from modules.machine_learning.trainer import train_ml_models


def test_eeg_band_powers_and_spectrogram() -> None:
    ensure_sample_datasets()
    eeg_ds = [d for d in scan_datasets("EEG") if d.source_folder == "sample"][0]
    loaded = load_signal_file(eeg_ds.file_path, "EEG")
    res = analyze_eeg(loaded)

    rel_sum = sum(res["rel_powers"].values())
    assert rel_sum == pytest.approx(100.0, abs=1.5)
    assert len(res["channel_summaries"]) == 4
    t_tf, f_tf, tf_pwr = res["spectrogram"]
    assert tf_pwr.shape == (len(f_tf), len(t_tf))


def test_eeg_ml_dl_and_xai() -> None:
    ensure_sample_datasets()
    eeg_ds = [d for d in scan_datasets("EEG") if d.source_folder == "sample"][0]
    loaded = load_signal_file(eeg_ds.file_path, "EEG")
    ds = build_labeled_windows(loaded)
    ml_res = train_ml_models(ds)
    dl_res = train_1d_cnn(ds, epochs=15)

    assert ml_res["models"]["random_forest"]["f1_macro"] >= 0.7
    assert dl_res["accuracy"] >= 0.7

    res = analyze_eeg(loaded)
    cls_ml = classify_eeg_signal(res["clean_signal"], res["sampling_frequency"], model_key="random_forest")
    cls_dl = classify_eeg_signal(res["clean_signal"], res["sampling_frequency"], model_key="cnn_1d")
    assert cls_ml["available"] and cls_dl["available"]
