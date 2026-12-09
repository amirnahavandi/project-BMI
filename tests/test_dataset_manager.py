"""تست‌های خودکار مدیریت دیتاست، لودرهای WFDB/EDF/CSV/ARFF و اعتبارسنجی کیفیت."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.dataset_manager import (
    delete_dataset_bundle,
    ensure_sample_datasets,
    load_manifest,
    scan_datasets,
)
from core.signal_loader import (
    estimate_fs_from_time,
    inspect_tabular_columns,
    load_edf_record,
    load_signal_file,
    load_tabular_signal,
    load_wfdb_record,
)
from core.signal_validator import validate_signal


def test_manifest_and_sample_datasets() -> None:
    ensure_sample_datasets()
    manifest = load_manifest()
    assert len(manifest.get("datasets", [])) >= 3
    found = scan_datasets()
    modalities = {d.modality for d in found}
    assert {"ECG", "EEG", "EMG"}.issubset(modalities)


def test_csv_parsing_and_fs_estimation(tmp_path: Path) -> None:
    fs = 250.0
    t = np.arange(500) / fs
    sig = np.sin(2 * np.pi * 10.0 * t)
    csv_path = tmp_path / "test_sig.csv"
    pd.DataFrame({"time": t, "ch1": sig, "label": ["A"] * 250 + ["B"] * 250}).to_csv(csv_path, index=False)

    info = inspect_tabular_columns(csv_path)
    assert info["inferred_fs"] == pytest.approx(250.0, abs=0.5)

    loaded = load_tabular_signal(csv_path, modality="ECG")
    assert loaded.sampling_frequency == pytest.approx(250.0, abs=0.5)
    assert loaded.n_samples == 500
    assert loaded.n_channels == 1
    assert loaded.labels is not None

    # Test ms time column (UCI EMG style, dt = 5 ms -> 200 Hz)
    assert estimate_fs_from_time(np.arange(0, 1000, 5, dtype=np.float64)) == pytest.approx(200.0, abs=0.5)


def test_wfdb_reading_and_missing_header(tmp_path: Path) -> None:
    fs = 360
    t = np.arange(fs * 2) / fs
    p_sig = np.column_stack([np.sin(2 * np.pi * 1.2 * t), 0.5 * np.cos(2 * np.pi * 1.2 * t)])
    wfdb.wrsamp(
        record_name="rec_test",
        fs=fs,
        units=["mV", "mV"],
        sig_name=["MLII", "V5"],
        p_signal=p_sig,
        write_dir=str(tmp_path),
    )
    wfdb.wrann(
        record_name="rec_test",
        extension="atr",
        sample=np.array([100, 360, 620]),
        symbol=["N", "N", "V"],
        write_dir=str(tmp_path),
    )

    loaded = load_wfdb_record(tmp_path / "rec_test.hea", modality="ECG")
    assert loaded.sampling_frequency == 360.0
    assert loaded.n_channels == 2
    assert len(loaded.annotations) == 3

    # Remove .hea and verify orphan .dat raises explicit error
    (tmp_path / "rec_test.hea").unlink()
    with pytest.raises(FileNotFoundError):
        load_wfdb_record(tmp_path / "rec_test.dat", modality="ECG")


def test_edf_reading_and_validation() -> None:
    ensure_sample_datasets()
    eeg_samples = [d for d in scan_datasets("EEG") if d.source_folder == "sample" and d.file_format == "EDF"]
    assert len(eeg_samples) >= 1
    loaded = load_edf_record(eeg_samples[0].file_path, modality="EEG")
    assert loaded.sampling_frequency == 256.0
    assert loaded.n_channels == 4
    assert any(a["symbol"] == "Seizure" for a in loaded.annotations)

    val = validate_signal(loaded)
    assert val.is_valid
    assert val.quality_score > 50.0


def test_validation_detects_missing_fs_and_nan(tmp_path: Path) -> None:
    csv_no_time = tmp_path / "no_time.csv"
    pd.DataFrame({"signal": [1.0, np.nan, 2.0, 3.0] * 20}).to_csv(csv_no_time, index=False)
    loaded = load_signal_file(csv_no_time, modality="ECG")
    assert loaded.sampling_frequency is None
    val = validate_signal(loaded)
    assert not val.fs_valid
    assert val.missing_count == 20


def test_delete_dataset_bundle_inside_raw_dir() -> None:
    from config.settings import RAW_ECG_DIR

    RAW_ECG_DIR.mkdir(parents=True, exist_ok=True)
    test_csv = RAW_ECG_DIR / "_pytest_temp_ecg.csv"
    pd.DataFrame({"time": [0.0, 0.01, 0.02], "MLII": [0.1, 0.2, 0.1]}).to_csv(test_csv, index=False)
    try:
        items = [d for d in scan_datasets("ECG") if d.name == "_pytest_temp_ecg"]
        assert len(items) == 1
        removed = delete_dataset_bundle(items[0])
        assert "_pytest_temp_ecg.csv" in removed
        assert not test_csv.exists()
    finally:
        test_csv.unlink(missing_ok=True)
