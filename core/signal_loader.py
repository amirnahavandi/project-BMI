"""لودر یکپارچه سیگنال‌های زیست‌پزشکی (WFDB، EDF/BDF، ARFF، CSV/TXT)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.io import arff as scipy_arff

from config.signal_config import MIT_BIH_BEAT_DESCRIPTIONS_FA, MODALITY_SPECS


@dataclass
class LoadedSignal:
    """ساختار استاندارد داده سیگنال بارگذاری‌شده در سراسر سامانه."""

    dataset_name: str
    file_path: str
    file_format: str
    modality: str  # ECG | EEG | EMG
    signals: np.ndarray  # shape: (n_samples, n_channels)
    channel_names: List[str]
    sampling_frequency: Optional[float]
    fs_source: str  # "header", "time_column", "metadata", "user", "unknown"
    time_axis: Optional[np.ndarray] = None
    labels: Optional[np.ndarray] = None  # per-sample labels if available
    annotations: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return int(self.signals.shape[0]) if self.signals.size else 0

    @property
    def n_channels(self) -> int:
        return int(self.signals.shape[1]) if self.signals.ndim == 2 else 0

    @property
    def duration_sec(self) -> Optional[float]:
        if self.sampling_frequency and self.sampling_frequency > 0:
            return float(self.n_samples / self.sampling_frequency)
        if self.time_axis is not None and len(self.time_axis) > 1:
            return float(self.time_axis[-1] - self.time_axis[0])
        return None

    def get_channel(self, channel: str | int = 0) -> np.ndarray:
        if isinstance(channel, int):
            idx = max(0, min(channel, self.n_channels - 1))
            return self.signals[:, idx].astype(np.float64)
        if channel in self.channel_names:
            idx = self.channel_names.index(channel)
            return self.signals[:, idx].astype(np.float64)
        return self.signals[:, 0].astype(np.float64)


def _load_sidecar_metadata(file_path: Path) -> Dict[str, Any]:
    """خواندن فایل متادیتای JSON مجاور در صورت وجود."""
    candidates = [
        file_path.with_suffix(".meta.json"),
        file_path.with_suffix(".json"),
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                return {}
    return {}


def load_wfdb_record(
    record_path: str | Path,
    modality: str = "ECG",
    max_samples: Optional[int] = None,
) -> LoadedSignal:
    """بارگذاری رکورد WFDB با استفاده از .hea، .dat و در صورت وجود .atr."""
    import wfdb

    p = Path(record_path)
    base_path = p.with_suffix("") if p.suffix.lower() in {".hea", ".dat", ".atr"} else p
    hea_file = base_path.with_suffix(".hea")
    dat_file = base_path.with_suffix(".dat")

    if not hea_file.exists():
        raise FileNotFoundError(
            f"فایل سربرگ WFDB ({hea_file.name}) یافت نشد. فایل .dat بدون فایل .hea قابل تفسیر علمی نیست."
        )
    if not dat_file.exists():
        raise FileNotFoundError(f"فایل داده WFDB ({dat_file.name}) یافت نشد.")

    sampto = max_samples if max_samples and max_samples > 0 else None
    record = wfdb.rdrecord(str(base_path), sampto=sampto)

    signals = np.asarray(record.p_signal, dtype=np.float64)
    if signals.ndim == 1:
        signals = signals[:, np.newaxis]

    fs = float(record.fs) if getattr(record, "fs", None) else None
    ch_names = list(record.sig_name) if getattr(record, "sig_name", None) else [
        f"CH{i + 1}" for i in range(signals.shape[1])
    ]
    time_axis = np.arange(signals.shape[0], dtype=np.float64) / fs if fs else None

    annotations: List[Dict[str, Any]] = []
    warnings: List[str] = []
    atr_file = base_path.with_suffix(".atr")
    if atr_file.exists():
        try:
            ann = wfdb.rdann(str(base_path), "atr", sampto=sampto)
            for sample_idx, sym in zip(ann.sample, ann.symbol):
                annotations.append(
                    {
                        "sample": int(sample_idx),
                        "time_sec": float(sample_idx / fs) if fs else None,
                        "symbol": str(sym),
                        "description_fa": MIT_BIH_BEAT_DESCRIPTIONS_FA.get(str(sym), f"نماد {sym}"),
                    }
                )
        except Exception as exc:
            warnings.append(f"خواندن فایل برچسب .atr با خطا مواجه شد: {exc}")
    else:
        warnings.append("فایل برچسب .atr در کنار رکورد یافت نشد؛ تحلیل بدون برچسب ضربان‌های مرجع انجام می‌شود.")

    return LoadedSignal(
        dataset_name=base_path.name,
        file_path=str(hea_file),
        file_format="WFDB (.hea/.dat)",
        modality=modality.upper(),
        signals=signals,
        channel_names=ch_names,
        sampling_frequency=fs,
        fs_source="header" if fs else "unknown",
        time_axis=time_axis,
        annotations=annotations,
        metadata={
            "units": list(getattr(record, "units", []) or []),
            "comments": list(getattr(record, "comments", []) or []),
            "has_atr": atr_file.exists(),
        },
        warnings=warnings,
    )


def _parse_chbmit_summary(summary_path: Path, target_edf_name: str) -> List[Dict[str, Any]]:
    """استخراج زمان‌های تشنج از فایل خلاصه متنی CHB-MIT."""
    if not summary_path.exists():
        return []
    text = summary_path.read_text(encoding="utf-8", errors="ignore")
    events: List[Dict[str, Any]] = []
    in_target = False
    pending_start: Optional[float] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.lower().startswith("file name:"):
            fname = line.split(":", 1)[1].strip()
            in_target = fname.lower() == target_edf_name.lower()
            pending_start = None
        elif in_target and "seizure" in line.lower() and "start time" in line.lower():
            try:
                sec_str = line.split(":", 1)[1].strip().split()[0]
                pending_start = float(sec_str)
            except Exception:
                pending_start = None
        elif in_target and "seizure" in line.lower() and "end time" in line.lower():
            try:
                sec_str = line.split(":", 1)[1].strip().split()[0]
                end_sec = float(sec_str)
                if pending_start is not None:
                    events.append(
                        {
                            "start_sec": pending_start,
                            "end_sec": end_sec,
                            "symbol": "Seizure",
                            "description_fa": "رویداد تشنجی ثبت‌شده در فایل خلاصه CHB-MIT",
                        }
                    )
                    pending_start = None
            except Exception:
                pass
    return events


def load_edf_record(
    edf_path: str | Path,
    modality: str = "EEG",
    max_duration_sec: Optional[float] = 120.0,
) -> LoadedSignal:
    """بارگذاری فایل‌های EDF/BDF با MNE و حفظ نام کانال‌ها، نرخ نمونه‌برداری و برچسب‌ها."""
    import mne

    p = Path(edf_path)
    if not p.exists():
        raise FileNotFoundError(f"فایل {p.name} یافت نشد.")

    ext = p.suffix.lower()
    if ext == ".bdf":
        raw = mne.io.read_raw_bdf(str(p), preload=False, verbose="ERROR")
    else:
        raw = mne.io.read_raw_edf(str(p), preload=False, verbose="ERROR")

    fs = float(raw.info["sfreq"]) if raw.info.get("sfreq") else None
    if max_duration_sec and fs:
        max_samp = min(raw.n_times, int(max_duration_sec * fs))
        data, times = raw[:, :max_samp]
    else:
        data, times = raw[:, :]

    # Convert Volts to microvolts for EEG if typical scale is < 0.05
    signals = np.asarray(data.T, dtype=np.float64)
    if modality.upper() == "EEG" and signals.size and np.nanmax(np.abs(signals)) < 0.05:
        signals = signals * 1e6  # V -> uV

    ch_names = list(raw.ch_names)
    annotations: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if raw.annotations and len(raw.annotations) > 0:
        for onset, dur, desc in zip(
            raw.annotations.onset, raw.annotations.duration, raw.annotations.description
        ):
            annotations.append(
                {
                    "start_sec": float(onset),
                    "end_sec": float(onset + dur),
                    "symbol": str(desc),
                    "description_fa": f"برچسب داخلی EDF: {desc}",
                }
            )

    # Check CHB-MIT summary.txt in same directory
    for summary_file in p.parent.glob("*-summary.txt"):
        annotations.extend(_parse_chbmit_summary(summary_file, p.name))

    seizure_file = p.with_name(p.name + ".seizures")
    has_seizures_bin = seizure_file.exists()
    if has_seizures_bin and not any(a.get("symbol") == "Seizure" for a in annotations):
        warnings.append(
            f"فایل باینری {seizure_file.name} وجود دارد. برای استخراج دقیق بازه‌های ثانیه‌ای، فایل summary.txt را نیز در پوشه قرار دهید."
        )

    return LoadedSignal(
        dataset_name=p.stem,
        file_path=str(p),
        file_format=ext.upper().lstrip("."),
        modality=modality.upper(),
        signals=signals,
        channel_names=ch_names,
        sampling_frequency=fs,
        fs_source="header" if fs else "unknown",
        time_axis=np.asarray(times, dtype=np.float64),
        annotations=annotations,
        metadata={
            "total_file_samples": int(raw.n_times),
            "truncated_to_sec": max_duration_sec if raw.n_times > signals.shape[0] else None,
            "has_seizures_file": has_seizures_bin,
        },
        warnings=warnings,
    )


def _infer_delimiter_and_header(file_path: Path) -> Tuple[str, Optional[int]]:
    """تشخیص خودکار جداکننده و وجود سربرگ در فایل‌های CSV/TXT."""
    sample_lines: List[str] = []
    with file_path.open("r", encoding="utf-8", errors="ignore") as f:
        for _ in range(15):
            line = f.readline()
            if not line:
                break
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and not stripped.startswith("%"):
                sample_lines.append(stripped)
    if not sample_lines:
        return ",", 0

    first = sample_lines[0]
    if "\t" in first:
        sep = "\t"
    elif "," in first:
        sep = ","
    elif ";" in first:
        sep = ";"
    elif file_path.suffix.lower() == ".csv":
        sep = ","
    else:
        sep = r"\s+"

    tokens = first.split() if sep == r"\s+" else first.split(sep)
    has_alpha = any(any(c.isalpha() for c in tok.strip()) for tok in tokens)
    return sep, (0 if has_alpha else None)


def _is_label_column_name(col_name: str) -> bool:
    low = col_name.strip().lower()
    if low in {"y", "label", "class", "target", "annotation", "state", "activity"}:
        return True
    return any(k in low for k in ("label", "class", "target", "annotation", "state", "activity"))


def _is_time_column_name(col_name: str) -> bool:
    low = col_name.strip().lower()
    if low in {"t", "time", "timestamp", "sec", "ms"}:
        return True
    return any(k in low for k in ("time", "t_", "timestamp", "sec"))


def inspect_tabular_columns(file_path: str | Path) -> Dict[str, Any]:
    """بررسی پیش‌نمایش و ستون‌های فایل CSV/TXT/ARFF بدون حدس زدن متادیتای نامشخص."""
    p = Path(file_path)
    ext = p.suffix.lower()
    if ext == ".arff":
        data, meta = scipy_arff.loadarff(str(p))
        df = pd.DataFrame(data)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(lambda v: v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v)
        sep = "ARFF"
    else:
        sep, header = _infer_delimiter_and_header(p)
        df = pd.read_csv(p, sep=sep, header=header, comment="#", engine="python", nrows=200)
        if header is None:
            df.columns = [f"col_{i}" for i in range(df.shape[1])]

    cols = [str(c) for c in df.columns]
    time_candidates = [c for c in cols if _is_time_column_name(c)]
    label_candidates = [c for c in cols if _is_label_column_name(c)]
    numeric_cols = [c for c in cols if pd.to_numeric(df[c], errors="coerce").notna().any()]
    signal_candidates = [c for c in numeric_cols if c not in time_candidates and c not in label_candidates]

    inferred_fs = None
    if time_candidates:
        t_col = time_candidates[0]
        t_vals = pd.to_numeric(df[t_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        inferred_fs = estimate_fs_from_time(t_vals)

    sidecar = _load_sidecar_metadata(p)
    if inferred_fs is None and sidecar.get("sampling_frequency"):
        inferred_fs = float(sidecar["sampling_frequency"])

    return {
        "columns": cols,
        "numeric_columns": numeric_cols,
        "time_candidates": time_candidates,
        "label_candidates": label_candidates,
        "signal_candidates": signal_candidates,
        "inferred_fs": inferred_fs,
        "sidecar_metadata": sidecar,
        "preview_df": df.head(10),
        "separator": sep,
    }


def estimate_fs_from_time(time_vals: np.ndarray) -> Optional[float]:
    """محاسبه نرخ نمونه‌برداری از ستون زمان با تشخیص ثانیه یا میلی‌ثانیه."""
    if time_vals.size < 5:
        return None
    diffs = np.diff(time_vals)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return None
    dt = float(np.median(diffs))
    if dt <= 0:
        return None
    fs = 1.0 / dt
    # If dt is ~5 ms (e.g. UCI EMG Gestures time in ms -> 1/5 = 0.2 Hz -> actually 200 Hz)
    if fs < 2.0 and dt >= 1.0:
        fs_ms = 1000.0 / dt
        if 10.0 <= fs_ms <= 20000.0:
            return round(fs_ms, 2)
    if 1.0 <= fs <= 50000.0:
        return round(fs, 2)
    return None


def load_tabular_signal(
    file_path: str | Path,
    modality: str,
    time_col: Optional[str] = None,
    signal_cols: Optional[Sequence[str]] = None,
    label_col: Optional[str] = None,
    user_fs: Optional[float] = None,
    max_rows: Optional[int] = None,
) -> LoadedSignal:
    """بارگذاری انعطاف‌پذیر فایل‌های CSV، TXT و ARFF."""
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"فایل {p.name} یافت نشد.")

    ext = p.suffix.lower()
    if ext == ".arff":
        data, _ = scipy_arff.loadarff(str(p))
        df = pd.DataFrame(data)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(lambda v: v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v)
        if max_rows:
            df = df.iloc[:max_rows]
    else:
        sep, header = _infer_delimiter_and_header(p)
        df = pd.read_csv(
            p,
            sep=sep,
            header=header,
            comment="#",
            engine="python",
            skip_blank_lines=(sep == r"\s+"),
            nrows=max_rows,
        )
        if header is None:
            df.columns = [f"col_{i}" for i in range(df.shape[1])]

    df.columns = [str(c) for c in df.columns]
    sidecar = _load_sidecar_metadata(p)
    warnings: List[str] = []

    if time_col is None:
        for c in df.columns:
            if _is_time_column_name(c):
                time_col = c
                break

    if label_col is None:
        for c in df.columns:
            if _is_label_column_name(c):
                label_col = c
                break

    if not signal_cols:
        excluded = {x for x in (time_col, label_col) if x}
        signal_cols = [
            c for c in df.columns if c not in excluded and pd.to_numeric(df[c], errors="coerce").notna().any()
        ]
    if not signal_cols:
        raise ValueError("هیچ ستون سیگنال عددی معتبری در فایل یافت نشد.")

    signals = df[list(signal_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if signals.ndim == 1:
        signals = signals[:, np.newaxis]

    time_axis: Optional[np.ndarray] = None
    fs: Optional[float] = None
    fs_source = "unknown"

    if time_col and time_col in df.columns:
        t_raw = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        inferred = estimate_fs_from_time(t_raw)
        if inferred is not None:
            fs = inferred
            fs_source = "time_column"
            # Normalize time axis to seconds if stored in ms
            diffs = np.diff(t_raw[np.isfinite(t_raw)])
            if diffs.size and np.median(diffs) >= 1.0 and fs > 5.0:
                time_axis = (t_raw - t_raw[0]) / 1000.0
            else:
                time_axis = t_raw - t_raw[0]

    if user_fs is not None and user_fs > 0:
        fs = float(user_fs)
        fs_source = "user"
    elif fs is None and sidecar.get("sampling_frequency"):
        fs = float(sidecar["sampling_frequency"])
        fs_source = "metadata"

    if fs is None:
        warnings.append(
            "نرخ نمونه‌برداری (Sampling Frequency) از فایل قابل استخراج نیست. لطفاً نرخ نمونه‌برداری واقعی را به صورت دستی وارد کنید."
        )
    elif time_axis is None:
        time_axis = np.arange(signals.shape[0], dtype=np.float64) / fs

    labels: Optional[np.ndarray] = None
    annotations: List[Dict[str, Any]] = []
    if label_col and label_col in df.columns:
        labels = df[label_col].to_numpy()
        unique_vals, counts = np.unique(labels.astype(str), return_counts=True)
        for val, cnt in zip(unique_vals, counts):
            annotations.append(
                {
                    "symbol": str(val),
                    "count": int(cnt),
                    "description_fa": f"برچسب کلاس {val} ({cnt} نمونه)",
                }
            )

    return LoadedSignal(
        dataset_name=p.stem,
        file_path=str(p),
        file_format=ext.upper().lstrip("."),
        modality=modality.upper(),
        signals=signals,
        channel_names=list(signal_cols),
        sampling_frequency=fs,
        fs_source=fs_source,
        time_axis=time_axis,
        labels=labels,
        annotations=annotations,
        metadata={
            "sidecar": sidecar,
            "time_column": time_col,
            "label_column": label_col,
        },
        warnings=warnings,
    )


def load_signal_file(
    file_path: str | Path,
    modality: str,
    **kwargs: Any,
) -> LoadedSignal:
    """نقطه ورود یکپارچه برای بارگذاری انواع فرمت‌های پشتیبانی‌شده."""
    p = Path(file_path)
    ext = p.suffix.lower()
    if ext in {".hea", ".dat", ".atr"}:
        return load_wfdb_record(p, modality=modality, max_samples=kwargs.get("max_samples"))
    if ext in {".edf", ".bdf"}:
        return load_edf_record(p, modality=modality, max_duration_sec=kwargs.get("max_duration_sec", 120.0))
    if ext in {".csv", ".txt", ".arff"}:
        return load_tabular_signal(
            p,
            modality=modality,
            time_col=kwargs.get("time_col"),
            signal_cols=kwargs.get("signal_cols"),
            label_col=kwargs.get("label_col"),
            user_fs=kwargs.get("user_fs"),
            max_rows=kwargs.get("max_rows"),
        )
    raise ValueError(f"فرمت فایل {ext} پشتیبانی نمی‌شود.")
