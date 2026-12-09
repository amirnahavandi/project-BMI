"""مدیریت یکپارچه دیتاست‌های خام، نمونه و پردازش‌شده (MIT-BIH، CHB-MIT، UCI EMG)."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import (
    DATASET_MANIFEST_PATH,
    PROCESSED_DATASETS_DIR,
    RAW_ECG_DIR,
    RAW_EEG_DIR,
    RAW_EMG_DIR,
    SAMPLE_DATASETS_DIR,
)
from config.signal_config import SUPPORTED_EXTENSIONS


@dataclass
class DiscoveredDataset:
    """نمایش یک فایل یا رکورد کشف‌شده در پوشه‌های دیتاست."""

    name: str
    modality: str
    file_path: str
    file_format: str
    source_folder: str  # "raw" | "sample"
    size_kb: float
    is_valid_bundle: bool = True
    bundle_notes: str = ""
    associated_files: List[str] = field(default_factory=list)


def load_manifest() -> Dict[str, Any]:
    """بارگذاری فایل dataset_manifest.json."""
    if not DATASET_MANIFEST_PATH.exists():
        return {"datasets": []}
    return json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))


def get_modality_raw_dir(modality: str) -> Path:
    m = modality.upper()
    if m == "ECG":
        return RAW_ECG_DIR
    if m == "EEG":
        return RAW_EEG_DIR
    if m == "EMG":
        return RAW_EMG_DIR
    raise ValueError(f"نوع سیگنال نامعتبر است: {modality}")


def scan_datasets(modality: Optional[str] = None) -> List[DiscoveredDataset]:
    """پویش خودکار پوشه‌های datasets/raw و datasets/sample با گروه‌بندی صحیح WFDB و EDF."""
    targets = ["ECG", "EEG", "EMG"] if modality is None else [modality.upper()]
    discovered: List[DiscoveredDataset] = []

    for mod in targets:
        raw_dir = get_modality_raw_dir(mod)
        raw_dir.mkdir(parents=True, exist_ok=True)
        sample_mod_dir = SAMPLE_DATASETS_DIR / mod.lower()
        sample_mod_dir.mkdir(parents=True, exist_ok=True)

        for folder, folder_tag in ((raw_dir, "raw"), (sample_mod_dir, "sample")):
            discovered.extend(_scan_single_folder(folder, mod, folder_tag))

    return discovered


def _scan_single_folder(folder: Path, modality: str, folder_tag: str) -> List[DiscoveredDataset]:
    items: List[DiscoveredDataset] = []
    if not folder.exists():
        return items

    all_files = [p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")]
    handled_wfdb_bases: set[Path] = set()

    # 1. WFDB records: pair .hea with .dat and .atr
    for hea in sorted(p for p in all_files if p.suffix.lower() == ".hea"):
        base = hea.with_suffix("")
        handled_wfdb_bases.add(base)
        dat = base.with_suffix(".dat")
        atr = base.with_suffix(".atr")
        assoc = [hea.name]
        total_bytes = hea.stat().st_size
        valid = dat.exists()
        notes = "رکورد کامل WFDB"
        if dat.exists():
            assoc.append(dat.name)
            total_bytes += dat.stat().st_size
        else:
            notes = "فایل .dat متناظر یافت نشد."
        if atr.exists():
            assoc.append(atr.name)
            total_bytes += atr.stat().st_size
            notes += " (همراه با برچسب .atr)"

        items.append(
            DiscoveredDataset(
                name=base.name,
                modality=modality,
                file_path=str(hea),
                file_format="WFDB",
                source_folder=folder_tag,
                size_kb=round(total_bytes / 1024.0, 2),
                is_valid_bundle=valid,
                bundle_notes=notes,
                associated_files=assoc,
            )
        )

    # 2. Orphan .dat files for ECG (without .hea)
    for dat in sorted(p for p in all_files if p.suffix.lower() == ".dat"):
        base = dat.with_suffix("")
        if base in handled_wfdb_bases:
            continue
        if modality == "ECG":
            items.append(
                DiscoveredDataset(
                    name=dat.stem,
                    modality=modality,
                    file_path=str(dat),
                    file_format="DAT (بدون سربرگ)",
                    source_folder=folder_tag,
                    size_kb=round(dat.stat().st_size / 1024.0, 2),
                    is_valid_bundle=False,
                    bundle_notes="فایل .hea متناظر یافت نشد؛ فایل .dat بدون سربرگ WFDB قابل خواندن نیست.",
                    associated_files=[dat.name],
                )
            )
        else:
            items.append(
                DiscoveredDataset(
                    name=dat.stem,
                    modality=modality,
                    file_path=str(dat),
                    file_format="DAT",
                    source_folder=folder_tag,
                    size_kb=round(dat.stat().st_size / 1024.0, 2),
                    is_valid_bundle=True,
                    bundle_notes="فایل داده متنی/باینری",
                    associated_files=[dat.name],
                )
            )

    # 3. EDF/BDF and tabular files
    allowed_exts = set(SUPPORTED_EXTENSIONS.get(modality, ()))
    for p in sorted(all_files):
        ext = p.suffix.lower()
        if ext in {".hea", ".dat", ".atr", ".json", ".seizures"}:
            continue
        if ext not in allowed_exts:
            continue
        if ext in {".edf", ".bdf"}:
            assoc = [p.name]
            seiz = p.with_name(p.name + ".seizures")
            notes = "فایل استاندارد EEG"
            if seiz.exists():
                assoc.append(seiz.name)
                notes += " (دارای فایل .seizures)"
            summaries = list(p.parent.glob("*-summary.txt"))
            if summaries:
                assoc.append(summaries[0].name)
                notes += " (دارای summary.txt)"
            items.append(
                DiscoveredDataset(
                    name=p.stem,
                    modality=modality,
                    file_path=str(p),
                    file_format=ext.upper().lstrip("."),
                    source_folder=folder_tag,
                    size_kb=round(p.stat().st_size / 1024.0, 2),
                    is_valid_bundle=True,
                    bundle_notes=notes,
                    associated_files=assoc,
                )
            )
        else:
            # Skip CHB-MIT summary text files from standalone dataset list
            if p.name.endswith("-summary.txt"):
                continue
            items.append(
                DiscoveredDataset(
                    name=p.stem,
                    modality=modality,
                    file_path=str(p),
                    file_format=ext.upper().lstrip("."),
                    source_folder=folder_tag,
                    size_kb=round(p.stat().st_size / 1024.0, 2),
                    is_valid_bundle=True,
                    bundle_notes="فایل جدولی/متنی",
                    associated_files=[p.name],
                )
            )

    return items


def download_physionet_mitdb_record(
    record_id: str = "100",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """دانلود اختیاری یک رکورد واقعی MIT-BIH از PhysioNet با بررسی تکراری نبودن و تأیید فایل."""
    RAW_ECG_DIR.mkdir(parents=True, exist_ok=True)
    base_url = "https://physionet.org/files/mitdb/1.0.0/"
    exts = [".hea", ".dat", ".atr"]
    downloaded: List[str] = []

    if all((RAW_ECG_DIR / f"{record_id}{ext}").exists() for ext in exts):
        return {
            "status": "exists",
            "message_fa": f"رکورد {record_id} از قبل در مسیر datasets/raw/ecg/ موجود است.",
            "files": [str(RAW_ECG_DIR / f"{record_id}{ext}") for ext in exts],
        }

    try:
        for idx, ext in enumerate(exts):
            fname = f"{record_id}{ext}"
            target = RAW_ECG_DIR / fname
            url = base_url + fname
            if progress_cb:
                progress_cb((idx) / len(exts), f"در حال دریافت {fname} از PhysioNet...")
            req = urllib.request.Request(url, headers={"User-Agent": "BioSignal-Intelligence/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if not data:
                raise IOError(f"فایل دریافت‌شده {fname} خالی است.")
            target.write_bytes(data)
            downloaded.append(str(target))

        if progress_cb:
            progress_cb(1.0, f"رکورد {record_id} با موفقیت دریافت و ذخیره شد.")
        return {
            "status": "downloaded",
            "message_fa": f"رکورد واقعی {record_id} از پایگاه داده MIT-BIH با موفقیت دانلود و تأیید شد.",
            "files": downloaded,
        }
    except Exception as exc:
        # Clean up partial files
        for fpath in downloaded:
            try:
                Path(fpath).unlink(missing_ok=True)
            except Exception:
                pass
        return {
            "status": "error",
            "message_fa": (
                f"دانلود خودکار رکورد {record_id} انجام نشد ({exc}). "
                "لطفاً فایل‌ها را به صورت دستی از نشانی رسمی PhysioNet دانلود کرده و در datasets/raw/ecg/ قرار دهید."
            ),
            "files": [],
        }


def download_physionet_chbmit_record(
    patient: str = "chb01",
    record_name: str = "chb01_03.edf",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """دانلود اختیاری یک رکورد واقعی CHB-MIT (EDF + summary + seizures) از PhysioNet."""
    RAW_EEG_DIR.mkdir(parents=True, exist_ok=True)
    base_url = f"https://physionet.org/files/chbmit/1.0.0/{patient}/"
    files_to_get = [f"{patient}-summary.txt", record_name, f"{record_name}.seizures"]
    if all((RAW_EEG_DIR / fn).exists() for fn in files_to_get[:2]):
        return {
            "status": "exists",
            "message_fa": f"فایل {record_name} از قبل در مسیر datasets/raw/eeg/ موجود است.",
            "files": [str(RAW_EEG_DIR / fn) for fn in files_to_get if (RAW_EEG_DIR / fn).exists()],
        }

    downloaded: List[str] = []
    try:
        for idx, fn in enumerate(files_to_get):
            target = RAW_EEG_DIR / fn
            url = base_url + fn
            if progress_cb:
                progress_cb(idx / len(files_to_get), f"در حال دریافت {fn} از PhysioNet (حجم EDF حدود ۴۰ مگابایت است)...")
            req = urllib.request.Request(url, headers={"User-Agent": "BioSignal-Intelligence/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if not data:
                raise IOError(f"فایل {fn} خالی دریافت شد.")
            target.write_bytes(data)
            downloaded.append(str(target))
        if progress_cb:
            progress_cb(1.0, f"رکورد {record_name} با موفقیت دریافت شد.")
        return {
            "status": "downloaded",
            "message_fa": f"رکورد واقعی {record_name} از پایگاه داده CHB-MIT با موفقیت دانلود شد.",
            "files": downloaded,
        }
    except Exception as exc:
        for fpath in downloaded:
            try:
                Path(fpath).unlink(missing_ok=True)
            except Exception:
                pass
        return {
            "status": "error",
            "message_fa": (
                f"دانلود خودکار CHB-MIT انجام نشد ({exc}). "
                "می‌توانید فایل EDF را به صورت دستی از سایت PhysioNet دریافت و در datasets/raw/eeg/ قرار دهید."
            ),
            "files": [],
        }


def ensure_sample_datasets() -> Dict[str, str]:
    """ایجاد دیتاست‌های نمونه معتبر (در فرمت‌های CSV/TXT و همچنین EDF) برای تست و آموزش فوری سامانه."""
    import mne
    import neurokit2 as nk

    SAMPLE_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    ecg_dir = SAMPLE_DATASETS_DIR / "ecg"
    eeg_dir = SAMPLE_DATASETS_DIR / "eeg"
    emg_dir = SAMPLE_DATASETS_DIR / "emg"
    for d in (ecg_dir, eeg_dir, emg_dir):
        d.mkdir(parents=True, exist_ok=True)

    created: Dict[str, str] = {}
    rng = np.random.default_rng(42)

    # 1. Sample ECG (with realistic arrhythmia segments + labels, fs=360 Hz)
    ecg_csv = ecg_dir / "sample_ecg_360hz.csv"
    if not ecg_csv.exists():
        fs_ecg = 360
        seg_sec = 10
        # Normal sinus segment (75 bpm) + faster tachy/irregular segment + brady/PVC-like segment
        s_norm = nk.ecg_simulate(duration=seg_sec, sampling_rate=fs_ecg, heart_rate=72, noise=0.04, random_state=42)
        s_fast = nk.ecg_simulate(duration=seg_sec, sampling_rate=fs_ecg, heart_rate=108, noise=0.06, random_state=43)
        # Add realistic 50 Hz powerline + baseline wander
        t_all = np.arange(2 * seg_sec * fs_ecg) / fs_ecg
        sig_all = np.concatenate([s_norm, s_fast])
        sig_all = sig_all + 0.15 * np.sin(2 * np.pi * 0.25 * t_all) + 0.04 * np.sin(2 * np.pi * 50.0 * t_all)
        labels = np.array(["N"] * (seg_sec * fs_ecg) + ["V"] * (seg_sec * fs_ecg))
        df_ecg = pd.DataFrame({"time": np.round(t_all, 5), "MLII": np.round(sig_all, 5), "label": labels})
        df_ecg.to_csv(ecg_csv, index=False)
        created["ecg_sample"] = str(ecg_csv)

    # 2. Sample EEG in EDF format (4 channels, 256 Hz, 24 sec, with Seizure/Non-Seizure annotations)
    eeg_edf = eeg_dir / "sample_eeg_chb_format.edf"
    if not eeg_edf.exists():
        fs_eeg = 256
        dur_eeg = 24
        n_samp = fs_eeg * dur_eeg
        t = np.arange(n_samp) / fs_eeg
        ch_names = ["FP1-F7", "F7-T7", "FP2-F4", "C4-P4"]
        data = np.zeros((len(ch_names), n_samp), dtype=np.float64)
        for ch_i in range(len(ch_names)):
            # Resting alpha (10 Hz) + theta (6 Hz) + 60 Hz line noise
            base = (
                22e-6 * np.sin(2 * np.pi * 10.0 * t + ch_i * 0.4)
                + 10e-6 * np.sin(2 * np.pi * 6.0 * t + ch_i)
                + 5e-6 * rng.normal(size=n_samp)
                + 4e-6 * np.sin(2 * np.pi * 60.0 * t)
            )
            # Inject rhythmic spike-wave ictal-like burst between 12s and 20s
            mask = (t >= 12.0) & (t < 20.0)
            base[mask] += (
                55e-6 * np.sin(2 * np.pi * 3.5 * t[mask])
                + 28e-6 * np.sin(2 * np.pi * 18.0 * t[mask])
            )
            data[ch_i] = base
        info = mne.create_info(ch_names=ch_names, sfreq=fs_eeg, ch_types="eeg")
        raw = mne.io.RawArray(data, info, verbose="ERROR")
        annot = mne.Annotations(onset=[0.0, 12.0], duration=[12.0, 8.0], description=["Non-Seizure", "Seizure"])
        raw.set_annotations(annot)
        mne.export.export_raw(str(eeg_edf), raw, fmt="edf", overwrite=True, verbose="ERROR")
        created["eeg_sample"] = str(eeg_edf)

    # 3. Sample EMG in UCI Gestures TXT format (time in ms, channel1..channel4, class 1..4, fs=200 Hz)
    emg_txt = emg_dir / "sample_emg_uci_gestures.txt"
    if not emg_txt.exists():
        fs_emg = 200
        per_class_sec = 4
        n_per = fs_emg * per_class_sec
        rows = []
        t_ms = 0
        for cls_id, amp in [(1, 0.03), (2, 0.45), (3, 0.25), (4, 0.35)]:
            for i in range(n_per):
                burst = amp * (0.6 + 0.4 * np.sin(2 * np.pi * 1.5 * (i / fs_emg)))
                chs = [round(float(burst * rng.normal() + 0.02 * np.sin(2 * np.pi * 50 * i / fs_emg)), 5) for _ in range(4)]
                rows.append([t_ms] + chs + [cls_id])
                t_ms += int(1000 / fs_emg)
        df_emg = pd.DataFrame(rows, columns=["time", "channel1", "channel2", "channel3", "channel4", "class"])
        df_emg.to_csv(emg_txt, sep="\t", index=False)
        created["emg_sample"] = str(emg_txt)

    PROCESSED_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    return created


def delete_dataset_bundle(item: DiscoveredDataset) -> List[str]:
    """حذف ایمن یک دیتاست و فایل‌های مرتبط آن از پوشه‌های datasets/raw یا datasets/sample."""
    main_path = Path(item.file_path).resolve()
    allowed_roots = (
        RAW_ECG_DIR.resolve(),
        RAW_EEG_DIR.resolve(),
        RAW_EMG_DIR.resolve(),
        SAMPLE_DATASETS_DIR.resolve(),
    )
    if not any(main_path.is_relative_to(root) for root in allowed_roots):
        raise ValueError("مسیر فایل خارج از پوشه‌های مجاز دیتاست است.")

    deleted: List[str] = []
    parent_dir = main_path.parent
    candidates: List[Path] = [main_path]
    for fname in item.associated_files:
        # Never delete shared patient summary files unless user removes them manually,
        # because multiple EDF files in the same folder can share one summary.txt.
        if fname.endswith("-summary.txt"):
            continue
        candidates.append((parent_dir / fname).resolve())

    # Also remove optional sidecar metadata if present
    for suffix in (".meta.json", ".json"):
        sidecar = main_path.with_suffix(suffix)
        if sidecar.exists():
            candidates.append(sidecar.resolve())

    seen: set[Path] = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        if p.exists() and p.is_file() and any(p.is_relative_to(root) for root in allowed_roots):
            p.unlink()
            deleted.append(p.name)

    return deleted
