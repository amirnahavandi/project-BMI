"""تنظیمات علمی و پارامترهای پردازش سیگنال برای ECG، EEG و EMG."""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class ModalitySpec:
    """مشخصات استاندارد پردازش برای هر نوع سیگنال زیست‌پزشکی."""

    modality: str
    persian_name: str
    unit: str
    default_fs: float
    bandpass_hz: Tuple[float, float]
    notch_hz: float
    notch_q: float = 30.0
    recommended_window_sec: float = 5.0


ECG_SPEC = ModalitySpec(
    modality="ECG",
    persian_name="الکتروکاردیوگرام (ECG)",
    unit="mV",
    default_fs=360.0,  # MIT-BIH standard
    bandpass_hz=(0.5, 40.0),
    notch_hz=50.0,
    recommended_window_sec=10.0,
)

EEG_SPEC = ModalitySpec(
    modality="EEG",
    persian_name="الکتروانسفالوگرام (EEG)",
    unit="µV",
    default_fs=256.0,  # CHB-MIT standard
    bandpass_hz=(0.5, 45.0),
    notch_hz=60.0,  # CHB-MIT US mains 60 Hz; configurable to 50 Hz in UI
    recommended_window_sec=4.0,
)

EMG_SPEC = ModalitySpec(
    modality="EMG",
    persian_name="الکترومیوگرام (EMG)",
    unit="mV",
    default_fs=1000.0,
    bandpass_hz=(20.0, 450.0),
    notch_hz=50.0,
    recommended_window_sec=2.0,
)

EEG_BANDS: Dict[str, Tuple[float, float]] = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 45.0),
}

EEG_BAND_LABELS_FA: Dict[str, str] = {
    "Delta": "دلتا (Delta: 0.5–4 Hz)",
    "Theta": "تتا (Theta: 4–8 Hz)",
    "Alpha": "آلفا (Alpha: 8–13 Hz)",
    "Beta": "بتا (Beta: 13–30 Hz)",
    "Gamma": "گاما (Gamma: 30–45 Hz)",
}

MODALITY_SPECS: Dict[str, ModalitySpec] = {
    "ECG": ECG_SPEC,
    "EEG": EEG_SPEC,
    "EMG": EMG_SPEC,
}

SUPPORTED_EXTENSIONS: Dict[str, Tuple[str, ...]] = {
    "ECG": (".dat", ".hea", ".atr", ".csv", ".txt"),
    "EEG": (".edf", ".bdf", ".csv", ".txt"),
    "EMG": (".csv", ".txt", ".dat", ".arff"),
}

MIT_BIH_BEAT_DESCRIPTIONS_FA: Dict[str, str] = {
    "N": "ضربان طبیعی (Normal)",
    "L": "بلوک شاخه‌ای چپ (LBBB)",
    "R": "بلوک شاخه‌ای راست (RBBB)",
    "A": "انقباض زودرس دهلیزی (APC)",
    "V": "انقباض زودرس بطنی (PVC)",
    "F": "ضربان ترکیبی (Fusion)",
    "/": "ضربان ضربان‌ساز (Paced)",
    "f": "ترکیب ضربان‌ساز و طبیعی",
    "j": "ضربان گریزان پیوندی",
    "a": "انقباض دهلیزی نابجا",
    "E": "ضربان گریزان بطنی",
    "S": "ضربان زودرس فوق‌بطنی",
}
