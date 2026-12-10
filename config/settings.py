"""تنظیمات اصلی و مسیرهای پلتفرم BioSignal Intelligence."""

import json
from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_DIR = BASE_DIR / "config"
CORE_DIR = BASE_DIR / "core"
MODULES_DIR = BASE_DIR / "modules"

DATASETS_DIR = BASE_DIR / "datasets"
RAW_DATASETS_DIR = DATASETS_DIR / "raw"
RAW_ECG_DIR = RAW_DATASETS_DIR / "ecg"
RAW_EEG_DIR = RAW_DATASETS_DIR / "eeg"
RAW_EMG_DIR = RAW_DATASETS_DIR / "emg"
PROCESSED_DATASETS_DIR = DATASETS_DIR / "processed"
SAMPLE_DATASETS_DIR = DATASETS_DIR / "sample"
DATASET_MANIFEST_PATH = DATASETS_DIR / "dataset_manifest.json"

MODELS_DIR = BASE_DIR / "models"
MODELS_ECG_DIR = MODELS_DIR / "ecg"
MODELS_EEG_DIR = MODELS_DIR / "eeg"
MODELS_EMG_DIR = MODELS_DIR / "emg"

ASSETS_DIR = BASE_DIR / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
ICONS_DIR = ASSETS_DIR / "icons"
LOGOS_DIR = ASSETS_DIR / "logos"
FONTS_DIR = ASSETS_DIR / "fonts"

REPORTS_DIR = BASE_DIR / "reports"
PRESENTATION_DIR = BASE_DIR / "presentation"
LOGS_DIR = BASE_DIR / "logs"

APP_TITLE = "BioSignal Intelligence"
APP_SUBTITLE = "پلتفرم چندوجهی پردازش و تحلیل هوشمند سیگنال‌های زیست‌پزشکی"
APP_VERSION = "1.0.0"

RANDOM_SEED = 42

UI_THEME = {
    "bg_primary": "#FFFFFF",
    "bg_secondary": "#F4F7FB",
    "bg_card": "#FFFFFF",
    "navy": "#0B2545",
    "deep_blue": "#134074",
    "royal_blue": "#1D4ED8",
    "cyan": "#0EA5E9",
    "cyan_light": "#E0F2FE",
    "border": "#DCE4F0",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
}

NAVIGATION_ITEMS = [
    {"id": "dashboard", "label": "داشبورد اصلی", "icon": "🏠"},
    {"id": "ecg", "label": "تحلیل ECG", "icon": "❤️"},
    {"id": "eeg", "label": "تحلیل EEG", "icon": "🧠"},
    {"id": "emg", "label": "تحلیل EMG", "icon": "💪"},
    {"id": "datasets", "label": "مدیریت دیتاست‌ها", "icon": "🗂️"},
    {"id": "pipeline", "label": "پردازش سیگنال", "icon": "⚙️"},
    {"id": "ai_models", "label": "مدل‌های هوش مصنوعی", "icon": "🤖"},
    {"id": "evaluation", "label": "ارزیابی عملکرد مدل‌ها", "icon": "📊"},
    {"id": "reports", "label": "گزارش‌های تحلیلی", "icon": "📄"},
    {"id": "settings", "label": "تنظیمات و درباره پروژه", "icon": "ℹ️"},
]

FONT_FILES = {
    "regular": FONTS_DIR / "Vazirmatn-Regular.ttf",
    "bold": FONTS_DIR / "Vazirmatn-Bold.ttf",
    "medium": FONTS_DIR / "Vazirmatn-Medium.ttf",
    "light": FONTS_DIR / "Vazirmatn-Light.ttf",
}

AUTHOR_PROFILE_PATH = CONFIG_DIR / "author_profile.json"

DEFAULT_AUTHOR_PROFILE: Dict[str, str] = {
    "author_name": "Amir Nahavandi",
    "role_fa": "دانشجو / پژوهشگر مهندسی پزشکی",
    "university": "نام دانشگاه / دانشکده",
    "course": "پردازش سیگنال‌های زیست‌پزشکی",
    "github_url": "https://github.com/amirnahavandi",
    "repo_url": "https://github.com/amirnahavandi/project-BMI",
    "email": "",
    "linkedin_url": "",
    "notes_fa": "طراحی و توسعه پلتفرم BioSignal Intelligence (پروژه BMI)",
}


def load_author_profile() -> Dict[str, str]:
    """خواندن مشخصات توسعه‌دهنده و لینک گیت‌هاب از config/author_profile.json."""
    profile = dict(DEFAULT_AUTHOR_PROFILE)
    if AUTHOR_PROFILE_PATH.exists():
        try:
            data = json.loads(AUTHOR_PROFILE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k in profile:
                    if k in data and data[k] is not None:
                        profile[k] = str(data[k])
        except Exception:
            pass
    return profile


def save_author_profile(profile: Dict[str, str]) -> Path:
    """ذخیره مشخصات توسعه‌دهنده و لینک گیت‌هاب در config/author_profile.json."""
    clean = {k: str(profile.get(k, DEFAULT_AUTHOR_PROFILE[k])).strip() for k in DEFAULT_AUTHOR_PROFILE}
    AUTHOR_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUTHOR_PROFILE_PATH.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    return AUTHOR_PROFILE_PATH
