"""اسکریپت بررسی سلامت محیط پایتون و وابستگی‌های پروژه روی هر سیستم جدید."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

REQUIRED_MODULES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("neurokit2", "neurokit2"),
    ("mne", "mne"),
    ("edfio", "edfio"),
    ("wfdb", "wfdb"),
    ("sklearn", "scikit-learn"),
    ("torch", "torch"),
    ("shap", "shap"),
    ("plotly", "plotly"),
    ("matplotlib", "matplotlib"),
    ("streamlit", "streamlit"),
    ("reportlab", "reportlab"),
    ("arabic_reshaper", "arabic-reshaper"),
    ("bidi", "python-bidi"),
    ("pptx", "python-pptx"),
    ("pytest", "pytest"),
    ("joblib", "joblib"),
]


def main() -> int:
    print(f"Python version: {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 10):
        print("[ERROR] Python 3.10+ is required.")
        return 1

    missing = []
    for mod, pip_name in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
            print(f"  [OK] {pip_name}")
        except ImportError:
            print(f"  [MISSING] {pip_name}")
            missing.append(pip_name)

    root = Path(__file__).resolve().parent
    font_ok = (root / "assets" / "fonts" / "Vazirmatn-Regular.ttf").exists()
    print(f"Local Vazirmatn font: {'OK' if font_ok else 'MISSING'}")

    if missing:
        print("\nInstall missing packages with:")
        print(f'  "{sys.executable}" -m pip install -r "{root / "requirements.txt"}"')
        return 1

    print("\nAll dependencies are installed. Launch with:")
    print(f'  "{sys.executable}" -m streamlit run "{root / "app.py"}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
