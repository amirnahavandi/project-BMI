"""تست‌های یکپارچه پایپ‌لاین ۱۱ مرحله‌ای، تولید گزارش PDF فارسی و راه‌اندازی اپلیکیشن Streamlit."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    FONT_FILES,
    NAVIGATION_ITEMS,
    load_author_profile,
    save_author_profile,
)
from core.analysis_engine import run_full_11_stage_pipeline
from core.dataset_manager import ensure_sample_datasets, scan_datasets
from core.signal_loader import load_signal_file
from modules.reporting.pdf_generator import generate_persian_pdf_report


def test_local_fonts_present() -> None:
    for name, path in FONT_FILES.items():
        assert path.exists(), f"فونت {name} یافت نشد: {path}"
        assert path.stat().st_size > 50_000


def test_11_stage_pipeline_and_pdf_report(tmp_path: Path) -> None:
    ensure_sample_datasets()
    ecg_ds = [d for d in scan_datasets("ECG") if d.source_folder == "sample"][0]
    loaded = load_signal_file(ecg_ds.file_path, "ECG")
    pipe_out = run_full_11_stage_pipeline(loaded)
    assert len(pipe_out["pipeline_stages"]) == 11

    pdf_path = generate_persian_pdf_report(
        pipe_out,
        {"dataset_name": loaded.dataset_name, "file_format": loaded.file_format},
        output_filename="pytest_ecg_check.pdf",
    )
    assert pdf_path.exists()
    raw_bytes = pdf_path.read_bytes()
    assert raw_bytes.startswith(b"%PDF-")
    assert len(raw_bytes) > 50_000


def test_author_profile_roundtrip() -> None:
    orig = load_author_profile()
    try:
        updated = dict(orig)
        updated["author_name"] = "تست نام توسعه‌دهنده"
        updated["github_url"] = "https://github.com/test-bmi-user"
        save_author_profile(updated)
        loaded = load_author_profile()
        assert loaded["author_name"] == "تست نام توسعه‌دهنده"
        assert loaded["github_url"] == "https://github.com/test-bmi-user"
    finally:
        save_author_profile(orig)


def test_streamlit_app_startup_and_navigation() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception

    # Verify all 10 navigation buttons exist in sidebar and can be clicked without error
    nav_ids = [item["id"] for item in NAVIGATION_ITEMS]
    assert len(nav_ids) == 10
    for nid in nav_ids:
        btn = [b for b in at.sidebar.button if b.key == f"nav_{nid}"]
        assert len(btn) == 1, f"دکمه ناوبری nav_{nid} در سایدبار یافت نشد"
        btn[0].click().run()
        assert not at.exception, f"خطا در رندر صفحه {nid}: {at.exception}"
