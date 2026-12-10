"""نقطه ورود اصلی اپلیکیشن Streamlit پلتفرم BioSignal Intelligence."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# Ensure Project BMI root is on sys.path regardless of launch directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _find_ready_python() -> list[str] | None:
    """یافتن مفسر پایتونی که کتابخانه‌های اصلی پروژه روی آن نصب باشد."""
    import shutil

    candidates: list[list[str]] = []
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        candidates.append([str(venv_py)])
    if shutil.which("py"):
        for ver in ("-3.12", "-3.11", "-3.10", "-3"):
            candidates.append(["py", ver])
    local_py = Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python312" / "python.exe"
    if local_py.exists():
        candidates.append([str(local_py)])

    check_code = "import streamlit, wfdb, mne, neurokit2, torch, sklearn, reportlab"
    for cmd in candidates:
        try:
            res = subprocess.run(cmd + ["-c", check_code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode == 0:
                return cmd
        except OSError:
            continue
    return None


def _ensure_dependencies_or_exit() -> None:
    """بررسی نصب کتابخانه‌ها در اجرای مستقیم و پیشنهاد نصب خودکار در سیستم‌های جدید."""
    missing = []
    for mod in ("streamlit", "numpy", "pandas", "scipy", "wfdb", "mne", "neurokit2", "sklearn", "torch", "plotly", "reportlab", "shap", "edfio"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if not missing:
        return

    ready_cmd = _find_ready_python()
    if ready_cmd:
        raise SystemExit(subprocess.call(ready_cmd + ["-m", "streamlit", "run", str(Path(__file__).resolve())]))

    print("برخی کتابخانه‌های مورد نیاز روی این سیستم نصب نیستند:", ", ".join(missing))
    req_file = PROJECT_ROOT / "requirements.txt"
    print(f"دستور نصب: \"{sys.executable}\" -m pip install -r \"{req_file}\"")
    if sys.stdin and sys.stdin.isatty():
        ans = input("آیا مایلید اکنون نصب خودکار انجام شود؟ [Y/n]: ").strip().lower()
        if ans in {"", "y", "yes"}:
            code = subprocess.call([sys.executable, "-m", "pip", "install", "-r", str(req_file)])
            if code == 0:
                return
    raise SystemExit(1)


_ensure_dependencies_or_exit()

import streamlit as st

from config.settings import APP_SUBTITLE, APP_TITLE, APP_VERSION, NAVIGATION_ITEMS, load_author_profile
from core.dataset_manager import ensure_sample_datasets
from ui.pages_analysis import (
    render_ecg_page,
    render_eeg_page,
    render_emg_page,
    render_pipeline_page,
)
from ui.pages_dashboard import render_dashboard_page, render_settings_about_page
from ui.pages_management import (
    render_ai_models_page,
    render_datasets_page,
    render_evaluation_page,
    render_reports_page,
)
from ui.styles import inject_rtl_persian_css


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} | پردازش سیگنال‌های زیست‌پزشکی",
        page_icon="🫀",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_rtl_persian_css()

    if "samples_initialized" not in st.session_state:
        ensure_sample_datasets()
        st.session_state["samples_initialized"] = True

    if "current_page" not in st.session_state:
        qp = st.query_params.get("page", "dashboard")
        valid_ids = {item["id"] for item in NAVIGATION_ITEMS}
        st.session_state["current_page"] = qp if qp in valid_ids else "dashboard"

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0.2rem 1rem 0.2rem; border-bottom: 1px solid rgba(255,255,255,0.16); margin-bottom: 0.9rem;">
                <div style="font-size: 1.25rem; font-weight: 700; color: #FFFFFF;">🫀 {APP_TITLE}</div>
                <div style="font-size: 0.78rem; color: #BAE6FD; margin-top: 0.25rem;">{APP_SUBTITLE}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for item in NAVIGATION_ITEMS:
            is_active = st.session_state["current_page"] == item["id"]
            if st.button(
                f"{item['icon']}  {item['label']}",
                key=f"nav_{item['id']}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["current_page"] = item["id"]
                st.rerun()

        import html as _html

        profile = load_author_profile()
        author_disp = _html.escape(profile.get("author_name", ""))
        gh_raw = profile.get("github_url", "").strip()
        gh_link = (
            f'<div style="margin-top:0.35rem;"><a href="{_html.escape(gh_raw)}" target="_blank" '
            f'style="color:#7DD3FC; text-decoration:none; font-weight:600;">🔗 GitHub</a></div>'
            if gh_raw.startswith(("http://", "https://"))
            else ""
        )

        st.markdown(
            f"""
            <div style="margin-top: 1.4rem; padding-top: 0.8rem; border-top: 1px solid rgba(255,255,255,0.14); font-size: 0.75rem; color: #CBD5E1;">
                نسخه {APP_VERSION} • پلتفرم پژوهشی مهندسی پزشکی<br/>
                فونت محلی Vazirmatn • چیدمان RTL<br/>
                <span style="color:#E0F2FE; font-weight:600;">توسعه‌دهنده: {author_disp}</span>
                {gh_link}
            </div>
            """,
            unsafe_allow_html=True,
        )

    page_handlers = {
        "dashboard": render_dashboard_page,
        "ecg": render_ecg_page,
        "eeg": render_eeg_page,
        "emg": render_emg_page,
        "datasets": render_datasets_page,
        "pipeline": render_pipeline_page,
        "ai_models": render_ai_models_page,
        "evaluation": render_evaluation_page,
        "reports": render_reports_page,
        "settings": render_settings_about_page,
    }

    handler = page_handlers.get(st.session_state["current_page"], render_dashboard_page)
    handler()

    import html as _html

    profile = load_author_profile()
    author_name = _html.escape(profile.get("author_name", "Amir Nahavandi"))
    gh_url = profile.get("github_url", "https://github.com/amirnahavandi").strip()
    gh_domain = gh_url.replace("https://", "").replace("http://", "").rstrip("/")
    gh_badge = (
        f'<a href="{_html.escape(gh_url)}" target="_blank" '
        f'style="color:#1D4ED8; font-weight:700; text-decoration:none; direction:ltr; unicode-bidi:isolate;">'
        f'{_html.escape(gh_domain)}</a>'
        if gh_url.startswith(("http://", "https://"))
        else _html.escape(gh_domain)
    )
    st.markdown(
        f"""
        <div style="margin-top: 2.2rem; padding: 0.85rem 1.2rem; border-top: 1px solid #DCE4F0;
                    background: #F4F7FB; border-radius: 10px; text-align: center; font-size: 0.84rem; color: #334155;">
            دیزاین و توسعه یافته توسط <b>{author_name}</b> &nbsp;|&nbsp; گیت‌هاب: {gh_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        import subprocess

        raise SystemExit(
            subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())])
        )
    main()
