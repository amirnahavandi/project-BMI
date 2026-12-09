"""ابزارهای مشترک شکل‌دهی حروف فارسی و جهت‌دهی RTL برای Matplotlib و ReportLab."""

from __future__ import annotations

import arabic_reshaper
from bidi.algorithm import get_display

from config.settings import FONT_FILES


def _has_persian_or_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06FF" or "\uFB50" <= ch <= "\uFEFF" for ch in text)


def fa_shape(text: str) -> str:
    """تبدیل متن فارسی (و متن ترکیبی) به فرم دیداری قابل رندر در ReportLab."""
    if not text:
        return ""
    s = str(text)
    lines = s.splitlines()
    shaped_lines = []
    for line in lines:
        if not line.strip():
            shaped_lines.append("")
            continue
        reshaped = arabic_reshaper.reshape(line)
        base_dir = "R" if _has_persian_or_arabic(line) else "L"
        shaped_lines.append(get_display(reshaped, base_dir=base_dir))
    return "\n".join(shaped_lines)


def fa_mpl(text: str) -> str:
    """آماده‌سازی متن فارسی برای Matplotlib 3.11+ (پشتیبانی بومی از حروف‌چینی و BiDi بدون معکوس‌سازی مجدد)."""
    return "" if not text else str(text)


def get_matplotlib_font():
    """دریافت شیء FontProperties برای فونت محلی Vazirmatn."""
    from matplotlib import font_manager

    regular = FONT_FILES["regular"]
    if regular.exists():
        return font_manager.FontProperties(fname=str(regular))
    return font_manager.FontProperties()
