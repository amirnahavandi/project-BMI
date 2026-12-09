"""موتور یکپارچه اجرای پایپ‌لاین ۱۱ مرحله‌ای تحلیل سیگنال و ثبت تاریخچه."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from config.settings import LOGS_DIR, MODELS_DIR
from core.preprocessing_engine import FilterConfig, compute_signal_stats
from core.signal_loader import LoadedSignal
from modules.ecg.analysis import analyze_ecg
from modules.ecg.classification import classify_ecg_signal
from modules.eeg.analysis import analyze_eeg
from modules.eeg.classification import classify_eeg_signal
from modules.emg.analysis import analyze_emg
from modules.emg.classification import classify_emg_signal


HISTORY_LOG_PATH = LOGS_DIR / "analysis_history.json"


def run_full_11_stage_pipeline(
    loaded: LoadedSignal,
    channel: str | int = 0,
    filter_cfg: Optional[FilterConfig] = None,
    ml_model_key: str = "random_forest",
) -> Dict[str, Any]:
    """اجرای کامل ۱۱ مرحله پردازش سیگنال با ذخیره خروجی میانی، آمار و وضعیت هر مرحله."""
    mod = loaded.modality.upper()
    if mod == "ECG":
        analysis = analyze_ecg(loaded, channel=channel, filter_cfg=filter_cfg)
        ml_cls = classify_ecg_signal(analysis["clean_signal"], analysis["sampling_frequency"], model_key=ml_model_key)
        dl_cls = classify_ecg_signal(analysis["clean_signal"], analysis["sampling_frequency"], model_key="cnn_1d")
    elif mod == "EEG":
        analysis = analyze_eeg(loaded, channel=channel, filter_cfg=filter_cfg)
        ml_cls = classify_eeg_signal(analysis["clean_signal"], analysis["sampling_frequency"], model_key=ml_model_key)
        dl_cls = classify_eeg_signal(analysis["clean_signal"], analysis["sampling_frequency"], model_key="cnn_1d")
    elif mod == "EMG":
        analysis = analyze_emg(loaded, channel=channel, filter_cfg=filter_cfg)
        ml_cls = classify_emg_signal(analysis["clean_signal"], analysis["sampling_frequency"], model_key=ml_model_key)
        dl_cls = classify_emg_signal(analysis["clean_signal"], analysis["sampling_frequency"], model_key="cnn_1d")
    else:
        raise ValueError(f"نوع سیگنال پشتیبانی نمی‌شود: {mod}")

    val = analysis["validation"]
    raw_sig = analysis["raw_signal"]
    clean_sig = analysis["clean_signal"]
    prep_map = {st["step_key"]: st for st in analysis["preprocessing_stages"]}

    def _stage_pair(key: str, fallback_sig: np.ndarray) -> tuple[np.ndarray, Dict[str, float], str]:
        if key in prep_map:
            st = prep_map[key]
            return st["signal"], st["stats"], st["algorithm"]
        return fallback_sig, compute_signal_stats(fallback_sig), "غیرفعال‌شده توسط کاربر"

    base_sig, base_stats, base_alg = _stage_pair("baseline", raw_sig)
    notch_sig, notch_stats, notch_alg = _stage_pair("notch", base_sig)
    bp_sig, bp_stats, bp_alg = _stage_pair("bandpass", notch_sig)
    art_sig, art_stats, art_alg = _stage_pair("artifact", bp_sig)
    norm_sig, norm_stats, norm_alg = _stage_pair("normalize", art_sig)

    pipeline_stages: List[Dict[str, Any]] = [
        {
            "stage_num": 1,
            "title_fa": "دریافت سیگنال",
            "algorithm": f"Loader ({loaded.file_format})",
            "explanation_fa": "خواندن فایل سیگنال زیست‌پزشکی، استخراج کانال‌ها، نرخ نمونه‌برداری و برچسب‌های مرجع بدون تغییر داده.",
            "input_signal": raw_sig,
            "output_signal": raw_sig,
            "metrics": {
                "تعداد نمونه‌ها": loaded.n_samples,
                "تعداد کانال": loaded.n_channels,
                "نرخ نمونه‌برداری (Hz)": analysis["sampling_frequency"],
            },
            "status": "تکمیل‌شده",
        },
        {
            "stage_num": 2,
            "title_fa": "بررسی کیفیت داده",
            "algorithm": "Signal Validator (NaN/Inf/Flatline/SNR)",
            "explanation_fa": "ارزیابی سلامت داده‌ها، شناسایی مقادیر گمشده، کانال‌های خط صاف و بررسی شرط نایکوئیست.",
            "input_signal": raw_sig,
            "output_signal": raw_sig,
            "metrics": {
                "امتیاز کیفیت": f"{val.quality_score}/100",
                "مقادیر گمشده": val.missing_count,
                "وضعیت اعتبار": val.quality_label_fa,
            },
            "status": "تکمیل‌شده" if val.is_valid else "هشدار کیفیت",
        },
        {
            "stage_num": 3,
            "title_fa": "شناسایی نویز",
            "algorithm": "Welch PSD & High-Freq Noise Proxy",
            "explanation_fa": "تخمین نسبت سیگنال به نویز (SNR) و شناسایی مؤلفه‌های مزاحم خط پایه و تداخل برق شهر در طیف توان.",
            "input_signal": raw_sig,
            "output_signal": base_sig,
            "metrics": {
                "SNR تخمینی (dB)": val.estimated_snr_db,
                "رانش خط پایه": base_alg,
                "انحراف معیار خام": compute_signal_stats(raw_sig)["std"],
            },
            "status": "تکمیل‌شده",
        },
        {
            "stage_num": 4,
            "title_fa": "فیلترگذاری",
            "algorithm": f"{notch_alg} + {bp_alg}",
            "explanation_fa": "اعمال فیلتر ناچ جهت حذف تداخل شبکه برق و فیلتر میان‌گذر دیجیتال برای حفظ باند فرکانسی معتبر سیگنال.",
            "input_signal": base_sig,
            "output_signal": bp_sig,
            "metrics": bp_stats,
            "status": "تکمیل‌شده" if ("notch" in prep_map or "bandpass" in prep_map) else "رد شده",
        },
        {
            "stage_num": 5,
            "title_fa": "حذف آرتیفکت‌ها",
            "algorithm": art_alg,
            "explanation_fa": "تضعیف جهش‌های ضربه‌ای ناگهانی ناشی از حرکت یا جابه‌جایی الکترود با روش آماری مقاوم MAD.",
            "input_signal": bp_sig,
            "output_signal": art_sig,
            "metrics": art_stats,
            "status": "تکمیل‌شده" if "artifact" in prep_map else "رد شده",
        },
        {
            "stage_num": 6,
            "title_fa": "نرمال‌سازی",
            "algorithm": norm_alg,
            "explanation_fa": "هم‌مقیاس‌سازی دامنه سیگنال تمیز برای مقایسه دقیق‌تر ویژگی‌ها و آماده‌سازی ورودی مدل‌های عصبی.",
            "input_signal": art_sig,
            "output_signal": norm_sig,
            "metrics": norm_stats,
            "status": "تکمیل‌شده" if "normalize" in prep_map else "رد شده",
        },
        {
            "stage_num": 7,
            "title_fa": "استخراج ویژگی",
            "algorithm": f"{mod} Domain Feature Extractor",
            "explanation_fa": "استخراج شاخص‌های تخصصی حوزه زمان، فرکانس و آمار متناسب با فیزیولوژی سیگنال.",
            "input_signal": clean_sig,
            "output_signal": clean_sig,
            "metrics": {k: v for i, (k, v) in enumerate(analysis["features"].items()) if i < 5},
            "status": "تکمیل‌شده",
        },
        {
            "stage_num": 8,
            "title_fa": "تحلیل یادگیری ماشین",
            "algorithm": ml_cls.get("model_name_fa", ml_model_key),
            "explanation_fa": "تحلیل بردار ویژگی استخراج‌شده توسط مدل‌های یادگیری ماشین کلاسیک (RF / SVM / GB) و استخراج SHAP.",
            "input_signal": clean_sig,
            "output_signal": clean_sig,
            "metrics": (
                {"کلاس پیشنهادی": ml_cls["predicted_label_fa"], "اطمینان": ml_cls["confidence"]}
                if ml_cls.get("available")
                else {"وضعیت": "نیازمند آموزش مدل"}
            ),
            "status": "تکمیل‌شده" if ml_cls.get("available") else "در انتظار آموزش",
        },
        {
            "stage_num": 9,
            "title_fa": "تحلیل یادگیری عمیق",
            "algorithm": "1D-CNN (PyTorch) + Integrated Gradients",
            "explanation_fa": "پردازش مستقیم شکل موج سیگنال در شبکه عصبی کانولوشنی یک‌بعدی و مکان‌یابی نقاط حساس زمانی.",
            "input_signal": clean_sig,
            "output_signal": clean_sig,
            "metrics": (
                {"کلاس پیشنهادی": dl_cls["predicted_label_fa"], "اطمینان": dl_cls["confidence"]}
                if dl_cls.get("available")
                else {"وضعیت": "نیازمند آموزش مدل"}
            ),
            "status": "تکمیل‌شده" if dl_cls.get("available") else "در انتظار آموزش",
        },
        {
            "stage_num": 10,
            "title_fa": "طبقه‌بندی",
            "algorithm": "Hybrid ML + 1D-CNN Decision Summary",
            "explanation_fa": "تجمیع خروجی مدل‌های یادگیری ماشین و یادگیری عمیق همراه با شواهد توضیح‌پذیری و محدودیت‌های علمی.",
            "input_signal": clean_sig,
            "output_signal": clean_sig,
            "metrics": {
                "نتیجه ML": ml_cls.get("predicted_class", "ناموجود"),
                "نتیجه 1D-CNN": dl_cls.get("predicted_class", "ناموجود"),
            },
            "status": "تکمیل‌شده" if (ml_cls.get("available") or dl_cls.get("available")) else "ناقص",
        },
        {
            "stage_num": 11,
            "title_fa": "تولید گزارش",
            "algorithm": "ReportLab Persian PDF Engine",
            "explanation_fa": "آماده‌سازی بسته کامل نتایج عددی، نمودارها و تفسیرهای علمی جهت خروجی PDF فارسی.",
            "input_signal": clean_sig,
            "output_signal": clean_sig,
            "metrics": {"تعداد یافته‌ها": len(analysis["findings_fa"]), "آماده صدور PDF": "بله"},
            "status": "آماده صدور",
        },
    ]

    record_analysis_history(
        modality=mod,
        dataset_name=loaded.dataset_name,
        channel=analysis["channel_name"],
        quality_score=val.quality_score,
        ml_pred=ml_cls.get("predicted_class") if ml_cls.get("available") else None,
        dl_pred=dl_cls.get("predicted_class") if dl_cls.get("available") else None,
    )

    return {
        "analysis": analysis,
        "ml_classification": ml_cls,
        "dl_classification": dl_cls,
        "pipeline_stages": pipeline_stages,
    }


def record_analysis_history(
    modality: str,
    dataset_name: str,
    channel: str,
    quality_score: float,
    ml_pred: Optional[str],
    dl_pred: Optional[str],
) -> None:
    """ثبت تاریخچه تحلیل‌های انجام‌شده در logs/analysis_history.json."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []
    if HISTORY_LOG_PATH.exists():
        try:
            history = json.loads(HISTORY_LOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            history = []

    history.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "modality": modality,
            "dataset_name": dataset_name,
            "channel": channel,
            "quality_score": quality_score,
            "ml_prediction": ml_pred or "آموزش‌ندیده",
            "dl_prediction": dl_pred or "آموزش‌ندیده",
        },
    )
    history = history[:50]
    HISTORY_LOG_PATH.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def load_analysis_history() -> List[Dict[str, Any]]:
    """خواندن تاریخچه تحلیل‌های ثبت‌شده."""
    if not HISTORY_LOG_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_LOG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def get_models_status_summary() -> Dict[str, Dict[str, Any]]:
    """گزارش وضعیت آموزش و فایل‌های مدل ذخیره شده برای هر سه مدالیته."""
    summary: Dict[str, Dict[str, Any]] = {}
    for mod in ("ECG", "EEG", "EMG"):
        mdir = MODELS_DIR / mod.lower()
        ml_json = mdir / "ml_evaluation_summary.json"
        dl_json = mdir / "dl_evaluation_summary.json"
        ml_metrics = json.loads(ml_json.read_text(encoding="utf-8")) if ml_json.exists() else {}
        dl_metrics = json.loads(dl_json.read_text(encoding="utf-8")) if dl_json.exists() else {}
        summary[mod] = {
            "ml_available": len(ml_metrics) > 0,
            "dl_available": len(dl_metrics) > 0,
            "ml_metrics": ml_metrics,
            "dl_metrics": dl_metrics,
        }
    return summary
