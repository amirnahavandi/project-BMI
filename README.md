# پلتفرم BioSignal Intelligence (پروژه BMI)
### سامانه چندوجهی پردازش و تحلیل هوشمند سیگنال‌های زیست‌پزشکی (ECG، EEG و EMG)

---

## ۱. معرفی پروژه
**BioSignal Intelligence** یک پلتفرم پژوهشی و مهندسی پزشکی برای بارگذاری، اعتبارسنجی، پیش‌پردازش دیجیتال، استخراج ویژگی، طبقه‌بندی با یادگیری ماشین و یادگیری عمیق، توضیح‌پذیری (XAI) و تولید گزارش‌های تحلیلی PDF و ارائه دانشگاهی از سه سیگنال حیاتی **ECG**، **EEG** و **EMG** است.

---

## ۲. ویژگی‌های نرم‌افزار
- رابط کاربری کاملاً فارسی با چیدمان راست‌به‌چپ (**RTL**) و فونت محلی **Vazirmatn** (بدون وابستگی به اینترنت یا CDN).
- داشبورد مدیریتی ۱۰ صفحه‌ای با طراحی یکپارچه سفید، سرمه‌ای و آبی فیروزه‌ای.
- پشتیبانی بومی از فرمت‌های استاندارد **WFDB** (`.hea/.dat/.atr`)، **EDF/BDF**، **ARFF** و واردکننده انعطاف‌پذیر **CSV/TXT**.
- پایپ‌لاین ۱۱ مرحله‌ای پردازش سیگنال با قابلیت مشاهده خروجی‌های میانی و فعال/غیرفعال‌سازی فیلترها.
- آموزش مدل‌های مستقل برای هر مدالیته: **Random Forest**، **SVM**، **Gradient Boosting** و **PyTorch 1D-CNN**.
- توضیح‌پذیری هوش مصنوعی با **SHAP**، **Feature Importance** و **Integrated Gradients**.
- تولید گزارش تحلیلی **PDF فارسی** با **ReportLab** و ارائه ۱۸ اسلایدی **PowerPoint** با ترنزیشن **Morph**.

---

## ۳. پشته فناوری (Technology Stack)
- **زبان و هسته عددی:** Python 3.10+ (آزمایش‌شده روی 3.12)، NumPy، Pandas، SciPy
- **پردازش سیگنال زیست‌پزشکی:** NeuroKit2، MNE، edfio، WFDB
- **هوش مصنوعی و XAI:** Scikit-learn، PyTorch (1D-CNN)، SHAP، Integrated Gradients
- **بصری‌سازی و رابط کاربری:** Streamlit، Plotly، Matplotlib
- **گزارش‌دهی و ارائه:** ReportLab، arabic-reshaper، python-bidi، python-pptx، pywin32 (PowerPoint COM)
- **تست خودکار:** Pytest

---

## ۴. ساختار پوشه‌های پروژه
تمامی فایل‌ها در داخل پوشه اصلی `Project BMI/` سازمان‌دهی شده‌اند:

- `app.py`: نقطه ورود اصلی اپلیکیشن Streamlit
- `config/`: تنظیمات مسیرها، تم و پارامترهای علمی سیگنال‌ها
- `core/`: مدیریت دیتاست (`dataset_manager.py`)، لودر یکپارچه (`signal_loader.py`)، اعتبارسنج (`signal_validator.py`)، موتور پیش‌پردازش (`preprocessing_engine.py`) و موتور پایپ‌لاین (`analysis_engine.py`)
- `modules/`: ماژول‌های تخصصی `ecg/`، `eeg/`، `emg/`، `machine_learning/`، `deep_learning/`، `explainability/` و `reporting/`
- `datasets/`: پوشه‌های `raw/{ecg,eeg,emg}`، `processed/`، `sample/` و فایل `dataset_manifest.json`
- `models/`: مدل‌های ذخیره‌شده مستقل برای `ecg/`، `eeg/` و `emg/`
- `assets/fonts/`: فایل‌های محلی فونت `Vazirmatn`
- `reports/`: گزارش‌های PDF تولیدشده
- `notebooks/`: نوت‌بوک‌های آزمایشی ECG، EEG و EMG
- `presentation/`: اسکریپت `presentation_generator.py` و فایل `Biomedical_Signal_Processing.pptx`
- `tests/`: تست‌های خودکار `pytest`

---

## ۵. نصب، اجرا و ارسال پروژه به دیگران (Windows)

### اجرای سریع با یک کلیک (برای هر کاربر جدید)
اگر پوشه `Project BMI` را برای شخص دیگری ارسال می‌کنید (کافی است روی سیستم مقصد فقط Python 3.10 تا 3.12 نصب باشد):
۱. گیرنده کافی است فایل **`run_app.bat`** داخل پوشه `Project BMI` را **دابل‌کلیک** کند.
۲. در اولین اجرا، اسکریپت به صورت خودکار یک محیط مجازی (`.venv`) می‌سازد، کتابخانه‌های `requirements.txt` را نصب می‌کند و نرم‌افزار را در مرورگر باز می‌کند.

### نصب و اجرای دستی در ترمینال (CMD / PowerShell / VS Code)

```bat
cd "Project BMI"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python check_environment.py
python -m streamlit run app.py
```

> **نکته:** با اجرای مستقیم `python app.py` نیز برنامه به صورت خودکار نبود کتابخانه‌ها را بررسی کرده و در صورت نصب بودن، رابط Streamlit را راه‌اندازی می‌کند.
> **نکته ارسال با حجم کمتر:** هنگام فشرده‌سازی (ZIP) برای ارسال به دیگران، در صورت وجود پوشه‌های `.venv` یا `__pycache__` آن‌ها را حذف کنید تا حجم فایل کم بماند؛ نرم‌افزار روی سیستم مقصد با `run_app.bat` دوباره آن‌ها را می‌سازد.

---

## ۶. اجرای نرم‌افزار

```bat
cd "c:\Users\Naha\Desktop\BMI\Project BMI"
python -m streamlit run app.py
```

پس از اجرا، مرورگر به صورت خودکار صفحه داشبورد را در نشانی محلی (معمولاً `http://localhost:8501`) باز می‌کند.

---

## ۷. فرمت‌های پشتیبانی‌شده دیتاست
- **ECG:** فرمت استاندارد WFDB (`.hea` + `.dat` + `.atr` اختیاری)، `.csv`، `.txt`
- **EEG:** فرمت استاندارد `.edf` و `.bdf` (همراه با فایل‌های `-summary.txt` یا `.seizures`)، `.csv`، `.txt`
- **EMG:** فرمت‌های `.txt`، `.csv`، `.dat` و `.arff`

---

## ۸. محل قرارگیری دیتاست‌های واقعی
فایل‌های دانلودشده را در مسیرهای زیر قرار دهید تا سامانه به صورت خودکار آن‌ها را شناسایی کند:
- **ECG:** `Project BMI\datasets\raw\ecg\`
- **EEG:** `Project BMI\datasets\raw\eeg\`
- **EMG:** `Project BMI\datasets\raw\emg\`

---

## ۹. راهنمای دریافت دیتاست‌های رسمی
۱. **MIT-BIH Arrhythmia Database (ECG):**
   - نشانی: `https://physionet.org/content/mitdb/1.0.0/`
   - فایل‌های هم‌نام `.hea`، `.dat` و `.atr` هر رکورد (مثلاً `100.hea`، `100.dat`، `100.atr`) را در `datasets\raw\ecg\` قرار دهید (یا از دکمه دانلود اختیاری در صفحه «مدیریت دیتاست‌ها» استفاده کنید).
۲. **CHB-MIT Scalp EEG Database (EEG):**
   - نشانی: `https://physionet.org/content/chbmit/1.0.0/`
   - فایل‌های `.edf` را به همراه فایل `chbXX-summary.txt` یا `.seizures` در `datasets\raw\eeg\` کپی کنید.
۳. **UCI EMG Data for Gestures (EMG):**
   - نشانی: `https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures`
   - فایل زیپ را دانلود و استخراج کرده و فایل‌های `.txt` آزمودنی‌ها (شامل ستون‌های `time`، `channel1..channel8` و `class`) را در `datasets\raw\emg\` قرار دهید.

---

## ۱۰. تحلیل ECG
حذف رانش خط پایه (0.5 Hz)، حذف تداخل برق شهر (50/60 Hz)، فیلتر میان‌گذر (0.5–40 Hz)، تشخیص قله‌های R، محاسبه فواصل RR، نرخ ضربان قلب (BPM)، شاخص‌های SDNN، RMSSD، pNN50، تخمین پهنای QRS و طبقه‌بندی الگوهای ضربان.

---

## ۱۱. تحلیل EEG
پشتیبانی چندکاناله با MNE، محاسبه توان مطلق و نسبی ۵ باند مغزی (**Delta، Theta، Alpha، Beta، Gamma**)، آنتروپی طیفی، پارامترهای هیورث، چگالی طیف توان Welch، اسپکتروگرام STFT و تحلیل بخش‌های برچسب‌خورده.

---

## ۱۲. تحلیل EMG
فیلتر میان‌گذر تطبیقی با نرخ نمونه‌برداری، یکسوسازی تمام‌موج (`|x(t)|`)، استخراج پوش خطی عضلانی (6 Hz LPF)، استخراج RMS، MAV، IEMG، WL، ZC، SSC، فرکانس میانگین (MNF)، فرکانس میانه (MDF) و طبقه‌بندی فعالیت‌های حرکتی.

---

## ۱۳. آموزش مدل‌های هوش مصنوعی و ارزیابی
از صفحه **«مدل‌های هوش مصنوعی»** می‌توانید برای هر یک از مدالیته‌های ECG، EEG و EMG به صورت جداگانه مدل‌های **Random Forest**، **SVM**، **Gradient Boosting** و **1D-CNN (PyTorch)** را با تقسیم‌بندی ضد نشت داده (Group-Wise Split) آموزش دهید و نتایج را در صفحه **«ارزیابی عملکرد مدل‌ها»** مشاهده کنید.

---

## ۱۴. تولید گزارش تحلیلی PDF و ارائه PowerPoint
- از صفحه **«گزارش‌های تحلیلی»** (یا دکمه انتهای صفحات تحلیل) می‌توانید گزارش PDF فارسی را در `reports\` تولید و دانلود کنید.
- فایل ارائه ۱۸ اسلایدی در مسیر `presentation\Biomedical_Signal_Processing.pptx` قرار دارد و با دستور زیر قابل بازتولید است:

```bat
python presentation\presentation_generator.py
```

---

## ۱۵. اجرای تست‌های خودکار و عیب‌یابی

```bat
python -m pytest tests -v
```

- **خطای نبودن فایل `.hea` در ECG:** فایل `.dat` WFDB بدون فایل سربرگ `.hea` قابل تفسیر علمی نیست؛ هر دو فایل را کنار هم قرار دهید.
- **نبود نرخ نمونه‌برداری در CSV:** در صورت نبود ستون زمان معتبر، نرخ نمونه‌برداری را در فرم واردکننده CSV وارد کنید.

---

## ۱۶. محدودیت‌های علمی و پژوهشی
این سامانه یک ابزار پژوهشی و آموزشی است. امتیازات کیفیت، شاخص‌های استخراج‌شده و مقادیر اطمینان مدل‌های هوش مصنوعی بر روی داده‌های نمونه یا دیتاست‌های برچسب‌دار آزمایشگاهی محاسبه می‌شوند و **به‌هیچ‌وجه جایگزین تشخیص بالینی پزشک متخصص نیستند**.
