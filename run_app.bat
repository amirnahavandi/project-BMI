@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================
echo   BioSignal Intelligence (Project BMI) - Portable Launcher
echo ============================================================
echo.

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import streamlit, wfdb, mne, neurokit2, torch, sklearn, reportlab" >nul 2>&1
    if !errorlevel! equ 0 (
        echo [OK] Virtual environment ready. Launching BioSignal Intelligence...
        "%VENV_PY%" -m streamlit run app.py
        goto :end
    )
)

for %%C in ("py -3.12" "py -3.11" "py -3.10" "py -3" "python") do (
    %%~C -c "import streamlit, wfdb, mne, neurokit2, torch, sklearn, reportlab" >nul 2>&1
    if !errorlevel! equ 0 (
        echo [OK] System Python environment ready ^(%%~C^). Launching BioSignal Intelligence...
        %%~C -m streamlit run app.py
        goto :end
    )
)

set "SYS_PY="
for %%C in ("py -3.12" "py -3.11" "py -3.10" "py -3" "python") do (
    if not defined SYS_PY (
        %%~C -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
        if !errorlevel! equ 0 (
            set "SYS_PY=%%~C"
        )
    )
)

if not defined SYS_PY (
    echo [ERROR] Python 3.10 or newer was not found on this computer!
    echo Please install Python 3.10 - 3.12 from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [INFO] Found Python: %SYS_PY%

if not exist "%VENV_PY%" (
    echo [1/3] Creating local virtual environment in .venv ...
    %SYS_PY% -m venv "%~dp0.venv"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo [2/3] Installing required packages from requirements.txt (first time only)...
"%VENV_PY%" -m pip install --upgrade pip
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
if !errorlevel! neq 0 (
    echo [ERROR] Dependency installation failed. Check your internet connection and retry.
    pause
    exit /b 1
)

echo [3/3] Launching BioSignal Intelligence...
"%VENV_PY%" -m streamlit run app.py

:end
if %errorlevel% neq 0 (
    echo.
    echo Application exited with an error.
    pause
)
