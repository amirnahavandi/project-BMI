@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================
echo   BioSignal Intelligence - Wi-Fi / Hotspot LAN Share
echo ============================================================
echo.

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "PY_CMD="
if exist "%VENV_PY%" (
    set "PY_CMD=%VENV_PY%"
) else (
    for %%C in ("py -3.12" "py -3.11" "py -3.10" "py -3" "python") do (
        if not defined PY_CMD (
            %%~C -c "import streamlit" >nul 2>&1
            if !errorlevel! equ 0 set "PY_CMD=%%~C"
        )
    )
)

if not defined PY_CMD (
    echo [ERROR] Streamlit environment not found. Run run_app.bat first.
    pause
    exit /b 1
)

echo Your teammates on the SAME Wi-Fi or mobile hotspot can open:
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notlike '*Loopback*' -and $_.IPAddress -notlike '169.254.*' -and $_.IPAddress -ne '198.18.0.1' } | Select-Object -First 3 -ExpandProperty IPAddress)"`) do (
    echo    http://%%I:8501
)
echo.
echo Starting server on 0.0.0.0:8501 (allow Windows Firewall if prompted)...
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8501 " ^| findstr "LISTENING"') do taskkill /F /PID %%P >nul 2>&1
%PY_CMD% -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
pause
