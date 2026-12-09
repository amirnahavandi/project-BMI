@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================
echo   BioSignal Intelligence - Remote Sharing (Zero Install)
echo ============================================================
echo.

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "PY_CMD="

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import streamlit" >nul 2>&1
    if !errorlevel! equ 0 set "PY_CMD="%VENV_PY%""
)

if not defined PY_CMD (
    for %%C in ("py -3.12" "py -3.11" "py -3.10" "py -3" "python") do (
        if not defined PY_CMD (
            %%~C -c "import streamlit" >nul 2>&1
            if !errorlevel! equ 0 set "PY_CMD=%%~C"
        )
    )
)

if not defined PY_CMD goto :no_python

echo [0/2] Cleaning any old process on port 8501...
taskkill /F /IM cloudflared.exe >nul 2>&1
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8501 " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%P >nul 2>&1
)

echo [1/2] Starting BioSignal Intelligence server on 127.0.0.1:8501...
start "BioSignal Server" /D "%~dp0" cmd /k "%PY_CMD% -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --server.enableCORS false --server.enableXsrfProtection false"

timeout /t 4 /nobreak >nul

where cloudflared >nul 2>&1
if %errorlevel% neq 0 goto :try_ssh

echo [2/2] Opening public HTTPS tunnel (HTTP/2 mode)...
echo Copy the "https://....trycloudflare.com" URL below and send it to your teammate!
echo Keep BOTH windows open while your teammate is using the app.
echo.
cloudflared tunnel --protocol http2 --url http://127.0.0.1:8501
if %errorlevel% equ 0 goto :done

:try_ssh
echo.
echo [FALLBACK] Trying SSH tunnel (localhost.run)...
where ssh >nul 2>&1
if %errorlevel% neq 0 goto :no_tunnel
ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R 80:127.0.0.1:8501 nokey@localhost.run
goto :done

:no_tunnel
echo [ERROR] Could not open a remote tunnel. Use share_lan.bat on the same Wi-Fi/hotspot.

:done
pause
exit /b 0

:no_python
echo [ERROR] Streamlit environment not found. Please run run_app.bat first.
pause
exit /b 1
