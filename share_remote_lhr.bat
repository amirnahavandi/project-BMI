@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================
echo   BioSignal Intelligence - Remote Share (localhost.run)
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

where ssh >nul 2>&1
if %errorlevel% neq 0 goto :no_ssh

echo [0/2] Cleaning any old process on port 8501...
for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8501 " ^| findstr "LISTENING"') do (
    taskkill /F /PID %%P >nul 2>&1
)

echo [1/2] Starting BioSignal Intelligence server on 127.0.0.1:8501...
start "BioSignal Server" /D "%~dp0" cmd /k "%PY_CMD% -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --server.enableCORS false --server.enableXsrfProtection false"

timeout /t 4 /nobreak >nul

:tunnel_loop
echo [2/2] Opening SSH HTTPS tunnel (serveo.net)...
echo Copy the "https://....serveousercontent.com" URL below and send it to your teammates!
echo Keep BOTH windows open while your teammates are using the app.
echo.
ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -R 80:127.0.0.1:8501 serveo.net
echo.
echo [INFO] Tunnel disconnected. Reconnecting in 3 seconds...
timeout /t 3 /nobreak >nul
goto :tunnel_loop

:no_python
echo [ERROR] Streamlit environment not found. Please run run_app.bat first.
pause
exit /b 1

:no_ssh
echo [ERROR] OpenSSH client not found on this Windows system.
pause
exit /b 1
