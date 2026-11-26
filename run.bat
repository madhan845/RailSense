@echo off
cd /d "%~dp0"
title RailSense AI - Railway Track Fitting Monitor
echo ========================================================
echo    RailSense AI (SIH26018) - Intelligent Track Monitor
echo ========================================================
echo.

set "PY_EXE=C:\Users\bablu\AppData\Local\Programs\Python\Python312\python.exe"

if exist "%PY_EXE%" goto RUN_PY312
goto RUN_PY_LAUNCHER

:RUN_PY312
echo [*] Launching RailSense AI with Python 3.12...
echo [*] Dashboard URL: http://127.0.0.1:5000
"%PY_EXE%" app.py
goto END

:RUN_PY_LAUNCHER
echo [*] Launching RailSense AI with Python Launcher...
echo [*] Dashboard URL: http://127.0.0.1:5000
py app.py
goto END

:END
if errorlevel 1 (
    echo.
    echo [!] Server exited with an error code.
    pause
)
