# RailSense AI - PowerShell Startup Script
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "   RailSense AI (SIH26018) - Intelligent Track Monitor" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$pythonExe = "C:\Users\bablu\AppData\Local\Programs\Python\Python312\python.exe"

if (Test-Path $pythonExe) {
    Write-Host "[*] Launching with Python 3.12: $pythonExe" -ForegroundColor Green
    Write-Host "[*] Open in browser: http://127.0.0.1:5000" -ForegroundColor Yellow
    & $pythonExe app.py
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    Write-Host "[*] Launching with Python Launcher (py)..." -ForegroundColor Green
    Write-Host "[*] Open in browser: http://127.0.0.1:5000" -ForegroundColor Yellow
    py app.py
} else {
    Write-Host "[!] Could not locate Python executable." -ForegroundColor Red
}
