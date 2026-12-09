@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The local Python environment was not found. See README.md for setup.
  pause
  exit /b 1
)
powershell -NoProfile -Command "try { $status = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/status' -TimeoutSec 2; if ($status.dataset -and $status.models) { Start-Process 'http://127.0.0.1:8765/'; exit 0 } } catch {} ; exit 1"
if not errorlevel 1 exit /b 0
echo Starting WorkBuddy Insight. Keep this window open while using the chat page.
".venv\Scripts\python.exe" -m medicalrsi.marketing.web
if errorlevel 1 pause
