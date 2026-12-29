@echo off
cd /d "%~dp0"
echo === OralCancer local demo ===
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if not errorlevel 1 (
       py -3.11 -m venv .venv 2>nul
       if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
    ) else (
       python -m venv .venv
    )
)
if not exist ".venv\Scripts\python.exe" (
  echo Please install Python 3.11 and retry.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import torch, torchvision, gradio, sklearn, pandas, matplotlib, requests" >nul 2>nul
if errorlevel 1 (
  echo Installing required Python packages. Internet required the first time.
  ".venv\Scripts\python.exe" -m pip install -r requirements-demo.txt
  if errorlevel 1 (echo Dependency installation failed.& pause & exit /b 1)
)
".venv\Scripts\python.exe" verify_local.py
if errorlevel 1 (echo Model check failed.& pause & exit /b 1)
".venv\Scripts\python.exe" run_local.py
if errorlevel 1 pause
