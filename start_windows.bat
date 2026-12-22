@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The project environment is missing. Complete setup_windows.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 (
  echo.
  echo The dashboard stopped with an error. Keep this window open to review it.
  pause
)
