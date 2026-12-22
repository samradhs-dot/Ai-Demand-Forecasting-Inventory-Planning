@echo off
setlocal
cd /d "%~dp0"
echo AI Supply Chain Planner - install and validate
echo.
py -3.13 --version
if errorlevel 1 (
  echo Python 3.13 was not found. Install 64-bit Python 3.13 first.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m unittest discover -s tests -v
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip freeze > requirements-lock.txt
echo.
echo Setup and tests finished. Check that the two integration tests ran without skips.
echo To open the dashboard, double-click start_windows.bat.
pause
exit /b 0
:failed
echo.
echo Setup or validation stopped. Keep this window open and share the error.
pause
exit /b 1
