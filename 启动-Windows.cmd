@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto fail
)
.venv\Scripts\python -c "import birdcull, PySide6, rawpy" >nul 2>&1
if errorlevel 1 (
  .venv\Scripts\python -m pip install -e .
  if errorlevel 1 goto fail
)
.venv\Scripts\python -m birdcull
if errorlevel 1 goto fail
exit /b 0
:fail
echo Please install Python 3.12 x64 and check the error above.
pause
exit /b 1
