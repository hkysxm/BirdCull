@echo off
setlocal
cd /d "%~dp0"
py -3 bootstrap.py %*
if errorlevel 1 (
  echo Startup failed. Please see the error above and install Python 3.12 x64 if required.
  pause
  exit /b 1
)
