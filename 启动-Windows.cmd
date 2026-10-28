@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows-bootstrap.ps1" %*
if errorlevel 1 (
  echo.
  echo Setup failed. See the diagnostic log path above. Press any key to close.
  pause >nul
  exit /b 1
)
