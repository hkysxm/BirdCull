@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem ============================================================================
rem BirdCull 自定义依赖与模型缓存安装位置（C 盘空间不足时可直接修改下面这一行后保存）
rem
rem 1) 懒人用法（留空）：首次双击本脚本时，会自动检测本机各盘剩余空间，推荐非 C 盘目录，
rem    支持直接回车采用、输入盘符（如 D）、输入自定义路径或输入 B 弹窗选择文件夹。
rem 2) 手动固定路径：在下面等号后填写目标目录（不要删除双引号），例如：
rem    set "BIRDCULL_INSTALL_ROOT=D:\BirdCullData"
rem    程序会把 Python、AI 依赖虚拟环境(venv)、模型缓存(cache)与下载临时目录(tmp)
rem    全部放到该目录，几乎不占用 C 盘空间。
rem 3) 也可以分别单独指定：BIRDCULL_ENV_DIR（依赖目录）与 BIRDCULL_CACHE_DIR（缓存目录）。
rem 4) 随时重新选择位置：在终端运行 "启动-Windows.cmd -ChooseDir"
rem ============================================================================
if not defined BIRDCULL_INSTALL_ROOT set "BIRDCULL_INSTALL_ROOT="
if not defined BIRDCULL_ENV_DIR set "BIRDCULL_ENV_DIR="
if not defined BIRDCULL_CACHE_DIR set "BIRDCULL_CACHE_DIR="

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows-bootstrap.ps1" %*
if errorlevel 1 (
  echo.
  echo 启动或安装失败，请查看上方诊断日志路径。按任意键关闭...
  pause >nul
  exit /b 1
)
