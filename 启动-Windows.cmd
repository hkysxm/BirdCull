@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem ============================================================================
rem BirdCull 自定义依赖与模型缓存安装位置 / 环境隔离模式
rem
rem 1) 懒人用法（全部留空）：首次双击本脚本时，会自动推荐非 C 盘目录，并让你选择
rem    [1] 复用本地/系统环境（自动复用本机 Python/Conda 已装组件）或 [2] 独立隔离环境。
rem 2) 手动固定路径：在等号后填写目标目录（不要删除双引号），例如：
rem    set "BIRDCULL_INSTALL_ROOT=D:\BirdCullData"
rem 3) 环境模式（留空 = 首次交互选择/沿用已保存设置）：
rem    system   = 复用本地/系统环境（默认推荐，省空间免重复下载）
rem    isolated = 独立隔离环境（完全独立，不继承系统/Conda 包）
rem 4) 常用命令行维护：
rem    • 重新选择安装位置与模式：启动-Windows.cmd -ChooseDir
rem    • 安装后切换隔离模式：    启动-Windows.cmd -SwitchMode isolated  或  -SwitchMode system
rem    • 检查本地复用状态：      启动-Windows.cmd -CheckReuse
rem ============================================================================
if not defined BIRDCULL_INSTALL_ROOT set "BIRDCULL_INSTALL_ROOT="
if not defined BIRDCULL_ENV_DIR set "BIRDCULL_ENV_DIR="
if not defined BIRDCULL_CACHE_DIR set "BIRDCULL_CACHE_DIR="
if not defined BIRDCULL_RUNTIME_MODE set "BIRDCULL_RUNTIME_MODE="

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows-bootstrap.ps1" %*
if errorlevel 1 (
  echo.
  echo 启动或安装失败，请查看上方诊断日志路径。按任意键关闭...
  pause >nul
  exit /b 1
)
