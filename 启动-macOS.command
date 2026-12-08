#!/bin/zsh
cd "$(dirname "$0")" || exit 1

# ============================================================================
# BirdCull 自定义依赖与模型缓存安装位置 / 环境隔离模式
# 示例：BIRDCULL_INSTALL_ROOT="/Volumes/SSD/BirdCullData"
#       BIRDCULL_RUNTIME_MODE="system"   (复用本地/系统环境，默认) 或 "isolated" (独立隔离环境)
# 留空则使用已保存的配置或默认设置；可传 --runtime-mode / --switch-mode / --check-reuse 覆盖
# ============================================================================
: "${BIRDCULL_INSTALL_ROOT:=}"
: "${BIRDCULL_ENV_DIR:=}"
: "${BIRDCULL_CACHE_DIR:=}"
: "${BIRDCULL_RUNTIME_MODE:=}"
export BIRDCULL_INSTALL_ROOT BIRDCULL_ENV_DIR BIRDCULL_CACHE_DIR BIRDCULL_RUNTIME_MODE

# Finder does not inherit the terminal's Homebrew or Conda PATH.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/miniforge3/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin:$PATH"
python_cmd=""
if [[ -n "${BIRDCULL_PYTHON:-}" ]]; then
  python_cmd="$BIRDCULL_PYTHON"
else
  # Prefer any active Conda/venv or system Python (bootstrap.py will also score component reuse)
  for candidate in \
    "${CONDA_PREFIX:-}/bin/python3" \
    "${VIRTUAL_ENV:-}/bin/python3" \
    /opt/homebrew/bin/python3.12 \
    /opt/homebrew/bin/python3.11 \
    /opt/homebrew/bin/python3.13 \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
    python3.12 python3.11 python3.13 python3.10 python3; do
    if [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null 2>&1; then
      python_cmd="$candidate"
      break
    fi
  done
fi
mkdir -p .setup-logs || exit 1
log_file=".setup-logs/setup-$(date +%Y%m%d-%H%M%S).log"
if [[ -z "$python_cmd" ]]; then
  echo "Please install native arm64 Python 3.12 for macOS from https://www.python.org/downloads/ (or: brew install python@3.12)." | tee "$log_file"
  result=1
else
  extra_args=()
  if [[ -n "$BIRDCULL_INSTALL_ROOT" ]]; then
    extra_args+=(--install-root "$BIRDCULL_INSTALL_ROOT")
  fi
  if [[ -n "$BIRDCULL_ENV_DIR" ]]; then
    extra_args+=(--env-dir "$BIRDCULL_ENV_DIR")
  fi
  if [[ -n "$BIRDCULL_CACHE_DIR" ]]; then
    extra_args+=(--cache-dir "$BIRDCULL_CACHE_DIR")
  fi
  if [[ -n "$BIRDCULL_RUNTIME_MODE" ]]; then
    extra_args+=(--runtime-mode "$BIRDCULL_RUNTIME_MODE")
  fi
  "$python_cmd" bootstrap.py "${extra_args[@]}" "$@" 2>&1 | tee "$log_file"
  result=${pipestatus[1]}
fi
if (( result != 0 )); then
  echo "Startup failed. Diagnostic log: $PWD/$log_file"
  if [[ -t 0 ]]; then
    echo "Press Return to close."
    read -r reply
  fi
fi
exit "$result"
