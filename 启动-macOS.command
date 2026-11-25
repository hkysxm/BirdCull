#!/bin/zsh
cd "$(dirname "$0")" || exit 1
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
  "$python_cmd" bootstrap.py "$@" 2>&1 | tee "$log_file"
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
