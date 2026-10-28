#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
if ! .venv/bin/python -c 'import birdcull, PySide6, rawpy' 2>/dev/null; then
  .venv/bin/python -m pip install -e .
fi
.venv/bin/python -m birdcull
