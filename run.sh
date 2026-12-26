#!/bin/sh
# Mac and Linux: sh run.sh
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python) || { echo "Install Python 3.10 or newer first: https://www.python.org/downloads/"; exit 1; }
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed. Found: $("$PY" -V)"; exit 1; }
# A .venv copied from another computer does not work, so rebuild it if it cannot start the app.
if ! .venv/bin/python -c 'import fastapi, uvicorn, python_multipart, PIL, numpy' 2>/dev/null; then
  echo "First run: installing the app's Python packages into .venv"
  "$PY" -m venv --clear .venv
  .venv/bin/python -m pip install -q -r requirements.txt
fi
if [ -f models/helioscan.pt2 ] && ! .venv/bin/python -c 'import torch' 2>/dev/null; then
  echo "Installing PyTorch to run the trained model"
  .venv/bin/python -m pip install -r requirements-model.txt
fi
exec .venv/bin/python -m helioscan "$@"
