#!/bin/sh
# Mac and Linux: sh train.sh
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python) || { echo "Install Python 3.10 or newer first: https://www.python.org/downloads/"; exit 1; }
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed. Found: $("$PY" -V)"; exit 1; }
.venv/bin/python -c '' 2>/dev/null || "$PY" -m venv --clear .venv
echo "Step 1 of 2: installing the training packages"
.venv/bin/python -m pip install -r requirements-train.txt
echo "Step 2 of 2: training. Keep this window open and the computer awake"
.venv/bin/python -m ml.train "$@"
echo "Now start the app with: sh run.sh"
