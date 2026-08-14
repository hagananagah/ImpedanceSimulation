#!/usr/bin/env bash
# Graphical user interface entry point.
set -e
cd "$(dirname "$0")"
if [ -f .venv/Scripts/python.exe ]; then
    PY=.venv/Scripts/python.exe
elif [ -f .venv/bin/python ]; then
    PY=.venv/bin/python
else
    echo "Virtual environment not found. Run ./setup.sh first."
    exit 1
fi
exec "$PY" gui.py
