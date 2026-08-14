#!/usr/bin/env bash
# Command line entry: no arguments -> interactive shell;
# with arguments -> one-shot analysis (see main.py --help).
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
exec "$PY" main.py "$@"
