#!/usr/bin/env bash
# Create a local .venv virtual environment and install the dependencies.
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    echo "Creating virtual environment in .venv ..."
    python -m venv .venv
else
    echo "Virtual environment .venv already exists."
fi

if [ -f .venv/Scripts/python.exe ]; then
    PY=.venv/Scripts/python.exe   # Windows venv layout
else
    PY=.venv/bin/python           # POSIX venv layout
fi

echo "Installing dependencies ..."
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt

echo ""
echo "Setup complete. Start the program with:"
echo "  ./cli.sh   - interactive terminal / one-shot command line"
echo "  ./gui.sh   - graphical interface"
