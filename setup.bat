@echo off
rem Create a local .venv virtual environment and install the dependencies.
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo Python not found on PATH. Install Python 3.10+ first.
    exit /b 1
)

if not exist .venv (
    echo Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 exit /b 1
) else (
    echo Virtual environment .venv already exists.
)

echo Installing dependencies ...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

echo.
echo Setup complete. Start the program with:
echo   cli.bat   - interactive terminal / one-shot command line
echo   gui.bat   - graphical interface
