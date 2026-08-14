@echo off
rem Command line entry: no arguments -> interactive shell;
rem with arguments -> one-shot analysis (see main.py --help).
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Virtual environment not found. Run setup.bat first.
    exit /b 1
)
.venv\Scripts\python.exe main.py %*
