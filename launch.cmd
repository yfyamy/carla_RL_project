@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo A Python environment is required. See README.md.
    pause
    exit /b 1
)
"%PYTHON%" workspace_ui.py
if errorlevel 1 pause
