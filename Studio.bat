@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m litesvc webui
) else (
    python -m litesvc webui
)
if errorlevel 1 pause
