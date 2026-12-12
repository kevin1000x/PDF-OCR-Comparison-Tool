@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" ocr_gui_modern.py
) else (
    python ocr_gui_modern.py
)
if errorlevel 1 pause
