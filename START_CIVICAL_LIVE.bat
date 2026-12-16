@echo off
cd /d "%~dp0"
".\backend\.venv\Scripts\python.exe" "backend\live_runner.py"
if errorlevel 1 pause
