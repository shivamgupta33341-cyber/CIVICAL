$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& ".\backend\.venv\Scripts\python.exe" "backend\live_runner.py" @args
