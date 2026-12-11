@echo off
title Chitragupt - Autonomous Local AI Agent
cd /d "%~dp0"

echo ========================================================
echo   Launching Chitragupt (चित्रगुप्त) Local Web Application
echo ========================================================
echo.

if exist .venv\Scripts\python.exe (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo Starting Chitragupt backend and loading model into GPU memory...
"%PYTHON_EXE%" app.py

pause

