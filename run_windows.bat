@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    set "PYTHON_CMD=.venv\Scripts\python.exe"
) else (
    set "PYTHON_CMD=python"
)

if "%~1"=="--help" (
    "%PYTHON_CMD%" -m streamlit run --help
    exit /b %errorlevel%
)

"%PYTHON_CMD%" -m streamlit run app.py %*
