@echo off
cd /d "%~dp0"

REM Pick available Python launcher
where py >nul 2>nul
if %errorlevel%==0 (
    set "SYS_PY=py -3"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "SYS_PY=python"
    ) else (
        echo Error: Python 3 is not installed. Please install Python 3.10+ from https://www.python.org/downloads/
        pause
        exit /b 1
    )
)

REM Create .venv if missing or broken (e.g. copied from another OS/computer)
if not exist ".venv\Scripts\python.exe" goto setup_venv
".venv\Scripts\python.exe" -c "import streamlit, pandas, numpy, matplotlib, sklearn" >nul 2>nul
if errorlevel 1 goto setup_venv
goto check_model

:setup_venv
echo Setting up virtual environment (.venv) for your computer...
if exist ".venv" rmdir /s /q .venv
%SYS_PY% -m venv .venv
if errorlevel 1 (
    echo Failed to create virtual environment.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt

:check_model
if not exist "outputs\model_artifacts.pkl" (
    echo Training model and creating outputs\model_artifacts.pkl...
    ".venv\Scripts\python.exe" train_and_evaluate.py
)

echo Launching Streamlit app at http://localhost:8501 ...
".venv\Scripts\streamlit.exe" run app.py
