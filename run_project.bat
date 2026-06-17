@echo off
REM =============================================================================
REM  run_project.bat – Setup and launch AI Traffic Signal Optimization System
REM  Run this file once to install dependencies, then every time to start the app.
REM =============================================================================

title AI Traffic Signal Optimization – Setup ^& Launch
color 0A

echo.
echo  ============================================================
echo   AI Traffic Signal Optimization System
echo   Setup ^& Launcher
echo  ============================================================
echo.

REM ── Step 1 : Check Python ────────────────────────────────────────────────────
echo [1/6] Checking for Python installation...
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo  Python not found. Attempting automatic download and install...
    echo.

    REM Download Python 3.11 installer using PowerShell
    powershell -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile '%TEMP%\python_installer.exe'"
    IF %ERRORLEVEL% NEQ 0 (
        echo  ERROR: Could not download Python installer.
        echo  Please install Python 3.10+ manually from https://www.python.org/downloads/
        pause
        exit /b 1
    )

    echo  Installing Python silently (this may take a minute)...
    "%TEMP%\python_installer.exe" /quiet InstallAllUsers=1 PrependPath=1 Include_test=0
    IF %ERRORLEVEL% NEQ 0 (
        echo  ERROR: Python installation failed.
        echo  Please install Python 3.10+ manually from https://www.python.org/downloads/
        pause
        exit /b 1
    )

    REM Refresh PATH in this session
    call refreshenv >nul 2>&1
    python --version >nul 2>&1
    IF %ERRORLEVEL% NEQ 0 (
        echo  Python installed but PATH not updated. Please restart this script.
        pause
        exit /b 1
    )
    echo  Python installed successfully.
) ELSE (
    FOR /F "tokens=*" %%v IN ('python --version 2^>^&1') DO echo  Found: %%v
)

REM ── Step 2 : Check pip ───────────────────────────────────────────────────────
echo.
echo [2/6] Checking pip...
python -m pip --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo  pip not found – installing...
    python -m ensurepip --upgrade
    IF %ERRORLEVEL% NEQ 0 (
        echo  ERROR: Could not install pip. Please check your Python installation.
        pause
        exit /b 1
    )
)
echo  pip OK.

REM ── Step 3 : Create virtual environment ──────────────────────────────────────
echo.
echo [3/6] Creating virtual environment (venv)...
IF NOT EXIST "venv\" (
    python -m venv venv
    IF %ERRORLEVEL% NEQ 0 (
        echo  ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo  Virtual environment created.
) ELSE (
    echo  Virtual environment already exists – skipping creation.
)

REM ── Step 4 : Activate virtual environment ────────────────────────────────────
echo.
echo [4/6] Activating virtual environment...
call venv\Scripts\activate.bat
IF %ERRORLEVEL% NEQ 0 (
    echo  ERROR: Could not activate virtual environment.
    pause
    exit /b 1
)
echo  Virtual environment active.

REM ── Step 5 : Install dependencies ────────────────────────────────────────────
echo.
echo [5/6] Installing dependencies from requirements.txt...
pip install --upgrade pip --quiet
pip install -r requirements.txt
IF %ERRORLEVEL% NEQ 0 (
    echo  ERROR: Dependency installation failed.
    echo  Check your internet connection and requirements.txt.
    pause
    exit /b 1
)
echo  All dependencies installed successfully.

REM ── Step 6 : Run the application ─────────────────────────────────────────────
echo.
echo [6/6] Launching AI Traffic Signal Optimization...
echo  ─────────────────────────────────────────────────────────
echo  Usage tips:
echo    - Close the window or press ESC to exit
echo    - To use video input:  python main.py --video your_video.mp4
echo    - Logs are saved to:   output_logs\metrics.csv
echo    - Q-table saved to:    models\q_table.npy
echo  ─────────────────────────────────────────────────────────
echo.

python main.py %*

echo.
echo  ============================================================
echo   Session ended.  Q-table and logs have been saved.
echo  ============================================================
pause
