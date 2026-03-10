@echo off
REM install.bat - TensorBoard Analyzer Setup Script (Windows)
REM Creates virtual environment and installs dependencies

echo.
echo ==============================================
echo 🔧 TensorBoard Analyzer - Installation Script
echo ==============================================
echo.

REM Check Python
where python >nul 2>&1
if errorlevel 1 (
    echo ❌ Error: python is not found in PATH
    echo    Install Python 3.10+ from https://python.org
    exit /b 1
)

python --version
echo ✅ Python found

REM Remove existing venv if present
if exist "venv" (
    echo 🗑️  Removing existing virtual environment...
    rmdir /s /q venv
)

REM Create virtual environment
echo 📦 Creating virtual environment...
python -m venv venv

if errorlevel 1 (
    echo ❌ Failed to create virtual environment
    exit /b 1
)

echo ✅ Virtual environment created

REM Activate and upgrade pip
echo ⬆️  Upgrading pip...
call venv\Scripts\activate.bat
python -m pip install --quiet --upgrade pip

REM Install dependencies
echo 📥 Installing dependencies...
pip install --quiet -r requirements.txt

if errorlevel 1 (
    echo ❌ Failed to install dependencies
    exit /b 1
)

REM Verify installation
echo.
echo 🧪 Verifying installation...
python -c "import tbparse, pandas, tabulate" 2>nul
if errorlevel 1 (
    echo ❌ Dependency verification failed
) else (
    echo ✅ All dependencies installed
)

REM Summary
echo.
echo ==============================================
echo ✅ Installation complete!
echo.
echo To activate the environment, run:
echo    startenv.bat
echo.
echo To run the analyzer:
echo    python tb_analyze.py C:\path\to\tensorboard\logs
echo.
echo ==============================================

REM Keep window open if double-clicked
if /i "%~1" neq "/batch" pause
