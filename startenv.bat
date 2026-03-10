@echo off
REM startenv.bat - Activate TensorBoard Analyzer Virtual Environment (Windows)
REM Usage: startenv.bat

cd /d "%~dp0"

if not exist "venv" (
    echo ❌ Virtual environment not found!
    echo    Run install.bat first to create it.
    exit /b 1
)

REM Activate the virtual environment
call venv\Scripts\activate.bat

echo ✅ TensorBoard Analyzer environment activated
echo    Run: python tb_analyze.py C:\path\to\logs
REM Don't exit - keep the environment active in this shell
