@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"
set "ENTRY=python\run_pipeline.py"
if defined PI_CHESS_TRAIN_GUI set "ENTRY=python\pichess_training_gui.py"

if not exist "python\pichess_variable_core.dll" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "c\build.ps1"
    if errorlevel 1 goto finish
)

if not defined PI_CHESS_PYTHON if exist ".train-python" set /p "PI_CHESS_PYTHON="<".train-python"

if defined PI_CHESS_PYTHON (
    "%PI_CHESS_PYTHON%" -u "%ENTRY%" %*
) else (
    python -u "%ENTRY%" %*
)

:finish
set "PI_EXIT=%ERRORLEVEL%"
if "%~1"=="" if not defined PI_CHESS_TRAIN_GUI pause
exit /b %PI_EXIT%
