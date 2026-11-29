@echo off
setlocal
title EMO-Agent
pushd "%~dp0" || exit /b 1

py -3.13 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3.13"
    goto python_ready
)
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=python"
    goto python_ready
)
echo Python 3.13 is required. Install it, then open this file again.
goto failed

:python_ready
if not exist ".env" (
    copy /-y ".env.example" ".env" >nul
    if errorlevel 1 goto failed
)
%PYTHON_CMD% -m uv --version >nul 2>&1
if errorlevel 1 (
    echo Installing the project's uv launcher...
    %PYTHON_CMD% -m pip install uv==0.13.7
    if errorlevel 1 goto failed
)

echo Starting EMO-Agent. Keep this window open while using the browser.
%PYTHON_CMD% -m uv run --locked streamlit run src/emo_agent/app.py --server.address=127.0.0.1 --server.headless=false --server.showEmailPrompt=false
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo.
echo EMO-Agent could not start. Please check the message above.
pause
popd
exit /b 1
