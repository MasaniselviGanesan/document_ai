@echo off
REM setup_env.bat
REM ==============
REM Plain cmd.exe alternative to setup_env.ps1, for anyone hitting
REM PowerShell execution-policy restrictions ("File cannot be loaded...
REM not digitally signed"). Run from an activated venv:
REM
REM     setup_env.bat
REM
REM Override the cache drive/folder if you don't want D:\ :
REM     setup_env.bat E:\ai_cache

setlocal

set "CACHE_ROOT=%~1"
if "%CACHE_ROOT%"=="" set "CACHE_ROOT=D:\hf_cache"
set "PIP_CACHE_DIR=D:\pip_cache"

if not exist "%CACHE_ROOT%" mkdir "%CACHE_ROOT%"
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"

set "HF_CACHE_DIR=%CACHE_ROOT%"

echo Using HF_CACHE_DIR  = %HF_CACHE_DIR%
echo Using PIP_CACHE_DIR = %PIP_CACHE_DIR%
echo.

python -m pip install --upgrade pip
python -m pip install --cache-dir "%PIP_CACHE_DIR%" -r requirements.txt

echo.
echo Done. To make these permanent for your user account, run once:
echo     setx HF_CACHE_DIR "%CACHE_ROOT%"
echo     setx PIP_CACHE_DIR "%PIP_CACHE_DIR%"

endlocal
