@echo off
rem Windows: double-click this file. It sets everything up on the first run, then opens the app.
cd /d "%~dp0"
set "PY=py -3"
where py >nul 2>nul || set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if not errorlevel 1 goto packages
set "PY="%LocalAppData%\Programs\Python\Python312\python.exe""
%PY% -c "" >nul 2>nul
if not errorlevel 1 goto packages
echo Python 3.10 or newer was not found. Installing Python 3.12 for this Windows user
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
%PY% -c "" >nul 2>nul
if errorlevel 1 goto nopython
:packages
.venv\Scripts\python.exe -c "import fastapi, uvicorn, python_multipart, PIL, numpy" >nul 2>nul
if not errorlevel 1 goto model
echo First run: installing the app's Python packages. Keep this window open
%PY% -m venv --clear .venv
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -q -r requirements.txt
if errorlevel 1 goto failed
:model
if not exist models\helioscan.pt2 goto start
.venv\Scripts\python.exe -c "import torch" >nul 2>nul
if not errorlevel 1 goto start
echo Installing PyTorch to run the trained model. (about 130 MB, plus smaller packages)
.venv\Scripts\python.exe -m pip install -r requirements-model.txt
if errorlevel 1 goto failed
:start
.venv\Scripts\python.exe -m helioscan %*
pause
exit /b
:nopython
echo Python could not be installed automatically. Install it from https://www.python.org/downloads/
echo Tick "Add Python to PATH" in the installer, then double-click run.bat again.
pause
exit /b 1
:failed
echo Something went wrong. The message above says what.
pause
exit /b 1
