@echo off
rem Windows: double-click this file once, before using the app on your own photos
cd /d "%~dp0"
set "PY=py -3"
where py >nul 2>nul || set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 10))"
if errorlevel 1 goto nopython
.venv\Scripts\python.exe -c "" >nul 2>nul
if not errorlevel 1 goto packages
%PY% -m venv --clear .venv
if errorlevel 1 goto failed
:packages
echo Step 1 of 2: installing the training packages
rem With an NVIDIA card, fetch the PyTorch build that can use it. If that fails, the normal build is installed below.
where nvidia-smi >nul 2>nul
if errorlevel 1 goto rest
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
:rest
.venv\Scripts\python.exe -m pip install -r requirements-train.txt
if errorlevel 1 goto failed
echo Step 2 of 2: training. Keep this window open and the computer awake
.venv\Scripts\python.exe -m ml.train %*
if errorlevel 1 goto failed
echo Now double-click run.bat to start the app.
pause
exit /b
:nopython
echo Install Python 3.10 or newer first: https://www.python.org/downloads/
pause
exit /b 1
:failed
echo Something went wrong. The message above says what.
pause
exit /b 1
