@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title CAGE AI

rem ---- find a Python that has Tkinter
set "PY="
for %%V in (3.12 3.13 3.11 3.10 3.14) do if not defined PY (
  py -%%V -c "import tkinter" >nul 2>&1 && set "PY=py -%%V"
)
if not defined PY (
  python -c "import tkinter" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo Python 3 with Tkinter was not found.
  echo Install it from https://www.python.org/downloads/windows/  ^(keep "tcl/tk" ticked^) and run this file again.
  pause
  exit /b 1
)

rem ---- first run: private virtual environment + packages
if not exist ".venv\Scripts\python.exe" (
  echo First run: creating the environment ^(this takes a few minutes^)...
  %PY% -m venv .venv
  if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
)
if not exist ".venv\.deps_ok" (
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 ( echo Package installation failed - see the messages above. & pause & exit /b 1 )
  echo ok> ".venv\.deps_ok"
)

rem ---- optional: exact sentence embeddings for the ML features
if not exist ".venv\.emb_asked" (
  echo.
  echo The ML models were trained with all-MiniLM-L6-v2 sentence embeddings. Without them the ML scores are less accurate.
  echo Installing them downloads about 200 MB ^(PyTorch^) plus a 90 MB model.
  set "ANS="
  set /p ANS=Install sentence-transformers now? [y/N] 
  if /i "!ANS!"=="y" ".venv\Scripts\python.exe" -m pip install sentence-transformers
  echo asked> ".venv\.emb_asked"
)

".venv\Scripts\python.exe" app.py %*
if errorlevel 1 (
  echo.
  echo CAGE AI stopped with an error - see the messages above.
  pause
)
