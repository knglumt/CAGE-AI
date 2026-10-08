#!/bin/bash
# CAGE AI - double-click this file to start the app on macOS.
# First time: right-click > Open (the file is unsigned).  If macOS says it cannot be opened: run  chmod +x Start_CAGE_AI.command  in Terminal.
cd "$(dirname "$0")" || exit 1

pause() { read -n 1 -s -r -p "Press any key to close"; echo; }

PY=""
for c in python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import tkinter" >/dev/null 2>&1; then PY=$(command -v "$c"); break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3 with Tkinter was not found."
  echo "Install Python from https://www.python.org/downloads/macos/ (includes Tkinter) or: brew install python-tk"
  pause; exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "First run: creating the environment (a few minutes)..."
  "$PY" -m venv .venv || { echo "Could not create the environment."; pause; exit 1; }
fi
if [ ! -f ".venv/.deps_ok" ]; then
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt || { echo "Package installation failed - see above."; pause; exit 1; }
  echo ok > .venv/.deps_ok
fi

if [ ! -f ".venv/.emb_asked" ]; then
  echo
  echo "The ML models were trained with all-MiniLM-L6-v2 sentence embeddings. Without them the ML scores are less accurate."
  echo "Installing them downloads about 200 MB (PyTorch) plus a 90 MB model."
  read -r -p "Install sentence-transformers now? [y/N] " ANS
  case "$ANS" in [yY]*) .venv/bin/python -m pip install sentence-transformers ;; esac
  echo asked > .venv/.emb_asked
fi

.venv/bin/python app.py "$@" || { echo; echo "CAGE AI stopped with an error - see above."; pause; }
