#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "=== OralCancer local demo ==="
if command -v python3.11 >/dev/null 2>&1; then PYTHON=python3.11
elif command -v python3.12 >/dev/null 2>&1; then PYTHON=python3.12
elif command -v python3 >/dev/null 2>&1; then PYTHON=python3
else echo "Python 3 not found. Install Python 3.11 from python.org."; read -r -p "Press Enter to exit..."; exit 1
fi
if [ ! -f .venv/bin/python ]; then
  echo "Creating local Python environment..."
  "$PYTHON" -m venv .venv
fi
source .venv/bin/activate
if ! python -c 'import torch, torchvision, gradio, sklearn, pandas, matplotlib, requests' >/dev/null 2>&1; then
  echo "Installing packages (internet required the first time)..."
  python -m pip install -r requirements-demo.txt
fi
python verify_local.py
python run_local.py
