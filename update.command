#!/bin/bash
set -euo pipefail

ROOT_DIR="$(dirname "$0")"
APP_DIR="$ROOT_DIR/app"

cd "$APP_DIR"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip

# Keep vendored libraries current.
if [ -d "vendors/pybaseball/.git" ]; then
  git -C vendors/pybaseball pull --ff-only
fi
if [ -d "vendors/python-mlb-statsapi/.git" ]; then
  git -C vendors/python-mlb-statsapi pull --ff-only
fi

python -m pip install -e vendors/pybaseball
python -m pip install -e vendors/python-mlb-statsapi
python -m pip install pandas pyarrow duckdb

python main.py update

echo "Auto-update finished"
