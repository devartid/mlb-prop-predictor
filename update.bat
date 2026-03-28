@echo off
setlocal

set ROOT_DIR=%~dp0
set APP_DIR=%ROOT_DIR%app
cd /d %APP_DIR%

if not exist .venv (
  py -3 -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

if exist vendors\pybaseball\.git (
  git -C vendors\pybaseball pull --ff-only
)
if exist vendors\python-mlb-statsapi\.git (
  git -C vendors\python-mlb-statsapi pull --ff-only
)

python -m pip install -e vendors\pybaseball
python -m pip install -e vendors\python-mlb-statsapi
python -m pip install pandas pyarrow duckdb

python main.py update

echo Auto-update finished
endlocal
