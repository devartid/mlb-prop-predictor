"""
Baseball Predictive Model — main entry point.

Usage:
    python main.py <command> [options]

Commands:
    update                  Run full daily data update + predictions
    build-db                Rebuild canonical DuckDB from raw data
    build-features          Rebuild feature tables from canonical DB
    predict                 Generate today's prop-bet predictions
    train-model             Train / retrain ML models
    track-outcomes          Auto-detect whether yesterday's predictions cashed
    backtest                Calibration analysis + historical simulation
    ingest-injury-status    Fetch real-time player injury designations
    ingest-historical-odds  Pull historical team-level odds (ML/spread/total)
    ingest-historical-props Pull historical player prop odds (2023-05-03+)
    cond-prob               Conditional probability query

Run `python main.py <command> --help` for per-command options.

All tools live in the tools/ sub-folder.  Data is stored in data/.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make sure tools/ is importable regardless of working directory.
_TOOLS_DIR = Path(__file__).parent / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

# Delegate entirely to run_pipeline, which owns all sub-commands.
import run_pipeline  # noqa: E402  (placed after sys.path setup)

if __name__ == "__main__":
    run_pipeline.main()
