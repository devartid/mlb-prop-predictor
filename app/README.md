# Baseball Data Auto-Updater

Project layout is intentionally split for cleanliness:

- Root folder: `update.command`, `update.bat`
- `app/`: all implementation code, vendor repos, data, and scripts

This project vendors two upstream libraries directly in the repository:

- `vendors/pybaseball`
- `vendors/python-mlb-statsapi`

## What `update.command` does

1. Creates/uses `.venv`
2. Pulls latest changes in both vendor repos (`git pull --ff-only`)
3. Installs both libraries in editable mode
4. Runs `tools/auto_update.py`

The updater is incremental and date-driven, so it keeps working for future MLB seasons without hardcoded year edits.

MLB Stats API ingestion is also backfill-aware: it scans schedules for the last N seasons and fetches only missing `game_id` boxscores, so reruns avoid duplicate game payloads.

## Run

- macOS/Linux: run root `update.command`
- Windows: run root `update.bat`

## Main Runner

Primary entrypoint script:

- `tools/run_pipeline.py`

Examples (from inside `app/`):

- `python tools/run_pipeline.py update`
- `python tools/run_pipeline.py build-db`
- `python tools/run_pipeline.py build-features`
- `python tools/run_pipeline.py cond-prob --event-col hit_1_plus --condition-sql "no_hit_prev_2 = 1" --group-by "player_id,player_name"`
- `python tools/run_pipeline.py ingest-odds`

## Output

Generated files are written under `data/`:

- `data/pybaseball/*.parquet`
- `data/mlb_statsapi/*.jsonl`
- `data/state/*.txt` (incremental sync cursors)
- `data/baseball.duckdb` (canonical merged database)

## Canonical DB Tables

`tools/build_canonical_db.py` creates and refreshes:

- `fact_team_game`
- `fact_player_game_batting`
- `fact_player_game_pitching`
- `season_player_batting`
- `season_player_pitching`
- `dim_players`
- `dim_teams`

Raw source snapshots are also retained:

- `raw_statsapi_boxscores`
- `raw_pybaseball_batting`
- `raw_pybaseball_pitching`

## Feature/Modeling Tables

`tools/build_feature_tables.py` creates:

- `feat_player_game_props` (player batting props features + trend windows)
- `feat_pitcher_game_props` (pitching props features + rest)
- `feat_team_pitching_usage` (bullpen usage summaries)
- `feat_matchup_context` (batter + opponent pitching context joins)
- `cond_prob_common` (precomputed conditional probabilities)
- `v_cond_prob_top` (filtered view of stronger conditional signals)

## Model Calibration

After enough games have been played, run calibration checks to audit model health:

```
python tools/run_pipeline.py calibrate
```

This reads from `fact_prediction_outcomes` (populated by `track-outcomes`) and runs three checks:

### Check 1 — Probability Calibration
Are predictions at 60-65% actually winning ~62% of the time?
A well-calibrated model tracks its own confidence intervals. Systematic gaps here = retrain signal.

- Mean calibration error < 3%  → excellent
- 3–6%                         → acceptable
- > 6%                         → consider retraining

### Check 2 — Confidence Tier Analysis
Are STRONG picks outperforming GOOD outperforming LEAN?
Expected healthy pattern: win rate and EV should both increase from LEAN → GOOD → STRONG.
If LEAN beats STRONG with ≥ 50 samples in each tier, the confidence thresholds need recalibration.

### Check 3 — Seasonal Drift
Is the model degrading as the season progresses?
Watch for post-trade-deadline drop-offs (Aug–Sep) when rosters shift away from training distributions.
If win rate drops ≥ 5pp from peak for 3 consecutive months, schedule a mid-season retrain.

**Options:**
```
python tools/run_pipeline.py calibrate --check tiers           # one check at a time
python tools/run_pipeline.py calibrate --prop-key hit_1plus    # filter by prop
python tools/run_pipeline.py calibrate --min-season 2025       # current season only
python tools/run_pipeline.py calibrate --out report.json       # JSON output for GUI
```

> **Note:** These three checks are designed to become GUI dashboard buttons.
> The `--out report.json` format is the data contract for the future GUI to consume.
> Each check maps to one function in `tools/calibrate.py`:
> - Button 1 → `run_calibration_check()`
> - Button 2 → `run_tier_check()`
> - Button 3 → `run_drift_check()`

## Betting Record

Track the model's all-time W/L record for every ★ BET recommendation.

```
python tools/run_pipeline.py betting-record
python tools/run_pipeline.py betting-record --confidence STRONG
python tools/run_pipeline.py betting-record --prop-key hit_1plus
python tools/run_pipeline.py betting-record --min-season 2025
python tools/run_pipeline.py betting-record --out record.json   # GUI data contract
```

Time windows reported: All Time | This Season | Last 12 Months | Last 6 Months | Last 3 Months | Last 30 Days | Last 7 Days

Each window shows: Bets, W, L, Push, Win%, Avg EV%, ROI%, Profit (units)

Breakdowns by confidence tier (STRONG / GOOD / LEAN) and prop type are also shown.

**Data source:** `fact_prediction_outcomes` WHERE `recommendation = 'bet'`
Watch-only (◇) and skipped bets are excluded from the record.

> **Note:** Old prediction files made before recommendation tagging was added won't have W/L records.
> Run `python tools/run_pipeline.py track-outcomes --force` to retroactively tag all historical predictions.
>
> The `--out record.json` format is the GUI data contract for the "Betting Record" dashboard panel.
> The record panel maps directly to `tools/betting_record.py`.

## Props Catalog

MLB props market taxonomy is tracked in:

- `config/mlb_prop_catalog.json`

This catalog helps map available sportsbook markets (hits, total bases, HR, Ks, outs, etc.) to model features.
