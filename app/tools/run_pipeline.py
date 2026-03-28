from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Main project runner for data pipeline tasks")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_storage_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--skip-storage-optimize",
            action="store_true",
            help="Skip post-run storage optimization (dedupe + vacuum + cache cleanup)",
        )
        p.add_argument(
            "--keep-raw-cache",
            action="store_true",
            help="Keep raw cache files (including DB temp/wal) after optimization",
        )
        p.add_argument(
            "--drop-statsapi-cache",
            action="store_true",
            help="Explicitly remove data/mlb_statsapi/game_boxscores.jsonl during optimization",
        )

    update = sub.add_parser("update", help="Run full data update pipeline")
    update.add_argument("--seasons-back", type=int, default=10)
    update.add_argument("--statcast-chunk-days", type=int, default=7)
    update.add_argument("--skip-statcast", action="store_true")
    update.add_argument("--skip-statsapi", action="store_true")
    update.add_argument("--skip-pybaseball-season", action="store_true")
    update.add_argument("--skip-build-db", action="store_true")
    update.add_argument("--skip-build-features", action="store_true")
    update.add_argument("--skip-ingest-handedness", action="store_true")
    update.add_argument("--skip-ingest-weather", action="store_true")
    update.add_argument("--skip-scrape-odds", action="store_true")
    update.add_argument("--skip-ingest-park-dimensions", action="store_true")
    update.add_argument("--skip-ingest-fielding", action="store_true")
    update.add_argument("--skip-ingest-espn-odds", action="store_true",
                        help="Skip ESPN BET game odds and athlete enrichment")
    update.add_argument("--espn-max-dates", type=int, default=60,
                        help="Max ESPN game-dates to fetch per run (default: 60)")
    update.add_argument("--skip-ingest-injuries", action="store_true",
                        help="Skip ingesting injury transactions/history")
    update.add_argument("--skip-ingest-injury-status", action="store_true",
                        help="Skip real-time player injury designation fetch")
    update.add_argument("--skip-ingest-lineups", action="store_true",
                        help="Skip today's lineup and roster-status fetch")
    update.add_argument("--skip-predict", action="store_true",
                        help="Skip prop-bet prediction generation")
    update.add_argument("--skip-track-outcomes", action="store_true",
                        help="Skip outcome recording for completed games")
    update.add_argument("--auto-retrain", action="store_true",
                        help="Auto-retrain ML models if enough new outcomes accumulated")
    update.add_argument("--retrain-threshold", type=int, default=200)
    update.add_argument("--max-weather-games", type=int, default=50)
    update.add_argument("--statsapi-max-new-games", type=int)
    add_storage_args(update)

    build = sub.add_parser("build-db", help="Rebuild canonical DuckDB from raw files")
    build.add_argument("--data-dir", default="data")
    build.add_argument("--seasons-back", type=int, default=10)
    add_storage_args(build)

    features = sub.add_parser("build-features", help="Build modeling feature tables")
    features.add_argument("--db-path", default="data/baseball.duckdb")
    add_storage_args(features)

    cond = sub.add_parser("cond-prob", help="Run conditional probability query")
    cond.add_argument("--db-path", default="data/baseball.duckdb")
    cond.add_argument("--table", default="feat_player_game_props")
    cond.add_argument("--event-col", required=True)
    cond.add_argument("--condition-sql", required=True)
    cond.add_argument("--group-by", default="")
    cond.add_argument("--min-sample", type=int, default=10)
    cond.add_argument("--limit", type=int, default=50)
    add_storage_args(cond)

    odds = sub.add_parser("ingest-odds", help="Ingest sportsbook odds and props snapshots")
    odds.add_argument("--sport", default="baseball_mlb")
    odds.add_argument("--regions", default="us")
    odds.add_argument("--bookmakers", default="fanduel,draftkings")
    odds.add_argument("--catalog-path", default="config/mlb_prop_catalog.json")
    add_storage_args(odds)

    handedness = sub.add_parser("ingest-handedness", help="Fetch player bat/pitch handedness from MLB Stats API")
    handedness.add_argument("--db-path", default="data/baseball.duckdb")
    handedness.add_argument("--max-players", type=int, default=None)
    handedness.add_argument("--force-refresh", action="store_true")
    add_storage_args(handedness)

    weather = sub.add_parser("ingest-weather", help="Ingest park factors and weather data")
    weather.add_argument("--db-path", default="data/baseball.duckdb")
    weather.add_argument("--max-weather-games", type=int, default=None)
    weather.add_argument("--skip-weather", action="store_true")
    add_storage_args(weather)

    scrape = sub.add_parser("scrape-odds", help="Scrape odds from free sportsbook sources (no API key needed)")
    scrape.add_argument("--date", default=None, help="YYYY-MM-DD — defaults to today + tomorrow")
    scrape.add_argument("--skip-actionnetwork", action="store_true")
    scrape.add_argument("--skip-draftkings", action="store_true")
    scrape.add_argument("--skip-fanduel", action="store_true")
    scrape.add_argument("--skip-props", action="store_true",
                        help="Skip player prop scraping (game lines only)")
    scrape.add_argument("--props-only", action="store_true",
                        help="Scrape player props only, skip game lines")
    scrape.add_argument("--out-dir", default="data/odds")
    scrape.add_argument("--db-path", default=None,
                        help="DuckDB path to also write props into fact_historical_prop_odds")
    add_storage_args(scrape)

    park_dim = sub.add_parser("ingest-park-dimensions", help="Upsert ballpark dimension data")
    park_dim.add_argument("--db-path", default="data/baseball.duckdb")
    add_storage_args(park_dim)

    fielding = sub.add_parser("ingest-fielding", help="Ingest FanGraphs fielding/defensive stats per season")
    fielding.add_argument("--db-path", default="data/baseball.duckdb")
    fielding.add_argument("--seasons-back", type=int, default=10)
    add_storage_args(fielding)

    injuries = sub.add_parser("ingest-injuries", help="Ingest MLB injury transaction history")
    injuries.add_argument("--db-path", default="data/baseball.duckdb")
    injuries.add_argument("--seasons-back", type=int, default=5)
    add_storage_args(injuries)

    lineups = sub.add_parser("ingest-lineups", help="Fetch today's MLB lineups and active-roster / IL status")
    lineups.add_argument("--db-path", default="data/baseball.duckdb")
    lineups.add_argument("--date", default=None, help="YYYY-MM-DD (defaults to today)")
    add_storage_args(lineups)

    predict = sub.add_parser("predict", help="Generate prop-bet predictions for today's games")
    predict.add_argument("--db-path", default="data/baseball.duckdb")
    predict.add_argument("--date", default=None, help="YYYY-MM-DD (defaults to today)")
    predict.add_argument("--min-confidence", choices=["LEAN", "GOOD", "STRONG"], default="LEAN")
    predict.add_argument("--min-career-games", type=int, default=30)
    predict.add_argument("--out-dir", default="data/predictions")
    predict.add_argument("--models-dir", default="data/models",
                         help="Directory with trained .joblib ML models")
    predict.add_argument("--ml-blend", type=float, default=0.40,
                         help="ML blend weight 0=rule-only, 1=ML-only (default 0.40)")
    add_storage_args(predict)

    inj_status = sub.add_parser("ingest-injury-status", help="Fetch real-time player injury designations (DTD, IL, active)")
    inj_status.add_argument("--db-path", default="data/baseball.duckdb")
    inj_status.add_argument("--date", default=None, help="YYYY-MM-DD (defaults to today)")
    inj_status.add_argument("--team-ids", nargs="+", type=int, default=None)
    add_storage_args(inj_status)

    outcomes = sub.add_parser("track-outcomes", help="Record prediction outcomes and bet quality metrics")
    outcomes.add_argument("--db-path", default="data/baseball.duckdb")
    outcomes.add_argument("--predictions-dir", default="data/predictions")
    outcomes.add_argument("--date", default=None, help="YYYY-MM-DD — only process this date (default: all untracked)")
    outcomes.add_argument("--force", action="store_true", help="Re-evaluate and overwrite already-tracked rows")
    add_storage_args(outcomes)

    recal = sub.add_parser("recalibrate", help="Apply outcome-based probability calibration to models")
    recal.add_argument("--db-path", default="data/baseball.duckdb")

    retag = sub.add_parser("retag", help="Retag all prediction JSONs: multi-book odds + new edge+EV rule")
    retag.add_argument("--dates", default=None, help="Comma-separated dates (default: all)")

    calibrate = sub.add_parser("calibrate", help="Model calibration checks: probability accuracy, tier analysis, seasonal drift")
    calibrate.add_argument("--db-path", default="data/baseball.duckdb")
    calibrate.add_argument("--check", choices=["calibration", "tiers", "drift", "all"], default="all")
    calibrate.add_argument("--prop-key", default=None)
    calibrate.add_argument("--min-season", type=int, default=None)
    calibrate.add_argument("--out", default=None, help="Write JSON report to this path")
    add_storage_args(calibrate)

    record = sub.add_parser("betting-record", help="W/L record for model-recommended bets across time windows")
    record.add_argument("--db-path", default="data/baseball.duckdb")
    record.add_argument("--prop-key", default=None, help="Filter to one prop type")
    record.add_argument("--confidence", choices=["LEAN", "GOOD", "STRONG"], default=None)
    record.add_argument("--min-season", type=int, default=None)
    record.add_argument("--out", default=None, help="Write JSON report to this path (for GUI)")
    add_storage_args(record)

    backtest = sub.add_parser("backtest", help="Calibration and EV analysis of historical predictions")
    backtest.add_argument("--db-path", default="data/baseball.duckdb")
    backtest.add_argument("--mode", choices=["outcomes", "simulate", "both"], default="both")
    backtest.add_argument("--prop-keys", nargs="+", default=None)
    backtest.add_argument("--min-season", type=int, default=None)
    backtest.add_argument("--out", default=None, help="Write JSON report to this file")
    add_storage_args(backtest)

    train = sub.add_parser("train-model", help="Train ML models on historical prediction outcomes")
    train.add_argument("--db-path", default="data/baseball.duckdb")
    train.add_argument("--models-dir", default="data/models")
    train.add_argument("--min-samples", type=int, default=500,
                       help="Minimum outcome rows required before training a prop model")
    train.add_argument("--test-season", type=int, default=None,
                       help="Hold out this season for evaluation (default: most recent full season)")
    train.add_argument("--train-through-season", type=int, default=None,
                       help="Walk-forward mode: train only on data up to this season")
    train.add_argument("--prop-keys", nargs="+", default=None)
    train.add_argument("--auto-retrain-threshold", type=int, default=None)
    add_storage_args(train)

    hist_odds = sub.add_parser("ingest-historical-odds",
                                help="Fetch historical team ML/spread/total odds")
    hist_odds.add_argument("--db-path", default="data/baseball.duckdb")
    hist_odds.add_argument("--source", choices=["api", "scrape", "auto"], default="auto")
    hist_odds.add_argument("--seasons", nargs="+", type=int, default=None)
    hist_odds.add_argument("--start-date", default=None)
    hist_odds.add_argument("--end-date", default=None)
    hist_odds.add_argument("--markets", default="h2h,spreads,totals")
    hist_odds.add_argument("--force", action="store_true")
    add_storage_args(hist_odds)

    hist_props = sub.add_parser("ingest-historical-props",
                                 help="Fetch historical player prop odds (The Odds API, requires paid plan)")
    hist_props.add_argument("--db-path", default="data/baseball.duckdb")
    hist_props.add_argument("--start", default=None)
    hist_props.add_argument("--end", default=None)
    hist_props.add_argument("--markets", nargs="+", default=None)
    hist_props.add_argument("--bookmakers", default=None)
    hist_props.add_argument("--force", action="store_true")
    hist_props.add_argument("--no-alternates", action="store_true",
                            help="Skip alternate-line markets (saves API credits)")
    add_storage_args(hist_props)

    espn = sub.add_parser("ingest-espn-odds", help="Ingest ESPN BET game odds and athlete profiles (free API, no key)")
    espn.add_argument("--db-path", default="data/baseball.duckdb")
    espn.add_argument("--start-date", default="2022-01-01",
                      help="Start date for historical odds backfill (YYYY-MM-DD)")
    espn.add_argument("--end-date", default=None,
                      help="End date (YYYY-MM-DD); defaults to yesterday")
    espn.add_argument("--skip-odds", action="store_true", help="Skip game odds ingestion")
    espn.add_argument("--skip-athletes", action="store_true", help="Skip athlete profile enrichment")
    espn.add_argument("--max-dates", type=int, default=None,
                      help="Max dates to process (useful for incremental/test runs)")
    espn.add_argument("--max-athletes", type=int, default=None)
    espn.add_argument("--rate-limit", type=float, default=0.08,
                      help="Seconds between ESPN API requests (default 0.08)")
    add_storage_args(espn)

    return parser.parse_args()


def run_cmd(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=str(cwd), check=True)


def maybe_optimize_storage(args: argparse.Namespace, root: Path, db_path: str = "data/baseball.duckdb") -> None:
    if getattr(args, "skip_storage_optimize", False):
        return

    cmd = [
        sys.executable,
        str(root / "tools" / "optimize_storage.py"),
        "--db-path",
        db_path,
    ]
    if not getattr(args, "keep_raw_cache", False):
        cmd.append("--drop-raw-cache")
    if getattr(args, "drop_statsapi_cache", False):
        cmd.append("--drop-statsapi-cache")
    run_cmd(cmd, cwd=root)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]

    if args.command == "update":
        cmd = [sys.executable, str(root / "tools" / "auto_update.py")]
        cmd += ["--seasons-back", str(args.seasons_back)]
        cmd += ["--statcast-chunk-days", str(args.statcast_chunk_days)]
        if args.skip_statcast:
            cmd.append("--skip-statcast")
        if args.skip_statsapi:
            cmd.append("--skip-statsapi")
        if args.skip_pybaseball_season:
            cmd.append("--skip-pybaseball-season")
        if args.skip_build_db:
            cmd.append("--skip-build-db")
        if args.skip_build_features:
            cmd.append("--skip-build-features")
        if args.skip_ingest_handedness:
            cmd.append("--skip-ingest-handedness")
        if args.skip_ingest_weather:
            cmd.append("--skip-ingest-weather")
        if args.skip_scrape_odds:
            cmd.append("--skip-scrape-odds")
        if args.skip_ingest_park_dimensions:
            cmd.append("--skip-ingest-park-dimensions")
        if args.skip_ingest_fielding:
            cmd.append("--skip-ingest-fielding")
        if getattr(args, "skip_ingest_espn_odds", False):
            cmd.append("--skip-ingest-espn-odds")
        if getattr(args, "espn_max_dates", None) is not None:
            cmd += ["--espn-max-dates", str(args.espn_max_dates)]
        if getattr(args, "skip_ingest_injuries", False):
            cmd.append("--skip-ingest-injuries")
        if getattr(args, "skip_ingest_injury_status", False):
            cmd.append("--skip-ingest-injury-status")
        if getattr(args, "skip_ingest_lineups", False):
            cmd.append("--skip-ingest-lineups")
        if getattr(args, "skip_predict", False):
            cmd.append("--skip-predict")
        if getattr(args, "skip_track_outcomes", False):
            cmd.append("--skip-track-outcomes")
        if getattr(args, "auto_retrain", False):
            cmd.append("--auto-retrain")
            cmd += ["--retrain-threshold", str(getattr(args, "retrain_threshold", 200))]
        if args.max_weather_games:
            cmd += ["--max-weather-games", str(args.max_weather_games)]
        if args.statsapi_max_new_games is not None:
            cmd += ["--statsapi-max-new-games", str(args.statsapi_max_new_games)]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path="data/baseball.duckdb")
        return

    if args.command == "build-db":
        cmd = [
            sys.executable,
            str(root / "tools" / "build_canonical_db.py"),
            "--data-dir",
            args.data_dir,
            "--seasons-back",
            str(args.seasons_back),
        ]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=f"{args.data_dir}/baseball.duckdb")
        return

    if args.command == "build-features":
        cmd = [
            sys.executable,
            str(root / "tools" / "build_feature_tables.py"),
            "--db-path",
            args.db_path,
        ]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "cond-prob":
        cmd = [
            sys.executable,
            str(root / "tools" / "conditional_probability.py"),
            "--db-path",
            args.db_path,
            "--table",
            args.table,
            "--event-col",
            args.event_col,
            "--condition-sql",
            args.condition_sql,
            "--group-by",
            args.group_by,
            "--min-sample",
            str(args.min_sample),
            "--limit",
            str(args.limit),
        ]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-odds":
        cmd = [
            sys.executable,
            str(root / "tools" / "ingest_odds_props.py"),
            "--sport",
            args.sport,
            "--regions",
            args.regions,
            "--bookmakers",
            args.bookmakers,
            "--catalog-path",
            args.catalog_path,
        ]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path="data/baseball.duckdb")
        return

    if args.command == "ingest-handedness":
        cmd = [sys.executable, str(root / "tools" / "ingest_handedness.py"),
               "--db-path", args.db_path]
        if args.max_players:
            cmd += ["--max-players", str(args.max_players)]
        if args.force_refresh:
            cmd.append("--force-refresh")
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-weather":
        cmd = [sys.executable, str(root / "tools" / "ingest_weather_park.py"),
               "--db-path", args.db_path]
        if args.max_weather_games:
            cmd += ["--max-weather-games", str(args.max_weather_games)]
        if args.skip_weather:
            cmd.append("--skip-weather")
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "scrape-odds":
        cmd = [sys.executable, str(root / "tools" / "ingest_sportsbook_scraper.py"),
               "--out-dir", args.out_dir]
        if args.date:
            cmd += ["--date", args.date]
        if args.skip_actionnetwork:
            cmd.append("--skip-actionnetwork")
        if args.skip_draftkings:
            cmd.append("--skip-draftkings")
        if args.skip_fanduel:
            cmd.append("--skip-fanduel")
        if getattr(args, "skip_props", False):
            cmd.append("--skip-props")
        if getattr(args, "props_only", False):
            cmd.append("--props-only")
        if getattr(args, "db_path", None):
            cmd += ["--db-path", args.db_path]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path="data/baseball.duckdb")
        return

    if args.command == "ingest-park-dimensions":
        cmd = [sys.executable, str(root / "tools" / "ingest_park_dimensions.py"),
               "--db-path", args.db_path]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-fielding":
        cmd = [sys.executable, str(root / "tools" / "ingest_fielding_defense.py"),
               "--db-path", args.db_path, "--seasons-back", str(args.seasons_back)]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-injuries":
        cmd = [sys.executable, str(root / "tools" / "ingest_injury_history.py"),
               "--db-path", args.db_path, "--seasons-back", str(args.seasons_back)]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-lineups":
        cmd = [sys.executable, str(root / "tools" / "ingest_daily_lineups.py"),
               "--db-path", args.db_path]
        if args.date:
            cmd += ["--date", args.date]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "predict":
        cmd = [sys.executable, str(root / "tools" / "generate_predictions.py"),
               "--db-path", args.db_path,
               "--min-confidence", args.min_confidence,
               "--min-career-games", str(args.min_career_games),
               "--out-dir", args.out_dir,
               "--models-dir", args.models_dir,
               "--ml-blend", str(args.ml_blend)]
        if args.date:
            cmd += ["--date", args.date]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-injury-status":
        cmd = [sys.executable, str(root / "tools" / "ingest_injury_status.py"),
               "--db-path", args.db_path]
        if args.date:
            cmd += ["--date", args.date]
        if getattr(args, "team_ids", None):
            cmd += ["--team-ids"] + [str(t) for t in args.team_ids]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "calibrate":
        cmd = [sys.executable, str(root / "tools" / "calibrate.py"),
               "--db-path", args.db_path,
               "--check", args.check]
        if args.prop_key:
            cmd += ["--prop-key", args.prop_key]
        if args.min_season:
            cmd += ["--min-season", str(args.min_season)]
        if args.out:
            cmd += ["--out", args.out]
        run_cmd(cmd, cwd=root)
        return

    if args.command == "betting-record":
        cmd = [sys.executable, str(root / "tools" / "betting_record.py"),
               "--db-path", args.db_path]
        if args.prop_key:
            cmd += ["--prop-key", args.prop_key]
        if args.confidence:
            cmd += ["--confidence", args.confidence]
        if args.min_season:
            cmd += ["--min-season", str(args.min_season)]
        if args.out:
            cmd += ["--out", args.out]
        run_cmd(cmd, cwd=root)
        return

    if args.command == "backtest":
        cmd = [sys.executable, str(root / "tools" / "backtest.py"),
               "--db-path", args.db_path,
               "--mode", args.mode]
        if args.prop_keys:
            cmd += ["--prop-keys"] + args.prop_keys
        if args.min_season:
            cmd += ["--min-season", str(args.min_season)]
        if args.out:
            cmd += ["--out", args.out]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "track-outcomes":
        cmd = [sys.executable, str(root / "tools" / "track_outcomes.py"),
               "--db-path", args.db_path,
               "--predictions-dir", args.predictions_dir]
        if args.date:
            cmd += ["--date", args.date]
        if args.force:
            cmd.append("--force")
        run_cmd(cmd, cwd=root)
        # Auto-run calibration check after every outcome update
        print("\n[pipeline] Checking calibration readiness…")
        run_cmd([sys.executable, str(root / "tools" / "recalibrate.py"),
                 "--db-path", args.db_path, "--check"], cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "recalibrate":
        run_cmd([sys.executable, str(root / "tools" / "recalibrate.py"),
                 "--db-path", getattr(args, "db_path", "data/baseball.duckdb"),
                 "--save"], cwd=root)
        return

    if args.command == "retag":
        cmd = [sys.executable, str(root / "tools" / "retag_predictions.py"), "--save"]
        if getattr(args, "dates", None):
            cmd += ["--dates", args.dates]
        run_cmd(cmd, cwd=root)
        # Re-run track-outcomes after retagging so DB is consistent
        print("\n[pipeline] Re-syncing outcomes after retag…")
        run_cmd([sys.executable, str(root / "tools" / "track_outcomes.py"),
                 "--db-path", "data/baseball.duckdb",
                 "--predictions-dir", "data/predictions",
                 "--force"], cwd=root)
        return

    if args.command == "train-model":
        cmd = [sys.executable, str(root / "tools" / "train_model.py"),
               "--db-path", args.db_path,
               "--models-dir", args.models_dir,
               "--min-samples", str(args.min_samples)]
        if args.test_season is not None:
            cmd += ["--test-season", str(args.test_season)]
        if getattr(args, "train_through_season", None):
            cmd += ["--train-through-season", str(args.train_through_season)]
        if getattr(args, "prop_keys", None):
            cmd += ["--prop-keys"] + args.prop_keys
        if getattr(args, "auto_retrain_threshold", None):
            cmd += ["--auto-retrain-threshold", str(args.auto_retrain_threshold)]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-historical-odds":
        cmd = [sys.executable, str(root / "tools" / "ingest_historical_odds.py"),
               "--db-path", args.db_path,
               "--source", args.source,
               "--markets", args.markets]
        if getattr(args, "seasons", None):
            cmd += ["--seasons"] + [str(s) for s in args.seasons]
        if getattr(args, "start_date", None):
            cmd += ["--start-date", args.start_date]
        if getattr(args, "end_date", None):
            cmd += ["--end-date", args.end_date]
        if getattr(args, "force", False):
            cmd.append("--force")
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-historical-props":
        cmd = [sys.executable, str(root / "tools" / "ingest_historical_props.py"),
               "--db-path", args.db_path]
        if getattr(args, "start", None):
            cmd += ["--start", args.start]
        if getattr(args, "end", None):
            cmd += ["--end", args.end]
        if getattr(args, "markets", None):
            cmd += ["--markets"] + args.markets
        if getattr(args, "bookmakers", None):
            cmd += ["--bookmakers", args.bookmakers]
        if getattr(args, "force", False):
            cmd.append("--force")
        if getattr(args, "no_alternates", False):
            cmd.append("--no-alternates")
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return

    if args.command == "ingest-espn-odds":
        cmd = [sys.executable, str(root / "tools" / "ingest_espn.py"),
               "--db-path", args.db_path,
               "--start-date", args.start_date]
        if getattr(args, "end_date", None):
            cmd += ["--end-date", args.end_date]
        if getattr(args, "skip_odds", False):
            cmd.append("--skip-odds")
        if getattr(args, "skip_athletes", False):
            cmd.append("--skip-athletes")
        if getattr(args, "max_dates", None) is not None:
            cmd += ["--max-dates", str(args.max_dates)]
        if getattr(args, "max_athletes", None) is not None:
            cmd += ["--max-athletes", str(args.max_athletes)]
        cmd += ["--rate-limit", str(args.rate_limit)]
        run_cmd(cmd, cwd=root)
        maybe_optimize_storage(args, root, db_path=args.db_path)
        return


if __name__ == "__main__":
    main()
