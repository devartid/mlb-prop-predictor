from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incremental baseball data updater")
    parser.add_argument("--seasons-back", type=int, default=10)
    parser.add_argument("--statcast-chunk-days", type=int, default=7)
    parser.add_argument("--skip-statcast", action="store_true")
    parser.add_argument("--skip-statsapi", action="store_true")
    parser.add_argument("--skip-pybaseball-season", action="store_true")
    parser.add_argument("--skip-build-db", action="store_true")
    parser.add_argument("--skip-build-features", action="store_true")
    parser.add_argument("--skip-ingest-handedness", action="store_true")
    parser.add_argument("--skip-ingest-weather", action="store_true")
    parser.add_argument("--skip-scrape-odds", action="store_true")
    parser.add_argument("--skip-odds-api", action="store_true",
                        help="Skip The Odds API player prop fetch (auto-skipped when quota exhausted)")
    parser.add_argument("--skip-actionnetwork", action="store_true",
                        help="Skip ActionNetwork game odds + sharp money scrape")
    parser.add_argument("--skip-an-props", action="store_true",
                        help="Skip ActionNetwork player prop odds scrape (line shopping)")
    parser.add_argument("--skip-ingest-park-dimensions", action="store_true")
    parser.add_argument("--skip-ingest-fielding", action="store_true")
    parser.add_argument("--skip-ingest-espn-odds", action="store_true",
                        help="Skip ESPN BET game odds and athlete enrichment")
    parser.add_argument("--espn-max-dates", type=int, default=60,
                        help="Max new ESPN game-dates to fetch per run (default: 60)")
    parser.add_argument("--skip-ingest-injuries", action="store_true",
                        help="Skip ingesting MLB injury transaction history")
    parser.add_argument("--skip-ingest-injury-status", action="store_true",
                        help="Skip fetching real-time player injury designations (DTD, IL, active)")
    parser.add_argument("--skip-ingest-lineups", action="store_true",
                        help="Skip fetching today's lineup and roster status")
    parser.add_argument("--skip-predict", action="store_true",
                        help="Skip generating prop-bet predictions")
    parser.add_argument("--skip-track-outcomes", action="store_true",
                        help="Skip recording prediction outcomes for completed games")
    parser.add_argument("--auto-retrain", action="store_true",
                        help="Retrain ML models after tracking outcomes if enough new data accumulated")
    parser.add_argument("--retrain-threshold", type=int, default=200,
                        help="Min new outcome rows to trigger auto-retrain (default: 200)")
    parser.add_argument("--statsapi-max-new-games", type=int)
    parser.add_argument("--max-weather-games", type=int, default=50,
                        help="Max new games to fetch weather for per run (default: 50)")
    return parser.parse_args()


def ensure_dirs(root: Path) -> dict[str, Path]:
    data = root / "data"
    pybaseball_dir = data / "pybaseball"
    statsapi_dir = data / "mlb_statsapi"
    state_dir = data / "state"

    for p in (pybaseball_dir, statsapi_dir, state_dir):
        p.mkdir(parents=True, exist_ok=True)

    return {
        "data": data,
        "pybaseball": pybaseball_dir,
        "statsapi": statsapi_dir,
        "state": state_dir,
    }


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def season_range(last_available_year: int, seasons_back: int) -> range:
    start = last_available_year - seasons_back + 1
    return range(start, last_available_year + 1)


def last_available_season_year(today: date) -> int:
    # Fangraphs season endpoints may be unavailable/partial before Opening Day.
    # Use previous year until April for stable automation.
    if today.month < 4:
        return today.year - 1
    return today.year


def _coerce_dict(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True)
    if hasattr(obj, "dict"):
        return obj.dict()
    if isinstance(obj, dict):
        return obj
    return {"value": str(obj)}


def _iter_schedule_game_index(schedule: Any) -> dict[int, str | None]:
    game_index: dict[int, str | None] = {}

    dates = getattr(schedule, "dates", None)
    if dates is None and isinstance(schedule, dict):
        dates = schedule.get("dates", [])

    if not dates:
        return game_index

    for d in dates:
        games = getattr(d, "games", None)
        if games is None and isinstance(d, dict):
            games = d.get("games", [])
        if not games:
            continue

        schedule_date = (
            getattr(d, "date", None)
            or getattr(d, "official_date", None)
            or (d.get("date") if isinstance(d, dict) else None)
            or (d.get("officialDate") if isinstance(d, dict) else None)
            or (d.get("official_date") if isinstance(d, dict) else None)
        )

        for g in games:
            game_date = (
                getattr(g, "official_date", None)
                or getattr(g, "game_date", None)
                or (g.get("officialDate") if isinstance(g, dict) else None)
                or (g.get("official_date") if isinstance(g, dict) else None)
                or (g.get("gameDate") if isinstance(g, dict) else None)
                or (g.get("game_date") if isinstance(g, dict) else None)
                or schedule_date
            )

            game_id = None
            for candidate in (
                getattr(g, "game_pk", None),
                getattr(g, "game_id", None),
                g.get("gamePk") if isinstance(g, dict) else None,
                g.get("game_pk") if isinstance(g, dict) else None,
            ):
                if candidate is not None:
                    try:
                        game_id = int(candidate)
                    except (TypeError, ValueError):
                        game_id = None
                    break

            if game_id is not None:
                game_index[game_id] = game_date

    return game_index


def _load_date_state(path: Path, default_date: date) -> date:
    if not path.exists():
        return default_date
    try:
        return datetime.strptime(path.read_text().strip(), "%Y-%m-%d").date()
    except ValueError:
        return default_date


def _save_date_state(path: Path, value: date) -> None:
    path.write_text(value.isoformat() + "\n")


def update_pybaseball_season_tables(out_dir: Path, years: Iterable[int]) -> None:
    from pybaseball import batting_stats, pitching_stats, standings
    try:
        from pybaseball import cache as pyb_cache
        pyb_cache.disable()
    except Exception:
        pass

    for year in years:
        print(f"[pybaseball] season tables: {year}")
        try:
            batting = batting_stats(year, qual=0)
            batting["season"] = year
            write_parquet(batting, out_dir / f"batting_stats_{year}.parquet")
        except Exception as exc:
            print(f"  batting_stats failed for {year}: {exc}")

        try:
            pitching = pitching_stats(year, qual=0)
            pitching["season"] = year
            write_parquet(pitching, out_dir / f"pitching_stats_{year}.parquet")
        except Exception as exc:
            print(f"  pitching_stats failed for {year}: {exc}")

        try:
            standings_obj = standings(year)
            standings_frames: list[pd.DataFrame] = []
            for div in standings_obj:
                if isinstance(div, pd.DataFrame):
                    div = div.copy()
                    div["season"] = year
                    standings_frames.append(div)

            if standings_frames:
                standings_df = pd.concat(standings_frames, ignore_index=True)
                write_parquet(standings_df, out_dir / f"standings_{year}.parquet")
        except Exception as exc:
            print(f"  standings failed for {year}: {exc}")


def update_statcast_incremental(pybaseball_dir: Path, state_dir: Path, chunk_days: int) -> None:
    from pybaseball import statcast
    try:
        from pybaseball import cache as pyb_cache
        pyb_cache.disable()
    except Exception:
        pass

    state_path = state_dir / "statcast_last_date.txt"
    today = date.today()
    # Pull through yesterday to avoid partial-day edge cases.
    end_target = today - timedelta(days=1)
    if end_target < date(2015, 4, 1):
        print("[pybaseball] statcast: skipped, date target before Statcast era")
        return

    start_date = _load_date_state(state_path, default_date=date(today.year, 1, 1))
    if start_date > end_target:
        print("[pybaseball] statcast: already up to date")
        return

    current = start_date
    while current <= end_target:
        chunk_end = min(current + timedelta(days=chunk_days - 1), end_target)
        s = current.isoformat()
        e = chunk_end.isoformat()
        print(f"[pybaseball] statcast chunk: {s} -> {e}")

        df = statcast(start_dt=s, end_dt=e)
        if not df.empty:
            out_file = pybaseball_dir / "statcast" / f"statcast_{s}_{e}.parquet"
            write_parquet(df, out_file)

        _save_date_state(state_path, chunk_end + timedelta(days=1))
        current = chunk_end + timedelta(days=1)


def _existing_statsapi_game_ids(path: Path) -> set[int]:
    ids: set[int] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            game_id = row.get("game_id")
            if isinstance(game_id, int):
                ids.add(game_id)
            elif isinstance(game_id, str) and game_id.isdigit():
                ids.add(int(game_id))
    return ids


def _backfill_statsapi_dates(path: Path, game_date_index: dict[int, str | None]) -> int:
    if not path.exists() or not game_date_index:
        return 0

    replaced = 0
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            game_id = row.get("game_id")
            if isinstance(game_id, str) and game_id.isdigit():
                game_id = int(game_id)

            if isinstance(game_id, int) and not row.get("date") and game_date_index.get(game_id):
                row["date"] = game_date_index[game_id]
                replaced += 1

            rows.append(row)

    if replaced > 0:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=True) + "\n")

    return replaced


def _fetch_boxscore_with_retry(mlb: Any, game_id: int, retries: int = 3) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            boxscore = mlb.get_game_box_score(game_id)
            return _coerce_dict(boxscore)
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  boxscore failed for game {game_id}: {exc}")
                return None
            wait = 1.5 * (attempt + 1)
            print(f"  retry boxscore game {game_id} after error: {exc} (sleep {wait:.1f}s)")
            time.sleep(wait)
    return None


def update_statsapi_incremental(statsapi_dir: Path, seasons_back: int, max_new_games: int | None = None) -> None:
    import mlbstatsapi

    out_path = statsapi_dir / "game_boxscores.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_ids = _existing_statsapi_game_ids(out_path)
    print(f"[mlbstatsapi] existing game IDs in store: {len(existing_ids)}")

    today = date.today()
    end_target = today - timedelta(days=1)
    if end_target.year < 2015:
        print("[mlbstatsapi] skipped: date target before supported seasons")
        return

    start_year = today.year - seasons_back + 1
    mlb = mlbstatsapi.Mlb()

    fetched = 0
    appended = 0
    known_game_dates: dict[int, str | None] = {}
    stop_requested = False
    for year in range(start_year, today.year + 1):
        if stop_requested:
            break
        year_start = date(year, 1, 1)
        year_end = min(date(year, 12, 31), end_target)
        if year_end < year_start:
            continue

        ys = year_start.isoformat()
        ye = year_end.isoformat()
        print(f"[mlbstatsapi] schedule range: {ys} -> {ye}")

        try:
            # gameType filter: R=regular, F/D/L/W=postseason — excludes spring (S) and exhibition (E/A)
            schedule = mlb.get_schedule(
                start_date=ys, end_date=ye, sport_id=1,
                gameType="R,F,D,L,W",
            )
            game_index = _iter_schedule_game_index(schedule)
            game_ids = sorted(game_index.keys())
            known_game_dates.update(game_index)
        except Exception as exc:
            print(f"  schedule fetch failed for {year}: {exc}")
            continue

        missing_ids = [gid for gid in game_ids if gid not in existing_ids]
        print(
            f"  season {year}: total_games={len(game_ids)}, missing_games={len(missing_ids)}"
        )

        if not missing_ids:
            continue

        with out_path.open("a", encoding="utf-8") as f:
            for game_id in missing_ids:
                if max_new_games is not None and fetched >= max_new_games:
                    print(f"  reached --statsapi-max-new-games={max_new_games}")
                    stop_requested = True
                    break

                payload_box = _fetch_boxscore_with_retry(mlb, game_id)
                fetched += 1
                if payload_box is None:
                    continue

                payload = {
                    "date": game_index.get(game_id),
                    "game_id": game_id,
                    "boxscore": payload_box,
                }
                f.write(json.dumps(payload, ensure_ascii=True) + "\n")
                existing_ids.add(game_id)
                appended += 1

        if stop_requested:
            break

    replaced = _backfill_statsapi_dates(out_path, known_game_dates)
    if replaced:
        print(f"[mlbstatsapi] backfilled missing dates for {replaced} rows")

    print(f"[mlbstatsapi] appended {appended} new boxscores")


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    dirs = ensure_dirs(root)

    today = date.today()
    season_year = last_available_season_year(today)
    years = list(season_range(last_available_year=season_year, seasons_back=args.seasons_back))

    print(f"Updating baseball data for seasons: {years[0]}-{years[-1]}")

    if not args.skip_pybaseball_season:
        update_pybaseball_season_tables(dirs["pybaseball"], years)

    if not args.skip_statcast:
        update_statcast_incremental(
            pybaseball_dir=dirs["pybaseball"],
            state_dir=dirs["state"],
            chunk_days=args.statcast_chunk_days,
        )

    if not args.skip_statsapi:
        update_statsapi_incremental(
            statsapi_dir=dirs["statsapi"],
            seasons_back=args.seasons_back,
            max_new_games=args.statsapi_max_new_games,
        )

    if not args.skip_build_db:
        print("[canonical-db] building merged database")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "build_canonical_db.py"),
                "--data-dir",
                str(dirs["data"].relative_to(root)),
                "--seasons-back",
                str(args.seasons_back),
            ],
            check=True,
        )

    if not args.skip_build_features:
        print("[features] building feature + conditional + matchup tables")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "build_feature_tables.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
            ],
            check=True,
        )

    if not args.skip_ingest_handedness:
        print("[handedness] fetching player bat/pitch handedness")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_handedness.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
            ],
            check=True,
        )

    if not args.skip_ingest_weather:
        print("[weather] ingesting park factors + game weather")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_weather_park.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                "--max-weather-games",
                str(args.max_weather_games),
            ],
            check=True,
        )

    if not args.skip_scrape_odds:
        print("[odds] scraping free sportsbook odds + player props")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_sportsbook_scraper.py"),
                "--out-dir",
                str((dirs["data"] / "odds").relative_to(root)),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
            ],
            check=True,
        )

    if not getattr(args, "skip_actionnetwork", False):
        print("[actionnetwork] fetching game odds + sharp money data")
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(root / "tools" / "ingest_actionnetwork.py"),
                    "--db-path",
                    str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                    # Today + tomorrow — keeps sharp money current
                    "--date", date.today().isoformat(),
                ],
                check=True,
                timeout=60,
            )
        except subprocess.CalledProcessError as e:
            print(f"[actionnetwork] Warning: failed (exit {e.returncode}) — skipping")
        except subprocess.TimeoutExpired:
            print("[actionnetwork] Warning: timed out after 60s — skipping")
        except Exception as e:
            print(f"[actionnetwork] Warning: {e} — skipping")

    if not getattr(args, "skip_odds_api", False):
        print("[odds-api] fetching player prop lines from The Odds API")
        result = subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_odds_api.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
            ],
        )
        if result.returncode == 2:
            # Exit code 2 = quota exhausted — not a crash, just skip
            print("[odds-api] Monthly quota exhausted — using sportsbook scraper data only.")
            print("[odds-api] Quota resets on the 1st of next month.")
        elif result.returncode != 0:
            print(f"[odds-api] Warning: ingest_odds_api.py exited with code {result.returncode} — skipping")

    if not getattr(args, "skip_an_props", False):
        print("[an-props] fetching player prop odds from ActionNetwork (line shopping)")
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(root / "tools" / "ingest_actionnetwork_props.py"),
                    "--db-path",
                    str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                ],
                check=True,
                timeout=120,
            )
        except subprocess.CalledProcessError as e:
            print(f"[an-props] Warning: failed (exit {e.returncode}) — skipping")
        except subprocess.TimeoutExpired:
            print("[an-props] Warning: timed out after 120s — skipping")
        except Exception as e:
            print(f"[an-props] Warning: {e} — skipping")

    if not args.skip_ingest_park_dimensions:
        print("[park-dimensions] upserting ballpark dimensions")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_park_dimensions.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
            ],
            check=True,
        )

    if not args.skip_ingest_fielding:
        print("[fielding] ingesting FanGraphs fielding/defensive stats")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_fielding_defense.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                "--seasons-back",
                str(args.seasons_back),
            ],
            check=True,
        )

    if not getattr(args, "skip_ingest_espn_odds", False):
        print("[espn] ingesting ESPN BET game odds and athlete profiles")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_espn.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                "--max-dates",
                str(getattr(args, "espn_max_dates", 60)),
                "--keep-raw-cache",
            ],
            check=True,
        )

    # Rebuild feature tables a second pass now that all dimension data is populated
    if not args.skip_build_features and not all([
        args.skip_ingest_handedness, args.skip_ingest_weather,
        args.skip_ingest_park_dimensions, args.skip_ingest_fielding,
    ]):
        print("[features] rebuilding feat_matchup_context with enriched data")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "build_feature_tables.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
            ],
            check=True,
        )

    if not args.skip_ingest_injuries:
        print("[injuries] ingesting MLB injury transaction history")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_injury_history.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                "--seasons-back",
                str(min(args.seasons_back, 6)),
            ],
            check=True,
        )

    if not args.skip_ingest_lineups:
        print("[lineups] fetching today's lineups and roster status")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_daily_lineups.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
            ],
            check=True,
        )

    if not getattr(args, "skip_ingest_injury_status", False):
        print("[injury-status] fetching real-time player designations")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "ingest_injury_status.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
            ],
            check=True,
        )

    if not getattr(args, "skip_track_outcomes", False):
        print("[outcomes] recording outcomes for completed games")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "track_outcomes.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                "--predictions-dir",
                str((dirs["data"] / "predictions").relative_to(root)),
            ],
            check=True,
        )

    if getattr(args, "auto_retrain", False):
        print("[retrain] checking if ML models need retraining ...")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "train_model.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                "--models-dir",
                str((dirs["data"] / "models").relative_to(root)),
                "--auto-retrain-threshold",
                str(getattr(args, "retrain_threshold", 200)),
            ],
            check=True,
        )

    if not args.skip_predict:
        print("[predict] generating prop-bet predictions")
        subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "generate_predictions.py"),
                "--db-path",
                str((dirs["data"] / "baseball.duckdb").relative_to(root)),
                "--out-dir",
                str((dirs["data"] / "predictions").relative_to(root)),
                "--models-dir",
                str((dirs["data"] / "models").relative_to(root)),
            ],
            check=True,
        )

    print("Update complete")


if __name__ == "__main__":
    main()
