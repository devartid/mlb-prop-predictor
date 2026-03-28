from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

# Game type codes returned by MLB Stats API.
# 'R' = Regular Season.  Everything else we either keep (postseason) or filter (preseason/exhibition).
# Spring training = 'S', Exhibition = 'E', All-Star = 'A'
_PRESEASON_GAME_TYPES: frozenset[str] = frozenset({"S", "E", "A"})


def _is_preseason_payload(payload: dict[str, Any]) -> bool:
    """Return True when a boxscore payload represents a spring-training / exhibition game.

    Detection strategy:
    1. ``gameData.game.type`` equals a known preseason code ('S', 'E', 'A').
    2. Date-based fallback: Feb or first 3 weeks of March are spring training.

    Note: the ``spring_league`` field on team objects is metadata present on ALL
    MLB teams regardless of game type, so it is NOT used for filtering.
    """
    box = payload.get("boxscore", {})
    if not isinstance(box, dict):
        return False

    # --- check game type from gameData -------------------------------------
    game_data = box.get("gameData", {})
    if isinstance(game_data, dict):
        game_info = game_data.get("game", {})
        if isinstance(game_info, dict):
            gtype = game_info.get("type")
            if gtype in _PRESEASON_GAME_TYPES:
                return True
            if gtype and gtype not in _PRESEASON_GAME_TYPES:
                return False  # explicitly regular/postseason

    # --- date-based fallback: Feb or early March = spring training ----------
    raw_date = payload.get("date", "")
    try:
        from datetime import date as _date
        parts = str(raw_date).split("-")
        month, day = int(parts[1]), int(parts[2])
        if month == 2 or (month == 3 and day < 20):
            return True
    except Exception:
        pass

    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build canonical baseball DuckDB tables")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seasons-back", type=int, default=10)
    return parser.parse_args()


def _safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _extract_team_name(team_obj: dict[str, Any] | None) -> str | None:
    if not team_obj:
        return None
    return (
        team_obj.get("name")
        or team_obj.get("teamName")
        or team_obj.get("team_name")
        or team_obj.get("club_name")
    )


def _get_first(d: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d:
            return d.get(k)
    return None


def _extract_game_metadata(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Extract venue, game type, day/night, weather delay flags from a boxscore payload.

    The MLB Stats API boxscore contains:
      boxscore.info  — list of {label, value} dicts (attendance, weather, wind, venue, etc.)
      boxscore.gameData (sometimes present in extended responses)
    We pull what's available and return a metadata dict keyed by game_id.
    """
    game_id = _safe_int(payload.get("game_id"))
    if game_id is None:
        return None

    date_value = payload.get("date")
    box = payload.get("boxscore", {}) if isinstance(payload.get("boxscore"), dict) else {}

    # -- info list (label/value pairs) -----------------------------------------
    info_list = box.get("info", []) if isinstance(box.get("info"), list) else []
    info: dict[str, str] = {}
    for item in info_list:
        if not isinstance(item, dict):
            continue
        label = (item.get("label") or item.get("title") or "").strip().lower()
        value = str(item.get("value") or "").strip()
        if label:
            info[label] = value

    # -- top-level gameData block (not always populated in boxscore call) --------
    game_data = box.get("gameData", {}) if isinstance(box.get("gameData"), dict) else {}
    weather_block = game_data.get("weather", {}) if isinstance(game_data.get("weather"), dict) else {}
    datetime_block = game_data.get("datetime", {}) if isinstance(game_data.get("datetime"), dict) else {}
    flags_block = game_data.get("flags", {}) if isinstance(game_data.get("flags"), dict) else {}
    venue_block = game_data.get("venue", {}) if isinstance(game_data.get("venue"), dict) else {}
    status_block = game_data.get("status", {}) if isinstance(game_data.get("status"), dict) else {}

    # -- venue -------------------------------------------------------------------
    venue_name = (
        venue_block.get("name")
        or info.get("venue")
        or info.get("location")
    )
    venue_id = _safe_int(venue_block.get("id"))

    # -- day/night ---------------------------------------------------------------
    day_night = (
        datetime_block.get("dayNight")
        or info.get("day/night")
        or info.get("time of day")
    )

    # -- start time metadata (if provided by StatsAPI payload) -----------------
    game_start_utc = (
        datetime_block.get("dateTime")
        or datetime_block.get("date_time")
        or datetime_block.get("officialDate")
    )
    game_start_time_local = (
        datetime_block.get("time")
        or info.get("first pitch")
        or info.get("first pitch:")
    )

    # -- game type (R=regular, S=spring, P=postseason, etc.) --------------------
    game_type = game_data.get("game", {}).get("type") if isinstance(game_data.get("game"), dict) else None
    if game_type is None:
        game_type = info.get("game type")

    # -- attendance --------------------------------------------------------------
    attendance_str = info.get("att") or info.get("attendance") or info.get("attendance:")
    attendance = _safe_int(attendance_str.replace(",", "") if attendance_str else None)

    # -- game duration -----------------------------------------------------------
    duration_str = info.get("t") or info.get("time") or info.get("duration")

    # -- weather recorded in official boxscore info ------------------------------
    # e.g. info label "weather": "72 degrees, partly cloudy"
    # or label "wind": "12 mph, In from RF"
    official_weather_condition = (
        weather_block.get("condition")
        or info.get("weather")
        or info.get("conditions")
    )
    official_temp_str = weather_block.get("temp") or info.get("temp")
    official_wind_str = (
        weather_block.get("wind")
        or info.get("wind")
        or info.get("wind speed")
    )

    official_temp_f = _safe_int(official_temp_str)

    # -- weather delay flag ------------------------------------------------------
    # Detected from: status detailedState containing "Delay" or "Rain"
    # or flags.weatherDelay or info containing "delay"
    delay_text = (
        status_block.get("detailedState") or ""
    ).lower()
    weather_delay = 0
    if (
        "weather" in delay_text
        or "rain" in delay_text
        or flags_block.get("weatherDelay", False)
        or any(
            "delay" in v.lower() and (
                "weather" in v.lower() or "rain" in v.lower()
            )
            for v in info.values()
        )
    ):
        weather_delay = 1

    # Postponement flag
    postponed = 1 if "postpone" in delay_text else 0

    return {
        "game_id": game_id,
        "game_date": date_value,
        "venue_id": venue_id,
        "venue_name": venue_name,
        "day_night": day_night,
        "game_start_utc": game_start_utc,
        "game_start_time_local": game_start_time_local,
        "game_type": game_type,
        "attendance": attendance,
        "game_duration": duration_str,
        "official_weather_condition": official_weather_condition,
        "official_temp_f": official_temp_f,
        "official_wind": official_wind_str,
        "weather_delay": weather_delay,
        "postponed": postponed,
    }


def _extract_side_records(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    date_value = payload.get("date")
    game_id = _safe_int(payload.get("game_id"))
    box = payload.get("boxscore", {})
    teams = box.get("teams", {}) if isinstance(box, dict) else {}

    team_rows: list[dict[str, Any]] = []
    batting_rows: list[dict[str, Any]] = []
    pitching_rows: list[dict[str, Any]] = []

    for side in ("home", "away"):
        side_obj = teams.get(side, {})
        if not isinstance(side_obj, dict):
            continue

        team_obj = side_obj.get("team", {}) if isinstance(side_obj.get("team", {}), dict) else {}
        team_id = _safe_int(_get_first(team_obj, "id", "team_id"))
        team_name = _extract_team_name(team_obj)

        # Infer opponent from the other side.
        opp_side = "away" if side == "home" else "home"
        opp_obj = teams.get(opp_side, {}) if isinstance(teams.get(opp_side, {}), dict) else {}
        opp_team_obj = opp_obj.get("team", {}) if isinstance(opp_obj.get("team", {}), dict) else {}
        opp_team_id = _safe_int(_get_first(opp_team_obj, "id", "team_id"))
        opp_team_name = _extract_team_name(opp_team_obj)

        team_stats = side_obj.get("teamStats", {}) if isinstance(side_obj.get("teamStats", {}), dict) else {}
        if not team_stats:
            team_stats = side_obj.get("team_stats", {}) if isinstance(side_obj.get("team_stats", {}), dict) else {}
        team_batting = team_stats.get("batting", {}) if isinstance(team_stats.get("batting", {}), dict) else {}
        team_fielding = team_stats.get("fielding", {}) if isinstance(team_stats.get("fielding", {}), dict) else {}

        if date_value is None:
            game_info = side_obj.get("game", {}) if isinstance(side_obj.get("game", {}), dict) else {}
            date_value = _get_first(game_info, "officialDate", "official_date", "gameDate", "game_date")

        team_rows.append(
            {
                "game_id": game_id,
                "game_date": date_value,
                "team_id": team_id,
                "team_name": team_name,
                "is_home": side == "home",
                "opponent_team_id": opp_team_id,
                "opponent_team_name": opp_team_name,
                "runs": _safe_int(team_batting.get("runs")),
                "hits": _safe_int(team_batting.get("hits")),
                "errors": _safe_int(team_fielding.get("errors")),
                "left_on_base": _safe_int(team_batting.get("leftOnBase")),
                "source": "statsapi",
            }
        )

        players = side_obj.get("players", {}) if isinstance(side_obj.get("players", {}), dict) else {}
        for player_blob in players.values():
            if not isinstance(player_blob, dict):
                continue

            person = player_blob.get("person", {}) if isinstance(player_blob.get("person", {}), dict) else {}
            player_id = _safe_int(_get_first(person, "id", "player_id"))
            player_name = _get_first(person, "fullName", "full_name", "name")
            bat_order = _safe_int(_get_first(player_blob, "battingOrder", "batting_order"))

            position = player_blob.get("position", {}) if isinstance(player_blob.get("position", {}), dict) else {}
            pos_abbr = _get_first(position, "abbreviation", "abbr", "code")

            stats = player_blob.get("stats", {}) if isinstance(player_blob.get("stats", {}), dict) else {}
            bat = stats.get("batting", {}) if isinstance(stats.get("batting", {}), dict) else {}
            pit = stats.get("pitching", {}) if isinstance(stats.get("pitching", {}), dict) else {}

            if bat:
                batting_rows.append(
                    {
                        "game_id": game_id,
                        "game_date": date_value,
                        "team_id": team_id,
                        "is_home": side == "home",
                        "player_id": player_id,
                        "player_name": player_name,
                        "batting_order": bat_order,
                        "position": pos_abbr,
                        "at_bats": _safe_int(_get_first(bat, "atBats", "at_bats")),
                        "plate_appearances": _safe_int(_get_first(bat, "plateAppearances", "plate_appearances")),
                        "hits": _safe_int(bat.get("hits")),
                        "doubles": _safe_int(bat.get("doubles")),
                        "triples": _safe_int(bat.get("triples")),
                        "home_runs": _safe_int(_get_first(bat, "homeRuns", "home_runs")),
                        "runs": _safe_int(bat.get("runs")),
                        "rbi": _safe_int(bat.get("rbi")),
                        "walks": _safe_int(_get_first(bat, "baseOnBalls", "base_on_balls", "walks")),
                        "strikeouts": _safe_int(_get_first(bat, "strikeOuts", "strike_outs", "strikeouts")),
                        "stolen_bases": _safe_int(_get_first(bat, "stolenBases", "stolen_bases")),
                        "left_on_base": _safe_int(_get_first(bat, "leftOnBase", "left_on_base")),
                        "source": "statsapi",
                    }
                )

            if pit:
                pitching_rows.append(
                    {
                        "game_id": game_id,
                        "game_date": date_value,
                        "team_id": team_id,
                        "is_home": side == "home",
                        "player_id": player_id,
                        "player_name": player_name,
                        "position": pos_abbr,
                        "innings_pitched": _safe_float(_get_first(pit, "inningsPitched", "innings_pitched")),
                        "hits_allowed": _safe_int(pit.get("hits")),
                        "runs_allowed": _safe_int(pit.get("runs")),
                        "earned_runs": _safe_int(_get_first(pit, "earnedRuns", "earned_runs")),
                        "walks": _safe_int(_get_first(pit, "baseOnBalls", "base_on_balls", "walks")),
                        "strikeouts": _safe_int(_get_first(pit, "strikeOuts", "strike_outs", "strikeouts")),
                        "home_runs_allowed": _safe_int(_get_first(pit, "homeRuns", "home_runs")),
                        "pitches": _safe_int(_get_first(pit, "pitchesThrown", "pitches_thrown", "pitches")),
                        "strikes": _safe_int(pit.get("strikes")),
                        "batters_faced": _safe_int(_get_first(pit, "battersFaced", "batters_faced")),
                        "era": _safe_float(pit.get("era")),
                        "source": "statsapi",
                    }
                )

    return team_rows, batting_rows, pitching_rows


def _normalize_pybaseball_season(path_glob: list[Path], metric: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in sorted(path_glob):
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        if df.empty:
            continue
        df = df.copy()
        df["source_file"] = str(p)
        df["metric"] = metric
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _project_season_player(df: pd.DataFrame, is_pitching: bool) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    mapping = {
        # --- Shared identifiers ---
        "season": "season",
        "Name": "player_name",
        "Team": "team",
        "IDfg": "fangraphs_id",
        "Age": "age",
        "G": "games",
        # --- Batting counting stats ---
        "PA": "pa",
        "AB": "ab",
        "H": "hits",
        "2B": "doubles",
        "3B": "triples",
        "HR": "home_runs",
        "R": "runs",
        "RBI": "rbi",
        "BB": "walks",
        "SO": "strikeouts",
        "HBP": "hbp",
        "SB": "sb",
        "CS": "cs",
        "GDP": "gdp",
        # --- Batting rate / slash stats ---
        "AVG": "avg",
        "OBP": "obp",
        "SLG": "slg",
        "OPS": "ops",
        # --- Batting weighted / sabermetric ---
        "wOBA": "woba",
        "wRC+": "wrc_plus",
        "wRAA": "wraa",
        "wRC": "wrc",
        "BABIP": "babip",
        "ISO": "iso",
        "K%": "k_pct",
        "BB%": "bb_pct",
        # --- Batting Statcast / expected stats ---
        "xwOBA": "xwoba",
        "xBA": "xba",
        "xSLG": "xslg",
        # --- Batting contact quality ---
        "Hard%": "hard_pct",
        "Barrel%": "barrel_pct",
        "HardHit%": "hardhit_pct",
        "EV": "exit_velocity",
        # --- Batting plate discipline ---
        "SwStr%": "swstr_pct",
        "Contact%": "contact_pct",
        "O-Swing%": "o_swing_pct",
        "Z-Swing%": "z_swing_pct",
        # --- Pitching counting stats ---
        "IP": "innings_pitched",
        "ER": "earned_runs",
        # --- Pitching rate / traditional ---
        "ERA": "era",
        "WHIP": "whip",
        "K/9": "k_per_9",
        "BB/9": "bb_per_9",
        # --- Pitching sabermetric estimators ---
        "FIP": "fip",
        "xFIP": "xfip",
        "SIERA": "siera",
        "xERA": "xera",
        "ERA-": "era_minus",
        "FIP-": "fip_minus",
        "xFIP-": "xfip_minus",
        "LOB%": "lob_pct",
        "K-BB%": "k_bb_pct",
        # --- WAR (shared) ---
        "WAR": "war",
    }

    cols = {src: dst for src, dst in mapping.items() if src in df.columns}
    out = df[list(cols.keys())].rename(columns=cols).copy()
    out["stat_group"] = "pitching" if is_pitching else "batting"
    out["source"] = "pybaseball"

    # Keep one row per (season, player, team, stat_group) if duplicates exist.
    dedup_keys = [c for c in ("season", "player_name", "team", "stat_group") if c in out.columns]
    if dedup_keys:
        out = out.drop_duplicates(subset=dedup_keys, keep="last")
    return out.reset_index(drop=True)


def _write_table(conn: duckdb.DuckDBPyConnection, table_name: str, df: pd.DataFrame) -> None:
    conn.register("_tmp_df", df)
    conn.execute(f"create or replace table {table_name} as select * from _tmp_df")
    conn.unregister("_tmp_df")


def _ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if df.empty and len(df.columns) == 0:
        return pd.DataFrame(columns=columns)
    for col in columns:
        if col not in df.columns:
            df[col] = None
    return df[columns]


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    data_dir = root / args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    pybaseball_dir = data_dir / "pybaseball"
    statsapi_dir = data_dir / "mlb_statsapi"
    db_path = data_dir / "baseball.duckdb"

    print("[canonical-db] loading raw sources")

    raw_payloads = _read_jsonl(statsapi_dir / "game_boxscores.jsonl")
    # ---- Filter out spring training, exhibition, and All-Star games ----------
    regular_payloads = [p for p in raw_payloads if not _is_preseason_payload(p)]
    preseason_count = len(raw_payloads) - len(regular_payloads)
    if preseason_count:
        print(f"[canonical-db] excluded {preseason_count} spring-training / preseason games")
    print(f"[canonical-db] processing {len(regular_payloads)} regular + postseason games")
    # -------------------------------------------------------------------------
    team_rows: list[dict[str, Any]] = []
    batting_rows: list[dict[str, Any]] = []
    pitching_rows: list[dict[str, Any]] = []

    for payload in regular_payloads:
        t, b, p = _extract_side_records(payload)
        team_rows.extend(t)
        batting_rows.extend(b)
        pitching_rows.extend(p)

    game_meta_rows: list[dict[str, Any]] = []
    for payload in regular_payloads:
        meta = _extract_game_metadata(payload)
        if meta is not None:
            game_meta_rows.append(meta)

    fact_game_metadata = pd.DataFrame(game_meta_rows) if game_meta_rows else pd.DataFrame()
    fact_game_metadata = _ensure_columns(
        fact_game_metadata,
        [
            "game_id", "game_date", "venue_id", "venue_name", "day_night",
            "game_start_utc", "game_start_time_local",
            "game_type", "attendance", "game_duration",
            "official_weather_condition", "official_temp_f", "official_wind",
            "weather_delay", "postponed",
        ],
    )
    if not fact_game_metadata.empty:
        fact_game_metadata = fact_game_metadata.drop_duplicates(
            subset=["game_id"], keep="last"
        ).reset_index(drop=True)

    fact_team_game = pd.DataFrame(team_rows)
    fact_player_game_batting = pd.DataFrame(batting_rows)
    fact_player_game_pitching = pd.DataFrame(pitching_rows)

    raw_statsapi_df = _ensure_columns(
        pd.DataFrame(regular_payloads),
        ["date", "game_id", "boxscore"],
    )

    fact_team_game = _ensure_columns(
        fact_team_game,
        [
            "game_id",
            "game_date",
            "team_id",
            "team_name",
            "is_home",
            "opponent_team_id",
            "opponent_team_name",
            "runs",
            "hits",
            "errors",
            "left_on_base",
            "source",
        ],
    )
    fact_player_game_batting = _ensure_columns(
        fact_player_game_batting,
        [
            "game_id",
            "game_date",
            "team_id",
            "is_home",
            "player_id",
            "player_name",
            "batting_order",
            "position",
            "at_bats",
            "plate_appearances",
            "hits",
            "doubles",
            "triples",
            "home_runs",
            "runs",
            "rbi",
            "walks",
            "strikeouts",
            "stolen_bases",
            "left_on_base",
            "source",
        ],
    )
    fact_player_game_pitching = _ensure_columns(
        fact_player_game_pitching,
        [
            "game_id",
            "game_date",
            "team_id",
            "is_home",
            "player_id",
            "player_name",
            "position",
            "innings_pitched",
            "hits_allowed",
            "runs_allowed",
            "earned_runs",
            "walks",
            "strikeouts",
            "home_runs_allowed",
            "pitches",
            "strikes",
            "batters_faced",
            "era",
            "source",
        ],
    )

    if not fact_team_game.empty:
        fact_team_game = fact_team_game.drop_duplicates(
            subset=["game_id", "team_id"], keep="last"
        ).reset_index(drop=True)

    if not fact_player_game_batting.empty:
        # Broad dedup on (game_id, player_id) — handles rare mid-game player transfers
        # (e.g. Danny Jansen 2024-06-26) where same player appears for both teams.
        # Keep the row with the most at_bats (the real appearance).
        fact_player_game_batting = (
            fact_player_game_batting
            .sort_values(["game_id", "player_id", "at_bats"], ascending=[True, True, False])
            .drop_duplicates(subset=["game_id", "player_id"], keep="first")
            .reset_index(drop=True)
        )

    if not fact_player_game_pitching.empty:
        fact_player_game_pitching = fact_player_game_pitching.drop_duplicates(
            subset=["game_id", "team_id", "player_id"], keep="last"
        ).reset_index(drop=True)

    batting_season_raw = _normalize_pybaseball_season(
        list(pybaseball_dir.glob("batting_stats_*.parquet")), metric="batting"
    )
    pitching_season_raw = _normalize_pybaseball_season(
        list(pybaseball_dir.glob("pitching_stats_*.parquet")), metric="pitching"
    )

    season_player_batting = _project_season_player(batting_season_raw, is_pitching=False)
    season_player_pitching = _project_season_player(pitching_season_raw, is_pitching=True)

    season_player_batting = _ensure_columns(
        season_player_batting,
        [
            "season",
            "player_name",
            "team",
            "fangraphs_id",
            "age",
            "games",
            "pa",
            "ab",
            "hits",
            "doubles",
            "triples",
            "home_runs",
            "runs",
            "rbi",
            "walks",
            "strikeouts",
            "hbp",
            "sb",
            "cs",
            "gdp",
            "avg",
            "obp",
            "slg",
            "ops",
            "war",
            # Weighted / sabermetric
            "woba",
            "wrc_plus",
            "wraa",
            "wrc",
            "babip",
            "iso",
            "k_pct",
            "bb_pct",
            # Statcast expected
            "xwoba",
            "xba",
            "xslg",
            # Contact quality
            "hard_pct",
            "barrel_pct",
            "hardhit_pct",
            "exit_velocity",
            # Plate discipline
            "swstr_pct",
            "contact_pct",
            "o_swing_pct",
            "z_swing_pct",
            "stat_group",
            "source",
        ],
    )
    season_player_pitching = _ensure_columns(
        season_player_pitching,
        [
            "season",
            "player_name",
            "team",
            "fangraphs_id",
            "age",
            "games",
            "innings_pitched",
            "earned_runs",
            "era",
            "whip",
            "k_per_9",
            "bb_per_9",
            "war",
            # Sabermetric estimators
            "fip",
            "xfip",
            "siera",
            "xera",
            "era_minus",
            "fip_minus",
            "xfip_minus",
            # Contact / batted-ball allowed
            "babip",
            "lob_pct",
            "hard_pct",
            "barrel_pct",
            "hardhit_pct",
            "swstr_pct",
            # Rate stats
            "k_pct",
            "bb_pct",
            "k_bb_pct",
            "stat_group",
            "source",
        ],
    )

    print("[canonical-db] writing DuckDB tables")
    with duckdb.connect(str(db_path)) as conn:
        # Raw tables
        _write_table(conn, "raw_statsapi_boxscores", raw_statsapi_df)
        _write_table(conn, "raw_pybaseball_batting", batting_season_raw)
        _write_table(conn, "raw_pybaseball_pitching", pitching_season_raw)

        # Canonical fact tables
        _write_table(conn, "fact_team_game", fact_team_game)
        _write_table(conn, "fact_player_game_batting", fact_player_game_batting)
        _write_table(conn, "fact_player_game_pitching", fact_player_game_pitching)
        _write_table(conn, "fact_game_metadata", fact_game_metadata)
        _write_table(conn, "season_player_batting", season_player_batting)
        _write_table(conn, "season_player_pitching", season_player_pitching)

        # Derived dimensions
        conn.execute(
            """
            create or replace table dim_players as
            select distinct
                player_id,
                player_name
            from (
                select player_id, player_name from fact_player_game_batting
                union all
                select player_id, player_name from fact_player_game_pitching
            )
            where player_id is not null
            """
        )

        conn.execute(
            """
            create or replace table dim_teams as
            select distinct team_id, team_name
            from fact_team_game
            where team_id is not null
            """
        )

        conn.execute(
            """
            create or replace view v_player_game_offense as
            select
                game_id,
                game_date,
                team_id,
                player_id,
                player_name,
                at_bats,
                hits,
                doubles,
                triples,
                home_runs,
                rbi,
                walks,
                strikeouts,
                stolen_bases
            from fact_player_game_batting
            """
        )

        conn.execute(
            """
            create or replace view v_player_game_pitching as
            select
                game_id,
                game_date,
                team_id,
                player_id,
                player_name,
                innings_pitched,
                hits_allowed,
                earned_runs,
                walks,
                strikeouts,
                pitches,
                batters_faced
            from fact_player_game_pitching
            """
        )

    print(f"[canonical-db] complete: {db_path}")
    print(
        "[canonical-db] row counts | "
        f"team_game={len(fact_team_game)}, "
        f"player_batting={len(fact_player_game_batting)}, "
        f"player_pitching={len(fact_player_game_pitching)}, "
        f"season_batting={len(season_player_batting)}, "
        f"season_pitching={len(season_player_pitching)}"
    )


if __name__ == "__main__":
    main()
