"""
ingest_daily_lineups.py
========================
Fetch today's MLB game schedule, confirmed/probable batting lineups,
starting pitchers, and active-roster / IL status for every team playing.

Tables written to baseball.duckdb:
  fact_daily_lineup   — one row per (game, team, batting-slot or pitcher)
  dim_player_status   — one row per player with current roster/IL status
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import urllib.parse
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

_MLB_BASE = "https://statsapi.mlb.com/api/v1"

# Use certifi's CA bundle so macOS Python SSL trusts MLB's certificate
try:
    import certifi as _certifi
    import ssl as _ssl
    _SSL_CTX: "_ssl.SSLContext | None" = _ssl.create_default_context(cafile=_certifi.where())
except Exception:
    _SSL_CTX = None

# Rounding retry delay (seconds) between consecutive API calls
_SLEEP = 0.25


def _api_get(path: str, params: dict[str, str] | None = None, retries: int = 3) -> dict[str, Any]:
    """Fetch JSON from the MLB Stats API public endpoint."""
    url = f"{_MLB_BASE}/{path}"
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "baseball-model/1.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [lineups] API error {path}: {exc}")
                return {}
            time.sleep(1.0 * (attempt + 1))
    return {}


def _fetch_todays_schedule(game_date: str) -> list[dict[str, Any]]:
    """Return list of scheduled game dicts for ``game_date`` (YYYY-MM-DD).

    Uses the ``lineups`` and ``probablePitcher`` hydrations so we get
    confirmed batting orders and probable starters in one call.
    """
    data = _api_get(
        "schedule",
        {
            "sportId": "1",
            "date": game_date,
            "hydrate": "lineups,probablePitcher(note),team,game(type)",
            "gameType": "R,F,D,L,W",  # regular + postseason only
        },
    )
    games: list[dict[str, Any]] = []
    for date_block in data.get("dates", []):
        for g in date_block.get("games", []):
            games.append(g)
    return games


def _extract_lineup_rows(game: dict[str, Any], game_date: str) -> list[dict[str, Any]]:
    """Parse a schedule game object into lineup rows."""
    game_id = game.get("gamePk")
    if not game_id:
        return []

    rows: list[dict[str, Any]] = []
    lineups_block = game.get("lineups") or {}
    teams_block = game.get("teams") or {}

    for side in ("home", "away"):
        team_info = (teams_block.get(side) or {}).get("team", {})
        team_id = team_info.get("id")
        team_name = team_info.get("name", "")

        # Probable starting pitcher (pre-game confirmation)
        probable = (teams_block.get(side) or {}).get("probablePitcher") or {}
        if probable:
            rows.append({
                "game_id": int(game_id),
                "game_date": game_date,
                "team_id": team_id,
                "team_name": team_name,
                "player_id": probable.get("id"),
                "player_name": probable.get("fullName"),
                "batting_order": None,
                "position": "P",
                "is_starting_pitcher": 1,
                "lineup_confirmed": 0,  # probable, not yet official
                "side": side,
            })

        # Confirmed batting order (submitted lineup)
        # MLB API returns "homePlayers"/"awayPlayers" — order = batting slot
        batting_order_list = (
            lineups_block.get(f"{side}Players")
            or lineups_block.get(f"{side}Batters")
            or []
        )
        for slot, batter in enumerate(batting_order_list, start=1):
            rows.append({
                "game_id": int(game_id),
                "game_date": game_date,
                "team_id": team_id,
                "team_name": team_name,
                "player_id": batter.get("id"),
                "player_name": batter.get("fullName"),
                "batting_order": slot,
                "position": None,  # position filled in from boxscore later
                "is_starting_pitcher": 0,
                "lineup_confirmed": 1,
                "side": side,
            })

    return rows


def _fetch_roster(team_id: int, season: int, roster_type: str) -> list[dict[str, Any]]:
    """Fetch a roster list (active, injuredList, etc.) for a team."""
    time.sleep(_SLEEP)
    data = _api_get(
        f"teams/{team_id}/roster",
        {"rosterType": roster_type, "season": str(season), "hydrate": "person"},
    )
    return data.get("roster") or []


def _build_player_status_rows(
    team_id: int,
    team_name: str,
    season: int,
    today_str: str,
) -> list[dict[str, Any]]:
    """Return status rows for all rostered players on a team."""
    rows: list[dict[str, Any]] = []

    # Active 40-man / active roster
    for entry in _fetch_roster(team_id, season, "active"):
        person = entry.get("person") or {}
        rows.append({
            "player_id": person.get("id"),
            "player_name": person.get("fullName"),
            "team_id": team_id,
            "team_name": team_name,
            "status": "Active",
            "status_description": entry.get("status", {}).get("description", "Active"),
            "season": season,
            "updated_date": today_str,
        })

    # 10-day IL
    for entry in _fetch_roster(team_id, season, "10Day"):
        person = entry.get("person") or {}
        rows.append({
            "player_id": person.get("id"),
            "player_name": person.get("fullName"),
            "team_id": team_id,
            "team_name": team_name,
            "status": "IL-10",
            "status_description": entry.get("status", {}).get("description", "IL-10"),
            "season": season,
            "updated_date": today_str,
        })

    # 60-day IL
    for entry in _fetch_roster(team_id, season, "60Day"):
        person = entry.get("person") or {}
        rows.append({
            "player_id": person.get("id"),
            "player_name": person.get("fullName"),
            "team_id": team_id,
            "team_name": team_name,
            "status": "IL-60",
            "status_description": entry.get("status", {}).get("description", "IL-60"),
            "season": season,
            "updated_date": today_str,
        })

    return rows


def _write_tables(db_path: Path, lineup_rows: list[dict], status_rows: list[dict]) -> None:
    lineup_df = pd.DataFrame(lineup_rows) if lineup_rows else pd.DataFrame(
        columns=[
            "game_id", "game_date", "team_id", "team_name", "player_id",
            "player_name", "batting_order", "position", "is_starting_pitcher",
            "lineup_confirmed", "side",
        ]
    )
    status_df = pd.DataFrame(status_rows) if status_rows else pd.DataFrame(
        columns=[
            "player_id", "player_name", "team_id", "team_name",
            "status", "status_description", "season", "updated_date",
        ]
    )

    # Dedup: keep last occurrence (latest fetch wins)
    if not lineup_df.empty and "game_id" in lineup_df and "player_id" in lineup_df:
        lineup_df = lineup_df.drop_duplicates(
            subset=["game_id", "team_id", "player_id"], keep="last"
        ).reset_index(drop=True)

    if not status_df.empty and "player_id" in status_df:
        status_df = status_df.drop_duplicates(
            subset=["player_id", "team_id", "season"], keep="first"
        ).reset_index(drop=True)

    with duckdb.connect(str(db_path)) as conn:
        conn.register("_tmp_lineup", lineup_df)
        conn.execute(
            """
            create table if not exists fact_daily_lineup (
                game_id             integer,
                game_date           text,
                team_id             integer,
                team_name           text,
                player_id           integer,
                player_name         text,
                batting_order       integer,
                position            text,
                is_starting_pitcher integer,
                lineup_confirmed    integer,
                side                text
            )
            """
        )
        # Upsert: replace today's rows then re-insert
        conn.execute(
            f"delete from fact_daily_lineup where game_date = '{lineup_df['game_date'].iloc[0] if not lineup_df.empty else ''}'"
        )
        if not lineup_df.empty:
            conn.execute("insert into fact_daily_lineup select * from _tmp_lineup")
        conn.unregister("_tmp_lineup")

        conn.register("_tmp_status", status_df)
        conn.execute(
            """
            create table if not exists dim_player_status (
                player_id          integer,
                player_name        text,
                team_id            integer,
                team_name          text,
                status             text,
                status_description text,
                season             integer,
                updated_date       text
            )
            """
        )
        if not status_df.empty:
            today_str = status_df["updated_date"].iloc[0]
            conn.execute(f"delete from dim_player_status where updated_date = '{today_str}'")
            conn.execute("insert into dim_player_status select * from _tmp_status")
        conn.unregister("_tmp_status")

    print(
        f"[lineups] wrote {len(lineup_df)} lineup rows, "
        f"{len(status_df)} player-status rows"
    )


def _load_props_players(props_path: Path, game_date: str) -> dict[str, dict[str, Any]]:
    """Return {player_name_lower: {player_name, team_name}} from scraped props JSONL.

    Used as fallback when a game has no confirmed batting lineup — any batter
    who appears in today's props is assumed to be playing.
    Pitcher-only markets (Pitcher Strikeouts, Outs Recorded, Hits Allowed,
    Walks Allowed, Earned Runs) are excluded so we don't add pitchers as batters.
    """
    PITCHER_MARKETS = {
        "pitcher_strikeouts", "pitcher_outs", "pitcher_hits_allowed",
        "pitcher_walks_allowed", "pitcher_earned_runs",
        # DK display names
        "pitcher strikeouts", "outs recorded", "hits allowed",
        "walks allowed", "earned runs",
    }
    players: dict[str, dict[str, Any]] = {}
    if not props_path.exists():
        return players
    import json as _json
    with open(props_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = _json.loads(line)
            except Exception:
                continue
            if row.get("game_date") != game_date:
                continue
            market = (row.get("market") or row.get("prop_type") or "").lower()
            if market in PITCHER_MARKETS:
                continue
            name = (row.get("player_name") or "").strip()
            if not name:
                continue
            key = name.lower()
            if key not in players:
                players[key] = {
                    "player_name": name,
                    "home_team": row.get("home_team") or "",
                    "away_team": row.get("away_team") or "",
                }
    return players


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch today's MLB lineups and roster status")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument(
        "--date",
        default=None,
        help="Game date YYYY-MM-DD (defaults to today)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    game_date = args.date or date.today().isoformat()
    season = int(game_date[:4])
    print(f"[lineups] fetching schedule for {game_date}")

    games = _fetch_todays_schedule(game_date)
    # Filter out spring training / exhibition at schedule level (gameType code)
    preseason_codes = {"S", "E", "A"}
    games = [g for g in games if g.get("gameType", "R") not in preseason_codes]
    print(f"[lineups] {len(games)} regular/postseason games found")

    if not games:
        print("[lineups] no games today — nothing to write")
        return

    lineup_rows: list[dict] = []
    seen_teams: set[int] = set()
    status_rows: list[dict] = []

    # Track which games have confirmed batters so we know which need the fallback
    games_by_id: dict[int, dict] = {}
    for game in games:
        gid = game.get("gamePk")
        if gid:
            games_by_id[int(gid)] = game
        lineup_rows.extend(_extract_lineup_rows(game, game_date))

        teams_block = game.get("teams") or {}
        for side in ("home", "away"):
            team_info = (teams_block.get(side) or {}).get("team", {})
            team_id = team_info.get("id")
            if not team_id or team_id in seen_teams:
                continue
            seen_teams.add(team_id)
            team_name = team_info.get("name", "")
            print(f"  [lineups] fetching roster for {team_name} ({team_id})")
            status_rows.extend(
                _build_player_status_rows(team_id, team_name, season, game_date)
            )

    # Fallback: for games with no confirmed batters, add players found in props.
    # This lets the model score batter props even before official lineup release.
    games_with_batters: set[int] = {
        r["game_id"] for r in lineup_rows if r.get("batting_order") is not None
    }
    games_missing_batters = set(games_by_id) - games_with_batters
    if games_missing_batters:
        props_path = root / "data" / "odds" / "player_props_snapshots.jsonl"
        props_players = _load_props_players(props_path, game_date)
        if props_players:
            # Look up player_id + most-recent team from historical batting stats
            try:
                with duckdb.connect(str(db_path), read_only=True) as _con:
                    name_id_df = _con.execute("""
                        SELECT player_name, player_id, team_id, team_name
                        FROM (
                            SELECT player_name, player_id, team_id, team_name,
                                   ROW_NUMBER() OVER (PARTITION BY lower(player_name) ORDER BY game_date DESC) as rn
                            FROM fact_player_game_batting
                            WHERE player_name IS NOT NULL
                        ) t WHERE rn = 1
                    """).fetchdf()
                    name_to_row = {
                        r["player_name"].lower(): r
                        for _, r in name_id_df.iterrows()
                    }
            except Exception:
                name_to_row = {}

            # Also build game matchup map: (home_lower, away_lower) → game_id
            game_matchup: dict[tuple[str, str], int] = {}
            for gid in games_missing_batters:
                game = games_by_id[gid]
                tb = game.get("teams") or {}
                g_home = (tb.get("home", {}).get("team", {}).get("name") or "").lower()
                g_away = (tb.get("away", {}).get("team", {}).get("name") or "").lower()
                game_matchup[(g_home, g_away)] = gid

            added = 0
            seen_props_players: set[str] = {
                r["player_name"].lower()
                for r in lineup_rows
                if r.get("batting_order") is None and r.get("is_starting_pitcher") == 0
            }
            for name_lower, pdata in props_players.items():
                if name_lower in seen_props_players:
                    continue
                db_row = name_to_row.get(name_lower)
                if db_row is None:
                    continue  # no historical data → no useful prediction
                # Find the matching game
                prop_home = (pdata.get("home_team") or "").lower()
                prop_away = (pdata.get("away_team") or "").lower()
                matched_gid = None
                for (g_home, g_away), gid in game_matchup.items():
                    if (prop_home and (prop_home in g_home or g_home in prop_home)) or \
                       (prop_away and (prop_away in g_away or g_away in prop_away)):
                        matched_gid = gid
                        break
                if matched_gid is None:
                    # Try matching by team_id from DB row
                    for gid in games_missing_batters:
                        game = games_by_id[gid]
                        tb = game.get("teams") or {}
                        for side in ("home", "away"):
                            t_info = (tb.get(side) or {}).get("team", {})
                            if t_info.get("id") == int(db_row["team_id"] or 0):
                                matched_gid = gid
                                break
                        if matched_gid:
                            break
                if matched_gid is None:
                    continue

                # Determine side from team_id
                game = games_by_id[matched_gid]
                tb = game.get("teams") or {}
                player_side = "home"
                player_team_id = int(db_row["team_id"] or 0)
                for side in ("home", "away"):
                    t_info = (tb.get(side) or {}).get("team", {})
                    if t_info.get("id") == player_team_id:
                        player_side = side
                        break

                t_info = (tb.get(player_side) or {}).get("team", {})
                lineup_rows.append({
                    "game_id": matched_gid,
                    "game_date": game_date,
                    "team_id": player_team_id,
                    "team_name": str(db_row["team_name"]),
                    "player_id": int(db_row["player_id"]),
                    "player_name": pdata["player_name"],
                    "batting_order": None,
                    "position": None,
                    "is_starting_pitcher": 0,
                    "lineup_confirmed": 0,
                    "side": player_side,
                })
                seen_props_players.add(name_lower)
                added += 1
            print(f"[lineups] props fallback: added {added} batter rows for {len(games_missing_batters)} game(s) without confirmed lineups")

    _write_tables(db_path, lineup_rows, status_rows)


if __name__ == "__main__":
    main()
