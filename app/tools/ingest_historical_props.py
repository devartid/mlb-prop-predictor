"""
ingest_historical_props.py
==========================
Fetches historical MLB player prop betting lines from The Odds API.

Player props are available in The Odds API from approximately May 2023 onward.
Pre-2023 historical prop lines are not available from any free source.

Each player prop market requires a separate API call, so this script is
designed to be frugal with API credits:
  - Only fetches dates not already in the database
  - Batches markets to reduce calls where the API allows
  - Fetches all available player prop markets by default

Prop markets fetched:
  Batter:  batter_hits, batter_home_runs, batter_total_bases, batter_rbis,
           batter_walks, batter_strikeouts, batter_singles, batter_doubles,
           batter_triples, batter_runs_scored, batter_hits_runs_rbis,
           batter_stolen_bases
           + alternate line markets for hits, total_bases, home_runs, rbis
  Pitcher: pitcher_strikeouts, pitcher_outs, pitcher_hits_allowed,
           pitcher_walks, pitcher_earned_runs, pitcher_record_a_win
           + alternate line markets for strikeouts, hits_allowed, walks

Writes:
  fact_historical_prop_odds — one row per (game_date, player, team, market,
                               description, bookmaker) with line + prices

Usage:
  python tools/ingest_historical_props.py                      # all dates from May 2023
  python tools/ingest_historical_props.py --start 2024-04-01 --end 2024-09-30
  python tools/ingest_historical_props.py --markets batter_hits batter_home_runs
  python tools/ingest_historical_props.py --bookmakers draftkings fanduel
  python tools/ingest_historical_props.py --no-alternates      # skip alternate-line markets

Note: Requires ODDS_API_KEY env var and a paid plan that includes historical data.
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

_ODDS_API_BASE = "https://api.the-odds-api.com/v4"
_SLEEP = 0.6

# Player props available in The Odds API (as of 2023)
_BATTER_MARKETS = [
    "batter_hits",
    "batter_home_runs",
    "batter_total_bases",
    "batter_rbis",
    "batter_walks",
    "batter_strikeouts",
    "batter_singles",
    "batter_doubles",
    "batter_triples",
    "batter_runs_scored",
    "batter_hits_runs_rbis",
    "batter_stolen_bases",
]
_PITCHER_MARKETS = [
    "pitcher_strikeouts",
    "pitcher_outs",
    "pitcher_hits_allowed",
    "pitcher_walks",
    "pitcher_earned_runs",
    "pitcher_record_a_win",
]
# Alternate-line markets (same player, different thresholds — more spread out)
_ALTERNATE_MARKETS = [
    "batter_hits_alternate",
    "batter_total_bases_alternate",
    "batter_home_runs_alternate",
    "batter_rbis_alternate",
    "pitcher_strikeouts_alternate",
    "pitcher_hits_allowed_alternate",
    "pitcher_walks_alternate",
]
_ALL_PROP_MARKETS = _BATTER_MARKETS + _PITCHER_MARKETS + _ALTERNATE_MARKETS

# Earliest date The Odds API has historical prop data
_PROPS_EARLIEST = date(2023, 5, 3)

try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = None


# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_CREATE_HIST_PROPS = """
CREATE TABLE IF NOT EXISTS fact_historical_prop_odds (
    game_date       TEXT    NOT NULL,
    home_team       TEXT,
    away_team       TEXT,
    player_name     TEXT    NOT NULL,
    player_id       INTEGER,           -- matched to dim_handedness.player_id (nullable)
    market          TEXT    NOT NULL,  -- 'batter_hits', 'pitcher_strikeouts', etc.
    description     TEXT,              -- 'Over 0.5', 'Under 1.5', etc.
    line            DOUBLE,            -- the threshold value (0.5, 1.5, etc.)
    over_price      INTEGER,           -- American odds on the over
    under_price     INTEGER,           -- American odds on the under
    bookmaker       TEXT    NOT NULL,
    snapshot_time   TEXT,
    source          TEXT
);
"""

_CREATE_HIST_PROPS_IDX = """
CREATE INDEX IF NOT EXISTS idx_hist_props_date
ON fact_historical_prop_odds (game_date);
"""

_CREATE_HIST_PROPS_PLAYER_IDX = """
CREATE INDEX IF NOT EXISTS idx_hist_props_player
ON fact_historical_prop_odds (player_name, market, game_date);
"""


# ---------------------------------------------------------------------------
# The Odds API helper
# ---------------------------------------------------------------------------

def _api_get(path: str, params: dict[str, Any]) -> Any:
    url = f"{_ODDS_API_BASE}/{path}?{urllib.parse.urlencode(params)}"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "baseball-model/1.0", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=45) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"  [hist-props/api] request failed: {e}")
        return None


def _fetch_prop_snapshot(
    api_key: str,
    snapshot_dt: str,
    market: str,
    regions: str = "us",
    bookmakers: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch one prop market snapshot for all games on a given date."""
    time.sleep(_SLEEP)
    params: dict[str, Any] = {
        "apiKey":     api_key,
        "date":       snapshot_dt,
        "regions":    regions,
        "markets":    market,
        "oddsFormat": "american",
        "dateFormat": "iso",
    }
    if bookmakers:
        params["bookmakers"] = bookmakers
    data = _api_get("historical/sports/baseball_mlb/odds", params)
    if data is None:
        return []
    return data.get("data", [])


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _parse_prop_events(
    events: list[dict],
    market: str,
    snapshot_time: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for ev in events:
        game_date = ev.get("commence_time", "")[:10]
        home_team = ev.get("home_team", "")
        away_team = ev.get("away_team", "")

        for bm in ev.get("bookmakers", []):
            book_key = bm.get("key", "unknown")
            for mkt in bm.get("markets", []):
                if mkt.get("key") != market:
                    continue
                for outcome in mkt.get("outcomes", []):
                    player_name = outcome.get("description") or outcome.get("name") or ""
                    name_str    = outcome.get("name", "").lower()
                    price       = outcome.get("price")
                    point       = outcome.get("point")   # the line value

                    # The Odds API encodes Over/Under in the `name` field
                    # e.g. name="Over", description="Aaron Judge", point=0.5
                    if not player_name:
                        continue

                    is_over  = "over"  in name_str
                    is_under = "under" in name_str
                    if not (is_over or is_under):
                        continue

                    # Find or create row for this player+market+line combo
                    # We accumulate over/under on same row below
                    key = (game_date, player_name, market, point, book_key)
                    # Build a partial row and we'll merge pairs in post-processing
                    rows.append({
                        "game_date":    game_date,
                        "home_team":    home_team,
                        "away_team":    away_team,
                        "player_name":  player_name.strip(),
                        "player_id":    None,
                        "market":       market,
                        "description":  f"{'Over' if is_over else 'Under'} {point}",
                        "line":         point,
                        "over_price":   price if is_over  else None,
                        "under_price":  price if is_under else None,
                        "_is_over":     is_over,
                        "bookmaker":    book_key,
                        "snapshot_time": snapshot_time,
                        "source":       "the_odds_api",
                    })

    # Merge over/under pairs for same (game_date, player, market, line, bookmaker)
    merged: dict[tuple, dict] = {}
    for r in rows:
        k = (r["game_date"], r["player_name"], r["market"], r["line"], r["bookmaker"])
        if k not in merged:
            merged[k] = {c: v for c, v in r.items() if c != "_is_over"}
        else:
            if r["_is_over"] and merged[k]["over_price"] is None:
                merged[k]["over_price"] = r["over_price"]
            elif not r["_is_over"] and merged[k]["under_price"] is None:
                merged[k]["under_price"] = r["under_price"]
            # Standardise description to "Over X.X" once both sides exist
            if merged[k]["over_price"] and merged[k]["under_price"]:
                merged[k]["description"] = f"Over/Under {r['line']}"

    return list(merged.values())


# ---------------------------------------------------------------------------
# Player name → player_id resolution
# ---------------------------------------------------------------------------

def _build_name_map(conn: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Build lower(full_name) → player_id map from dim_handedness."""
    try:
        rows = conn.execute(
            "SELECT player_id, lower(full_name) FROM dim_handedness"
        ).fetchall()
        return {name: pid for pid, name in rows if name}
    except Exception:
        return {}


def _resolve_player_ids(
    rows: list[dict[str, Any]],
    name_map: dict[str, int],
) -> None:
    """Mutate rows in-place to fill player_id where name matches."""
    for r in rows:
        key = r.get("player_name", "").lower().strip()
        pid = name_map.get(key)
        if pid is None:
            # Try last-name matching as fallback
            parts = key.split()
            if len(parts) >= 2:
                last_name = parts[-1]
                for full_name, full_pid in name_map.items():
                    if full_name.endswith(last_name):
                        pid = full_pid
                        break
        r["player_id"] = pid


# ---------------------------------------------------------------------------
# Write to DuckDB
# ---------------------------------------------------------------------------

def _write_props(conn: duckdb.DuckDBPyConnection, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0

    import pandas as pd
    # Drop helper columns
    for r in rows:
        r.pop("_is_over", None)

    df = pd.DataFrame(rows)
    conn.register("_tmp_props", df)
    conn.execute(
        """
        INSERT INTO fact_historical_prop_odds
        SELECT
            game_date, home_team, away_team, player_name, player_id,
            market, description, line, over_price, under_price,
            bookmaker, snapshot_time, source
        FROM _tmp_props
        WHERE game_date IS NOT NULL AND player_name IS NOT NULL
        """
    )
    conn.unregister("_tmp_props")
    return len(df)


def _already_have(
    conn: duckdb.DuckDBPyConnection,
    game_date: str,
    market: str,
) -> bool:
    try:
        result = conn.execute(
            "SELECT 1 FROM fact_historical_prop_odds WHERE game_date = ? AND market = ? LIMIT 1",
            [game_date, market],
        ).fetchone()
        return result is not None
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def fetch_props_date_range(
    api_key: str,
    conn: duckdb.DuckDBPyConnection,
    name_map: dict[str, int],
    markets: list[str],
    start: date,
    end: date,
    bookmakers: str | None,
    force: bool = False,
) -> int:
    total = 0
    cur = start
    while cur <= end:
        date_str = cur.isoformat()
        snapshot_dt = f"{date_str}T16:00:00Z"

        for market in markets:
            if not force and _already_have(conn, date_str, market):
                continue

            events = _fetch_prop_snapshot(
                api_key, snapshot_dt, market,
                bookmakers=bookmakers,
            )
            if not events:
                continue

            rows = _parse_prop_events(events, market, snapshot_dt)
            _resolve_player_ids(rows, name_map)
            n = _write_props(conn, rows)
            total += n
            if n:
                print(f"  {date_str} {market} → {n} rows")

        cur += timedelta(days=1)
    return total


# ---------------------------------------------------------------------------
# Implied probability helpers (exposed for track_outcomes.py)
# ---------------------------------------------------------------------------

def get_prop_line_for_player(
    conn: duckdb.DuckDBPyConnection,
    player_name: str,
    game_date: str,
    market: str,
    bookmakers: list[str] | None = None,
) -> dict[str, Any] | None:
    """
    Look up the pre-game odds for a player's prop on a specific date.
    Returns {'line': float, 'over_price': int, 'under_price': int, 'implied_over_prob': float}
    or None if not found.
    """
    bm_filter = ""
    params: list[Any] = [player_name.lower(), game_date, market]
    if bookmakers:
        placeholders = ", ".join("?" * len(bookmakers))
        bm_filter = f"AND lower(bookmaker) IN ({placeholders})"
        params.extend(b.lower() for b in bookmakers)

    try:
        row = conn.execute(
            f"""
            SELECT line, over_price, under_price
            FROM fact_historical_prop_odds
            WHERE lower(player_name) = lower(?)
              AND game_date = ?
              AND market = ?
              {bm_filter}
            ORDER BY bookmaker
            LIMIT 1
            """,
            params,
        ).fetchone()
        if not row:
            return None
        line, op, up = row
        implied_p = None
        if op is not None:
            if op > 0:
                implied_p = round(100 / (op + 100), 4)
            else:
                implied_p = round(abs(op) / (abs(op) + 100), 4)
        return {
            "line":             line,
            "over_price":       op,
            "under_price":      up,
            "implied_over_prob": implied_p,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch historical MLB player prop odds (The Odds API)")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--start", default=None,
                   help=f"Start date YYYY-MM-DD (default: {_PROPS_EARLIEST})")
    p.add_argument("--end", default=None,
                   help="End date YYYY-MM-DD (default: yesterday)")
    p.add_argument("--markets", nargs="+", default=None,
                   help=f"Prop markets to fetch (default: all {len(_ALL_PROP_MARKETS)} markets)")
    p.add_argument("--bookmakers", default=None,
                   help="Comma-separated bookmakers (default: all US books)")
    p.add_argument("--force", action="store_true",
                   help="Re-fetch even if date+market already in DB")
    p.add_argument("--no-alternates", action="store_true",
                   help="Skip alternate-line markets (saves API credits)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    api_key = os.getenv("ODDS_API_KEY")
    if not api_key:
        print("[hist-props] ODDS_API_KEY not set.")
        print("[hist-props] Historical player props require a paid The Odds API plan.")
        print("[hist-props] Set ODDS_API_KEY and ensure your plan includes historical data.")
        return

    if not db_path.exists():
        print(f"[hist-props] DB not found: {db_path}")
        return

    start = date.fromisoformat(args.start) if args.start else _PROPS_EARLIEST
    end   = date.fromisoformat(args.end)   if args.end   else date.today() - timedelta(days=1)

    if start < _PROPS_EARLIEST:
        print(f"[hist-props] Note: The Odds API has prop data from {_PROPS_EARLIEST} onward.")
        print(f"[hist-props] Adjusting start date from {start} to {_PROPS_EARLIEST}.")
        start = _PROPS_EARLIEST

    if args.markets:
        markets = args.markets
    elif args.no_alternates:
        markets = _BATTER_MARKETS + _PITCHER_MARKETS
    else:
        markets = _ALL_PROP_MARKETS
    bookmakers = args.bookmakers  # None = all US books

    conn = duckdb.connect(str(db_path))
    conn.execute(_CREATE_HIST_PROPS)
    conn.execute(_CREATE_HIST_PROPS_IDX)
    conn.execute(_CREATE_HIST_PROPS_PLAYER_IDX)

    name_map = _build_name_map(conn)
    print(f"[hist-props] player name map: {len(name_map)} players")
    print(f"[hist-props] fetching {len(markets)} markets from {start} to {end}")
    print(f"[hist-props] markets: {markets}")

    total = fetch_props_date_range(
        api_key, conn, name_map, markets, start, end,
        bookmakers=bookmakers,
        force=args.force,
    )

    conn.commit()
    print(f"\n[hist-props] done — {total} rows written")

    try:
        count = conn.execute("SELECT count(*) FROM fact_historical_prop_odds").fetchone()[0]
        print(f"[hist-props] total rows in table: {count:,}")
    except Exception:
        pass
    conn.close()


if __name__ == "__main__":
    main()
