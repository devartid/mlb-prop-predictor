"""
ingest_actionnetwork.py
=======================
Scrape MLB game odds + sharp money data from ActionNetwork.

Data available (no auth required):
  - Moneyline, spread, total per sportsbook
  - Tickets % and Money % per side  ← sharp money indicator
    (when money% >> tickets%, sharp/large bettors are one-sided)

Architecture:
  ActionNetwork is a Next.js app. All odds + betting % data is embedded
  in __NEXT_DATA__ on the main /mlb/odds page, accessible by ?date=.
  No Playwright or API key needed.

Outputs (DuckDB):
  fact_an_game_odds — one row per game × book × market type
  Columns include: ml_home, ml_away, total, spread,
                   home_tickets_pct, away_tickets_pct,
                   home_money_pct, away_money_pct

Usage
-----
  python tools/ingest_actionnetwork.py                   # today + tomorrow
  python tools/ingest_actionnetwork.py --date 2025-09-01 # specific date
  python tools/ingest_actionnetwork.py --start 2023-04-01 --max-dates 100
  python tools/ingest_actionnetwork.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import requests

AN_PAGE_URL = "https://www.actionnetwork.com/mlb/odds"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}

# Book ID → name mapping
AN_BOOK_MAP: dict[int, str] = {
    15:   "draftkings",
    16:   "fanduel",
    3:    "betmgm",
    69:   "caesars",
    23:   "pointsbet",
    19:   "barstool",
    268:  "bet365",
    973:  "fanatics",
    276:  "hard_rock_bet",
    506:  "espnbet",
    30:   "pinnacle",
    68:   "betrivers",
    71:   "williamhill",
    79:   "unibet",
    2988: "fliff",
}

DDL = """
CREATE TABLE IF NOT EXISTS fact_an_game_odds (
    game_date        VARCHAR,
    an_game_id       INTEGER,
    away_team        VARCHAR,
    home_team        VARCHAR,
    game_time_utc    VARCHAR,
    book             VARCHAR,
    book_id          INTEGER,
    -- Moneyline
    away_ml          INTEGER,
    home_ml          INTEGER,
    -- Totals
    total_line       DOUBLE,
    over_odds        INTEGER,
    under_odds       INTEGER,
    -- Spread
    away_spread      DOUBLE,
    home_spread      DOUBLE,
    away_spread_odds INTEGER,
    home_spread_odds INTEGER,
    -- Sharp money signals (tickets = number of bets, money = dollar volume)
    away_tickets_pct DOUBLE,
    home_tickets_pct DOUBLE,
    away_money_pct   DOUBLE,
    home_money_pct   DOUBLE,
    -- Over/under betting %
    over_tickets_pct  DOUBLE,
    under_tickets_pct DOUBLE,
    over_money_pct    DOUBLE,
    under_money_pct   DOUBLE,
    scraped_at       VARCHAR
)
"""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _safe_int(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _safe_float(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _pct(bet_info: dict, side: str, field: str) -> float | None:
    """Extract tickets or money percentage. Returns 0–100 float or None."""
    try:
        return _safe_float(bet_info.get(field, {}).get("percent"))
    except Exception:
        return None


def _parse_ml_entries(entries: list[dict]) -> dict:
    """Extract moneyline + tickets/money % from a list of outcome entries."""
    out: dict[str, Any] = {}
    for e in entries:
        side = (e.get("side") or "").lower()
        bi   = e.get("bet_info") or {}
        if side == "home":
            out["home_ml"]          = _safe_int(e.get("odds"))
            out["home_tickets_pct"] = _pct(bi, side, "tickets")
            out["home_money_pct"]   = _pct(bi, side, "money")
        elif side == "away":
            out["away_ml"]          = _safe_int(e.get("odds"))
            out["away_tickets_pct"] = _pct(bi, side, "tickets")
            out["away_money_pct"]   = _pct(bi, side, "money")
    return out


def _parse_total_entries(entries: list[dict]) -> dict:
    """Extract total line + over/under tickets/money %."""
    out: dict[str, Any] = {}
    for e in entries:
        side = (e.get("side") or "").lower()
        bi   = e.get("bet_info") or {}
        val  = _safe_float(e.get("value"))
        if side == "over":
            out["total_line"]       = val
            out["over_odds"]        = _safe_int(e.get("odds"))
            out["over_tickets_pct"] = _pct(bi, side, "tickets")
            out["over_money_pct"]   = _pct(bi, side, "money")
        elif side == "under":
            out["under_odds"]        = _safe_int(e.get("odds"))
            out["under_tickets_pct"] = _pct(bi, side, "tickets")
            out["under_money_pct"]   = _pct(bi, side, "money")
    return out


def _parse_spread_entries(entries: list[dict]) -> dict:
    """Extract spread lines."""
    out: dict[str, Any] = {}
    for e in entries:
        side = (e.get("side") or "").lower()
        val  = _safe_float(e.get("value"))
        if side == "home":
            out["home_spread"]      = val
            out["home_spread_odds"] = _safe_int(e.get("odds"))
        elif side == "away":
            out["away_spread"]      = val
            out["away_spread_odds"] = _safe_int(e.get("odds"))
    return out


def parse_games(games: list[dict], game_date: str, scraped_at: str) -> list[dict]:
    """Flatten all game × book odds into records."""
    records = []

    for g in games:
        gid    = g.get("id")
        teams  = g.get("teams") or []
        home   = next((t for t in teams if t.get("is_home")), None) or {}
        away   = next((t for t in teams if not t.get("is_home")), None) or {}
        # Fallback: first/second team
        if not home and len(teams) >= 2:
            home, away = teams[1], teams[0]

        home_name = home.get("full_name") or home.get("name") or ""
        away_name = away.get("full_name") or away.get("name") or ""
        game_time = g.get("start_time") or g.get("scheduled") or ""

        markets_by_book = g.get("markets") or {}

        for book_id_str, book_data in markets_by_book.items():
            try:
                book_id = int(book_id_str)
            except ValueError:
                continue
            book_name = AN_BOOK_MAP.get(book_id, f"book_{book_id}")

            event = book_data.get("event") or {}

            ml_data     = _parse_ml_entries(event.get("moneyline") or [])
            total_data  = _parse_total_entries(event.get("total") or [])
            spread_data = _parse_spread_entries(event.get("spread") or [])

            # Only store if we have at least a moneyline
            if not ml_data.get("home_ml") and not ml_data.get("away_ml"):
                continue

            rec = {
                "game_date":     game_date,
                "an_game_id":    gid,
                "away_team":     away_name,
                "home_team":     home_name,
                "game_time_utc": game_time,
                "book":          book_name,
                "book_id":       book_id,
                **ml_data,
                **total_data,
                **spread_data,
                "scraped_at":    scraped_at,
            }
            # Fill missing keys with None
            for col in (
                "away_ml", "home_ml", "total_line", "over_odds", "under_odds",
                "away_spread", "home_spread", "away_spread_odds", "home_spread_odds",
                "away_tickets_pct", "home_tickets_pct", "away_money_pct", "home_money_pct",
                "over_tickets_pct", "under_tickets_pct", "over_money_pct", "under_money_pct",
            ):
                rec.setdefault(col, None)

            records.append(rec)

    return records


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def fetch_date(session: requests.Session, target_date: date) -> list[dict]:
    """Scrape AN for one date. Returns flat game-book rows."""
    ds = target_date.isoformat()
    try:
        resp = session.get(
            AN_PAGE_URL,
            params={"date": ds},
            headers=HEADERS,
            timeout=20,
        )
        if resp.status_code != 200:
            print(f"  HTTP {resp.status_code} for {ds}")
            return []
        html = resp.text
    except Exception as e:
        print(f"  fetch error for {ds}: {e}")
        return []

    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.DOTALL)
    if not m:
        print(f"  no __NEXT_DATA__ for {ds}")
        return []

    try:
        data  = json.loads(m.group(1))
        games = data["props"]["pageProps"]["scoreboardResponse"]["games"]
    except (KeyError, json.JSONDecodeError) as e:
        print(f"  parse error for {ds}: {e}")
        return []

    scraped_at = datetime.utcnow().isoformat()
    records = parse_games(games, ds, scraped_at)
    return records


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _existing_dates(conn: duckdb.DuckDBPyConnection) -> set[str]:
    try:
        rows = conn.execute("SELECT DISTINCT game_date FROM fact_an_game_odds").fetchall()
        return {r[0] for r in rows}
    except Exception:
        return set()


def _upsert(conn: duckdb.DuckDBPyConnection, records: list[dict]) -> int:
    if not records:
        return 0
    import pandas as pd
    df = pd.DataFrame(records)
    dates = df["game_date"].unique().tolist()
    for d in dates:
        conn.execute("DELETE FROM fact_an_game_odds WHERE game_date = ?", [d])
    conn.execute("INSERT INTO fact_an_game_odds SELECT * FROM df")
    return len(records)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrape ActionNetwork MLB odds + sharp money data")
    p.add_argument("--db-path",   default="data/baseball.duckdb")
    p.add_argument("--date",      default=None, help="Single date YYYY-MM-DD")
    p.add_argument("--start",     default=None, help="Start date for range scrape")
    p.add_argument("--end",       default=None, help="End date (default: yesterday)")
    p.add_argument("--max-dates", type=int, default=None, help="Max new dates per run")
    p.add_argument("--delay",     type=float, default=1.2, help="Seconds between requests")
    p.add_argument("--dry-run",   action="store_true")
    p.add_argument("--force",     action="store_true", help="Re-scrape already-stored dates")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root    = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[an] DB not found: {db_path}")
        return

    conn = duckdb.connect(str(db_path))
    conn.execute(DDL)

    existing = set() if args.force else _existing_dates(conn)
    print(f"[an] Already stored: {len(existing)} dates")

    # Build date list
    if args.date:
        dates_to_fetch = [date.fromisoformat(args.date)]
    else:
        yesterday  = date.today() - timedelta(days=1)
        tomorrow   = date.today() + timedelta(days=1)
        end_date   = date.fromisoformat(args.end) if args.end else tomorrow

        if args.start:
            start_date = date.fromisoformat(args.start)
        else:
            # Auto: earliest game in DB or 2021
            try:
                row = conn.execute(
                    "SELECT MIN(game_date) FROM fact_player_game_batting WHERE game_date >= '2021-01-01'"
                ).fetchone()
                start_date = date.fromisoformat(row[0][:10]) if row and row[0] else date(2021, 4, 1)
            except Exception:
                start_date = date(2021, 4, 1)

        dates_to_fetch = []
        cur = start_date
        while cur <= end_date:
            # MLB season Apr–Oct + late March opening day
            if cur.month in (4, 5, 6, 7, 8, 9, 10) or (cur.month == 3 and cur.day >= 20):
                ds = cur.isoformat()
                if ds not in existing:
                    dates_to_fetch.append(cur)
            cur += timedelta(days=1)

    if args.max_dates:
        dates_to_fetch = dates_to_fetch[:args.max_dates]

    print(f"[an] Dates to scrape: {len(dates_to_fetch)}")
    if not dates_to_fetch:
        print("[an] Nothing to do.")
        conn.close()
        return

    session  = requests.Session()
    total_rows  = 0
    total_dates = 0

    for i, d in enumerate(dates_to_fetch):
        print(f"[an] {d.isoformat()} ({i+1}/{len(dates_to_fetch)})", end="  ")
        records = fetch_date(session, d)

        n_games = len({r["an_game_id"] for r in records})
        print(f"{n_games} games, {len(records)} book rows", end="")

        if records and not args.dry_run:
            n = _upsert(conn, records)
            print(f" → saved {n}")
            total_rows  += n
            total_dates += 1
        elif records and args.dry_run:
            print()
            for r in records[:3]:
                ml_str    = f"ML {r['away_ml']}/{r['home_ml']}"
                total_str = f"O/U {r['total_line']}" if r.get("total_line") else ""
                money_str = (
                    f"money {r['away_money_pct']}%/{r['home_money_pct']}%"
                    if r.get("away_money_pct") is not None else ""
                )
                print(f"    {r['away_team']} @ {r['home_team']} | {r['book']} | {ml_str} {total_str} {money_str}")
        else:
            print(" (no data)")

        if i < len(dates_to_fetch) - 1:
            time.sleep(args.delay)

    conn.close()
    print(f"\n[an] Done — {total_rows} rows across {total_dates} dates → fact_an_game_odds")


if __name__ == "__main__":
    main()
