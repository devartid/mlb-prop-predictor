"""
ingest_sbr_odds.py
==================
Scrape historical MLB game odds (moneyline, spread, total) from
SportsbookReview.com and store in fact_sbr_game_odds.

Iterates backwards from yesterday through all available history,
skipping dates already in the DB (incremental).

Usage
-----
  python tools/ingest_sbr_odds.py                        # scrape all missing dates
  python tools/ingest_sbr_odds.py --start 2024-04-01     # start from a specific date
  python tools/ingest_sbr_odds.py --max-dates 30          # limit to 30 new dates
  python tools/ingest_sbr_odds.py --dry-run               # print without saving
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

# Preferred sportsbooks in priority order (first available wins for consensus line)
PREFERRED_BOOKS = [
    "draftkings", "fanduel", "betmgm", "caesars", "pointsbet",
    "betrivers", "williamhill", "pinnacle", "thrillzz", "novig",
]

BASE_URL = "https://www.sportsbookreview.com/betting-odds/mlb-baseball/?date={date}"
TOTALS_URL = "https://www.sportsbookreview.com/betting-odds/mlb-baseball/totals/?date={date}"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.sportsbookreview.com/",
}

DDL = """
CREATE TABLE IF NOT EXISTS fact_sbr_game_odds (
    game_date       VARCHAR,
    sbr_game_id     INTEGER,
    away_team       VARCHAR,
    home_team       VARCHAR,
    away_starter    VARCHAR,
    home_starter    VARCHAR,
    venue           VARCHAR,
    away_score      INTEGER,
    home_score      INTEGER,
    -- Consensus / best-available line
    book            VARCHAR,
    away_ml         INTEGER,
    home_ml         INTEGER,
    total_line      DOUBLE,
    over_odds       INTEGER,
    under_odds      INTEGER,
    away_spread     DOUBLE,
    home_spread     DOUBLE,
    away_spread_odds INTEGER,
    home_spread_odds INTEGER,
    -- Opening line (same book)
    open_away_ml    INTEGER,
    open_home_ml    INTEGER,
    open_total      DOUBLE,
    scraped_at      VARCHAR
)
"""


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _extract_json_from_html(html: str) -> dict | None:
    """Pull the Next.js page props JSON out of the largest script tag."""
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL)
    for s in scripts:
        s = s.strip()
        if s.startswith("{") and "gameRows" in s:
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                pass
    return None


def _best_odds_view(odds_views: list, line_type: str = "money_line") -> dict | None:
    """Pick the best available odds view by preferred sportsbook."""
    # Index by lowercase sportsbook name
    by_book = {}
    for ov in (odds_views or []):
        if ov is None:
            continue
        book = (ov.get("sportsbook") or "").lower()
        by_book[book] = ov

    for pref in PREFERRED_BOOKS:
        if pref in by_book:
            return by_book[pref]

    # Fallback: first non-null
    for ov in (odds_views or []):
        if ov is not None:
            return ov
    return None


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


def parse_game_rows(
    ml_rows: list[dict],
    totals_rows: list[dict] | None = None,
) -> list[dict]:
    """Parse game rows from SBR JSON into flat dicts."""
    # Build totals lookup by sbr_game_id
    totals_by_id: dict[int, dict] = {}
    if totals_rows:
        for row in totals_rows:
            gv = row.get("gameView", {})
            gid = gv.get("gameId")
            if gid:
                best = _best_odds_view(row.get("oddsViews", []))
                if best:
                    cl = best.get("currentLine") or {}
                    ol = best.get("openingLine") or {}
                    totals_by_id[gid] = {
                        "total_line":     _safe_float(cl.get("total")),
                        "over_odds":      _safe_int(cl.get("overOdds")),
                        "under_odds":     _safe_int(cl.get("underOdds")),
                        "away_spread":    _safe_float(cl.get("awaySpread")),
                        "home_spread":    _safe_float(cl.get("homeSpread")),
                        "away_spread_odds": _safe_int(cl.get("awayOdds")),
                        "home_spread_odds": _safe_int(cl.get("homeOdds")),
                        "open_total":     _safe_float(ol.get("total")),
                    }

    records = []
    now = datetime.utcnow().isoformat()

    for row in ml_rows:
        gv = row.get("gameView", {})
        gid = gv.get("gameId")
        if not gid:
            continue

        away = gv.get("awayTeam", {})
        home = gv.get("homeTeam", {})
        start = gv.get("startDate", "")
        game_date = start[:10] if start else ""

        # Away/home starter names
        away_starter = (gv.get("awayStarter") or {}).get("name", "") if isinstance(gv.get("awayStarter"), dict) else str(gv.get("awayStarter") or "")
        home_starter = (gv.get("homeStarter") or {}).get("name", "") if isinstance(gv.get("homeStarter"), dict) else str(gv.get("homeStarter") or "")

        best_ml = _best_odds_view(row.get("oddsViews", []))
        if not best_ml:
            continue

        cl  = best_ml.get("currentLine") or {}
        ol  = best_ml.get("openingLine") or {}
        book = (best_ml.get("sportsbook") or "unknown").lower()

        tot = totals_by_id.get(gid, {})

        rec = {
            "game_date":        game_date,
            "sbr_game_id":      gid,
            "away_team":        away.get("fullName", away.get("name", "")),
            "home_team":        home.get("fullName", home.get("name", "")),
            "away_starter":     away_starter,
            "home_starter":     home_starter,
            "venue":            gv.get("venueName", ""),
            "away_score":       _safe_int(gv.get("awayTeamScore")),
            "home_score":       _safe_int(gv.get("homeTeamScore")),
            "book":             book,
            "away_ml":          _safe_int(cl.get("awayOdds")),
            "home_ml":          _safe_int(cl.get("homeOdds")),
            "total_line":       tot.get("total_line"),
            "over_odds":        tot.get("over_odds"),
            "under_odds":       tot.get("under_odds"),
            "away_spread":      tot.get("away_spread"),
            "home_spread":      tot.get("home_spread"),
            "away_spread_odds": tot.get("away_spread_odds"),
            "home_spread_odds": tot.get("home_spread_odds"),
            "open_away_ml":     _safe_int(ol.get("awayOdds")),
            "open_home_ml":     _safe_int(ol.get("homeOdds")),
            "open_total":       tot.get("open_total"),
            "scraped_at":       now,
        }
        records.append(rec)

    return records


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def fetch_date(
    session: requests.Session,
    target_date: date,
) -> list[dict]:
    """Fetch ML + totals for one date. Returns list of game record dicts."""
    ds = target_date.isoformat()

    def _get_rows(url: str) -> list[dict] | None:
        try:
            resp = session.get(url.format(date=ds), headers=HEADERS, timeout=20)
            if resp.status_code != 200:
                return None
            data = _extract_json_from_html(resp.text)
            if not data:
                return None
            tables = data.get("props", {}).get("pageProps", {}).get("oddsTables", [])
            if not tables:
                return None
            return tables[0].get("oddsTableModel", {}).get("gameRows", [])
        except Exception as e:
            print(f"  fetch error {url.format(date=ds)}: {e}")
            return None

    ml_rows = _get_rows(BASE_URL)
    if ml_rows is None:
        return []

    time.sleep(0.8)  # polite delay between the two page fetches
    totals_rows = _get_rows(TOTALS_URL)

    return parse_game_rows(ml_rows, totals_rows)


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _existing_dates(conn: duckdb.DuckDBPyConnection) -> set[str]:
    try:
        rows = conn.execute("SELECT DISTINCT game_date FROM fact_sbr_game_odds").fetchall()
        return {r[0] for r in rows}
    except Exception:
        return set()


def _upsert_records(conn: duckdb.DuckDBPyConnection, records: list[dict]) -> int:
    if not records:
        return 0
    import pandas as pd
    df = pd.DataFrame(records)
    # Delete existing rows for these dates then reinsert
    dates = df["game_date"].unique().tolist()
    for d in dates:
        conn.execute("DELETE FROM fact_sbr_game_odds WHERE game_date = ?", [d])
    conn.execute("INSERT INTO fact_sbr_game_odds SELECT * FROM df")
    return len(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrape SBR historical MLB odds")
    p.add_argument("--db-path",    default="data/baseball.duckdb")
    p.add_argument("--start",      default=None, help="Start date YYYY-MM-DD (default: auto from DB)")
    p.add_argument("--end",        default=None, help="End date YYYY-MM-DD (default: yesterday)")
    p.add_argument("--max-dates",  type=int, default=None, help="Max new dates to scrape per run")
    p.add_argument("--delay",      type=float, default=1.5, help="Seconds between date requests (default: 1.5)")
    p.add_argument("--dry-run",    action="store_true", help="Print results without saving")
    p.add_argument("--force",      action="store_true", help="Re-scrape dates already in DB")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root    = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[sbr] DB not found: {db_path}")
        return

    conn = duckdb.connect(str(db_path))
    conn.execute(DDL)

    existing = set() if args.force else _existing_dates(conn)
    print(f"[sbr] Already scraped: {len(existing)} dates")

    # Determine date range
    yesterday = date.today() - timedelta(days=1)
    end_date  = date.fromisoformat(args.end) if args.end else yesterday

    if args.start:
        start_date = date.fromisoformat(args.start)
    else:
        # Auto: earliest game in our DB or MLB statcast era
        try:
            row = conn.execute(
                "SELECT MIN(game_date) FROM fact_player_game_batting WHERE game_date >= '2016-01-01'"
            ).fetchone()
            start_date = date.fromisoformat(row[0][:10]) if row and row[0] else date(2016, 3, 1)
        except Exception:
            start_date = date(2016, 3, 1)

    # Build list of dates to fetch (skip existing, skip off-season months)
    all_dates = []
    cur = start_date
    while cur <= end_date:
        # MLB season roughly April–October
        if cur.month in (4, 5, 6, 7, 8, 9, 10) or (cur.month == 3 and cur.day >= 20):
            ds = cur.isoformat()
            if ds not in existing:
                all_dates.append(cur)
        cur += timedelta(days=1)

    if args.max_dates:
        all_dates = all_dates[:args.max_dates]

    print(f"[sbr] Dates to scrape: {len(all_dates)}  ({start_date} → {end_date})")
    if not all_dates:
        print("[sbr] Nothing to do.")
        conn.close()
        return

    session = requests.Session()
    total_games = 0
    total_dates = 0

    for i, d in enumerate(all_dates):
        print(f"[sbr] {d.isoformat()} ({i+1}/{len(all_dates)})", end="  ")
        records = fetch_date(session, d)
        print(f"{len(records)} games", end="")

        if records and not args.dry_run:
            n = _upsert_records(conn, records)
            print(f" → saved {n} rows")
            total_games += n
            total_dates += 1
        elif records:
            for r in records[:3]:
                print(f"\n    {r['away_team']} @ {r['home_team']}  ML: {r['away_ml']}/{r['home_ml']}  O/U: {r['total_line']}")
            print()
        else:
            print(" (no data)")

        if i < len(all_dates) - 1:
            time.sleep(args.delay)

    conn.close()
    print(f"\n[sbr] Done — {total_games} game rows across {total_dates} dates saved to fact_sbr_game_odds")


if __name__ == "__main__":
    main()
