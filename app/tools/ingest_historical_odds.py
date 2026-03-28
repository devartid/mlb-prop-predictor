"""
ingest_historical_odds.py
=========================
Fetches historical MLB team-level betting lines (moneyline, run-line/spread,
over/under total) from two sources:

  Source A — The Odds API historical endpoint  (best quality, requires paid plan)
    API key set via ODDS_API_KEY env var.
    Endpoint: GET /v4/historical/sports/baseball_mlb/odds
    Covers moneyline, spreads, totals from ~2019 onward.
    Player props are in ingest_historical_props.py.

  Source B — sportsoddshistory.com  (free, HTML table scraper)
    Covers moneyline + totals from ~2010 onward.
    No API key required.
    Run-line not available; only open/close moneylines and totals.

The two sources are complementary:
  - Use Source B for 2016–2021 moneylines when no API key is available.
  - Use Source A for higher-quality, multi-book data from 2021 onward.

Writes:
  fact_historical_odds  — one row per (game_date, home_team, away_team,
                           market, bookmaker) with lines + prices

Usage:
  python tools/ingest_historical_odds.py                  # auto: API if key, else scrape
  python tools/ingest_historical_odds.py --source api     # API only
  python tools/ingest_historical_odds.py --source scrape  # scraper only
  python tools/ingest_historical_odds.py --seasons 2022 2023 2024
  python tools/ingest_historical_odds.py --start-date 2024-04-01 --end-date 2024-09-30
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import ssl
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

_ODDS_API_BASE = "https://api.the-odds-api.com/v4"
_SOHS_BASE = "https://www.sportsoddshistory.com"
_SLEEP = 0.5

try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = None


# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_CREATE_HIST_ODDS = """
CREATE TABLE IF NOT EXISTS fact_historical_odds (
    game_date       TEXT   NOT NULL,
    home_team       TEXT   NOT NULL,
    away_team       TEXT   NOT NULL,
    market          TEXT   NOT NULL,   -- 'h2h' | 'spreads' | 'totals'
    bookmaker       TEXT   NOT NULL,   -- 'draftkings' | 'fanduel' | 'pinnacle' | 'consensus' | ...
    home_price      INTEGER,           -- American odds (h2h: home win; spreads: home cover)
    away_price      INTEGER,           -- American odds (h2h: away win; spreads: away cover)
    spread_line     DOUBLE,            -- Run-line value (e.g. -1.5 for home favourite)
    total_line      DOUBLE,            -- Over/under total runs
    over_price      INTEGER,           -- American odds on the over
    under_price     INTEGER,           -- American odds on the under
    is_open         INTEGER,           -- 1 = opening line, 0 = closing line
    snapshot_time   TEXT,              -- UTC ISO when snapshot was taken
    source          TEXT               -- 'the_odds_api' | 'sportsoddshistory'
);
"""

_CREATE_HIST_ODDS_IDX = """
CREATE INDEX IF NOT EXISTS idx_hist_odds_date
ON fact_historical_odds (game_date);
"""


# ---------------------------------------------------------------------------
# Team name normalisation (maps sportsoddshistory names → standard MLB names)
# ---------------------------------------------------------------------------

_TEAM_NAME_MAP: dict[str, str] = {
    "arizona":         "Arizona Diamondbacks",
    "diamondbacks":    "Arizona Diamondbacks",
    "atlanta":         "Atlanta Braves",
    "braves":          "Atlanta Braves",
    "baltimore":       "Baltimore Orioles",
    "orioles":         "Baltimore Orioles",
    "boston":          "Boston Red Sox",
    "red sox":         "Boston Red Sox",
    "chicago cubs":    "Chicago Cubs",
    "cubs":            "Chicago Cubs",
    "chicago white":   "Chicago White Sox",
    "white sox":       "Chicago White Sox",
    "cincinnati":      "Cincinnati Reds",
    "reds":            "Cincinnati Reds",
    "cleveland":       "Cleveland Guardians",
    "guardians":       "Cleveland Guardians",
    "colorado":        "Colorado Rockies",
    "rockies":         "Colorado Rockies",
    "detroit":         "Detroit Tigers",
    "tigers":          "Detroit Tigers",
    "houston":         "Houston Astros",
    "astros":          "Houston Astros",
    "kansas city":     "Kansas City Royals",
    "royals":          "Kansas City Royals",
    "los angeles angels": "Los Angeles Angels",
    "angels":          "Los Angeles Angels",
    "los angeles dodgers": "Los Angeles Dodgers",
    "dodgers":         "Los Angeles Dodgers",
    "miami":           "Miami Marlins",
    "marlins":         "Miami Marlins",
    "milwaukee":       "Milwaukee Brewers",
    "brewers":         "Milwaukee Brewers",
    "minnesota":       "Minnesota Twins",
    "twins":           "Minnesota Twins",
    "new york mets":   "New York Mets",
    "mets":            "New York Mets",
    "new york yankees": "New York Yankees",
    "yankees":         "New York Yankees",
    "oakland":         "Oakland Athletics",
    "athletics":       "Oakland Athletics",
    "philadelphia":    "Philadelphia Phillies",
    "phillies":        "Philadelphia Phillies",
    "pittsburgh":      "Pittsburgh Pirates",
    "pirates":         "Pittsburgh Pirates",
    "san diego":       "San Diego Padres",
    "padres":          "San Diego Padres",
    "san francisco":   "San Francisco Giants",
    "giants":          "San Francisco Giants",
    "seattle":         "Seattle Mariners",
    "mariners":        "Seattle Mariners",
    "st. louis":       "St. Louis Cardinals",
    "cardinals":       "St. Louis Cardinals",
    "tampa bay":       "Tampa Bay Rays",
    "rays":            "Tampa Bay Rays",
    "texas":           "Texas Rangers",
    "rangers":         "Texas Rangers",
    "toronto":         "Toronto Blue Jays",
    "blue jays":       "Toronto Blue Jays",
    "washington":      "Washington Nationals",
    "nationals":       "Washington Nationals",
}


def _normalise_team(raw: str) -> str:
    cleaned = html.unescape(raw).strip().lower()
    for key, val in _TEAM_NAME_MAP.items():
        if key in cleaned:
            return val
    return raw.strip().title()


# ---------------------------------------------------------------------------
# American odds helpers
# ---------------------------------------------------------------------------

def _implied_prob(american_odds: int) -> float:
    """Convert American odds to implied probability (raw, no vig removal)."""
    if american_odds > 0:
        return 100 / (american_odds + 100)
    return abs(american_odds) / (abs(american_odds) + 100)


def _american_to_int(s: str | None) -> int | None:
    if s is None:
        return None
    s = s.strip().replace("+", "").replace("−", "-").replace("–", "-")
    try:
        return int(s)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Source A: The Odds API historical endpoint
# ---------------------------------------------------------------------------

def _api_get(path: str, params: dict[str, Any]) -> Any:
    url = f"{_ODDS_API_BASE}/{path}?{urllib.parse.urlencode(params)}"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "baseball-model/1.0", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=30) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"  [hist-odds/api] request failed: {e}")
        return None


def _fetch_api_snapshot(
    api_key: str,
    snapshot_dt: str,
    markets: str = "h2h,spreads,totals",
    regions: str = "us",
    bookmakers: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch one historical snapshot from The Odds API."""
    time.sleep(_SLEEP)
    params: dict[str, Any] = {
        "apiKey":     api_key,
        "date":       snapshot_dt,       # ISO 8601 UTC e.g. "2024-04-15T17:00:00Z"
        "regions":    regions,
        "markets":    markets,
        "oddsFormat": "american",
        "dateFormat": "iso",
    }
    if bookmakers:
        params["bookmakers"] = bookmakers
    data = _api_get("historical/sports/baseball_mlb/odds", params)
    if data is None:
        return []
    return data.get("data", [])


def _parse_api_events(events: list[dict], snapshot_time: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ev in events:
        game_date = ev.get("commence_time", "")[:10]
        home_team = ev.get("home_team", "")
        away_team = ev.get("away_team", "")

        for bm in ev.get("bookmakers", []):
            book_key = bm.get("key", "unknown")
            for mkt in bm.get("markets", []):
                mkt_key = mkt.get("key", "")
                outcomes = {o["name"]: o["price"] for o in mkt.get("outcomes", []) if "name" in o and "price" in o}

                if mkt_key == "h2h":
                    rows.append({
                        "game_date":    game_date,
                        "home_team":    home_team,
                        "away_team":    away_team,
                        "market":       "h2h",
                        "bookmaker":    book_key,
                        "home_price":   outcomes.get(home_team),
                        "away_price":   outcomes.get(away_team),
                        "spread_line":  None,
                        "total_line":   None,
                        "over_price":   None,
                        "under_price":  None,
                        "is_open":      0,
                        "snapshot_time": snapshot_time,
                        "source":       "the_odds_api",
                    })
                elif mkt_key == "spreads":
                    home_outcome = next((o for o in mkt.get("outcomes", []) if o.get("name") == home_team), None)
                    away_outcome = next((o for o in mkt.get("outcomes", []) if o.get("name") == away_team), None)
                    rows.append({
                        "game_date":    game_date,
                        "home_team":    home_team,
                        "away_team":    away_team,
                        "market":       "spreads",
                        "bookmaker":    book_key,
                        "home_price":   home_outcome.get("price") if home_outcome else None,
                        "away_price":   away_outcome.get("price") if away_outcome else None,
                        "spread_line":  home_outcome.get("point") if home_outcome else None,
                        "total_line":   None,
                        "over_price":   None,
                        "under_price":  None,
                        "is_open":      0,
                        "snapshot_time": snapshot_time,
                        "source":       "the_odds_api",
                    })
                elif mkt_key == "totals":
                    over_o  = next((o for o in mkt.get("outcomes", []) if o.get("name", "").lower() == "over"), None)
                    under_o = next((o for o in mkt.get("outcomes", []) if o.get("name", "").lower() == "under"), None)
                    rows.append({
                        "game_date":    game_date,
                        "home_team":    home_team,
                        "away_team":    away_team,
                        "market":       "totals",
                        "bookmaker":    book_key,
                        "home_price":   None,
                        "away_price":   None,
                        "spread_line":  None,
                        "total_line":   over_o.get("point") if over_o else None,
                        "over_price":   over_o.get("price") if over_o else None,
                        "under_price":  under_o.get("price") if under_o else None,
                        "is_open":      0,
                        "snapshot_time": snapshot_time,
                        "source":       "the_odds_api",
                    })
    return rows


def fetch_api_date_range(
    api_key: str,
    start_date: date,
    end_date: date,
    markets: str = "h2h,spreads,totals",
    regions: str = "us",
) -> list[dict[str, Any]]:
    """Iterate game dates and fetch a noon-ET (16:00 UTC) pre-game snapshot."""
    rows: list[dict[str, Any]] = []
    cur = start_date
    while cur <= end_date:
        snapshot_dt = f"{cur.isoformat()}T16:00:00Z"
        print(f"  [hist-odds/api] fetching {cur.isoformat()} ...")
        events = _fetch_api_snapshot(api_key, snapshot_dt, markets=markets, regions=regions)
        if events:
            batch = _parse_api_events(events, snapshot_dt)
            rows.extend(batch)
            print(f"    → {len(batch)} market rows")
        cur += timedelta(days=1)
    return rows


# ---------------------------------------------------------------------------
# Source B: sportsoddshistory.com HTML scraper
# ---------------------------------------------------------------------------

def _sohs_fetch_year(year: int) -> str:
    """Fetch HTML for a full season from sportsoddshistory.com."""
    time.sleep(_SLEEP)
    url = f"{_SOHS_BASE}/mlb-odds/?y={year}&t=reg&o=t"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
            },
        )
        with urllib.request.urlopen(req, context=_SSL_CTX, timeout=30) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"  [hist-odds/scrape] failed to fetch {year}: {e}")
        return ""


def _sohs_parse_html(html_text: str, year: int) -> list[dict[str, Any]]:
    """
    Parse the HTML table from sportsoddshistory.com.

    The page renders a table with columns roughly:
      Date | Home Team | Away Team | Score | Open ML Home | Close ML Home |
      Open ML Away | Close ML Away | Open Total | Close Total | Result

    Column order can vary; we do our best with regex + heuristics.
    """
    rows: list[dict[str, Any]] = []
    if not html_text:
        return rows

    # Extract all <tr> rows from the main data table
    # Look for table rows containing date patterns (M/D or MM/DD)
    date_pattern = re.compile(r"\b(\d{1,2})/(\d{1,2})\b")
    odds_pattern  = re.compile(r"([+-]?\d{3,4})")

    # Strip HTML tags
    clean = re.sub(r"<[^>]+>", " ", html_text)
    clean = re.sub(r"&nbsp;", " ", clean)
    clean = re.sub(r"\s+", " ", clean)

    # Find table rows by looking for patterns like "4/1 Houston Astros ... -150 +130"
    # Each row typically: date | home | away | score | odds...
    # Split on date boundaries
    # Match lines that start with a date like "4/1" or "9/28"
    row_re = re.compile(
        r"(?:^|\s)(\d{1,2}/\d{1,2})\s+"  # date
        r"([A-Za-z .']+?)\s+"              # home team (rough)
        r"([A-Za-z .']+?)\s+"              # away team (rough)
        r"[\d\-]+\s+"                      # score
        r"([+-]?\d{3,4})\s+"               # open ML home
        r"([+-]?\d{3,4})\s+"               # close ML home
        r"([+-]?\d{3,4})\s+"               # open ML away
        r"([+-]?\d{3,4})\s+"               # close ML away
        r"([\d.]+)\s+"                     # open total
        r"([\d.]+)",                       # close total
        re.MULTILINE,
    )

    for m in row_re.finditer(clean):
        try:
            date_str, home_raw, away_raw, open_home, close_home, open_away, close_away, open_tot, close_tot = m.groups()
            month_str, day_str = date_str.split("/")
            game_date = f"{year}-{int(month_str):02d}-{int(day_str):02d}"
            home_team = _normalise_team(home_raw)
            away_team = _normalise_team(away_raw)

            # Open ML
            rows.append({
                "game_date":    game_date,
                "home_team":    home_team,
                "away_team":    away_team,
                "market":       "h2h",
                "bookmaker":    "consensus",
                "home_price":   _american_to_int(open_home),
                "away_price":   _american_to_int(open_away),
                "spread_line":  None,
                "total_line":   None,
                "over_price":   None,
                "under_price":  None,
                "is_open":      1,
                "snapshot_time": f"{game_date}T12:00:00Z",
                "source":       "sportsoddshistory",
            })
            # Close ML
            rows.append({
                "game_date":    game_date,
                "home_team":    home_team,
                "away_team":    away_team,
                "market":       "h2h",
                "bookmaker":    "consensus",
                "home_price":   _american_to_int(close_home),
                "away_price":   _american_to_int(close_away),
                "spread_line":  None,
                "total_line":   None,
                "over_price":   None,
                "under_price":  None,
                "is_open":      0,
                "snapshot_time": f"{game_date}T19:00:00Z",
                "source":       "sportsoddshistory",
            })
            # Totals
            for is_open, tot_val in [(1, open_tot), (0, close_tot)]:
                try:
                    total_f = float(tot_val)
                except ValueError:
                    continue
                rows.append({
                    "game_date":    game_date,
                    "home_team":    home_team,
                    "away_team":    away_team,
                    "market":       "totals",
                    "bookmaker":    "consensus",
                    "home_price":   None,
                    "away_price":   None,
                    "spread_line":  None,
                    "total_line":   total_f,
                    "over_price":   -110,
                    "under_price":  -110,
                    "is_open":      is_open,
                    "snapshot_time": f"{game_date}T{'12:00:00' if is_open else '19:00:00'}Z",
                    "source":       "sportsoddshistory",
                })
        except (ValueError, IndexError):
            continue

    return rows


def fetch_scrape_seasons(seasons: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year in seasons:
        print(f"  [hist-odds/scrape] scraping {year} ...")
        html_text = _sohs_fetch_year(year)
        batch = _sohs_parse_html(html_text, year)
        print(f"    → {len(batch)} rows parsed")
        rows.extend(batch)
    return rows


# ---------------------------------------------------------------------------
# Write to DuckDB
# ---------------------------------------------------------------------------

def _write_odds(conn: duckdb.DuckDBPyConnection, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0

    import pandas as pd
    df = pd.DataFrame(rows)

    conn.register("_tmp_odds", df)
    conn.execute(
        """
        INSERT INTO fact_historical_odds
        SELECT
            game_date, home_team, away_team, market, bookmaker,
            home_price, away_price, spread_line, total_line,
            over_price, under_price, is_open, snapshot_time, source
        FROM _tmp_odds
        WHERE game_date IS NOT NULL
          AND home_team IS NOT NULL
          AND away_team IS NOT NULL
        """
    )
    conn.unregister("_tmp_odds")
    return len(df)


def _already_have_date(conn: duckdb.DuckDBPyConnection, game_date: str, source: str) -> bool:
    try:
        result = conn.execute(
            "SELECT 1 FROM fact_historical_odds WHERE game_date = ? AND source = ? LIMIT 1",
            [game_date, source],
        ).fetchone()
        return result is not None
    except Exception:
        return False


def _dates_in_range(start: date, end: date) -> list[date]:
    out = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur += timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch historical MLB betting lines")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--source", choices=["api", "scrape", "auto"], default="auto",
                   help="Data source: api=The Odds API historical (paid), "
                        "scrape=sportsoddshistory.com (free), auto=api if key else scrape")
    p.add_argument("--seasons", nargs="+", type=int, default=None,
                   help="Seasons to fetch (e.g. 2022 2023 2024). Default: 2016-current year")
    p.add_argument("--start-date", default=None, help="YYYY-MM-DD — for API source date range")
    p.add_argument("--end-date", default=None, help="YYYY-MM-DD — for API source date range")
    p.add_argument("--markets", default="h2h,spreads,totals",
                   help="Comma-separated markets for API source (default: h2h,spreads,totals)")
    p.add_argument("--regions", default="us", help="Bookmaker regions (default: us)")
    p.add_argument("--skip-existing", action="store_true", default=True,
                   help="Skip dates already in DB (default: True)")
    p.add_argument("--force", action="store_true",
                   help="Re-fetch even if date already in DB")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[hist-odds] DB not found: {db_path}")
        return

    api_key = os.getenv("ODDS_API_KEY")
    use_api = (args.source == "api") or (args.source == "auto" and api_key)
    use_scrape = (args.source == "scrape") or (args.source == "auto" and not api_key)

    conn = duckdb.connect(str(db_path))
    conn.execute(_CREATE_HIST_ODDS)
    conn.execute(_CREATE_HIST_ODDS_IDX)

    total_written = 0

    # ---- Source A: The Odds API historical ----
    if use_api and api_key:
        if args.start_date and args.end_date:
            start = date.fromisoformat(args.start_date)
            end   = date.fromisoformat(args.end_date)
        else:
            # Default: current season April–September
            current_year = date.today().year
            start = date(current_year, 4, 1)
            end   = min(date(current_year, 9, 30), date.today())

        dates_to_fetch = _dates_in_range(start, end)
        if not getattr(args, "force", False):
            dates_to_fetch = [
                d for d in dates_to_fetch
                if not _already_have_date(conn, d.isoformat(), "the_odds_api")
            ]

        print(f"[hist-odds/api] fetching {len(dates_to_fetch)} dates ({start} – {end})")
        for d in dates_to_fetch:
            snapshot_dt = f"{d.isoformat()}T16:00:00Z"
            events = _fetch_api_snapshot(api_key, snapshot_dt, markets=args.markets, regions=args.regions)
            if events:
                rows = _parse_api_events(events, snapshot_dt)
                n = _write_odds(conn, rows)
                total_written += n
                print(f"  {d.isoformat()} → {n} rows")
            else:
                print(f"  {d.isoformat()} → (no data)")
            time.sleep(_SLEEP)

    # ---- Source B: sportsoddshistory.com scraper ----
    if use_scrape:
        if args.seasons:
            seasons = args.seasons
        else:
            current_year = date.today().year
            seasons = list(range(2016, current_year + 1))

        # Skip seasons already fully scraped
        if not getattr(args, "force", False):
            seasons = [
                y for y in seasons
                if not _already_have_date(conn, f"{y}-09-01", "sportsoddshistory")
            ]

        if seasons:
            print(f"[hist-odds/scrape] fetching seasons: {seasons}")
            rows = fetch_scrape_seasons(seasons)
            n = _write_odds(conn, rows)
            total_written += n
            print(f"[hist-odds/scrape] wrote {n} rows")
        else:
            print("[hist-odds/scrape] all requested seasons already in DB")

    conn.commit()
    try:
        count = conn.execute("SELECT count(*) FROM fact_historical_odds").fetchone()[0]
        print(f"\n[hist-odds] done — {total_written} new rows. Total in table: {count:,}")
    except Exception:
        pass
    conn.close()


if __name__ == "__main__":
    main()
