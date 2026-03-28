"""
ingest_odds_api.py
==================
Pull today's MLB player prop odds from The Odds API (free tier).

Markets fetched:
  - batter_hits          → hit_1plus / hit_2plus / hit_3plus lines
  - pitcher_strikeouts   → k_3plus through k_7plus lines

Stores results in fact_historical_prop_odds so generate_predictions.py
can compare model fair odds against actual market lines.

Free tier limits: ~500 requests/month.  Each event call costs 2 requests
(one per market group).  With ~15 games/day that's ~30 requests/day.
The script stops automatically when fewer than 10 requests remain.

Usage
-----
  python tools/ingest_odds_api.py                      # fetch today's props
  python tools/ingest_odds_api.py --date 2026-03-27    # specific date (upcoming only)
  python tools/ingest_odds_api.py --dry-run            # print without saving
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import requests

API_BASE      = "https://api.the-odds-api.com/v4"
SPORT         = "baseball_mlb"
API_KEY       = "b9cd768b6134591261a0c0ff39de915d"
MIN_REMAINING = 10    # stop fetching props if fewer than this many requests remain
QUOTA_CHECK_REMAINING = 5  # abort entirely (exit 2) if quota is this low on startup

# Exit codes
EXIT_OK           = 0
EXIT_ERROR        = 1
EXIT_QUOTA_EMPTY  = 2   # caller (auto_update) can detect this and skip gracefully

DDL_PROP_ODDS = """
CREATE TABLE IF NOT EXISTS fact_historical_prop_odds (
    player_name      VARCHAR,
    game_date        VARCHAR,
    market           VARCHAR,
    line             DOUBLE,
    over_odds        INTEGER,
    under_odds       INTEGER,
    book             VARCHAR,
    book_implied_prob DOUBLE,
    event_id         VARCHAR,
    scraped_at       VARCHAR
)
"""

HEADERS = {"Accept": "application/json"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _american_to_prob(odds: int | None) -> float | None:
    if odds is None:
        return None
    try:
        o = float(odds)
        if o < 0:
            return abs(o) / (abs(o) + 100)
        else:
            return 100 / (o + 100)
    except (TypeError, ValueError):
        return None


def _market_to_prop_key(market: str, line: float) -> str:
    """Map Odds API market + line to our internal prop key name."""
    if market == "batter_hits":
        if line <= 0.5:
            return "hit_1plus"
        if line <= 1.5:
            return "hit_2plus"
        return "hit_3plus"
    if market == "pitcher_strikeouts":
        if line <= 3.5:
            return "k_3plus"
        if line <= 4.5:
            return "k_4plus"
        if line <= 5.5:
            return "k_5plus"
        if line <= 6.5:
            return "k_6plus"
        return "k_7plus"
    return market


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------

class QuotaExceeded(Exception):
    pass


def _get(session: requests.Session, url: str, params: dict) -> tuple[dict | list, int]:
    """Make a GET request; return (data, remaining_quota)."""
    resp = session.get(url, params=params, headers=HEADERS, timeout=15)
    remaining = int(resp.headers.get("x-requests-remaining", 999))
    if resp.status_code == 401:
        raise ValueError("Invalid API key")
    if resp.status_code == 429:
        raise QuotaExceeded("Rate limit hit")
    resp.raise_for_status()
    return resp.json(), remaining


def fetch_upcoming_events(session: requests.Session) -> tuple[list[dict], int]:
    """Return list of upcoming MLB events with basic info."""
    data, remaining = _get(
        session,
        f"{API_BASE}/sports/{SPORT}/odds/",
        {"apiKey": API_KEY, "regions": "us", "markets": "h2h", "oddsFormat": "american"},
    )
    events = []
    for g in (data if isinstance(data, list) else []):
        events.append({
            "id":           g["id"],
            "home_team":    g["home_team"],
            "away_team":    g["away_team"],
            "commence_time": g["commence_time"],
        })
    return events, remaining


def fetch_event_props(
    session: requests.Session,
    event_id: str,
    markets: list[str],
) -> tuple[dict, int]:
    """Fetch player props for one event."""
    data, remaining = _get(
        session,
        f"{API_BASE}/sports/{SPORT}/events/{event_id}/odds",
        {
            "apiKey":      API_KEY,
            "regions":     "us",
            "markets":     ",".join(markets),
            "oddsFormat":  "american",
        },
    )
    return data, remaining


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

PREFERRED_BOOKS = ["draftkings", "fanduel", "betmgm", "caesars", "betrivers", "bovada"]


def _best_odds(outcomes_by_book: dict[str, dict]) -> dict | None:
    """Pick the best-available book's outcome."""
    for book in PREFERRED_BOOKS:
        if book in outcomes_by_book:
            return outcomes_by_book[book]
    return next(iter(outcomes_by_book.values()), None) if outcomes_by_book else None


def parse_props(
    event_data: dict,
    game_date: str,
    scraped_at: str,
) -> list[dict]:
    """Convert raw event odds response to flat prop records."""
    records = []
    event_id = event_data.get("id", "")

    for bm in event_data.get("bookmakers", []):
        book = bm.get("title", "").lower().replace(" ", "")
        for mkt in bm.get("markets", []):
            market_key = mkt.get("key", "")
            if market_key not in ("batter_hits", "pitcher_strikeouts"):
                continue

            # Group outcomes by player + point
            player_outcomes: dict[tuple[str, float], dict] = {}
            for o in mkt.get("outcomes", []):
                name   = o.get("description", "")
                side   = o.get("name", "")     # "Over" or "Under"
                price  = o.get("price")
                point  = o.get("point")
                if not name or point is None:
                    continue
                key = (name, float(point))
                if key not in player_outcomes:
                    player_outcomes[key] = {"over_odds": None, "under_odds": None}
                if side == "Over":
                    player_outcomes[key]["over_odds"]  = price
                    player_outcomes[key]["book"]       = book
                    player_outcomes[key]["line"]       = float(point)
                    player_outcomes[key]["player"]     = name
                elif side == "Under":
                    player_outcomes[key]["under_odds"] = price

            for (pname, line), odds_info in player_outcomes.items():
                over_price  = odds_info.get("over_odds")
                under_price = odds_info.get("under_odds")
                # Use over implied prob as book_implied_prob for the "over" side
                impl = _american_to_prob(over_price)
                prop_key = _market_to_prop_key(market_key, line)

                records.append({
                    "player_name":      pname,
                    "game_date":        game_date,
                    "market":           prop_key,
                    "line":             line,
                    "over_odds":        over_price,
                    "under_odds":       under_price,
                    "book":             book,
                    "book_implied_prob": round(impl, 4) if impl else None,
                    "event_id":         event_id,
                    "scraped_at":       scraped_at,
                })

    return records


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _save_records(conn: duckdb.DuckDBPyConnection, records: list[dict], game_date: str) -> int:
    if not records:
        return 0
    import pandas as pd
    df = pd.DataFrame(records)
    # Clear today's entries then reinsert
    conn.execute("DELETE FROM fact_historical_prop_odds WHERE game_date = ?", [game_date])
    conn.execute("INSERT INTO fact_historical_prop_odds SELECT * FROM df")
    return len(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch player prop odds from The Odds API")
    p.add_argument("--db-path",  default="data/baseball.duckdb")
    p.add_argument("--api-key",  default=API_KEY)
    p.add_argument("--date",     default=None, help="Game date to fetch YYYY-MM-DD (default: today)")
    p.add_argument("--dry-run",  action="store_true")
    p.add_argument("--markets",  nargs="+", default=["batter_hits", "pitcher_strikeouts"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root    = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[odds-api] DB not found: {db_path}")
        return

    game_date  = args.date or date.today().isoformat()
    scraped_at = datetime.utcnow().isoformat()

    session = requests.Session()

    try:
        print("[odds-api] Fetching upcoming events...")
        events, remaining = fetch_upcoming_events(session)
        print(f"[odds-api] {len(events)} upcoming games  |  quota remaining: {remaining}")

        if remaining <= QUOTA_CHECK_REMAINING:
            print(
                f"[odds-api] QUOTA EXHAUSTED — only {remaining} requests left this month.\n"
                f"[odds-api] Falling back to sportsbook scraper data. Reset date: 1st of next month."
            )
            sys.exit(EXIT_QUOTA_EMPTY)

        if remaining < MIN_REMAINING:
            print(f"[odds-api] Quota low ({remaining} remaining) — skipping prop fetches")
            sys.exit(EXIT_QUOTA_EMPTY)

        all_records: list[dict] = []
        for i, event in enumerate(events):
            ct = event["commence_time"][:10]
            print(
                f"  [{i+1}/{len(events)}] {event['away_team']} @ {event['home_team']} "
                f"({ct})  remaining={remaining}",
                end="  "
            )

            if remaining < MIN_REMAINING:
                print("quota low — stopping")
                break

            try:
                data, remaining = fetch_event_props(session, event["id"], args.markets)
                records = parse_props(data, ct, scraped_at)
                all_records.extend(records)
                print(f"{len(records)} props")
            except QuotaExceeded:
                print("quota exceeded — stopping")
                break
            except Exception as e:
                print(f"error: {e}")

            if i < len(events) - 1:
                time.sleep(0.5)

        print(f"\n[odds-api] Total prop records: {len(all_records)}")
        print(f"[odds-api] Quota remaining: {remaining}")

        # Summary by market
        from collections import Counter
        mkt_counts = Counter(r["market"] for r in all_records)
        for mkt, cnt in sorted(mkt_counts.items()):
            print(f"  {mkt}: {cnt} props")

        if not args.dry_run and all_records:
            conn = duckdb.connect(str(db_path))
            conn.execute(DDL_PROP_ODDS)
            saved = _save_records(conn, all_records, game_date)
            conn.close()
            print(f"\n[odds-api] Saved {saved} rows to fact_historical_prop_odds")
        elif args.dry_run:
            print("\n[odds-api] Dry run — not saving")
            for r in all_records[:5]:
                print(f"  {r['player_name']} | {r['market']} {r['line']} | "
                      f"Over {r['over_odds']} | {r['book']} | impl={r['book_implied_prob']}")

    except SystemExit:
        raise  # let exit codes pass through
    except Exception as e:
        print(f"[odds-api] Fatal error: {e}")
        sys.exit(EXIT_ERROR)


if __name__ == "__main__":
    main()
