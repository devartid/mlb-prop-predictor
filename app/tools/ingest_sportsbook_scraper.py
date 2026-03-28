"""Free sportsbook odds scraper — no API key required.

Sources (tried in order, each is a graceful fallback):
  1. ActionNetwork  — stable public web API, aggregates DK, FD, BetMGM, Caesars, etc.
  2. DraftKings     — public eventgroup API (no auth; may change)
                      Includes player props (batter/pitcher) via category subcategory API
  3. FanDuel        — public events API (no auth; may change)
  4. The Odds API   — 500 free req/month if ODDS_API_KEY env var set (bonus fallback)

Player prop sources:
  - DraftKings player props: fetched via DK's subcategory API (category 1000=batter, 1001=pitcher)
  - The Odds API: if ODDS_API_KEY is set, fetches current player prop lines for today's games

Outputs:
  data/odds/scrape_snapshots.jsonl       — raw game-line JSON rows, append-only
  data/odds/player_props_snapshots.jsonl — raw player prop rows, append-only
  data/odds/scrape_meta.json             — last run time + source success flags

Run standalone:
    python tools/ingest_sportsbook_scraper.py [--date YYYY-MM-DD]
    python tools/ingest_sportsbook_scraper.py --props-only
Or via pipeline:
    python tools/run_pipeline.py scrape-odds [--date YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

# ---------------------------------------------------------------------------
# ActionNetwork public web API
# ---------------------------------------------------------------------------
AN_GAMES_URL = "https://api.actionnetwork.com/web/v1/games"

# Book ID → name inside ActionNetwork responses
AN_BOOK_NAMES: dict[int, str] = {
    15: "draftkings",
    16: "fanduel",
    3:  "betmgm",
    69: "caesars",
    23: "pointsbet",
    19: "barstool",
    268: "bet365",
    973: "fanatics",
}


def _an_fetch_games(game_date: str) -> list[dict[str, Any]]:
    """Fetch game odds from ActionNetwork for a given date (YYYY-MM-DD)."""
    params = {"sport": "mlb", "date": game_date, "bookIds": "15,16,3,69,23"}
    headers = {"User-Agent": "Mozilla/5.0 (compatible; baseball-model/1.0)"}
    resp = requests.get(AN_GAMES_URL, params=params, headers=headers, timeout=20)
    resp.raise_for_status()
    return resp.json().get("games", [])


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _an_parse_game(game: dict, game_date: str, fetched_at: str) -> dict[str, Any]:
    teams = game.get("teams") or []
    home_team = next((t for t in teams if t.get("is_home")), None)
    away_team = next((t for t in teams if not t.get("is_home")), None)

    raw_odds = game.get("odds") or []
    books: list[dict] = []
    for odd in raw_odds:
        book_id = odd.get("book_id")
        books.append(
            {
                "book": AN_BOOK_NAMES.get(book_id, f"book_{book_id}"),
                "book_id": book_id,
                "ml_home": odd.get("ml_home"),
                "ml_away": odd.get("ml_away"),
                "spread_home": odd.get("spread_home"),
                "spread_home_line": odd.get("spread_home_line"),
                "spread_away": odd.get("spread_away"),
                "spread_away_line": odd.get("spread_away_line"),
                "total": odd.get("total"),
                "over_line": odd.get("over_line") or odd.get("o_line"),
                "under_line": odd.get("under_line") or odd.get("u_line"),
            }
        )

    return {
        "source": "actionnetwork",
        "fetched_at": fetched_at,
        "game_date": game_date,
        "game_id_external": game.get("id"),
        "home_team": (home_team or {}).get("full_name"),
        "away_team": (away_team or {}).get("full_name"),
        "scheduled": game.get("scheduled"),
        "books": books,
    }


def scrape_actionnetwork(game_date: str) -> list[dict[str, Any]]:
    fetched_at = _utcnow()
    try:
        games = _an_fetch_games(game_date)
        results = [_an_parse_game(g, game_date, fetched_at) for g in games]
        print(f"[actionnetwork] scraped {len(results)} games for {game_date}")
        return results
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            print(f"[actionnetwork] no games found for {game_date} (404 — Spring Training or off-day)")
        else:
            print(f"[actionnetwork] HTTP error for {game_date}: {exc}")
        return []
    except Exception as exc:
        print(f"[actionnetwork] failed for {game_date}: {exc}")
        return []


# ---------------------------------------------------------------------------
# DraftKings public eventgroup API
# MLB event group ID = 84240
# ---------------------------------------------------------------------------
DK_EVENTGROUP_URL = "https://sportsbook.draftkings.com/api/v4/eventgroups/{group_id}"
DK_MLB_GROUP = 84240


def _dk_american_to_int(s: Any) -> int | None:
    if s is None:
        return None
    try:
        return int(str(s).replace("+", ""))
    except (ValueError, TypeError):
        return None


def scrape_draftkings(game_date: str) -> list[dict[str, Any]]:
    fetched_at = _utcnow()
    try:
        url = DK_EVENTGROUP_URL.format(group_id=DK_MLB_GROUP)
        headers = {"User-Agent": "Mozilla/5.0 (compatible; baseball-model/1.0)"}
        resp = requests.get(url, params={"format": "json"}, headers=headers, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        events = (
            data.get("eventGroup", {}).get("events")
            or data.get("events")
            or []
        )

        results = []
        for ev in events:
            # DK events have startDate; filter to requested game_date
            start = ev.get("startDate") or ev.get("startDateTime") or ""
            if game_date and not start.startswith(game_date):
                continue

            name = ev.get("name") or ev.get("eventName") or ""
            # Extract moneyline from display groups
            ml_home = ml_away = total = None
            for dg in ev.get("displayGroups") or []:
                for mkt in dg.get("markets") or []:
                    mkt_name = (mkt.get("marketName") or "").lower()
                    if "moneyline" in mkt_name:
                        for oc in mkt.get("outcomes") or []:
                            odds_val = _dk_american_to_int(oc.get("oddsAmerican"))
                            label = (oc.get("label") or "").lower()
                            # DK labels the home team with the team name, not 'home'
                            # We'll just store both outcomes
                            if ml_home is None:
                                ml_home = odds_val
                            else:
                                ml_away = ml_home
                                ml_home = odds_val
                    if "total" in mkt_name and total is None:
                        for oc in mkt.get("outcomes") or []:
                            if "over" in (oc.get("label") or "").lower():
                                total = oc.get("line")

            results.append(
                {
                    "source": "draftkings",
                    "fetched_at": fetched_at,
                    "game_date": game_date,
                    "game_id_external": ev.get("eventId"),
                    "event_name": name,
                    "scheduled": start,
                    "ml_home": ml_home,
                    "ml_away": ml_away,
                    "total": total,
                }
            )

        print(f"[draftkings] scraped {len(results)} games for {game_date}")
        return results

    except Exception as exc:
        print(f"[draftkings] failed for {game_date}: {exc}")
        return []


# ---------------------------------------------------------------------------
# FanDuel public API
# ---------------------------------------------------------------------------
FD_URL = "https://sbapi.fanduel.com/api/getEvents"


def scrape_fanduel(game_date: str) -> list[dict[str, Any]]:
    fetched_at = _utcnow()
    try:
        # FanDuel uses event type 2 for baseball/MLB
        params = {
            "_ak": "FhMFpcPWXMeyZxOx",
            "betId": "BASEBALL",
            "regionCode": "GBR",
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; baseball-model/1.0)",
            "Accept": "application/json",
        }
        resp = requests.get(FD_URL, params=params, headers=headers, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        events = data.get("events") or data.get("attachments", {}).get("events", {})
        if isinstance(events, dict):
            events = list(events.values())

        results = []
        for ev in events:
            name = ev.get("name") or ev.get("eventName") or ""
            start = ev.get("openDate") or ev.get("startTime") or ""
            if game_date and not start.startswith(game_date):
                continue
            results.append(
                {
                    "source": "fanduel",
                    "fetched_at": fetched_at,
                    "game_date": game_date,
                    "game_id_external": ev.get("eventId"),
                    "event_name": name,
                    "scheduled": start,
                    # Detailed market parsing would require fetching each event's markets
                    "raw": ev,
                }
            )

        print(f"[fanduel] scraped {len(results)} events for {game_date}")
        return results

    except Exception as exc:
        print(f"[fanduel] failed for {game_date}: {exc}")
        return []


# ---------------------------------------------------------------------------
# The Odds API (bonus: 500 req/month free, env-var activated)
# ---------------------------------------------------------------------------
ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"


def scrape_the_odds_api(game_date: str) -> list[dict[str, Any]]:
    api_key = os.environ.get("ODDS_API_KEY")
    if not api_key:
        return []
    fetched_at = _utcnow()
    try:
        params = {
            "apiKey": api_key,
            "regions": "us",
            "markets": "h2h,spreads,totals",
            "dateFormat": "iso",
            "oddsFormat": "american",
        }
        resp = requests.get(ODDS_API_URL, params=params, timeout=20)
        resp.raise_for_status()
        events = resp.json()

        results = []
        for ev in events:
            start = ev.get("commence_time") or ""
            if game_date and not start.startswith(game_date):
                continue
            results.append(
                {
                    "source": "the_odds_api",
                    "fetched_at": fetched_at,
                    "game_date": game_date,
                    "game_id_external": ev.get("id"),
                    "home_team": ev.get("home_team"),
                    "away_team": ev.get("away_team"),
                    "scheduled": start,
                    "bookmakers": ev.get("bookmakers"),
                }
            )

        remaining = resp.headers.get("x-requests-remaining", "?")
        print(f"[the-odds-api] scraped {len(results)} events | requests remaining: {remaining}")
        return results

    except Exception as exc:
        print(f"[the-odds-api] failed for {game_date}: {exc}")
        return []


# ---------------------------------------------------------------------------
# DraftKings player props — Playwright-based scraper
# ---------------------------------------------------------------------------
# DraftKings renders its site as a React SPA. All prop data comes from
# sportsbook-nash.draftkings.com via XHR. We use Playwright to load each
# subcategory page, intercept the nash API response, and parse the result.
#
# Batter subcategories:
#   hits, home-runs, total-bases, rbis, hits-%252b-runs-%252b-rbis, stolen-bases
# Pitcher subcategories:
#   strikeouts-o-u, outs-recorded-o-u, hits-allowed-o-u,
#   walks-allowed-o-u, earned-runs-allowed-o-u
#
# Parsed fields per row:
#   source, bookmaker, fetched_at, game_date, event, player_name,
#   prop_type, threshold, milestone, odds (American string e.g. "-158" / "+373")

_DK_BATTER_SUBCATS: list[tuple[str, str]] = [
    ("hits",                      "Hits"),
    ("home-runs",                 "Home Runs"),
    ("total-bases",               "Total Bases"),
    ("rbis",                      "RBIs"),
    ("hits-%252b-runs-%252b-rbis","H+R+RBI"),
    ("stolen-bases",              "Stolen Bases"),
]
_DK_PITCHER_SUBCATS: list[tuple[str, str]] = [
    ("strikeouts-o-u",            "Pitcher Strikeouts"),
    ("outs-recorded-o-u",         "Outs Recorded"),
    ("hits-allowed-o-u",          "Hits Allowed"),
    ("walks-allowed-o-u",         "Walks Allowed"),
    ("earned-runs-allowed-o-u",   "Earned Runs"),
]


def _dk_fix_american(s: Any) -> str | None:
    """Normalise DraftKings American odds (unicode minus → ASCII, strip + prefix)."""
    if not s:
        return None
    return str(s).replace("\u2212", "-")


def _dk_parse_nash_body(
    body: dict,
    prop_type: str,
    fetched_at: str,
    game_date: str,
) -> list[dict[str, Any]]:
    """Parse a sportsbook-nash markets response into flat prop rows."""
    events_map = {ev["id"]: ev.get("name", ev["id"]) for ev in body.get("events", [])}
    mkt_map    = {m["id"]: m for m in body.get("markets", [])}

    # Group selections by marketId
    from collections import defaultdict
    by_market: dict[str, list] = defaultdict(list)
    for sel in body.get("selections", []):
        by_market[sel.get("marketId", "")].append(sel)

    rows: list[dict[str, Any]] = []
    for mkt_id, sels in by_market.items():
        mkt = mkt_map.get(mkt_id, {})
        event_name = events_map.get(mkt.get("eventId", ""), "")

        for sel in sels:
            player_name = ""
            for part in sel.get("participants", []):
                if part.get("type") == "Player":
                    player_name = part.get("name", "")
                    break

            # line value: O/U props use `points`, milestone props use `milestoneValue`
            line = sel.get("points") if sel.get("points") is not None else sel.get("milestoneValue")
            rows.append({
                "source":      "draftkings",
                "bookmaker":   "draftkings",
                "fetched_at":  fetched_at,
                "game_date":   game_date,
                "event":       event_name,
                "player_name": player_name.strip(),
                "prop_type":   prop_type,
                "threshold":   sel.get("label", ""),       # "1+", "Over", "Under"
                "line":        line,                        # 4.5, 6.5, 1, 2, 3…
                "odds":        _dk_fix_american(
                                   (sel.get("displayOdds") or {}).get("american")
                               ),
            })
    return rows


async def _dk_fetch_all_props_async(game_date: str) -> list[dict[str, Any]]:
    """Async core: load each DK prop subcategory page and capture the nash XHR."""
    import asyncio, re, urllib.parse
    from playwright.async_api import async_playwright

    fetched_at = _utcnow()
    all_rows: list[dict[str, Any]] = []

    all_subcats = (
        [("batter-props",  s, l) for s, l in _DK_BATTER_SUBCATS] +
        [("pitcher-props", s, l) for s, l in _DK_PITCHER_SUBCATS]
    )

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        ctx = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        )
        page = await ctx.new_page()
        captured: dict[str, Any] = {}

        async def on_response(resp: Any) -> None:
            if "nash.draftkings" in resp.url and "markets" in resp.url:
                try:
                    captured["body"] = await resp.json()
                except Exception:
                    pass

        page.on("response", on_response)

        for cat, subcat_slug, prop_type in all_subcats:
            captured.clear()
            url = (
                f"https://sportsbook.draftkings.com/leagues/baseball/mlb"
                f"?category={cat}&subcategory={subcat_slug}"
            )
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            except Exception:
                pass
            await asyncio.sleep(2)

            body = captured.get("body")
            if not body:
                print(f"  [dk-props/{prop_type}]: no data captured")
                continue

            rows = _dk_parse_nash_body(body, prop_type, fetched_at, game_date)
            all_rows.extend(rows)
            n_players = len({r["player_name"] for r in rows})
            print(f"  [dk-props/{prop_type}]: {n_players} players, {len(rows)} selections")

        await browser.close()

    return all_rows


def scrape_draftkings_player_props(game_date: str) -> list[dict[str, Any]]:
    """Scrape DraftKings MLB player props for *game_date* using Playwright.

    Returns a list of flat dicts with fields:
      source, bookmaker, fetched_at, game_date, event, player_name,
      prop_type, threshold, milestone, odds
    Falls back gracefully to [] if Playwright is not installed or the site
    is unreachable.
    """
    try:
        import asyncio
        from playwright.async_api import async_playwright  # noqa: F401 (import check)
    except ImportError:
        print("[dk-props] playwright not installed — run: pip install playwright && playwright install chromium")
        return []

    try:
        import asyncio
        rows = asyncio.run(_dk_fetch_all_props_async(game_date))
        print(f"[dk-props] total: {len(rows)} selections scraped for {game_date}")
        return rows
    except Exception as exc:
        print(f"[dk-props] scrape failed: {exc}")
        return []


# ---------------------------------------------------------------------------
# The Odds API — current player props (uses free quota if ODDS_API_KEY set)
# ---------------------------------------------------------------------------
ODDS_API_PROPS_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/events/{event_id}/odds"
ODDS_API_EVENTS_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"

# Markets to fetch for current games (main lines only, not alternates, to save quota)
_CURRENT_PROP_MARKETS = [
    "batter_hits",
    "batter_home_runs",
    "batter_total_bases",
    "batter_rbis",
    "batter_walks",
    "batter_strikeouts",
    "batter_singles",
    "batter_runs_scored",
    "batter_hits_runs_rbis",
    "batter_stolen_bases",
    "pitcher_strikeouts",
    "pitcher_outs",
]


def scrape_odds_api_player_props(game_date: str) -> list[dict]:
    """Fetch current MLB player props from The Odds API (free quota)."""
    api_key = os.environ.get("ODDS_API_KEY")
    if not api_key:
        return []

    fetched_at = _utcnow()

    # Step 1: get today's events
    try:
        params = {
            "apiKey": api_key,
            "regions": "us",
            "markets": "h2h",   # lightweight call to get event IDs
            "dateFormat": "iso",
            "oddsFormat": "american",
        }
        resp = requests.get(ODDS_API_EVENTS_URL, params=params, timeout=20)
        resp.raise_for_status()
        events = resp.json()
    except Exception as exc:
        print(f"[odds-api-props] event list failed: {exc}")
        return []

    # Filter to today's games
    today_events = [
        ev for ev in events
        if (ev.get("commence_time") or "").startswith(game_date)
    ]
    if not today_events:
        print(f"[odds-api-props] no events found for {game_date}")
        return []

    all_rows: list[dict] = []
    markets_str = ",".join(_CURRENT_PROP_MARKETS)

    for ev in today_events:
        event_id = ev.get("id")
        if not event_id:
            continue
        try:
            url = ODDS_API_PROPS_URL.format(event_id=event_id)
            params = {
                "apiKey": api_key,
                "regions": "us",
                "markets": markets_str,
                "oddsFormat": "american",
                "dateFormat": "iso",
                "bookmakers": "draftkings,fanduel,betmgm,caesars,pointsbet",
            }
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            ev_data = resp.json()
        except Exception as exc:
            print(f"[odds-api-props] event {event_id} failed: {exc}")
            continue

        home_team = ev_data.get("home_team", "")
        away_team = ev_data.get("away_team", "")

        for bm in ev_data.get("bookmakers", []):
            book_key = bm.get("key", "unknown")
            for mkt in bm.get("markets", []):
                market_key = mkt.get("key", "")
                for outcome in mkt.get("outcomes", []):
                    player_name = outcome.get("description") or outcome.get("name") or ""
                    name_lower = (outcome.get("name") or "").lower()
                    price = outcome.get("price")
                    point = outcome.get("point")

                    is_over = "over" in name_lower
                    is_under = "under" in name_lower
                    if not (is_over or is_under) or not player_name:
                        continue

                    all_rows.append({
                        "source": "the_odds_api",
                        "fetched_at": fetched_at,
                        "game_date": game_date,
                        "home_team": home_team,
                        "away_team": away_team,
                        "bookmaker": book_key,
                        "market": market_key,
                        "player_name": player_name.strip(),
                        "line": point,
                        "over_price": price if is_over else None,
                        "under_price": price if is_under else None,
                    })

    remaining = getattr(resp, "headers", {}).get("x-requests-remaining", "?") if today_events else "?"
    print(f"[odds-api-props] {len(all_rows)} prop rows for {game_date} | quota remaining: {remaining}")
    return all_rows


# ---------------------------------------------------------------------------
# DraftKings props → DuckDB loader
# ---------------------------------------------------------------------------

# Map DK display prop_type → The Odds API market key
_DK_PROP_TYPE_TO_MARKET: dict[str, str] = {
    "Hits":               "batter_hits",
    "Home Runs":          "batter_home_runs",
    "Total Bases":        "batter_total_bases",
    "RBIs":               "batter_rbis",
    "H+R+RBI":            "batter_hits_runs_rbis",
    "Stolen Bases":       "batter_stolen_bases",
    "Pitcher Strikeouts": "pitcher_strikeouts",
    "Outs Recorded":      "pitcher_outs",
    "Hits Allowed":       "pitcher_hits_allowed",
    "Walks Allowed":      "pitcher_walks",
    "Earned Runs":        "pitcher_earned_runs",
}


def _parse_event_teams(event_name: str) -> tuple[str, str]:
    """'Away Team at Home Team' → (home_team, away_team)."""
    if " at " in event_name:
        parts = event_name.split(" at ", 1)
        return parts[1].strip(), parts[0].strip()
    return "", ""


def _dk_props_to_db_rows(
    props: list[dict],
    name_map: dict[str, int],
) -> list[dict]:
    """Convert flat DK prop rows into fact_historical_prop_odds-compatible rows.

    Batter milestone props ("1+", "2+"…) are stored as individual rows with
    over_price = odds.  Pitcher O/U props are paired so each player+line has
    a single row with both over_price and under_price.
    """
    from collections import defaultdict

    # Build pairing buckets for O/U props
    # key: (game_date, player_name, market, line, bookmaker) → row dict
    paired: dict[tuple, dict] = {}
    singles: list[dict] = []

    fetched_at = _utcnow()

    for r in props:
        if not r.get("player_name"):
            continue
        market = _DK_PROP_TYPE_TO_MARKET.get(r.get("prop_type", ""))
        if not market:
            continue

        home_team, away_team = _parse_event_teams(r.get("event", ""))
        threshold = r.get("threshold", "")
        line = r.get("line")
        odds_str = r.get("odds")
        odds_int: int | None = None
        if odds_str is not None:
            try:
                odds_int = int(str(odds_str).replace("+", ""))
            except (ValueError, TypeError):
                pass

        game_date = r.get("game_date", "")
        player_name = r.get("player_name", "").strip()
        snapshot_time = r.get("fetched_at", fetched_at)
        bookmaker = "draftkings"

        # Player ID resolution
        pid = name_map.get(player_name.lower())
        if pid is None:
            parts = player_name.lower().split()
            if len(parts) >= 2:
                last = parts[-1]
                for full, full_pid in name_map.items():
                    if full.endswith(last):
                        pid = full_pid
                        break

        is_over  = threshold.lower() == "over"
        is_under = threshold.lower() == "under"
        is_milestone = not is_over and not is_under  # "1+", "2+", etc.

        if is_milestone:
            singles.append({
                "game_date":    game_date,
                "home_team":    home_team,
                "away_team":    away_team,
                "player_name":  player_name,
                "player_id":    pid,
                "market":       market,
                "description":  threshold,
                "line":         line,
                "over_price":   odds_int,
                "under_price":  None,
                "bookmaker":    bookmaker,
                "snapshot_time": snapshot_time,
                "source":       "draftkings",
            })
        else:
            key = (game_date, player_name, market, line, bookmaker)
            if key not in paired:
                paired[key] = {
                    "game_date":    game_date,
                    "home_team":    home_team,
                    "away_team":    away_team,
                    "player_name":  player_name,
                    "player_id":    pid,
                    "market":       market,
                    "description":  f"Over/Under {line}",
                    "line":         line,
                    "over_price":   None,
                    "under_price":  None,
                    "bookmaker":    bookmaker,
                    "snapshot_time": snapshot_time,
                    "source":       "draftkings",
                }
            if is_over:
                paired[key]["over_price"] = odds_int
            else:
                paired[key]["under_price"] = odds_int

    return list(paired.values()) + singles


def _write_dk_props_to_db(db_path: Path, props: list[dict]) -> int:
    """Write scraped DK player props into fact_historical_prop_odds.

    Skips rows that are already present (same game_date + player_name +
    market + line + bookmaker) to allow idempotent re-runs.
    """
    if not props:
        return 0

    try:
        import duckdb
        import pandas as pd
    except ImportError:
        print("[dk-props/db] duckdb or pandas not installed — skipping DB write")
        return 0

    try:
        conn = duckdb.connect(str(db_path))
    except Exception as exc:
        print(f"[dk-props/db] could not open DB: {exc}")
        return 0

    # Ensure table exists (mirrors ingest_historical_props.py DDL)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fact_historical_prop_odds (
            game_date       TEXT    NOT NULL,
            home_team       TEXT,
            away_team       TEXT,
            player_name     TEXT    NOT NULL,
            player_id       INTEGER,
            market          TEXT    NOT NULL,
            description     TEXT,
            line            DOUBLE,
            over_price      INTEGER,
            under_price     INTEGER,
            bookmaker       TEXT    NOT NULL,
            snapshot_time   TEXT,
            source          TEXT
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_hist_props_date
        ON fact_historical_prop_odds (game_date)
    """)

    try:
        name_map: dict[str, int] = {}
        try:
            rows_nm = conn.execute(
                "SELECT player_id, lower(full_name) FROM dim_handedness"
            ).fetchall()
            name_map = {name: pid for pid, name in rows_nm if name}
        except Exception:
            pass

        db_rows = _dk_props_to_db_rows(props, name_map)
        if not db_rows:
            conn.close()
            return 0

        df = pd.DataFrame(db_rows)
        conn.register("_tmp_dk_props", df)

        # Dedup: skip combinations already stored for today
        conn.execute("""
            INSERT INTO fact_historical_prop_odds
            SELECT t.game_date, t.home_team, t.away_team, t.player_name, t.player_id,
                   t.market, t.description, t.line, t.over_price, t.under_price,
                   t.bookmaker, t.snapshot_time, t.source
            FROM _tmp_dk_props t
            WHERE t.game_date IS NOT NULL
              AND t.player_name IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM fact_historical_prop_odds e
                  WHERE e.game_date    = t.game_date
                    AND e.player_name  = t.player_name
                    AND e.market       = t.market
                    AND e.line         IS NOT DISTINCT FROM t.line
                    AND e.bookmaker    = t.bookmaker
                    AND e.source       = 'draftkings'
              )
        """)
        conn.unregister("_tmp_dk_props")
        conn.commit()
        n = len(db_rows)
        print(f"[dk-props/db] {n} rows eligible; written to fact_historical_prop_odds")
    except Exception as exc:
        print(f"[dk-props/db] write failed: {exc}")
        n = 0
    finally:
        conn.close()

    return n


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def write_snapshots(results: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=True, default=str) + "\n")


def write_meta(meta_path: Path, date_run: str, source_counts: dict[str, int]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "last_run": _utcnow(),
        "date_scraped": date_run,
        "results_by_source": source_counts,
    }
    meta_path.write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape free sportsbook odds from multiple sources")
    parser.add_argument(
        "--date",
        default=None,
        help="Game date to scrape (YYYY-MM-DD). Defaults to today + tomorrow.",
    )
    parser.add_argument("--skip-actionnetwork", action="store_true")
    parser.add_argument("--skip-draftkings", action="store_true")
    parser.add_argument("--skip-fanduel", action="store_true")
    parser.add_argument("--skip-props", action="store_true",
                        help="Skip player prop scraping (game lines only)")
    parser.add_argument("--props-only", action="store_true",
                        help="Scrape player props only, skip game lines")
    parser.add_argument("--out-dir", default="data/odds")
    parser.add_argument("--db-path", default=None,
                        help="DuckDB path to also write props into fact_historical_prop_odds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    out_dir = root / args.out_dir
    snapshots_path = out_dir / "scrape_snapshots.jsonl"
    props_path = out_dir / "player_props_snapshots.jsonl"
    meta_path = out_dir / "scrape_meta.json"

    # Scrape today and tomorrow by default so we capture upcoming games
    if args.date:
        dates_to_scrape = [args.date]
    else:
        today = date.today()
        dates_to_scrape = [today.isoformat(), (today + timedelta(days=1)).isoformat()]

    all_results: list[dict] = []
    all_props: list[dict] = []
    source_counts: dict[str, int] = {}

    for game_date in dates_to_scrape:
        print(f"\n--- Scraping odds for {game_date} ---")

        if not args.props_only:
            if not args.skip_actionnetwork:
                rows = scrape_actionnetwork(game_date)
                all_results.extend(rows)
                source_counts["actionnetwork"] = source_counts.get("actionnetwork", 0) + len(rows)

            if not args.skip_draftkings:
                rows = scrape_draftkings(game_date)
                all_results.extend(rows)
                source_counts["draftkings"] = source_counts.get("draftkings", 0) + len(rows)

            if not args.skip_fanduel:
                rows = scrape_fanduel(game_date)
                all_results.extend(rows)
                source_counts["fanduel"] = source_counts.get("fanduel", 0) + len(rows)

            # The Odds API game lines (free quota bonus)
            rows = scrape_the_odds_api(game_date)
            all_results.extend(rows)
            if rows:
                source_counts["the_odds_api"] = source_counts.get("the_odds_api", 0) + len(rows)

        if not args.skip_props:
            print(f"\n--- Scraping player props for {game_date} ---")

            # DraftKings player props (free, undocumented API)
            prop_rows = scrape_draftkings_player_props(game_date)
            all_props.extend(prop_rows)
            if prop_rows:
                source_counts["dk_props"] = source_counts.get("dk_props", 0) + len(prop_rows)

            # The Odds API player props (free quota; falls back gracefully if no key)
            prop_rows = scrape_odds_api_player_props(game_date)
            all_props.extend(prop_rows)
            if prop_rows:
                source_counts["odds_api_props"] = source_counts.get("odds_api_props", 0) + len(prop_rows)

    if all_results:
        write_snapshots(all_results, snapshots_path)
    if all_props:
        write_snapshots(all_props, props_path)
        if args.db_path:
            db_path = root / args.db_path
            if db_path.exists():
                _write_dk_props_to_db(db_path, all_props)
            else:
                print(f"[dk-props/db] DB not found at {db_path} — skipping DB write")

    write_meta(meta_path, dates_to_scrape[-1], source_counts)
    print(f"\n[scrape-odds] game-line records: {len(all_results)}")
    print(f"[scrape-odds] player prop records: {len(all_props)}")
    print(f"[scrape-odds] sources: {source_counts}")


if __name__ == "__main__":
    main()
