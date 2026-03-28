"""
ingest_actionnetwork_props.py
==============================
Scrape MLB player prop odds from ActionNetwork across all major sportsbooks
for line shopping — find the best odds for each player prop across books.

Uses the undocumented ActionNetwork v2 API:
  https://api.actionnetwork.com/web/v2/scoreboard/mlb/markets
  ?customPickTypes=core_bet_type_36_hits&date=YYYYMMDD

No auth required. Returns per-book odds for all players on today's slate.

Prop types fetched:
  batter:
    core_bet_type_36_hits          → hits (0.5 / 1.5 / 2.5)
    core_bet_type_77_total_bases   → total bases
    core_bet_type_34_rbi           → RBIs
    core_bet_type_78_runs_scored   → runs scored
    core_bet_type_73_stolen_bases  → stolen bases
    core_bet_type_33_hr            → home runs
    core_bet_type_709_hitter_strikeouts → batter Ks
    core_bet_type_76_walks         → walks
    core_bet_type_35_doubles       → doubles
  pitcher:
    core_bet_type_37_strikeouts    → pitcher strikeouts
    core_bet_type_42_pitching_outs → pitching outs (×3 = innings)
    core_bet_type_74_earned_runs   → earned runs allowed
    core_bet_type_72_hits_allowed  → hits allowed

Outputs (DuckDB):
  fact_an_prop_odds — one row per player × line × book × date
  Columns: player_name, player_id, game_date, an_event_id, team_id,
           prop_type, line, book_id, book, over_odds, under_odds,
           over_implied_prob, scraped_at

Usage
-----
  python tools/ingest_actionnetwork_props.py               # today
  python tools/ingest_actionnetwork_props.py --date 2025-06-15
  python tools/ingest_actionnetwork_props.py --dry-run     # print table, no DB write
  python tools/ingest_actionnetwork_props.py --show-shopping  # print line shopping table
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import requests

API_BASE = "https://api.actionnetwork.com/web"
AN_PAGE  = "https://www.actionnetwork.com/mlb/props"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": AN_PAGE,
}

# Prop type → friendly name
PROP_TYPES: dict[str, str] = {
    "core_bet_type_36_hits":               "hits",
    "core_bet_type_77_total_bases":        "total_bases",
    "core_bet_type_34_rbi":                "rbi",
    "core_bet_type_78_runs_scored":        "runs",
    "core_bet_type_73_stolen_bases":       "stolen_bases",
    "core_bet_type_33_hr":                 "home_runs",
    "core_bet_type_709_hitter_strikeouts": "batter_ks",
    "core_bet_type_76_walks":              "walks",
    "core_bet_type_32_singles":            "singles",
    "core_bet_type_35_doubles":            "doubles",
    "core_bet_type_75_triples":            "triples",
    "core_bet_type_37_strikeouts":         "pitcher_ks",
    "core_bet_type_42_pitching_outs":      "pitching_outs",
    "core_bet_type_74_earned_runs":        "earned_runs",
    "core_bet_type_72_hits_allowed":       "hits_allowed",
}

# ---------------------------------------------------------------------------
# Dynamic book map — built from AN's /v1/books endpoint at ingest time.
# source_name patterns → canonical brand name used throughout this codebase.
# ---------------------------------------------------------------------------

_SOURCE_BRAND_PATTERNS: list[tuple[str, str]] = [
    ("draftkings",   "draftkings"),
    ("fanduel",      "fanduel"),
    ("betmgm",       "betmgm"),
    ("njplaymgm",    "betmgm"),
    ("mgmmirage",    "betmgm"),
    ("caesars",      "caesars"),
    ("williamhill",  "caesars"),
    ("willhill",     "caesars"),
    ("njsugarhouse", "betrivers"),   # BetRivers NJ branded as SugarHouse
    ("betrivers",    "betrivers"),
    ("bet365",       "bet365"),
    ("hardrock",     "hard_rock_bet"),
    ("hard_rock",    "hard_rock_bet"),
    ("fanatics",     "fanatics"),
    ("pointsbet",    "pointsbet"),
    ("pbmd",         "pointsbet"),
    ("pinnacle",     "pinnacle"),
    ("bovada",       "bovada"),
    ("unibet",       "unibet"),
    ("superbook",    "superbook"),
    ("paparx",       "betparx"),
    ("parx",         "betparx"),
    ("betparx",      "betparx"),
    ("bally",        "bally_bet"),
    ("espnbet",      "espnbet"),
    ("barstool",     "barstool"),
    ("fliff",        "fliff"),
    ("thescore",     "thescore"),
    ("circa",        "circa"),
    ("wynn",         "wynn"),
    ("mybookie",     "mybookie"),
    ("prophet",      "prophet"),
    # Reference lines — ingested but never used for betting recommendations
    ("consensus",    "consensus"),
    ("open",         "open"),
    ("siconsensus",  "consensus"),
]


def _build_book_map() -> tuple[dict[int, str], str]:
    """Fetch AN book list, build id→brand map and bookIds param string.

    Returns (book_map, book_ids_csv).
    Falls back to an empty map on error — unknown IDs get labelled 'book_<id>'.
    """
    try:
        resp = requests.get(
            f"{API_BASE}/v1/books",
            headers=HEADERS,
            timeout=10,
        )
        books = resp.json().get("books", [])
    except Exception:
        return {}, ""

    book_map: dict[int, str] = {}
    for b in books:
        src = (b.get("source_name") or "").lower()
        for pattern, brand in _SOURCE_BRAND_PATTERNS:
            if pattern in src:
                book_map[b["id"]] = brand
                break

    # All non-reference book IDs to pass as bookIds param
    ref_brands = {"consensus", "open"}
    betting_ids = [str(bid) for bid, brand in book_map.items() if brand not in ref_brands]
    return book_map, ",".join(betting_ids)


# Built once at module load — all subsequent calls reuse these
BOOK_MAP, _ALL_BOOK_IDS = _build_book_map()

DDL = """
CREATE TABLE IF NOT EXISTS fact_an_prop_odds (
    player_name      VARCHAR,
    player_id        INTEGER,
    game_date        VARCHAR,
    an_event_id      INTEGER,
    team_id          INTEGER,
    prop_type        VARCHAR,   -- friendly name: hits, pitcher_ks, etc.
    prop_raw_type    VARCHAR,   -- raw AN type: core_bet_type_36_hits
    line             DOUBLE,    -- e.g. 0.5 / 1.5 / 2.5
    book_id          INTEGER,
    book             VARCHAR,
    over_odds        INTEGER,
    under_odds       INTEGER,
    over_implied_prob  DOUBLE,
    under_implied_prob DOUBLE,
    scraped_at       VARCHAR
)
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _american_to_prob(odds: int | None) -> float | None:
    if odds is None:
        return None
    try:
        o = float(odds)
        return abs(o) / (abs(o) + 100) if o < 0 else 100 / (o + 100)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

def fetch_prop_type(
    session: requests.Session,
    prop_raw_type: str,
    game_date: str,  # YYYYMMDD
    chunk_size: int = 30,
) -> dict:
    """Fetch all player prop odds for one prop type. Returns merged API response.

    Sends bookIds in chunks of chunk_size to avoid 504 timeouts that occur
    when AN receives 200+ IDs in a single request.
    """
    url = f"{API_BASE}/v2/scoreboard/mlb/markets"
    base_params: dict[str, str] = {"customPickTypes": prop_raw_type, "date": game_date}

    id_list = _ALL_BOOK_IDS.split(",") if _ALL_BOOK_IDS else []
    chunks = [id_list[i:i + chunk_size] for i in range(0, len(id_list), chunk_size)] if id_list else [[]]

    merged: dict = {}  # final merged response

    for chunk in chunks:
        params = dict(base_params)
        if chunk:
            params["bookIds"] = ",".join(chunk)
        try:
            resp = session.get(url, params=params, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                print(f"    HTTP {resp.status_code} for {prop_raw_type} (chunk {chunk[:3]}...)")
                continue
            data = resp.json()
        except Exception as e:
            print(f"    fetch error for {prop_raw_type}: {e}")
            continue

        if not merged:
            merged = data
        else:
            # Merge players dict (union by player id)
            existing_players = {p["id"]: p for p in merged.get("players", [])}
            for p in data.get("players", []):
                existing_players.setdefault(p["id"], p)
            merged["players"] = list(existing_players.values())
            # Merge markets dict (union by book id — first chunk wins on conflict)
            chunk_markets = data.get("markets", {})
            for book_id, book_data in chunk_markets.items():
                merged["markets"].setdefault(book_id, book_data)

    return merged


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------

def parse_prop_data(
    data: dict,
    prop_raw_type: str,
    game_date_iso: str,  # YYYY-MM-DD
    scraped_at: str,
) -> list[dict]:
    """Flatten API response into per-(player, line, book) rows."""
    records = []
    prop_type = PROP_TYPES.get(prop_raw_type, prop_raw_type)

    players = {p["id"]: p for p in data.get("players", [])}
    markets = data.get("markets", {})

    # Collect per (player_id, event_id, line) → {book: {over: odds, under: odds}}
    entries: dict[tuple, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))

    for book_id_str, book_data in markets.items():
        try:
            book_id = int(book_id_str)
        except ValueError:
            continue
        book_name = BOOK_MAP.get(book_id, f"book_{book_id}")

        event = book_data.get("event", {})
        for ptype, prop_entries in event.items():
            if ptype != prop_raw_type:
                continue
            for e in (prop_entries or []):
                pid      = e.get("player_id")
                eid      = e.get("event_id")
                val      = e.get("value")
                side     = (e.get("side") or "").lower()
                odds     = e.get("odds")
                team_id  = e.get("team_id") or 0

                if pid is None or val is None or odds is None:
                    continue

                key = (pid, eid, float(val), team_id)
                if side == "over":
                    entries[key][book_name]["over"]  = odds
                    entries[key][book_name]["book_id"] = book_id
                elif side == "under":
                    entries[key][book_name]["under"] = odds
                    entries[key][book_name]["book_id"] = book_id

    for (pid, eid, line, team_id), book_odds in entries.items():
        player = players.get(pid, {})
        player_name = player.get("full_name") or player.get("abbr") or f"player_{pid}"

        for book_name, odds_info in book_odds.items():
            over_odds  = odds_info.get("over")
            under_odds = odds_info.get("under")
            book_id    = odds_info.get("book_id", 0)

            records.append({
                "player_name":        player_name,
                "player_id":          pid,
                "game_date":          game_date_iso,
                "an_event_id":        eid,
                "team_id":            team_id,
                "prop_type":          prop_type,
                "prop_raw_type":      prop_raw_type,
                "line":               line,
                "book_id":            book_id,
                "book":               book_name,
                "over_odds":          over_odds,
                "under_odds":         under_odds,
                "over_implied_prob":  round(_american_to_prob(over_odds) or 0, 4) if over_odds else None,
                "under_implied_prob": round(_american_to_prob(under_odds) or 0, 4) if under_odds else None,
                "scraped_at":         scraped_at,
            })

    return records


# ---------------------------------------------------------------------------
# DB
# ---------------------------------------------------------------------------

def save_records(
    conn: duckdb.DuckDBPyConnection,
    records: list[dict],
    game_date: str,
) -> int:
    if not records:
        return 0
    import pandas as pd
    df = pd.DataFrame(records)
    conn.execute("DELETE FROM fact_an_prop_odds WHERE game_date = ?", [game_date])
    conn.execute("INSERT INTO fact_an_prop_odds SELECT * FROM df")
    return len(records)


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_shopping_table(records: list[dict]) -> None:
    """Print a line shopping table grouped by prop_type → player → line."""
    from collections import defaultdict

    # Group: prop_type → (player_name, line) → {book: over_odds}
    by_prop: dict[str, dict] = defaultdict(lambda: defaultdict(dict))
    for r in records:
        key = (r["player_name"], r["line"])
        by_prop[r["prop_type"]][key][r["book"]] = (r["over_odds"], r["under_odds"])

    all_books = sorted({r["book"] for r in records})

    for prop_type in sorted(by_prop.keys()):
        print(f"\n{'='*80}")
        print(f"  {prop_type.upper()} — Line Shopping Table")
        print(f"{'='*80}")

        # Header
        hdr = f"{'Player':<22} {'Line':>5}"
        for bk in all_books:
            hdr += f"  {bk[:12]:>12}"
        hdr += f"  {'BestOver':>9}  {'BestUnder':>10}"
        print(hdr)
        print("-" * len(hdr))

        player_lines = sorted(by_prop[prop_type].items(), key=lambda x: x[0][0])
        for (player, line), book_odds in player_lines:
            row = f"{player:<22} {line:>5.1f}"
            over_vals  = []
            under_vals = []
            for bk in all_books:
                ov, un = book_odds.get(bk, (None, None))
                ov_str = f"{ov:+d}" if ov is not None else "  — "
                row += f"  {ov_str:>12}"
                if ov is not None:
                    over_vals.append(ov)
                if un is not None:
                    under_vals.append(un)

            best_over  = max(over_vals)  if over_vals  else None
            best_under = max(under_vals) if under_vals else None
            row += f"  {f'{best_over:+d}':>9}" if best_over  else f"  {'—':>9}"
            row += f"  {f'{best_under:+d}':>10}" if best_under else f"  {'—':>10}"
            print(row)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrape AN MLB player prop odds for line shopping")
    p.add_argument("--db-path",       default="data/baseball.duckdb")
    p.add_argument("--date",          default=None, help="Date YYYY-MM-DD (default: today)")
    p.add_argument("--prop-types",    nargs="+", default=None,
                   help="Subset of raw prop types (default: all)")
    p.add_argument("--dry-run",       action="store_true")
    p.add_argument("--show-shopping", action="store_true", help="Print line shopping table")
    p.add_argument("--delay",         type=float, default=0.8, help="Seconds between prop type fetches")
    return p.parse_args()


def main() -> None:
    args  = parse_args()
    root  = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    game_date_iso = args.date or date.today().isoformat()
    game_date_num = game_date_iso.replace("-", "")  # YYYYMMDD for API
    scraped_at    = datetime.utcnow().isoformat()

    prop_types = args.prop_types or list(PROP_TYPES.keys())
    unknown    = [p for p in prop_types if p not in PROP_TYPES]
    if unknown:
        print(f"[an-props] Unknown prop types: {unknown}")
        return

    print(f"[an-props] Date: {game_date_iso}  |  Props: {len(prop_types)}")

    session    = requests.Session()
    all_records: list[dict] = []

    for i, ptype in enumerate(prop_types):
        friendly = PROP_TYPES[ptype]
        print(f"  [{i+1}/{len(prop_types)}] {friendly:20s}", end="  ")

        data = fetch_prop_type(session, ptype, game_date_num)
        if not data:
            print("no data")
        else:
            records = parse_prop_data(data, ptype, game_date_iso, scraped_at)
            n_players = len({r["player_id"] for r in records})
            n_lines   = len({(r["player_id"], r["line"]) for r in records})
            n_books   = len({r["book"] for r in records})
            print(f"{n_players} players  {n_lines} player-lines  {n_books} books  → {len(records)} rows")
            all_records.extend(records)

        if i < len(prop_types) - 1:
            time.sleep(args.delay)

    print(f"\n[an-props] Total rows: {len(all_records)}")

    if args.show_shopping or args.dry_run:
        print_shopping_table(all_records)

    if not args.dry_run and all_records:
        if not db_path.exists():
            print(f"[an-props] DB not found: {db_path}")
            return
        conn = duckdb.connect(str(db_path))
        conn.execute(DDL)
        saved = save_records(conn, all_records, game_date_iso)
        conn.close()
        print(f"\n[an-props] Saved {saved} rows → fact_an_prop_odds")
    elif args.dry_run:
        print("\n[an-props] Dry run — not saving")


if __name__ == "__main__":
    main()
