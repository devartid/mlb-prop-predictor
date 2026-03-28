"""
ingest_espn.py — ESPN API data ingestion (free, no API key required)

Fetches:
1. Historical game odds (moneyline, spread, totals) from ESPN BET / other bookmakers
   via sports.core.api.espn.com for every MLB regular/postseason game date.
   Writes to: fact_espn_game_odds

2. Athlete profiles (bats/throws, height, weight, DOB, birthplace, status)
   via sports.core.api.espn.com/v2/sports/baseball/leagues/mlb/athletes
   Writes to: dim_espn_athlete_map
   Also backfills dim_handedness where bat_side / pitch_hand is NULL.

Usage:
    python tools/ingest_espn.py [--start-date 2022-01-01] [--end-date 2025-12-31]
    python tools/ingest_espn.py --skip-odds            # only athlete enrichment
    python tools/ingest_espn.py --skip-athletes        # only odds
    python tools/ingest_espn.py --max-dates 30         # test run (30 days only)
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests
import duckdb

_ESPN_BASE = "https://sports.core.api.espn.com/v2/sports/baseball/leagues/mlb"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; baseball-model/1.0)"}

# Preferred bookmaker priority order
_PREFERRED_PROVIDERS = ["58", "45", "3"]  # ESPN BET, DraftKings, Caesars

# ESPN team name → dim_teams.team_name last-word match helper
_ESPN_TEAM_LAST_WORD: dict[str, str] = {
    "Angels": "angels", "Astros": "astros", "Athletics": "athletics",
    "Blue Jays": "blue jays", "Braves": "braves", "Brewers": "brewers",
    "Cardinals": "cardinals", "Cubs": "cubs", "Diamondbacks": "diamondbacks",
    "Dodgers": "dodgers", "Giants": "giants", "Guardians": "guardians",
    "Mariners": "mariners", "Marlins": "marlins", "Mets": "mets",
    "Nationals": "nationals", "Orioles": "orioles", "Padres": "padres",
    "Phillies": "phillies", "Pirates": "pirates", "Rangers": "rangers",
    "Rays": "rays", "Red Sox": "red sox", "Reds": "reds",
    "Rockies": "rockies", "Royals": "royals", "Tigers": "tigers",
    "Twins": "twins", "White Sox": "white sox", "Yankees": "yankees",
}


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _fetch(url: str, rate_limit: float = 0.1, retries: int = 2) -> dict | None:
    for attempt in range(retries + 1):
        try:
            time.sleep(rate_limit)
            r = requests.get(url, headers=_HEADERS, timeout=15)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (404, 204):
                return None
        except Exception as exc:
            if attempt == retries:
                return None
    return None


# ---------------------------------------------------------------------------
# Schema setup
# ---------------------------------------------------------------------------

def _ensure_tables(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fact_espn_game_odds (
            espn_event_id    TEXT    NOT NULL,
            game_date        TEXT    NOT NULL,
            home_team_espn   TEXT,
            away_team_espn   TEXT,
            mlb_game_id      INTEGER,
            provider_id      TEXT,
            provider_name    TEXT,
            home_ml          INTEGER,
            away_ml          INTEGER,
            spread           DOUBLE,
            over_under       DOUBLE,
            over_odds        INTEGER,
            under_odds       INTEGER,
            source           TEXT DEFAULT 'espn'
        )
    """)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS ux_espn_odds
        ON fact_espn_game_odds (espn_event_id, provider_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_espn_odds_date
        ON fact_espn_game_odds (game_date)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_espn_odds_gameid
        ON fact_espn_game_odds (mlb_game_id)
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS dim_espn_athlete_map (
            espn_athlete_id  INTEGER PRIMARY KEY,
            espn_sdr_id      TEXT,
            full_name        TEXT,
            mlb_player_id    INTEGER,
            bats             TEXT,
            throws_hand      TEXT,
            height_in        DOUBLE,
            weight_lbs       DOUBLE,
            date_of_birth    TEXT,
            birth_city       TEXT,
            birth_country    TEXT,
            status           TEXT,
            updated_date     TEXT
        )
    """)


# ---------------------------------------------------------------------------
# Odds ingestion
# ---------------------------------------------------------------------------

def _dates_already_ingested(conn: duckdb.DuckDBPyConnection) -> set[str]:
    rows = conn.execute(
        "SELECT DISTINCT game_date FROM fact_espn_game_odds"
    ).fetchall()
    return {r[0] for r in rows}


def _iter_dates(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def _fetch_event_ids_for_date(date_str: str, rate_limit: float) -> list[str]:
    """Return list of ESPN event $ref URLs for the given date (YYYYMMDD)."""
    url = f"{_ESPN_BASE}/events?dates={date_str}&limit=100"
    data = _fetch(url, rate_limit)
    if not data:
        return []
    items = data.get("items", [])
    refs = []
    for item in items:
        ref = item.get("$ref") if isinstance(item, dict) else item
        if ref:
            refs.append(ref)
    # Handle pagination
    page_count = data.get("pageCount", 1)
    for page in range(2, page_count + 1):
        pdata = _fetch(f"{url}&page={page}", rate_limit)
        if not pdata:
            break
        for item in pdata.get("items", []):
            ref = item.get("$ref") if isinstance(item, dict) else item
            if ref:
                refs.append(ref)
    return refs


def _pick_best_odds_item(items: list[dict]) -> dict | None:
    """Pick the preferred bookmaker's odds entry."""
    if not items:
        return None
    # Try preferred providers in order
    by_provider = {str(i.get("provider", {}).get("id", "")): i for i in items if isinstance(i, dict)}
    for pid in _PREFERRED_PROVIDERS:
        if pid in by_provider:
            return by_provider[pid]
    # Fall back to first item
    return items[0] if items else None


def _parse_ml(val: Any) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _fetch_event_odds(event_url: str, rate_limit: float) -> dict | None:
    """Fetch event, extract metadata + odds. Returns a dict of row data."""
    ev = _fetch(event_url, rate_limit)
    if not ev:
        return None

    espn_event_id = str(ev.get("id", ""))
    date_str = (ev.get("date") or "")[:10]  # ISO date YYYY-MM-DD

    competitions = ev.get("competitions", [])
    if not competitions:
        return None
    comp = competitions[0]

    # Team names: ESPN returns team as a $ref (not inline).
    # Extract from event-level "name" field: format is "Away Team at Home Team"
    home_team = away_team = None
    event_name = ev.get("name", "")
    if " at " in event_name:
        parts = event_name.split(" at ", 1)
        away_team = parts[0].strip()
        home_team = parts[1].strip()
    else:
        # Fallback: try inline competitors if available
        for c in comp.get("competitors", []):
            team = c.get("team", {}) if isinstance(c.get("team"), dict) else {}
            name = team.get("displayName") or team.get("name") or team.get("shortDisplayName") or ""
            if name and c.get("homeAway") == "home":
                home_team = name
            elif name and c.get("homeAway") == "away":
                away_team = name

    # Check it's a regular/postseason game (skip exhibitions)
    status = comp.get("status", {})
    if isinstance(status, dict):
        comp_type = comp.get("type", {})
        if isinstance(comp_type, dict):
            type_abbr = comp_type.get("abbreviation", "")
            if type_abbr in ("ST", "E"):  # Spring Training, Exhibition
                return None

    # Odds
    odds_data = comp.get("odds")
    if not odds_data:
        return None

    # Odds may be a $ref or inline list
    odds_items = []
    if isinstance(odds_data, dict):
        odds_ref = odds_data.get("$ref")
        if odds_ref:
            od = _fetch(odds_ref, rate_limit)
            if od:
                odds_items = od.get("items", [])
        else:
            odds_items = odds_data.get("items", [])
    elif isinstance(odds_data, list):
        odds_items = odds_data

    if not odds_items:
        return None

    best = _pick_best_odds_item(odds_items)
    if not best:
        return None

    provider = best.get("provider", {})
    home_odds = best.get("homeTeamOdds", {})
    away_odds = best.get("awayTeamOdds", {})

    return {
        "espn_event_id": espn_event_id,
        "game_date": date_str,
        "home_team_espn": home_team,
        "away_team_espn": away_team,
        "mlb_game_id": None,  # filled later
        "provider_id": str(provider.get("id", "")),
        "provider_name": provider.get("name", ""),
        "home_ml": _parse_ml(home_odds.get("moneyLine")),
        "away_ml": _parse_ml(away_odds.get("moneyLine")),
        "spread": best.get("spread"),
        "over_under": best.get("overUnder"),
        "over_odds": _parse_ml(best.get("overOdds")),
        "under_odds": _parse_ml(best.get("underOdds")),
    }


def _match_mlb_game_id(
    conn: duckdb.DuckDBPyConnection,
    game_date: str,
    home_team_espn: str | None,
    away_team_espn: str | None,
) -> int | None:
    """Match ESPN game to MLB Stats API game_id via date + team name."""
    if not game_date or not home_team_espn:
        return None
    # Use last word of ESPN team name (e.g. "Toronto Blue Jays" → "blue jays")
    home_kw = (home_team_espn.split()[-2] + " " + home_team_espn.split()[-1]).lower() \
        if len(home_team_espn.split()) >= 2 else home_team_espn.lower()
    # Try to match: home team in fact_team_game on that date
    rows = conn.execute("""
        SELECT DISTINCT ftg.game_id
        FROM fact_team_game ftg
        JOIN dim_teams dt ON dt.team_id = ftg.team_id
        WHERE ftg.game_date = ?
          AND ftg.is_home = 1
          AND lower(dt.team_name) LIKE '%' || ? || '%'
        LIMIT 1
    """, [game_date, home_kw]).fetchall()
    if rows:
        return rows[0][0]
    # Fallback: try single last word
    home_kw_single = home_team_espn.split()[-1].lower()
    rows = conn.execute("""
        SELECT DISTINCT ftg.game_id
        FROM fact_team_game ftg
        JOIN dim_teams dt ON dt.team_id = ftg.team_id
        WHERE ftg.game_date = ?
          AND ftg.is_home = 1
          AND lower(dt.team_name) LIKE '%' || ? || '%'
        LIMIT 1
    """, [game_date, home_kw_single]).fetchall()
    return rows[0][0] if rows else None


def _upsert_rows(conn: duckdb.DuckDBPyConnection, rows: list[dict]) -> int:
    if not rows:
        return 0
    import pandas as pd
    df = pd.DataFrame(rows)
    # Ensure all expected columns exist
    for col in ["espn_event_id", "game_date", "home_team_espn", "away_team_espn",
                "mlb_game_id", "provider_id", "provider_name",
                "home_ml", "away_ml", "spread", "over_under", "over_odds", "under_odds"]:
        if col not in df.columns:
            df[col] = None
    df["source"] = "espn"

    conn.execute("""
        INSERT INTO fact_espn_game_odds
        SELECT * FROM df
        ON CONFLICT (espn_event_id, provider_id) DO UPDATE SET
            game_date       = excluded.game_date,
            home_team_espn  = excluded.home_team_espn,
            away_team_espn  = excluded.away_team_espn,
            mlb_game_id     = excluded.mlb_game_id,
            provider_name   = excluded.provider_name,
            home_ml         = excluded.home_ml,
            away_ml         = excluded.away_ml,
            spread          = excluded.spread,
            over_under      = excluded.over_under,
            over_odds       = excluded.over_odds,
            under_odds      = excluded.under_odds
    """)
    return len(df)


def run_odds_ingest(
    conn: duckdb.DuckDBPyConnection,
    start_date: date,
    end_date: date,
    rate_limit: float,
    max_dates: int | None,
) -> None:
    already_done = _dates_already_ingested(conn)
    dates_processed = 0
    total_inserted = 0

    for d in _iter_dates(start_date, end_date):
        date_str = d.strftime("%Y-%m-%d")
        espn_date_str = d.strftime("%Y%m%d")

        if date_str in already_done:
            continue

        if max_dates and dates_processed >= max_dates:
            print(f"[espn-odds] reached --max-dates {max_dates}, stopping")
            break

        event_refs = _fetch_event_ids_for_date(espn_date_str, rate_limit)
        if not event_refs:
            dates_processed += 1
            continue

        rows = []
        for ref in event_refs:
            row = _fetch_event_odds(ref, rate_limit)
            if row:
                row["mlb_game_id"] = _match_mlb_game_id(
                    conn, row["game_date"],
                    row.get("home_team_espn"),
                    row.get("away_team_espn"),
                )
                rows.append(row)

        if rows:
            n = _upsert_rows(conn, rows)
            total_inserted += n
            print(f"  [espn-odds] {date_str}: {n} game odds written")

        dates_processed += 1
        if dates_processed % 20 == 0:
            print(f"[espn-odds] processed {dates_processed} dates, {total_inserted} total rows")

    print(f"[espn-odds] done — {dates_processed} dates, {total_inserted} rows written")


# ---------------------------------------------------------------------------
# Athlete enrichment
# ---------------------------------------------------------------------------

def _espn_athletes_already_fetched(conn: duckdb.DuckDBPyConnection) -> set[int]:
    rows = conn.execute(
        "SELECT espn_athlete_id FROM dim_espn_athlete_map"
    ).fetchall()
    return {r[0] for r in rows}


def _parse_hand(val: Any) -> str | None:
    if not val:
        return None
    if isinstance(val, dict):
        abbr = val.get("abbreviation") or val.get("type") or ""
        return abbr[0].upper() if abbr else None
    return str(val)[0].upper() if val else None


def run_athlete_enrichment(
    conn: duckdb.DuckDBPyConnection,
    rate_limit: float,
    max_athletes: int | None,
) -> None:
    already_fetched = _espn_athletes_already_fetched(conn)
    fetched = 0
    inserted = 0

    # Page through all active athletes
    page = 1
    while True:
        url = f"{_ESPN_BASE}/athletes?limit=100&page={page}"
        data = _fetch(url, rate_limit)
        if not data:
            break

        items = data.get("items", [])
        if not items:
            break

        rows = []
        for item in items:
            # Item may be a $ref
            athlete_url = item.get("$ref") if isinstance(item, dict) else item
            if not athlete_url:
                continue

            # Extract ESPN ID from URL
            try:
                espn_id = int(athlete_url.rstrip("/").split("/")[-1].split("?")[0])
            except (ValueError, IndexError):
                continue

            if espn_id in already_fetched:
                continue

            ath = _fetch(athlete_url, rate_limit)
            if not ath:
                continue

            fetched += 1

            # Get alternate IDs
            alt_ids = ath.get("alternateIds", {})
            sdr_id = alt_ids.get("sdr") if isinstance(alt_ids, dict) else None

            full_name = ath.get("fullName") or f"{ath.get('firstName','')} {ath.get('lastName','')}".strip()
            status_obj = ath.get("status", {})
            status_str = status_obj.get("name") if isinstance(status_obj, dict) else str(status_obj or "")
            birthplace = ath.get("birthPlace", {})

            rows.append({
                "espn_athlete_id": espn_id,
                "espn_sdr_id": sdr_id,
                "full_name": full_name,
                "mlb_player_id": None,
                "bats": _parse_hand(ath.get("bats")),
                "throws_hand": _parse_hand(ath.get("throws")),
                "height_in": ath.get("height"),
                "weight_lbs": ath.get("weight"),
                "date_of_birth": (ath.get("dateOfBirth") or "")[:10] or None,
                "birth_city": birthplace.get("city") if isinstance(birthplace, dict) else None,
                "birth_country": birthplace.get("country") if isinstance(birthplace, dict) else None,
                "status": status_str,
                "updated_date": date.today().isoformat(),
            })

            if max_athletes and fetched >= max_athletes:
                break

        if rows:
            import pandas as pd
            df = pd.DataFrame(rows)

            # Match MLB player IDs by full_name
            name_map = conn.execute(
                "SELECT lower(player_name), player_id FROM dim_players"
            ).fetchall()
            name_to_id = {r[0]: r[1] for r in name_map}
            df["mlb_player_id"] = df["full_name"].apply(
                lambda n: name_to_id.get(str(n).lower())
            )

            conn.execute("""
                INSERT INTO dim_espn_athlete_map SELECT * FROM df
                ON CONFLICT (espn_athlete_id) DO UPDATE SET
                    full_name     = excluded.full_name,
                    mlb_player_id = COALESCE(excluded.mlb_player_id, dim_espn_athlete_map.mlb_player_id),
                    bats          = COALESCE(excluded.bats, dim_espn_athlete_map.bats),
                    throws_hand   = COALESCE(excluded.throws_hand, dim_espn_athlete_map.throws_hand),
                    height_in     = COALESCE(excluded.height_in, dim_espn_athlete_map.height_in),
                    weight_lbs    = COALESCE(excluded.weight_lbs, dim_espn_athlete_map.weight_lbs),
                    date_of_birth = COALESCE(excluded.date_of_birth, dim_espn_athlete_map.date_of_birth),
                    status        = excluded.status,
                    updated_date  = excluded.updated_date
            """)
            inserted += len(rows)
            already_fetched.update(df["espn_athlete_id"].tolist())

        page_count = data.get("pageCount", 1)
        if page >= page_count:
            break
        page += 1

        if max_athletes and fetched >= max_athletes:
            break

    # Backfill dim_handedness where bat_side or pitch_hand is NULL
    backfilled = conn.execute("""
        UPDATE dim_handedness dh
        SET bat_side   = COALESCE(dh.bat_side, ea.bats),
            pitch_hand = COALESCE(dh.pitch_hand, ea.throws_hand)
        FROM dim_espn_athlete_map ea
        WHERE ea.mlb_player_id = dh.player_id
          AND (dh.bat_side IS NULL OR dh.pitch_hand IS NULL)
    """).rowcount
    if backfilled:
        print(f"[espn-athletes] backfilled {backfilled} dim_handedness rows from ESPN")

    total_db = conn.execute("SELECT COUNT(*) FROM dim_espn_athlete_map").fetchone()[0]
    print(f"[espn-athletes] done — fetched {fetched} new, inserted {inserted} | total in DB: {total_db}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest ESPN BET odds and athlete data")
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    parser.add_argument("--start-date", default="2022-01-01",
                        help="Start date for historical odds backfill (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None,
                        help="End date (YYYY-MM-DD); defaults to yesterday")
    parser.add_argument("--skip-odds", action="store_true",
                        help="Skip game odds ingestion")
    parser.add_argument("--skip-athletes", action="store_true",
                        help="Skip athlete profile enrichment")
    parser.add_argument("--max-dates", type=int, default=None,
                        help="Max number of dates to process (for incremental/test runs)")
    parser.add_argument("--max-athletes", type=int, default=None,
                        help="Max athletes to fetch in enrichment mode")
    parser.add_argument("--rate-limit", type=float, default=0.08,
                        help="Seconds between API requests (default 0.08)")
    parser.add_argument("--keep-raw-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_path = Path(args.db_path)
    if not db_path.is_absolute():
        db_path = Path(__file__).parent.parent / db_path

    end_date = (
        date.fromisoformat(args.end_date)
        if args.end_date
        else date.today() - timedelta(days=1)
    )
    start_date = date.fromisoformat(args.start_date)

    with duckdb.connect(str(db_path)) as conn:
        _ensure_tables(conn)

        if not args.skip_odds:
            print(f"[espn-odds] fetching game odds {start_date} → {end_date}")
            run_odds_ingest(conn, start_date, end_date, args.rate_limit, args.max_dates)
            total = conn.execute("SELECT COUNT(*) FROM fact_espn_game_odds").fetchone()[0]
            matched = conn.execute(
                "SELECT COUNT(*) FROM fact_espn_game_odds WHERE mlb_game_id IS NOT NULL"
            ).fetchone()[0]
            print(f"[espn-odds] fact_espn_game_odds total={total:,} | matched_to_mlb={matched:,}")

        if not args.skip_athletes:
            print("[espn-athletes] enriching athlete profiles from ESPN")
            run_athlete_enrichment(conn, args.rate_limit, args.max_athletes)

    # Storage optimization (vacuum)
    try:
        import subprocess, sys
        optimize_path = Path(__file__).parent / "optimize_storage.py"
        if optimize_path.exists() and not args.keep_raw_cache:
            subprocess.run([sys.executable, str(optimize_path),
                           "--db-path", str(db_path)],
                          check=False)
        else:
            with duckdb.connect(str(db_path)) as conn:
                conn.execute("VACUUM")
            print("[optimize] vacuum done")
    except Exception:
        pass


if __name__ == "__main__":
    main()
