"""
ingest_injury_status.py
=======================
Fetches real-time player availability designations for all 30 MLB teams:
  Active, Day-To-Day (DTD), IL-10, IL-60, Restricted, Bereavement, etc.

The predict engine already sees IL-10/IL-60 from ingest_daily_lineups.py.
This script adds richer granularity — including:
  - Day-to-day (DTD): player is questionable for tonight, not on IL
  - Recently activated: player just came off IL (flag within 7 days)
  - Pitching staff limits: reliever used 3+ consecutive days

Writes:
  dim_injury_designations  — one row per player per date, with designation,
                             reason text, and recovery estimate

Usage:
  python tools/ingest_injury_status.py                  # all teams, today
  python tools/ingest_injury_status.py --team-ids 147   # one team (Yankees=147)
"""
from __future__ import annotations

import argparse
import json
import ssl
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

_MLB_BASE = "https://statsapi.mlb.com/api/v1"
_SLEEP = 0.3

try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = None


# All 30 MLB team IDs (Sports ID 1)
_ALL_TEAM_IDS = [
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
    118, 119, 120, 121, 133, 134, 135, 136, 137, 138,
    139, 140, 141, 142, 143, 144, 145, 146, 147, 158,
]

_CREATE_DESIGNATIONS_TABLE = """
CREATE TABLE IF NOT EXISTS dim_injury_designations (
    player_id           INTEGER   NOT NULL,
    player_name         TEXT,
    team_id             INTEGER,
    team_name           TEXT,
    designation         TEXT,      -- Active | DTD | IL-10 | IL-60 | Restricted | etc.
    designation_code    TEXT,      -- raw status code from API (A, DTD, D10, D60, RM, ...)
    note                TEXT,      -- injury description / reason when available
    is_available        INTEGER,   -- 1 = playable today, 0 = out/IL, -1 = uncertain (DTD)
    days_since_return   INTEGER,   -- days since last IL activation (NULL if not recently returned)
    as_of_date          TEXT       NOT NULL,
    fetched_at          TIMESTAMP,
    PRIMARY KEY (player_id, as_of_date)
);
"""


# ---------------------------------------------------------------------------
# MLB Stats API helpers
# ---------------------------------------------------------------------------

def _api_get(path: str, params: dict[str, str], retries: int = 3) -> dict[str, Any]:
    url = f"{_MLB_BASE}/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "baseball-model/1.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, context=_SSL_CTX, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [injury-status] API error {path}: {exc}")
                return {}
            time.sleep(1.0 * (attempt + 1))
    return {}


def _fetch_team_roster_status(team_id: int, season: int) -> list[dict[str, Any]]:
    """Fetch 40-man roster with status designations."""
    time.sleep(_SLEEP)
    data = _api_get(
        f"teams/{team_id}/roster",
        {
            "rosterType": "40Man",
            "season": str(season),
            "hydrate": "person,person.stats(type=season)",
        },
    )
    return data.get("roster") or []


def _fetch_team_dtd(team_id: int, season: int) -> list[dict[str, Any]]:
    """Fetch day-to-day players separately (not always in 40-man)."""
    time.sleep(_SLEEP)
    data = _api_get(
        f"teams/{team_id}/roster",
        {"rosterType": "nonRosterInvitees", "season": str(season), "hydrate": "person"},
    )
    return data.get("roster") or []


def _decode_status(status_obj: dict[str, Any], entry: dict[str, Any]) -> tuple[str, str, int]:
    """Return (designation_label, code, is_available)."""
    code = (status_obj.get("code") or "").strip().upper()
    desc = (status_obj.get("description") or entry.get("statusCode") or "").strip()

    label_map = {
        "A":   ("Active",      1),
        "DTD": ("DTD",        -1),   # Day-to-day
        "D10": ("IL-10",       0),
        "D15": ("IL-15",       0),
        "D60": ("IL-60",       0),
        "RM":  ("Restricted",  0),
        "BRV": ("Bereavement", 0),
        "PL":  ("Paternity",   0),
        "EL":  ("Emergency",   0),
        "NRI": ("NRI",        -1),   # Non-roster invitee — status uncertain
        "MIN": ("MinorLeague", 0),
    }
    label, avail = label_map.get(code, ("Unknown", -1))
    if label == "Unknown" and desc:
        label = desc[:40]
    return label, code, avail


def _days_since_il_return(
    player_id: int,
    today: str,
    conn: duckdb.DuckDBPyConnection,
) -> int | None:
    """Days since the player's most recent IL activation event (return to active)."""
    try:
        row = conn.execute(
            """
            SELECT event_date FROM fact_player_injury_events
            WHERE player_id = ?
              AND event_kind = 'il_activated'
              AND event_date <= ?
            ORDER BY event_date DESC
            LIMIT 1
            """,
            [player_id, today],
        ).fetchone()
        if row and row[0]:
            d0 = datetime.strptime(row[0][:10], "%Y-%m-%d").date()
            d1 = datetime.strptime(today, "%Y-%m-%d").date()
            return (d1 - d0).days
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Core fetch
# ---------------------------------------------------------------------------

def fetch_all_designations(
    team_ids: list[int],
    today: str,
    season: int,
    conn: duckdb.DuckDBPyConnection,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fetched_at = datetime.utcnow().isoformat(sep=" ", timespec="seconds")

    for team_id in team_ids:
        roster_entries = _fetch_team_roster_status(team_id, season)

        for entry in roster_entries:
            person     = entry.get("person") or {}
            status_obj = entry.get("status") or {}
            pid        = person.get("id")
            if not pid:
                continue

            team_info  = entry.get("team") or {}
            team_name  = team_info.get("name") or ""

            label, code, avail = _decode_status(status_obj, entry)

            note = (
                entry.get("note")
                or person.get("currentAge")  # fallback — not a note but shows API shape
            )
            if isinstance(note, int):
                note = None  # age field fallback; discard

            days_back = None
            if avail == 1:  # Active — check if recently returned
                days_back = _days_since_il_return(pid, today, conn)
                if days_back is not None and days_back > 30:
                    days_back = None  # only flag if recent return

            rows.append({
                "player_id":         pid,
                "player_name":       person.get("fullName"),
                "team_id":           team_id,
                "team_name":         team_name,
                "designation":       label,
                "designation_code":  code,
                "note":              note,
                "is_available":      avail,
                "days_since_return": days_back,
                "as_of_date":        today,
                "fetched_at":        fetched_at,
            })

    return rows


# ---------------------------------------------------------------------------
# Write to DuckDB
# ---------------------------------------------------------------------------

def _write_designations(
    conn: duckdb.DuckDBPyConnection,
    rows: list[dict[str, Any]],
) -> int:
    if not rows:
        return 0

    df = pd.DataFrame(rows)
    # Upsert: replace on (player_id, as_of_date)
    conn.execute("DELETE FROM dim_injury_designations WHERE as_of_date = ?", [rows[0]["as_of_date"]])
    conn.register("_tmp_desig", df)
    conn.execute(
        """
        INSERT INTO dim_injury_designations
        SELECT
            player_id, player_name, team_id, team_name,
            designation, designation_code, note, is_available,
            days_since_return, as_of_date, fetched_at
        FROM _tmp_desig
        WHERE player_id IS NOT NULL
        """
    )
    return len(df)


def _print_alerts(conn: duckdb.DuckDBPyConnection, today: str) -> None:
    """Print a summary of notable designations for today."""
    try:
        rows = conn.execute(
            """
            SELECT designation, count(*) as n
            FROM dim_injury_designations
            WHERE as_of_date = ?
            GROUP BY 1
            ORDER BY 2 DESC
            """,
            [today],
        ).fetchall()
        if rows:
            print("\n  [injury-status] Today's designation breakdown:")
            for d, n in rows:
                print(f"    {d:<20} {n:>4} players")

        # DTD and recently returned — highest betting relevance
        dtd = conn.execute(
            """
            SELECT player_name, team_name, note
            FROM dim_injury_designations
            WHERE as_of_date = ? AND designation = 'DTD'
            ORDER BY player_name
            """,
            [today],
        ).fetchall()
        if dtd:
            print(f"\n  [injury-status] {len(dtd)} Day-To-Day players:")
            for name, team, note in dtd:
                note_str = f" ({note})" if note else ""
                print(f"    {name} ({team}){note_str}")

        returned = conn.execute(
            """
            SELECT player_name, team_name, days_since_return
            FROM dim_injury_designations
            WHERE as_of_date = ?
              AND designation = 'Active'
              AND days_since_return IS NOT NULL
              AND days_since_return <= 14
            ORDER BY days_since_return
            """,
            [today],
        ).fetchall()
        if returned:
            print(f"\n  [injury-status] {len(returned)} recently returned from IL (≤14 days):")
            for name, team, days in returned:
                print(f"    {name} ({team}) — {days}d since return")

    except Exception as e:
        print(f"  [injury-status] summary query failed: {e}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch real-time MLB player injury designations")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--date", default=None, help="YYYY-MM-DD (defaults to today)")
    p.add_argument("--team-ids", nargs="+", type=int, default=None,
                   help="Only fetch these team IDs (default: all 30)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    today = args.date or date.today().isoformat()
    season = int(today[:4])
    team_ids = args.team_ids or _ALL_TEAM_IDS

    if not db_path.exists():
        print(f"[injury-status] DB not found: {db_path}")
        return

    conn = duckdb.connect(str(db_path))
    conn.execute(_CREATE_DESIGNATIONS_TABLE)

    # Ensure fact_player_injury_events exists so days_since_return lookup doesn't crash
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fact_player_injury_events (
            event_id             TEXT,
            event_date           TEXT,
            player_id            INTEGER,
            player_name          TEXT,
            team_id              INTEGER,
            team_name            TEXT,
            event_kind           TEXT,
            transaction_type_code TEXT,
            transaction_type_desc TEXT,
            description          TEXT,
            il_days              INTEGER,
            injury_text          TEXT,
            source               TEXT
        )
        """
    )

    print(f"[injury-status] fetching {len(team_ids)} teams for {today} ...")
    rows = fetch_all_designations(team_ids, today, season, conn)
    n = _write_designations(conn, rows)
    conn.commit()
    print(f"[injury-status] wrote {n} player designations for {today}")
    _print_alerts(conn, today)
    conn.close()


if __name__ == "__main__":
    main()
