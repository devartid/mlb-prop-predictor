"""
ingest_injury_history.py
========================
Ingest MLB injury-related transaction history and build player injury snapshots.

Data source:
  MLB Stats API /api/v1/transactions (transactionTypes=SC - Status Change)

Writes:
  - fact_player_injury_events
  - dim_player_injury_snapshot
"""
from __future__ import annotations

import argparse
import json
import re
import ssl
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

_MLB_BASE = "https://statsapi.mlb.com/api/v1"

try:
    import certifi

    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest injury transaction history from MLB Stats API")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--seasons-back", type=int, default=5)
    p.add_argument("--sleep-seconds", type=float, default=0.25)
    return p.parse_args()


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
                print(f"[injuries] API failure for {path}: {exc}")
                return {}
            time.sleep(1.0 * (attempt + 1))
    return {}


def _parse_il_days(desc: str) -> int | None:
    d = desc.lower()
    if "60-day" in d or "60 day" in d:
        return 60
    if "15-day" in d or "15 day" in d:
        return 15
    if "10-day" in d or "10 day" in d:
        return 10
    return None


def _parse_event_kind(desc: str) -> str | None:
    d = desc.lower()
    if "placed" in d and "injured list" in d:
        return "il_placed"
    if "transferred" in d and "injured list" in d:
        return "il_placed"
    if "activated" in d and "injured list" in d:
        return "il_activated"
    if "returned" in d and "injured list" in d:
        return "il_activated"
    if "reinstated" in d and "injured list" in d:
        return "il_activated"
    return None


def _extract_injury_text(desc: str) -> str | None:
    # Common format: "... injured list. Right shoulder inflammation."
    if "." in desc:
        tail = desc.split(".", 1)[1].strip()
        if tail:
            return tail
    m = re.search(r"injured list\.?\s*(.*)$", desc, flags=re.IGNORECASE)
    if m:
        tail = (m.group(1) or "").strip()
        return tail or None
    return None


def fetch_injury_events(seasons_back: int, sleep_seconds: float) -> list[dict[str, Any]]:
    today = date.today()
    start_year = today.year - seasons_back + 1

    all_rows: list[dict[str, Any]] = []
    for year in range(start_year, today.year + 1):
        start_date = f"{year}-01-01"
        end_date = f"{year}-12-31" if year < today.year else today.isoformat()

        print(f"[injuries] transactions {start_date} -> {end_date}")
        payload = _api_get(
            "transactions",
            {
                "sportId": "1",
                "startDate": start_date,
                "endDate": end_date,
                "transactionTypes": "SC",  # Status Change carries IL placed/activated events
            },
        )
        txs = payload.get("transactions", [])
        print(f"  [injuries] year={year}, total_status_changes={len(txs)}")

        for t in txs:
            desc = (t.get("description") or "").strip()
            if not desc:
                continue

            event_kind = _parse_event_kind(desc)
            if not event_kind:
                continue

            person = t.get("person") or {}
            team = t.get("toTeam") or t.get("fromTeam") or t.get("team") or {}
            player_id = person.get("id")
            event_date = t.get("effectiveDate") or t.get("date")
            if not player_id or not event_date:
                continue

            all_rows.append(
                {
                    "event_id": t.get("id"),
                    "event_date": event_date,
                    "player_id": player_id,
                    "player_name": person.get("fullName"),
                    "team_id": team.get("id"),
                    "team_name": team.get("name"),
                    "event_kind": event_kind,
                    "transaction_type_code": t.get("typeCode"),
                    "transaction_type_desc": t.get("typeDesc"),
                    "description": desc,
                    "il_days": _parse_il_days(desc),
                    "injury_text": _extract_injury_text(desc),
                    "source": "mlb_statsapi_transactions",
                }
            )

        time.sleep(max(0.0, sleep_seconds))

    return all_rows


def write_tables(db_path: Path, rows: list[dict[str, Any]]) -> None:
    events_df = pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=[
            "event_id",
            "event_date",
            "player_id",
            "player_name",
            "team_id",
            "team_name",
            "event_kind",
            "transaction_type_code",
            "transaction_type_desc",
            "description",
            "il_days",
            "injury_text",
            "source",
        ]
    )

    if not events_df.empty:
        events_df = events_df.drop_duplicates(
            subset=["event_id", "player_id", "event_date", "event_kind"], keep="last"
        ).reset_index(drop=True)

    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            """
            create table if not exists fact_player_injury_events (
                event_id               integer,
                event_date             text,
                player_id              integer,
                player_name            text,
                team_id                integer,
                team_name              text,
                event_kind             text,
                transaction_type_code  text,
                transaction_type_desc  text,
                description            text,
                il_days                integer,
                injury_text            text,
                source                 text
            )
            """
        )

        # Rebuild the injury-event table each run for clean consistency.
        conn.execute("delete from fact_player_injury_events")

        conn.register("_tmp_injury_events", events_df)
        if not events_df.empty:
            conn.execute("insert into fact_player_injury_events select * from _tmp_injury_events")
        conn.unregister("_tmp_injury_events")

        # Latest injury/activation timeline per player.
        conn.execute(
            """
            create or replace table dim_player_injury_snapshot as
            with base as (
                select
                    player_id,
                    any_value(player_name) as player_name,
                    max(case when event_kind = 'il_placed' then try_cast(event_date as date) end) as last_il_placed_date,
                    max(case when event_kind = 'il_activated' then try_cast(event_date as date) end) as last_il_activated_date,
                    max(case when event_kind = 'il_placed' then il_days end) as last_il_days,
                    any_value(
                        case
                            when event_kind = 'il_placed' then injury_text
                            else null
                        end
                    ) as last_injury_text
                from fact_player_injury_events
                where player_id is not null
                group by player_id
            )
            select
                player_id,
                player_name,
                last_il_placed_date,
                last_il_activated_date,
                last_il_days,
                last_injury_text,
                case
                    when last_il_placed_date is not null
                     and (last_il_activated_date is null or last_il_placed_date > last_il_activated_date)
                    then 1 else 0
                end as currently_on_il_from_transactions,
                case
                    when last_il_activated_date is null then null
                    else datediff('day', last_il_activated_date, current_date)
                end as days_since_last_activation,
                case
                    when last_il_placed_date is null then null
                    else datediff('day', last_il_placed_date, current_date)
                end as days_since_last_il_placement
            from base
            """
        )

        snapshot_count = conn.execute("select count(*) from dim_player_injury_snapshot").fetchone()[0]

    print(f"[injuries] wrote events={len(events_df)} | snapshots={snapshot_count}")


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    rows = fetch_injury_events(seasons_back=args.seasons_back, sleep_seconds=args.sleep_seconds)
    write_tables(db_path=db_path, rows=rows)


if __name__ == "__main__":
    main()
