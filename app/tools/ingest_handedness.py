"""Fetch player handedness (bat side + pitch hand) for all known players
from the MLB Stats API and store in DuckDB dim_handedness table.

Run standalone:
    python tools/ingest_handedness.py
Or via pipeline:
    python tools/run_pipeline.py ingest-handedness
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import pandas as pd


_SCHEMA_HANDEDNESS = """
create table if not exists dim_handedness (
    player_id    integer primary key,
    full_name    text,
    bat_side     text,   -- L / R / S (switch hitter)
    pitch_hand   text,   -- L / R / S
    updated_date text
)
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest player handedness from MLB Stats API")
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    parser.add_argument(
        "--max-players",
        type=int,
        default=None,
        help="Cap the number of new players fetched per run (useful for incremental testing)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-fetch players already in dim_handedness",
    )
    return parser.parse_args()


def _coerce(obj) -> dict:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True)
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in obj.__dict__.items() if not k.startswith("_")}
    if isinstance(obj, dict):
        return obj
    return {}


def _get_code(field) -> str | None:
    """Extract .code from a hand/side object that may be dict or object."""
    if field is None:
        return None
    if isinstance(field, dict):
        return field.get("code")
    return getattr(field, "code", None)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    import mlbstatsapi
    from datetime import date

    today = date.today().isoformat()
    mlb = mlbstatsapi.Mlb()

    with duckdb.connect(str(db_path)) as conn:
        conn.execute(_SCHEMA_HANDEDNESS)

        # All player IDs tracked in our fact tables
        all_pids_df = conn.execute(
            """
            select distinct player_id from (
                select player_id from fact_player_game_batting  where player_id is not null
                union
                select player_id from fact_player_game_pitching where player_id is not null
            )
            """
        ).fetchdf()

        if all_pids_df.empty:
            print("[handedness] no player IDs found in fact tables — run build-db first")
            return

        existing_ids: set[int] = set()
        if not args.force_refresh:
            existing_ids = set(
                int(r) for r in conn.execute("select player_id from dim_handedness").fetchdf()["player_id"].tolist()
            )

        player_ids = [
            int(pid)
            for pid in all_pids_df["player_id"].tolist()
            if int(pid) not in existing_ids
        ]

        if args.max_players:
            player_ids = player_ids[: args.max_players]

        print(f"[handedness] {len(player_ids)} new players to fetch (already have {len(existing_ids)})")

        if not player_ids:
            total = conn.execute("select count(*) from dim_handedness").fetchone()[0]
            print(f"[handedness] dim_handedness rows: {total} (all up to date)")
            return

        rows = []
        for i, player_id in enumerate(player_ids):
            try:
                player = mlb.get_person(player_id)
                if player is None:
                    continue
                d = _coerce(player)

                bat = d.get("bat_side") or d.get("batSide")
                hand = d.get("pitch_hand") or d.get("pitchHand")
                full_name = d.get("full_name") or d.get("fullName") or ""

                rows.append(
                    {
                        "player_id": player_id,
                        "full_name": full_name,
                        "bat_side": _get_code(bat),
                        "pitch_hand": _get_code(hand),
                        "updated_date": today,
                    }
                )

                if (i + 1) % 100 == 0:
                    print(f"  fetched {i + 1}/{len(player_ids)}")
                time.sleep(0.04)  # polite rate limiting (~25 req/s)

            except Exception as exc:
                print(f"  player {player_id} failed: {exc}")
                continue

        if rows:
            df = pd.DataFrame(rows)
            # Ensure unique index exists for ON CONFLICT to work
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_dim_handedness_pid ON dim_handedness (player_id)"
            )
            conn.execute(
                """
                insert into dim_handedness
                select * from df
                on conflict (player_id) do update set
                    full_name    = excluded.full_name,
                    bat_side     = excluded.bat_side,
                    pitch_hand   = excluded.pitch_hand,
                    updated_date = excluded.updated_date
                """
            )
            print(f"[handedness] inserted/updated {len(rows)} player records")
        else:
            print("[handedness] nothing to insert")

        total = conn.execute("select count(*) from dim_handedness").fetchone()[0]
        coverage = conn.execute(
            """
            select
                sum(case when bat_side is not null then 1 else 0 end) as has_bat,
                sum(case when pitch_hand is not null then 1 else 0 end) as has_pitch
            from dim_handedness
            """
        ).fetchone()
        print(
            f"[handedness] dim_handedness total={total} | "
            f"bat_side_filled={coverage[0]} | pitch_hand_filled={coverage[1]}"
        )


if __name__ == "__main__":
    main()
