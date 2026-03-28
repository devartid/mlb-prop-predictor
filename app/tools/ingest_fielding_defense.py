"""Ingest fielding / defensive rankings from FanGraphs via pybaseball.

Creates season_player_fielding in DuckDB with:
  - Per-player, per-position, per-season defensive metrics
  - UZR (Ultimate Zone Rating)
  - DRS (Defensive Runs Saved)
  - OAA (Outs Above Average — Statcast era, 2016+)
  - Def (combined defensive runs)
  - ARM / RNG (component ratings)
  - Position-year ranking (rank within position for that season)

Also creates dim_position_defense_rank: the positional defensive tier
(elite/above_avg/avg/below_avg/poor) for each player-season, used as a
feature for "is this batter facing a premium defender at their likely hit
zone?"

Run standalone:
    python tools/ingest_fielding_defense.py [--seasons-back 10]
Or via pipeline:
    python tools/run_pipeline.py ingest-fielding
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


# FanGraphs fielding column → canonical name mapping
_FIELD_COLS: dict[str, str] = {
    "Name":    "player_name",
    "Team":    "team",
    "IDfg":    "fangraphs_id",
    "Age":     "age",
    "Pos":     "position",
    "G":       "games",
    "GS":      "games_started",
    "Inn":     "innings",
    "A":       "assists",
    "E":       "errors",
    "FE":      "fielding_errors",
    "TE":      "throwing_errors",
    "DP":      "double_plays",
    "DRS":     "drs",
    "UZR":     "uzr",
    "UZR/150": "uzr_150",
    "Def":     "def_runs",
    "OAA":     "oaa",
    "ARM":     "arm",
    "RngR":    "range_runs",
    "ErrR":    "error_runs",
    "Rdrs":    "rdrs",
    "DPR":     "dpr",
}


def _safe_float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _pull_fielding_year(year: int) -> pd.DataFrame:
    """Pull FanGraphs fielding stats for a given season via pybaseball."""
    from pybaseball import fielding_stats

    try:
        df = fielding_stats(year, qual=0)
        df = df.copy()
        df["season"] = year
        return df
    except Exception as exc:
        print(f"  [fielding] fielding_stats({year}) failed: {exc}")
        return pd.DataFrame()


def _normalize(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Rename columns to canonical names, keep only relevant ones."""
    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    df["season"] = year

    rename = {src: dst for src, dst in _FIELD_COLS.items() if src in df.columns}
    df = df.rename(columns=rename)

    # Ensure all canonical columns exist
    canonical = list(_FIELD_COLS.values()) + ["season"]
    for col in canonical:
        if col not in df.columns:
            df[col] = None

    out = df[canonical].copy()
    out["source"] = "pybaseball_fangraphs"

    # Dedup: one row per (season, player, team, position)
    keys = [c for c in ("season", "player_name", "team", "position") if c in out.columns]
    out = out.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    return out


def _add_position_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Rank each player within their position for each season by Def runs."""
    if df.empty or "def_runs" not in df.columns:
        return df

    df = df.copy()
    df["def_runs_f"] = df["def_runs"].apply(_safe_float)
    df["position_season_rank"] = df.groupby(["season", "position"])["def_runs_f"].rank(
        ascending=False, method="min", na_option="bottom"
    )
    # 5-tier label
    df["def_tier"] = pd.cut(
        df["position_season_rank"],
        bins=[0, 5, 15, 30, 50, float("inf")],
        labels=["elite", "above_avg", "avg", "below_avg", "poor"],
        right=True,
    ).astype(str)
    df = df.drop(columns=["def_runs_f"])
    return df


def upsert_fielding(conn: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    if df.empty:
        return

    conn.execute(
        """
        create table if not exists season_player_fielding (
            season               integer,
            player_name          text,
            team                 text,
            fangraphs_id         text,
            age                  double,
            position             text,
            games                double,
            games_started        double,
            innings              double,
            assists              double,
            errors               double,
            fielding_errors      double,
            throwing_errors      double,
            double_plays         double,
            drs                  double,
            uzr                  double,
            uzr_150              double,
            def_runs             double,
            oaa                  double,
            arm                  double,
            range_runs           double,
            error_runs           double,
            rdrs                 double,
            dpr                  double,
            source               text,
            position_season_rank double,
            def_tier             text
        )
        """
    )
    # Register and upsert — DuckDB doesn't support upsert on non-PK tables easily,
    # so we load into temp and merge by deleting existing season rows first.
    seasons = df["season"].dropna().unique().tolist()
    for s in seasons:
        conn.execute("delete from season_player_fielding where season = ?", [int(s)])

    conn.register("_fielding_tmp", df)
    conn.execute(
        """
        insert into season_player_fielding
        select
            cast(season as integer),
            player_name,
            team,
            cast(fangraphs_id as text),
            cast(age as double),
            position,
            cast(games as double),
            cast(games_started as double),
            cast(innings as double),
            cast(assists as double),
            cast(errors as double),
            cast(fielding_errors as double),
            cast(throwing_errors as double),
            cast(double_plays as double),
            cast(drs as double),
            cast(uzr as double),
            cast(uzr_150 as double),
            cast(def_runs as double),
            cast(oaa as double),
            cast(arm as double),
            cast(range_runs as double),
            cast(error_runs as double),
            cast(rdrs as double),
            cast(dpr as double),
            source,
            cast(position_season_rank as double),
            def_tier
        from _fielding_tmp
        """
    )
    conn.unregister("_fielding_tmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest FanGraphs fielding/defensive stats")
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    parser.add_argument("--seasons-back", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    today = date.today()
    # Use completed seasons only (avoid partial FanGraphs data before April)
    last_year = today.year - 1 if today.month < 4 else today.year
    first_year = last_year - args.seasons_back + 1

    print(f"[fielding] fetching FanGraphs fielding stats for {first_year}–{last_year}")

    all_frames: list[pd.DataFrame] = []
    for year in range(first_year, last_year + 1):
        print(f"  [fielding] season {year}")
        raw = _pull_fielding_year(year)
        if raw.empty:
            continue
        norm = _normalize(raw, year)
        norm = _add_position_ranks(norm)
        if not norm.empty:
            all_frames.append(norm)

    if not all_frames:
        print("[fielding] no fielding data retrieved")
        return

    combined = pd.concat(all_frames, ignore_index=True)
    print(f"[fielding] total rows to insert: {len(combined)}")

    with duckdb.connect(str(db_path)) as conn:
        upsert_fielding(conn, combined)
        total = conn.execute("select count(*) from season_player_fielding").fetchone()[0]
        print(f"[fielding] season_player_fielding total rows: {total}")

        # Summary by position
        summary = conn.execute(
            """
            select position, count(distinct season) as seasons,
                   round(avg(def_runs), 2) as avg_def, round(avg(uzr), 2) as avg_uzr
            from season_player_fielding
            where position is not null
            group by position
            order by position
            """
        ).fetchdf()
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
