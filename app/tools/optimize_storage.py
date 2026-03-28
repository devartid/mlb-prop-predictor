from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deduplicate tables, vacuum DuckDB, and optionally clear raw cache files"
    )
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    parser.add_argument("--drop-raw-cache", action="store_true")
    parser.add_argument(
        "--drop-statsapi-cache",
        action="store_true",
        help="Also remove data/mlb_statsapi/game_boxscores.jsonl (disabled by default)",
    )
    return parser.parse_args()


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_exists(con: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    return (
        con.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_name = ?
            """,
            [table_name],
        ).fetchone()[0]
        > 0
    )


def _columns_for_table(con: duckdb.DuckDBPyConnection, table_name: str) -> set[str]:
    return {
        r[0]
        for r in con.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'main' AND table_name = ?
            """,
            [table_name],
        ).fetchall()
    }


def dedupe_table_by_keys(con: duckdb.DuckDBPyConnection, table_name: str, keys: list[str]) -> None:
    if not _table_exists(con, table_name):
        return

    cols = _columns_for_table(con, table_name)
    if not all(k in cols for k in keys):
        return

    qt = _quote_ident(table_name)
    key_sql = ", ".join(_quote_ident(k) for k in keys)
    before = con.execute(f"SELECT COUNT(*) FROM {qt}").fetchone()[0]
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {qt} AS
        SELECT * EXCLUDE (_rn)
        FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY {key_sql} ORDER BY 1) AS _rn
            FROM {qt}
        )
        WHERE _rn = 1
        """
    )
    after = con.execute(f"SELECT COUNT(*) FROM {qt}").fetchone()[0]
    removed = before - after
    if removed > 0:
        print(f"[optimize] deduped {table_name}: removed {removed:,} duplicate rows")


def dedupe_known_tables(con: duckdb.DuckDBPyConnection) -> None:
    # Key-based dedupe keeps one row per natural key while preserving full data coverage.
    dedupe_table_by_keys(con, "raw_statsapi_boxscores", ["game_id"])
    dedupe_table_by_keys(con, "fact_team_game", ["game_id", "team_id"])
    dedupe_table_by_keys(con, "fact_player_game_batting", ["game_id", "team_id", "player_id"])
    dedupe_table_by_keys(con, "fact_player_game_pitching", ["game_id", "team_id", "player_id"])
    dedupe_table_by_keys(con, "season_player_batting", ["season", "player_id"])
    dedupe_table_by_keys(con, "season_player_pitching", ["season", "player_id"])


def vacuum_db(con: duckdb.DuckDBPyConnection) -> None:
    print("[optimize] running VACUUM")
    con.execute("VACUUM")


def compact_database_file(db_path: Path) -> None:
    compact_path = db_path.with_name(db_path.stem + "_compact.duckdb")
    if compact_path.exists():
        compact_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        source_db = con.execute("PRAGMA database_list").fetchone()[1]
        con.execute(f"ATTACH '{compact_path.as_posix()}' AS compact")
        con.execute(f"COPY FROM DATABASE {source_db} TO compact")
        con.execute("DETACH compact")
    finally:
        con.close()

    old_size = db_path.stat().st_size
    new_size = compact_path.stat().st_size
    if new_size <= old_size:
        db_path.unlink()
        compact_path.rename(db_path)
        print(
            f"[optimize] compacted database file: "
            f"{old_size / (1024**3):.2f} GiB -> {new_size / (1024**3):.2f} GiB"
        )
    else:
        compact_path.unlink(missing_ok=True)
        print("[optimize] compacted copy was not smaller; kept existing DB file")


def cleanup_raw_cache(root: Path, drop_statsapi_cache: bool = False) -> None:
    candidates = [
        root / "data" / "baseball.duckdb.tmp",
        root / "data" / "baseball.duckdb.wal",
    ]
    if drop_statsapi_cache:
        candidates.append(root / "data" / "mlb_statsapi" / "game_boxscores.jsonl")

    for path in candidates:
        if path.exists() and path.is_file():
            size = path.stat().st_size
            path.unlink()
            print(f"[optimize] removed cache file: {path} ({size / (1024**3):.2f} GiB)")


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[optimize] database not found: {db_path}")
        return

    con = duckdb.connect(str(db_path))
    try:
        dedupe_known_tables(con)
        vacuum_db(con)
        size_row = con.execute("PRAGMA database_size").fetchone()
        print(f"[optimize] database size after vacuum: {size_row[1]}")
    finally:
        con.close()

    compact_database_file(db_path)

    if args.drop_raw_cache:
        cleanup_raw_cache(root, drop_statsapi_cache=args.drop_statsapi_cache)


if __name__ == "__main__":
    main()
