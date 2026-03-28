from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generic conditional probability query engine")
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    parser.add_argument("--table", default="feat_player_game_props")
    parser.add_argument("--event-col", required=True, help="Binary event column, e.g. hit_1_plus")
    parser.add_argument("--condition-sql", required=True, help="SQL condition over table columns")
    parser.add_argument("--group-by", default="", help="Comma-separated columns, e.g. player_id,player_name")
    parser.add_argument("--min-sample", type=int, default=10)
    parser.add_argument("--limit", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    with duckdb.connect(str(db_path)) as conn:
        if args.group_by.strip():
            group_cols = [c.strip() for c in args.group_by.split(",") if c.strip()]
            select_cols = ", ".join(group_cols)
            query = f"""
                select
                    {select_cols},
                    count(*) as sample_size,
                    sum(case when {args.event_col} = 1 then 1 else 0 end) as successes,
                    cast(sum(case when {args.event_col} = 1 then 1 else 0 end) as double) / count(*) as conditional_probability
                from {args.table}
                where {args.condition_sql}
                group by {select_cols}
                having count(*) >= ?
                order by conditional_probability desc, sample_size desc
                limit ?
            """
            df = conn.execute(query, [args.min_sample, args.limit]).fetchdf()
        else:
            query = f"""
                select
                    count(*) as sample_size,
                    sum(case when {args.event_col} = 1 then 1 else 0 end) as successes,
                    cast(sum(case when {args.event_col} = 1 then 1 else 0 end) as double) / nullif(count(*), 0) as conditional_probability
                from {args.table}
                where {args.condition_sql}
            """
            df = conn.execute(query).fetchdf()

    if df.empty:
        print("No rows for the requested condition")
        return

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
