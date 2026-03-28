"""
track_outcomes.py
=================
Records whether each prediction in a predictions JSON file came true,
and computes bet-quality meta-features used to train the ML models.

Bet-quality metrics stored per prediction
------------------------------------------
  outcome              1 if the prop triggered, 0 if not, NULL if game not yet played
  chances              at_bats (batters) or outs_recorded (pitchers)
  near_miss            1 if prop missed but player had ≥3 at-bats / ≥12 outs
  insufficient_chances 1 if player had ≤1 at-bat (batters) or ≤9 outs (pitchers)
  early_season         1 if game is in March or April
  injury_return        1 if player came back from IL ≤14 days before game
  bet_quality_score    composite float summarising how "good" the bet decision was
                       independent of the raw outcome

Usage
-----
  python tools/track_outcomes.py                      # process all untracked dates
  python tools/track_outcomes.py --date 2025-07-04    # one specific date
  python tools/track_outcomes.py --predictions-dir data/predictions --db-path data/baseball.duckdb
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, date
from pathlib import Path
from typing import Any

import duckdb


# ---------------------------------------------------------------------------
# Prop → (table, stat_col, threshold) registry
# "total_bases" and "outs_recorded" are computed columns.
# ---------------------------------------------------------------------------

PROP_THRESHOLDS: dict[str, tuple[str, str, int]] = {
    "hit_1plus":    ("batting",  "hits",         1),
    "hit_2plus":    ("batting",  "hits",         2),
    "hit_3plus":    ("batting",  "hits",         3),
    "tb_2plus":     ("batting",  "total_bases",  2),
    "tb_3plus":     ("batting",  "total_bases",  3),
    "tb_4plus":     ("batting",  "total_bases",  4),
    "hr_1plus":     ("batting",  "home_runs",    1),
    "rbi_1plus":    ("batting",  "rbi",          1),
    "rbi_2plus":    ("batting",  "rbi",          2),
    "bb_1plus":     ("batting",  "walks",        1),
    "k_1plus":      ("batting",  "strikeouts",   1),
    "k_3plus":      ("pitching", "strikeouts",   3),
    "k_5plus":      ("pitching", "strikeouts",   5),
    "k_6plus":      ("pitching", "strikeouts",   6),
    "k_7plus":      ("pitching", "strikeouts",   7),
    "k_8plus":      ("pitching", "strikeouts",   8),
    "k_9plus":      ("pitching", "strikeouts",   9),
    "outs_15plus":  ("pitching", "outs_recorded", 15),
    "outs_18plus":  ("pitching", "outs_recorded", 18),
}

# Minimum "meaningful chance" thresholds
_BATTER_MIN_CHANCES   = 3   # at-bats — below this, near-miss doesn't apply
_BATTER_INSUF_CUTOFF  = 1   # at-bats — at or below = insufficient
_PITCHER_NEAR_MISS_OUTS = 12  # ~4 IP — below this, near-miss doesn't apply for pitchers
_PITCHER_INSUF_OUTS   = 9   # ~3 IP — at or below = insufficient


# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_CREATE_OUTCOMES_TABLE = """
CREATE TABLE IF NOT EXISTS fact_prediction_outcomes (
    player_id               INTEGER   NOT NULL,
    player_name             TEXT,
    game_date               TEXT      NOT NULL,
    prop_type               TEXT,
    prop_key                TEXT      NOT NULL,
    prop_label              TEXT,
    base_prob               DOUBLE,
    final_prob              DOUBLE,
    rule_prob               DOUBLE,    -- rule-based prob before ML blend (if applicable)
    confidence              TEXT,
    -- Recommendation tier at prediction time
    recommendation          TEXT,      -- 'bet' | 'watch' | 'skip'
    ev_at_bet               DOUBLE,    -- EV% at prediction time (from model vs scraped line)
    market_odds_at_bet      INTEGER,   -- American odds at prediction time
    best_book_at_bet        TEXT,      -- which book had the best line at prediction time
    kelly_pct_at_bet        DOUBLE,    -- Kelly % suggested at prediction time
    outcome                 INTEGER,
    chances                 INTEGER,
    near_miss               INTEGER,
    insufficient_chances    INTEGER,
    early_season            INTEGER,
    -- Odds / EV columns (populated if historical prop odds are available)
    book_line               DOUBLE,    -- the O/U line from the sportsbook (0.5, 1.5, etc.)
    book_over_price         INTEGER,   -- American odds on the over
    book_under_price        INTEGER,   -- American odds on the under
    book_implied_prob       DOUBLE,    -- sportsbook's implied probability (vig included)
    ev                      DOUBLE,    -- expected value: model_prob - book_implied_prob
    clv                     DOUBLE,    -- closing line value (null until closing line added)
    bet_result              TEXT,      -- 'win' | 'loss' | 'push' | null (with real odds)
    injury_return           INTEGER,
    bet_quality_score       DOUBLE,
    recorded_at             TIMESTAMP,
    -- Per-book odds snapshot at prediction time: {"draftkings": -115, "fanduel": +105, ...}
    -- Populated from AN scraper + ev_calculator; used by betting_record.py to compute
    -- config-aware ROI (filter to currently-enabled books, pick best available odds).
    book_odds_json          TEXT,
    PRIMARY KEY (player_id, game_date, prop_key)
);
"""


# Mapping from our prop_key to The Odds API market name
_PROP_KEY_TO_MARKET: dict[str, str] = {
    "hit_1plus":   "batter_hits",
    "hit_2plus":   "batter_hits",
    "hit_3plus":   "batter_hits",
    "tb_2plus":    "batter_total_bases",
    "tb_3plus":    "batter_total_bases",
    "tb_4plus":    "batter_total_bases",
    "hr_1plus":    "batter_home_runs",
    "rbi_1plus":   "batter_rbis",
    "rbi_2plus":   "batter_rbis",
    "bb_1plus":    "batter_walks",
    "k_1plus":     "batter_strikeouts",
    "k_3plus":     "pitcher_strikeouts",
    "k_5plus":     "pitcher_strikeouts",
    "k_6plus":     "pitcher_strikeouts",
    "k_7plus":     "pitcher_strikeouts",
    "k_8plus":     "pitcher_strikeouts",
    "k_9plus":     "pitcher_strikeouts",
    "outs_15plus": "pitcher_outs",
    "outs_18plus": "pitcher_outs",
}

# The line threshold implied by each prop_key
_PROP_KEY_LINE: dict[str, float] = {
    "hit_1plus": 0.5, "hit_2plus": 1.5, "hit_3plus": 2.5,
    "tb_2plus":  1.5, "tb_3plus":  2.5, "tb_4plus":  3.5,
    "hr_1plus":  0.5,
    "rbi_1plus": 0.5, "rbi_2plus": 1.5,
    "bb_1plus":  0.5,
    "k_1plus":   0.5,
    "k_3plus":   2.5, "k_5plus":  4.5, "k_6plus":  5.5,
    "k_7plus":   6.5, "k_8plus":  7.5, "k_9plus":  8.5,
    "outs_15plus": 14.5, "outs_18plus": 17.5,
}


# ---------------------------------------------------------------------------
# Bet quality scoring
# ---------------------------------------------------------------------------

def _bet_quality_score(
    outcome: int | None,
    near_miss: int,
    insufficient_chances: int,
    early_season: int,
    injury_return: int,
) -> float:
    """Composite bet-quality float in [0, 1].

    Measures how "good" the betting decision was, somewhat independently of
    the binary outcome.  This feeds ML models as a training signal so the
    model can learn to identify bets that were well-reasoned even when they
    lost due to low-probability misses.

    Score breakdown:
      - Prop triggered (outcome=1):                     1.00 base
      - Near-miss (sufficient chances but missed):       0.65 base
      - Plain miss with sufficient chances:              0.35 base
      - Insufficient chances (too few PA/outs):          0.25 base
      - Game not found (outcome=None):                   0.50 base (neutral)
    Context multipliers applied on top:
      - Early season:    × 0.90  (higher variance, less historical data)
      - Injury return:   × 0.85  (performance uncertainty)
    """
    if outcome is None:
        base = 0.50
    elif outcome == 1:
        base = 1.00
    elif near_miss:
        base = 0.65
    elif insufficient_chances:
        base = 0.25
    else:
        base = 0.35

    multiplier = 1.0
    if early_season:
        multiplier *= 0.90
    if injury_return:
        multiplier *= 0.85

    return round(base * multiplier, 4)


# ---------------------------------------------------------------------------
# Data loaders (DuckDB)
# ---------------------------------------------------------------------------

def _load_batting_stats(
    conn: duckdb.DuckDBPyConnection, player_id: int, game_date: str
) -> dict[str, Any] | None:
    """Return actual batting stats for player on game_date, or None."""
    try:
        row = conn.execute(
            """
            SELECT
                at_bats,
                hits,
                doubles,
                triples,
                home_runs,
                rbi,
                walks,
                strikeouts,
                (hits + doubles + 2 * triples + 3 * home_runs) AS total_bases
            FROM fact_player_game_batting
            WHERE player_id = ? AND game_date = ?
            LIMIT 1
            """,
            [player_id, game_date],
        ).fetchone()
        if row is None:
            return None
        return {
            "at_bats":     row[0],
            "hits":        row[1],
            "doubles":     row[2],
            "triples":     row[3],
            "home_runs":   row[4],
            "rbi":         row[5],
            "walks":       row[6],
            "strikeouts":  row[7],
            "total_bases": row[8],
        }
    except Exception:
        return None


def _load_pitching_stats(
    conn: duckdb.DuckDBPyConnection, player_id: int, game_date: str
) -> dict[str, Any] | None:
    """Return actual pitching stats for player on game_date, or None."""
    try:
        row = conn.execute(
            """
            SELECT
                innings_pitched,
                strikeouts,
                CAST(FLOOR(innings_pitched * 3) AS INTEGER) AS outs_recorded
            FROM fact_player_game_pitching
            WHERE player_id = ? AND game_date = ?
            LIMIT 1
            """,
            [player_id, game_date],
        ).fetchone()
        if row is None:
            return None
        return {
            "innings_pitched": row[0],
            "strikeouts":      row[1],
            "outs_recorded":   row[2],
        }
    except Exception:
        return None


def _load_prop_odds(
    conn: duckdb.DuckDBPyConnection,
    player_name: str,
    game_date: str,
    prop_key: str,
) -> dict[str, Any] | None:
    """Look up pre-game odds from fact_historical_prop_odds.

    Returns dict with book_line, over_price, under_price, implied_prob
    or None if no odds data available for this prediction.
    """
    market = _PROP_KEY_TO_MARKET.get(prop_key)
    expected_line = _PROP_KEY_LINE.get(prop_key)
    if not market:
        return None

    try:
        # Try exact line match first; fall back to closest available line
        params: list[Any] = [player_name.lower(), game_date, market]
        line_filter = ""
        if expected_line is not None:
            line_filter = "AND ABS(line - ?) < 0.1"
            params.append(expected_line)

        row = conn.execute(
            f"""
            SELECT line, over_price, under_price
            FROM fact_historical_prop_odds
            WHERE lower(player_name) = lower(?)
              AND game_date = ?
              AND market = ?
              {line_filter}
            ORDER BY bookmaker
            LIMIT 1
            """,
            params,
        ).fetchone()

        if row is None:
            return None

        line, op, up = row
        implied_p = None
        if op is not None:
            if op > 0:
                implied_p = round(100 / (op + 100), 4)
            else:
                implied_p = round(abs(op) / (abs(op) + 100), 4)

        return {
            "book_line":         line,
            "book_over_price":   op,
            "book_under_price":  up,
            "book_implied_prob": implied_p,
        }
    except Exception:
        return None


def _already_tracked(
    conn: duckdb.DuckDBPyConnection, player_id: int, game_date: str, prop_key: str
) -> bool:
    try:
        result = conn.execute(
            """
            SELECT 1 FROM fact_prediction_outcomes
            WHERE player_id = ? AND game_date = ? AND prop_key = ?
            LIMIT 1
            """,
            [player_id, game_date, prop_key],
        ).fetchone()
        return result is not None
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def _evaluate_prediction(
    rec: dict[str, Any],
    game_date: str,
    conn: duckdb.DuckDBPyConnection,
) -> dict[str, Any]:
    """Evaluate a single prediction record and return an outcome row dict."""
    player_id = int(rec["player_id"])
    prop_key  = rec["prop_key"]

    if prop_key not in PROP_THRESHOLDS:
        return {}

    table_key, stat_col, threshold = PROP_THRESHOLDS[prop_key]

    # Load actual stats
    if table_key == "batting":
        stats = _load_batting_stats(conn, player_id, game_date)
        if stats is not None:
            chances = int(stats.get("at_bats") or 0)
            stat_val = int(stats.get(stat_col) or 0)
        else:
            chances = None
            stat_val = None
    else:
        stats = _load_pitching_stats(conn, player_id, game_date)
        if stats is not None:
            chances = int(stats.get("outs_recorded") or 0)
            stat_val = int(stats.get(stat_col) or 0)
        else:
            chances = None
            stat_val = None

    # Outcome
    outcome: int | None = None
    if stat_val is not None:
        outcome = 1 if stat_val >= threshold else 0

    # Bet quality flags
    near_miss = 0
    insufficient_chances = 0

    if outcome is not None and chances is not None:
        if table_key == "batting":
            if outcome == 0 and chances >= _BATTER_MIN_CHANCES:
                near_miss = 1
            if chances <= _BATTER_INSUF_CUTOFF:
                insufficient_chances = 1
        else:
            if outcome == 0 and chances >= _PITCHER_NEAR_MISS_OUTS:
                near_miss = 1
            if chances <= _PITCHER_INSUF_OUTS:
                insufficient_chances = 1

    # Early season: March (3) or April (4)
    try:
        game_month = int(game_date[5:7])
        early_season = 1 if game_month <= 4 else 0
    except (ValueError, IndexError):
        early_season = 0

    # Injury return: already computed in prediction record
    days_back = rec.get("days_since_player_il_activation")
    try:
        days_back = int(days_back) if days_back is not None else None
    except (ValueError, TypeError):
        days_back = None
    injury_return = 1 if (days_back is not None and days_back <= 14) else 0

    quality = _bet_quality_score(
        outcome=outcome,
        near_miss=near_miss,
        insufficient_chances=insufficient_chances,
        early_season=early_season,
        injury_return=injury_return,
    )

    # Look up historical prop odds and compute EV
    odds_data = _load_prop_odds(conn, rec.get("player_name", ""), game_date, prop_key)
    book_line         = odds_data["book_line"]         if odds_data else None
    book_over_price   = odds_data["book_over_price"]   if odds_data else None
    book_under_price  = odds_data["book_under_price"]  if odds_data else None
    book_implied_prob = odds_data["book_implied_prob"] if odds_data else None

    # EV = model_prob - sportsbook_implied_prob (positive = model thinks it hits more than book implies)
    final_prob = rec.get("final_prob") or 0.0
    ev = round(final_prob - book_implied_prob, 4) if book_implied_prob is not None else None

    # Actual bet result (win/loss) — only meaningful when we have odds
    bet_result = None
    if outcome is not None and book_over_price is not None:
        if outcome == 1:
            bet_result = "win"
        elif chances is not None and chances == 0:
            bet_result = "push"    # no at-bats → many books push
        else:
            bet_result = "loss"

    return {
        "player_id":            player_id,
        "player_name":          rec.get("player_name"),
        "game_date":            game_date,
        "prop_type":            rec.get("prop_type"),
        "prop_key":             prop_key,
        "prop_label":           rec.get("prop_label"),
        "base_prob":            rec.get("base_prob"),
        "final_prob":           final_prob,
        "rule_prob":            rec.get("rule_prob"),
        "confidence":           rec.get("confidence"),
        "recommendation":       rec.get("recommendation"),
        "ev_at_bet":            rec.get("ev_per_100"),
        "market_odds_at_bet":   rec.get("market_odds"),
        "best_book_at_bet":     rec.get("best_book"),
        "kelly_pct_at_bet":     rec.get("kelly_pct"),
        "outcome":              outcome,
        "chances":              chances,
        "near_miss":            near_miss,
        "insufficient_chances": insufficient_chances,
        "early_season":         early_season,
        "book_line":            book_line,
        "book_over_price":      book_over_price,
        "book_under_price":     book_under_price,
        "book_implied_prob":    book_implied_prob,
        "ev":                   ev,
        "clv":                  None,    # closing line value — populated separately
        "bet_result":           bet_result,
        "injury_return":        injury_return,
        "bet_quality_score":    quality,
        "recorded_at":          datetime.utcnow().isoformat(sep=" ", timespec="seconds"),
        # Per-book odds snapshot: {"draftkings": -115, "fanduel": +105, ...}
        # Written by generate_predictions.py from AN scraper + ev_calculator data.
        "book_odds_json":       json.dumps(rec["book_odds"]) if rec.get("book_odds") else None,
    }


def _upsert_outcome(conn: duckdb.DuckDBPyConnection, row: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO fact_prediction_outcomes (
            player_id, player_name, game_date, prop_type, prop_key, prop_label,
            base_prob, final_prob, rule_prob, confidence,
            recommendation, ev_at_bet, market_odds_at_bet, best_book_at_bet, kelly_pct_at_bet,
            outcome, chances, near_miss, insufficient_chances,
            early_season,
            book_line, book_over_price, book_under_price, book_implied_prob,
            ev, clv, bet_result,
            injury_return, bet_quality_score, recorded_at,
            book_odds_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            row["player_id"],
            row["player_name"],
            row["game_date"],
            row["prop_type"],
            row["prop_key"],
            row["prop_label"],
            row["base_prob"],
            row["final_prob"],
            row.get("rule_prob"),
            row["confidence"],
            row.get("recommendation"),
            row.get("ev_at_bet"),
            row.get("market_odds_at_bet"),
            row.get("best_book_at_bet"),
            row.get("kelly_pct_at_bet"),
            row["outcome"],
            row["chances"],
            row["near_miss"],
            row["insufficient_chances"],
            row["early_season"],
            row.get("book_line"),
            row.get("book_over_price"),
            row.get("book_under_price"),
            row.get("book_implied_prob"),
            row.get("ev"),
            row.get("clv"),
            row.get("bet_result"),
            row["injury_return"],
            row["bet_quality_score"],
            row["recorded_at"],
            row.get("book_odds_json"),
        ],
    )


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------

def _process_predictions_file(
    json_path: Path,
    conn: duckdb.DuckDBPyConnection,
    force: bool = False,
) -> tuple[int, int]:
    """Process one predictions JSON file.  Returns (inserted, skipped)."""
    stem = json_path.stem  # predictions_YYYY-MM-DD
    parts = stem.split("_", 1)
    if len(parts) < 2:
        print(f"  [outcomes] skipping {json_path.name}: unexpected filename format")
        return 0, 0

    game_date = parts[1]  # YYYY-MM-DD

    try:
        records: list[dict[str, Any]] = json.loads(json_path.read_text())
    except Exception as e:
        print(f"  [outcomes] could not read {json_path.name}: {e}")
        return 0, 0

    inserted = skipped = 0
    for rec in records:
        # Only track positive-EV ★ BET recommendations — watch/skip don't go in the record
        if rec.get("recommendation") != "bet":
            skipped += 1
            continue

        player_id = rec.get("player_id")
        prop_key  = rec.get("prop_key")
        if player_id is None or prop_key is None:
            skipped += 1
            continue

        if not force and _already_tracked(conn, int(player_id), game_date, prop_key):
            skipped += 1
            continue

        row = _evaluate_prediction(rec, game_date, conn)
        if not row:
            skipped += 1
            continue

        _upsert_outcome(conn, row)
        inserted += 1

    return inserted, skipped


# ---------------------------------------------------------------------------
# Summary stats
# ---------------------------------------------------------------------------

def _print_summary(conn: duckdb.DuckDBPyConnection) -> None:
    try:
        stats = conn.execute(
            """
            SELECT
                count(*)                                        AS total,
                sum(CASE WHEN outcome IS NOT NULL THEN 1 END)   AS resolved,
                sum(CASE WHEN outcome = 1 THEN 1 ELSE 0 END)    AS hits,
                sum(CASE WHEN near_miss = 1 THEN 1 ELSE 0 END)  AS near_misses,
                sum(CASE WHEN insufficient_chances = 1 THEN 1 ELSE 0 END) AS insuf,
                round(avg(bet_quality_score), 4)                AS avg_quality
            FROM fact_prediction_outcomes
            """
        ).fetchone()
        if stats and stats[0]:
            total, resolved, hits, near_miss_ct, insuf, avg_q = stats
            hit_rate = (hits / resolved * 100) if resolved else 0
            print(
                f"\n  [outcomes] table summary: {total} total | "
                f"{resolved} resolved | {hits} hits ({hit_rate:.1f}%) | "
                f"{near_miss_ct} near-misses | {insuf} insufficient | "
                f"avg quality {avg_q}"
            )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track prediction outcomes and bet quality")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--predictions-dir", default="data/predictions")
    p.add_argument("--date", default=None,
                   help="YYYY-MM-DD — only process this date's file (default: all untracked)")
    p.add_argument("--force", action="store_true",
                   help="Re-evaluate and overwrite already-tracked rows")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path
    pred_dir = root / args.predictions_dir

    if not db_path.exists():
        print(f"[outcomes] DB not found: {db_path}")
        return

    conn = duckdb.connect(str(db_path))
    conn.execute(_CREATE_OUTCOMES_TABLE)
    # Migration: add book_odds_json for DBs created before this column existed
    try:
        conn.execute(
            "ALTER TABLE fact_prediction_outcomes ADD COLUMN IF NOT EXISTS book_odds_json TEXT"
        )
    except Exception:
        pass

    # Collect files to process
    if args.date:
        files = [pred_dir / f"predictions_{args.date}.json"]
    else:
        files = sorted(pred_dir.glob("predictions_????-??-??.json"))

    if not files:
        print("[outcomes] no prediction files found")
        return

    total_ins = total_skip = 0
    for f in files:
        if not f.exists():
            print(f"  [outcomes] {f.name} not found, skipping")
            continue
        ins, skip = _process_predictions_file(f, conn, force=args.force)
        print(f"  [outcomes] {f.name}: +{ins} recorded, {skip} skipped")
        total_ins += ins
        total_skip += skip

    conn.commit()
    print(f"\n[outcomes] done — {total_ins} new rows, {total_skip} skipped")
    _print_summary(conn)
    conn.close()


if __name__ == "__main__":
    main()
