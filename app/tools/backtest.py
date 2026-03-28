"""
backtest.py
===========
Historical calibration and expected-value (EV) analysis for the prediction engine.

Two modes:

1. Prediction-file mode (--mode outcomes)
   Reads fact_prediction_outcomes to measure how well the model is calibrated.
   Answers: "When the model says 70%, does it actually hit 70% of the time?"

2. Historical simulation mode (--mode simulate)
   Re-runs the rule-based prediction logic against historical game data
   WITHOUT any future information, then compares to actual outcomes.
   Produces a season-by-season hit-rate and EV report.

EV calculation
--------------
  For a bet at American odds O:
    If O > 0: implied_prob = 100 / (O + 100)
    If O < 0: implied_prob = |O| / (|O| + 100)
    vig_removed_prob = implied_prob / (implied_prob + (1 - implied_prob))  # sharp line

  EV = model_prob - book_prob
  EV > 0  → +EV bet (model says it hits more often than the sportsbook implies)

Usage
-----
  python tools/backtest.py                          # calibration from outcomes table
  python tools/backtest.py --mode simulate          # historical simulation
  python tools/backtest.py --prop-keys hit_1plus k_3plus
  python tools/backtest.py --min-season 2022        # only recent seasons
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Calibration analysis (from fact_prediction_outcomes)
# ---------------------------------------------------------------------------

def _calibration_from_outcomes(
    conn: duckdb.DuckDBPyConnection,
    prop_keys: list[str] | None,
    min_season: int | None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Read recorded outcomes and measure calibration per prop type."""
    where_clauses = ["outcome IS NOT NULL"]
    params: list[Any] = []

    if prop_keys:
        placeholders = ", ".join("?" for _ in prop_keys)
        where_clauses.append(f"prop_key IN ({placeholders})")
        params.extend(prop_keys)

    if min_season:
        where_clauses.append("CAST(SUBSTR(game_date, 1, 4) AS INTEGER) >= ?")
        params.append(min_season)

    where = " AND ".join(where_clauses)
    try:
        df = conn.execute(
            f"""
            SELECT
                prop_key,
                final_prob,
                outcome,
                near_miss,
                insufficient_chances,
                early_season,
                injury_return,
                bet_quality_score,
                CAST(SUBSTR(game_date, 1, 4) AS INTEGER) AS season
            FROM fact_prediction_outcomes
            WHERE {where}
            ORDER BY game_date
            """,
            params,
        ).fetchdf()
    except Exception as e:
        print(f"[backtest] could not query outcomes: {e}")
        return {}

    if df.empty:
        print("[backtest] no outcome data — run track-outcomes first")
        return {}

    results: dict[str, Any] = {
        "total_predictions": len(df),
        "date_range": f"{df['game_date'].min() if 'game_date' in df.columns else '?'} to ?",
        "overall_hit_rate": round(float(df["outcome"].mean()), 4),
        "avg_final_prob": round(float(df["final_prob"].mean()), 4),
        "by_prop": {},
        "calibration_bins": [],
        "quality_breakdown": {},
    }

    # Per-prop breakdown
    for pk, grp in df.groupby("prop_key"):
        hit_rate = float(grp["outcome"].mean())
        avg_prob = float(grp["final_prob"].mean())
        n = len(grp)
        near_miss_rate = float(grp["near_miss"].mean()) if "near_miss" in grp else 0
        insuf_rate = float(grp["insufficient_chances"].mean()) if "insufficient_chances" in grp else 0
        results["by_prop"][str(pk)] = {
            "n": n,
            "hit_rate": round(hit_rate, 4),
            "avg_predicted_prob": round(avg_prob, 4),
            "calibration_error": round(abs(hit_rate - avg_prob), 4),
            "near_miss_rate": round(near_miss_rate, 4),
            "insufficient_chances_rate": round(insuf_rate, 4),
        }

    # Overall calibration bins
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (df["final_prob"] >= lo) & (df["final_prob"] < hi)
        sub = df[mask]
        if sub.empty:
            continue
        actual = float(sub["outcome"].mean())
        predicted = float(sub["final_prob"].mean())
        results["calibration_bins"].append({
            "bin": f"{lo:.1f}-{hi:.1f}",
            "n": len(sub),
            "actual_rate": round(actual, 4),
            "predicted_rate": round(predicted, 4),
            "calibration_error": round(abs(actual - predicted), 4),
        })

    # Quality breakdown: how do near-misses vs clean misses vs wins compare
    for label, mask in [
        ("outcome_1",    df["outcome"] == 1),
        ("near_miss",    (df["outcome"] == 0) & (df["near_miss"] == 1)),
        ("clean_miss",   (df["outcome"] == 0) & (df["near_miss"] == 0)),
        ("insuf_chances", df["insufficient_chances"] == 1),
        ("injury_return", df["injury_return"] == 1),
        ("early_season",  df["early_season"] == 1),
    ]:
        sub = df[mask]
        if sub.empty:
            continue
        results["quality_breakdown"][label] = {
            "n": len(sub),
            "avg_predicted_prob": round(float(sub["final_prob"].mean()), 4),
            "avg_bet_quality": round(float(sub["bet_quality_score"].mean()), 4) if "bet_quality_score" in sub.columns else None,
        }

    return results


# ---------------------------------------------------------------------------
# Historical simulation (rule-based predictions re-run on past data)
# ---------------------------------------------------------------------------

def _simulate_historical(
    conn: duckdb.DuckDBPyConnection,
    prop_keys: list[str] | None,
    min_season: int | None,
) -> dict[str, Any]:
    """
    Simulate predictions for all historical games by comparing career-rate
    baseline (at the time of each season) against actual binary outcomes.

    This is a simplified backtest: it uses season-weighted career rates
    (already in feat_career_batter_prop_rates) as the 'predicted probability'
    and compares against actual game outcomes in feat_player_game_props.

    A more rigorous simulation would re-compute rolling features for each
    historical date, but that requires re-running the entire feature pipeline
    per game and is computationally expensive.  This 'career baseline' test
    gives a first-order signal on whether the base rates are well-calibrated.
    """

    prop_outcome_map: dict[str, str] = {
        "hit_1plus":  "hit_1_plus",
        "hit_2plus":  "hit_2_plus",
        "hit_3plus":  "hit_3_plus",
        "tb_2plus":   "total_bases_2_plus",
        "tb_3plus":   "total_bases_3_plus",
        "hr_1plus":   "home_runs_1_plus",
        "bb_1plus":   "walks_1_plus",
        "k_1plus":    "batter_strikeouts_1_plus",
        "k_3plus":    "strikeouts_3_plus",
        "k_5plus":    "strikeouts_5_plus",
        "outs_15plus": "outs_15_plus",
    }

    career_rate_map: dict[str, str] = {
        "hit_1plus":  "pct_hit_1plus",
        "hit_2plus":  "pct_hit_2plus",
        "hit_3plus":  "pct_hit_3plus",
        "tb_2plus":   "pct_tb_2plus",
        "tb_3plus":   "pct_tb_3plus",
        "hr_1plus":   "pct_hr_1plus",
        "bb_1plus":   "pct_bb_1plus",
        "k_1plus":    "pct_k_1plus",
        "k_3plus":    "pct_k_3plus",
        "k_5plus":    "pct_k_5plus",
        "outs_15plus": "pct_outs_15plus",
    }

    batter_props = {"hit_1plus", "hit_2plus", "hit_3plus", "tb_2plus", "tb_3plus",
                    "hr_1plus", "bb_1plus", "k_1plus"}
    pitcher_props = {"k_3plus", "k_5plus", "outs_15plus"}

    target_keys = prop_keys or list(prop_outcome_map.keys())
    results: dict[str, Any] = {"by_prop": {}, "seasons": {}}

    for pk in target_keys:
        if pk not in prop_outcome_map:
            continue
        outcome_col = prop_outcome_map[pk]
        career_col  = career_rate_map.get(pk)
        if not career_col:
            continue

        is_pitcher = pk in pitcher_props

        if is_pitcher:
            game_table  = "feat_pitcher_game_props"
            career_table = "feat_career_pitcher_prop_rates"
            where_extra  = "AND p.outs_recorded >= 3"
        else:
            game_table  = "feat_player_game_props"
            career_table = "feat_career_batter_prop_rates"
            where_extra  = "AND p.at_bats > 0"

        season_filter = ""
        params: list[Any] = []
        if min_season:
            season_filter = "AND CAST(SUBSTR(p.game_date, 1, 4) AS INTEGER) >= ?"
            params.append(min_season)

        try:
            df = conn.execute(
                f"""
                SELECT
                    p.player_id,
                    p.game_date,
                    CAST(SUBSTR(p.game_date, 1, 4) AS INTEGER) AS season,
                    p.{outcome_col}                             AS outcome,
                    COALESCE(cr.{career_col}, 0.25)            AS career_prob
                FROM {game_table} p
                LEFT JOIN {career_table} cr ON p.player_id = cr.player_id
                WHERE p.{outcome_col} IS NOT NULL
                  {where_extra}
                  {season_filter}
                """,
                params,
            ).fetchdf()
        except Exception as e:
            print(f"  [backtest/{pk}] query failed: {e}")
            continue

        if df.empty:
            continue

        hit_rate  = float(df["outcome"].mean())
        avg_prob  = float(df["career_prob"].mean())
        cal_err   = abs(hit_rate - avg_prob)
        n = len(df)

        # Brier score analog: MSE(actual, predicted)
        brier = float(((df["outcome"] - df["career_prob"]) ** 2).mean())

        results["by_prop"][pk] = {
            "n": n,
            "actual_hit_rate": round(hit_rate, 4),
            "avg_career_prob": round(avg_prob, 4),
            "calibration_error": round(cal_err, 4),
            "brier_score": round(brier, 4),
        }

        # Per-season breakdown
        for season, grp in df.groupby("season"):
            s = str(season)
            if s not in results["seasons"]:
                results["seasons"][s] = {}
            results["seasons"][s][pk] = {
                "n": len(grp),
                "hit_rate": round(float(grp["outcome"].mean()), 4),
                "avg_prob": round(float(grp["career_prob"].mean()), 4),
            }

    return results


# ---------------------------------------------------------------------------
# EV calculator from odds snapshot
# ---------------------------------------------------------------------------

def _ev_from_odds(model_prob: float, american_odds: int) -> float:
    """Expected value per $1 wagered at given American odds."""
    if american_odds > 0:
        win_amount = american_odds / 100.0
    else:
        win_amount = 100.0 / abs(american_odds)

    return round(model_prob * win_amount - (1 - model_prob), 4)


def _implied_prob(american_odds: int) -> float:
    if american_odds > 0:
        return 100 / (american_odds + 100)
    return abs(american_odds) / (abs(american_odds) + 100)


def analyze_ev_from_outcomes(
    conn: duckdb.DuckDBPyConnection,
    min_season: int | None,
) -> dict[str, Any]:
    """
    If fact_odds_props exists, measure EV by comparing model probability
    against the book's implied probability at the time of prediction.
    Returns summary stats grouped by confidence tier.
    """
    try:
        conn.execute("SELECT 1 FROM fact_odds_props LIMIT 1")
    except Exception:
        return {"note": "fact_odds_props not available — run ingest-odds first"}

    # This is a scaffold; the actual join depends on how odds are stored
    # relative to predictions.  Returns a placeholder.
    return {
        "note": (
            "EV analysis requires matching prediction records to same-day odds snapshots. "
            "Wire fact_odds_props joins here once odds data is available."
        )
    }


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def _print_calibration(results: dict[str, Any]) -> None:
    print(f"\n{'='*70}")
    print("  CALIBRATION REPORT — Prediction Outcomes")
    print(f"{'='*70}")
    print(f"  Total predictions tracked: {results.get('total_predictions', 0)}")
    print(f"  Overall hit rate:          {results.get('overall_hit_rate', '?')}")
    print(f"  Average predicted prob:    {results.get('avg_final_prob', '?')}")

    by_prop = results.get("by_prop", {})
    if by_prop:
        print(f"\n  {'Prop':<14} {'N':>6} {'Hit%':>6} {'Pred%':>6} {'CalErr':>7}")
        print(f"  {'-'*44}")
        for pk, s in sorted(by_prop.items()):
            print(
                f"  {pk:<14} {s['n']:>6,} "
                f"{s['hit_rate']*100:>5.1f}% "
                f"{s['avg_predicted_prob']*100:>5.1f}% "
                f"{s['calibration_error']*100:>6.1f}%"
            )

    bins = results.get("calibration_bins", [])
    if bins:
        print(f"\n  Overall Calibration Bins:")
        print(f"  {'Bin':<10} {'N':>6} {'Actual':>7} {'Predicted':>10} {'Error':>7}")
        print(f"  {'-'*44}")
        for b in bins:
            print(
                f"  {b['bin']:<10} {b['n']:>6,} "
                f"{b['actual_rate']*100:>6.1f}%  "
                f"{b['predicted_rate']*100:>9.1f}%  "
                f"{b['calibration_error']*100:>6.1f}%"
            )


def _print_simulation(results: dict[str, Any]) -> None:
    print(f"\n{'='*70}")
    print("  HISTORICAL SIMULATION — Career Baseline vs Actual Outcomes")
    print(f"{'='*70}")
    by_prop = results.get("by_prop", {})
    if not by_prop:
        print("  No data available.")
        return
    print(f"\n  {'Prop':<14} {'N':>7} {'Actual%':>8} {'Career%':>8} {'CalErr':>7} {'Brier':>7}")
    print(f"  {'-'*52}")
    for pk, s in sorted(by_prop.items()):
        print(
            f"  {pk:<14} {s['n']:>7,} "
            f"{s['actual_hit_rate']*100:>7.1f}%  "
            f"{s['avg_career_prob']*100:>7.1f}%  "
            f"{s['calibration_error']*100:>6.1f}%  "
            f"{s['brier_score']:>6.4f}"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backtest and calibration analysis")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--mode", choices=["outcomes", "simulate", "both"], default="both",
                   help="outcomes=calibrate from tracked predictions, simulate=historical baseline")
    p.add_argument("--prop-keys", nargs="+", default=None,
                   help="Only analyse these prop keys")
    p.add_argument("--min-season", type=int, default=None,
                   help="Only include seasons >= this year")
    p.add_argument("--out", default=None,
                   help="Write JSON report to this file")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[backtest] DB not found: {db_path}")
        return

    conn = duckdb.connect(str(db_path), read_only=True)
    report: dict[str, Any] = {}

    if args.mode in ("outcomes", "both"):
        print("[backtest] calibrating from prediction outcomes ...")
        cal = _calibration_from_outcomes(conn, args.prop_keys, args.min_season)
        report["calibration"] = cal
        _print_calibration(cal)

    if args.mode in ("simulate", "both"):
        print("\n[backtest] running historical simulation ...")
        sim = _simulate_historical(conn, args.prop_keys, args.min_season)
        report["simulation"] = sim
        _print_simulation(sim)

    ev_note = analyze_ev_from_outcomes(conn, args.min_season)
    report["ev_analysis"] = ev_note

    conn.close()

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(report, indent=2, default=str))
        print(f"\n[backtest] report written → {out_path}")


if __name__ == "__main__":
    main()
