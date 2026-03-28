"""
backtest_walkforward.py
=======================
Full multi-year walk-forward backtest.

For each evaluation year from first_eval_year through last_eval_year:
  - Train on all data UP TO and INCLUDING (eval_year - 1)
  - Predict eval_year outcomes
  - Record AUC, LogLoss, Brier score, calibration, and threshold hit-rates

This is the most honest measure of model quality because no future data
ever leaks into any training fold.

Usage
-----
  python tools/backtest_walkforward.py                    # auto-detect year range
  python tools/backtest_walkforward.py --first-year 2020  # start from 2020
  python tools/backtest_walkforward.py --prop-keys hit_1plus k_5plus
  python tools/backtest_walkforward.py --out backtest_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Import shared components from train_model
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from train_model import (
    ALL_PROPS,
    BATTER_FEATURE_COLS,
    PITCHER_FEATURE_COLS,
    PITCHER_PROPS,
    _build_pipeline,
    _build_query,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _calibration_buckets(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float]]:
    """Return calibration data: predicted vs actual hit-rate per probability bucket."""
    bins = np.linspace(0, 1, n_bins + 1)
    buckets = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() < 5:
            continue
        buckets.append({
            "bin_center": round((lo + hi) / 2, 2),
            "predicted_avg": round(float(y_prob[mask].mean()), 4),
            "actual_hit_rate": round(float(y_true[mask].mean()), 4),
            "n": int(mask.sum()),
        })
    return buckets


def _threshold_accuracy(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] = (0.50, 0.55, 0.60, 0.65, 0.70),
) -> list[dict[str, Any]]:
    """For each probability threshold: how many bets flagged, what % actually hit."""
    results = []
    for t in thresholds:
        mask = y_prob >= t
        n = int(mask.sum())
        if n == 0:
            continue
        hit_rate = float(y_true[mask].mean())
        results.append({
            "threshold": t,
            "n_bets": n,
            "hit_rate": round(hit_rate, 4),
            # Estimated ROI assumes even-money (-110 standard) for simplicity
            "est_roi_at_minus110": round((hit_rate * 100/110) - (1 - hit_rate), 4),
        })
    return results


# ---------------------------------------------------------------------------
# Core backtest loop
# ---------------------------------------------------------------------------

def run_backtest(
    conn: duckdb.DuckDBPyConnection,
    prop_keys: list[str],
    first_eval_year: int,
    last_eval_year: int,
    min_train_samples: int = 500,
) -> list[dict[str, Any]]:
    """
    For each (prop_key, eval_year) pair:
      - Train on seasons < eval_year
      - Evaluate on eval_year
    Returns list of result dicts.
    """
    # Pre-fetch all data for each prop once (avoid re-querying per year)
    prop_data: dict[str, pd.DataFrame] = {}
    print("[backtest] Loading data for all props...")
    for pk in prop_keys:
        is_pitcher = pk in PITCHER_PROPS
        _, outcome_col = ALL_PROPS[pk]
        sql = _build_query(pk, outcome_col, is_pitcher)
        try:
            df = conn.execute(sql).fetchdf()
            prop_data[pk] = df
            print(f"  {pk}: {len(df):,} rows, seasons {int(df['season'].min())}-{int(df['season'].max())}")
        except Exception as e:
            print(f"  {pk}: FAILED — {e}")

    results = []
    eval_years = list(range(first_eval_year, last_eval_year + 1))
    total = len(prop_keys) * len(eval_years)
    done = 0

    print(f"\n[backtest] Running {len(prop_keys)} props × {len(eval_years)} years = {total} folds")
    print(f"[backtest] Eval years: {eval_years}\n")

    for eval_year in eval_years:
        print(f"── Eval year: {eval_year} ──────────────────────────────")
        for pk in prop_keys:
            done += 1
            is_pitcher = pk in PITCHER_PROPS
            feature_cols = PITCHER_FEATURE_COLS if is_pitcher else BATTER_FEATURE_COLS

            df = prop_data.get(pk)
            if df is None or df.empty:
                continue

            train_df = df[df["season"] < eval_year].copy()
            test_df  = df[df["season"] == eval_year].copy()

            if len(train_df) < min_train_samples:
                print(f"  [{pk}] skip — only {len(train_df)} train rows for {eval_year}")
                continue
            if len(test_df) < 50:
                print(f"  [{pk}] skip — only {len(test_df)} test rows in {eval_year}")
                continue

            available_cols = [c for c in feature_cols if c in df.columns]
            X_train = train_df[available_cols].values.astype(float)
            y_train = train_df["outcome"].values.astype(int)
            X_test  = test_df[available_cols].values.astype(float)
            y_test  = test_df["outcome"].values.astype(int)

            pipe = _build_pipeline()
            try:
                pipe.fit(X_train, y_train)
                y_prob = pipe.predict_proba(X_test)[:, 1]
            except Exception as e:
                print(f"  [{pk}] train/predict failed: {e}")
                continue

            auc      = round(float(roc_auc_score(y_test, y_prob)), 4)
            ll       = round(float(log_loss(y_test, y_prob)), 4)
            brier    = round(float(brier_score_loss(y_test, y_prob)), 4)
            hit_rate = round(float(y_test.mean()), 4)

            result = {
                "prop_key":     pk,
                "prop_type":    "pitcher" if is_pitcher else "batter",
                "eval_year":    eval_year,
                "n_train":      len(train_df),
                "n_test":       len(test_df),
                "hit_rate":     hit_rate,
                "auc":          auc,
                "logloss":      ll,
                "brier":        brier,
                "calibration":  _calibration_buckets(y_test, y_prob),
                "thresholds":   _threshold_accuracy(y_test, y_prob),
            }
            results.append(result)
            print(f"  [{pk}] n_train={len(train_df):,} n_test={len(test_df):,} "
                  f"AUC={auc:.4f} LogLoss={ll:.4f} HitRate={hit_rate:.3f}  ({done}/{total})")

    return results


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_summary(results: list[dict[str, Any]]) -> None:
    if not results:
        print("\n[backtest] No results to summarize.")
        return

    df = pd.DataFrame(results)
    eval_years = sorted(df["eval_year"].unique())
    prop_keys  = sorted(df["prop_key"].unique())

    print("\n" + "=" * 90)
    print("WALK-FORWARD BACKTEST SUMMARY — AUC by Year")
    print("=" * 90)

    # Header
    hdr = f"{'Prop':<18}"
    for yr in eval_years:
        hdr += f"  {yr}"
    hdr += f"  {'Avg':>6}"
    print(hdr)
    print("-" * 90)

    prop_avgs = []
    for pk in prop_keys:
        row_df = df[df["prop_key"] == pk]
        row = f"{pk:<18}"
        aucs = []
        for yr in eval_years:
            yr_row = row_df[row_df["eval_year"] == yr]
            if yr_row.empty:
                row += f"  {'—':>6}"
            else:
                auc = yr_row["auc"].values[0]
                row += f"  {auc:.4f}"
                aucs.append(auc)
        avg = np.mean(aucs) if aucs else float("nan")
        row += f"  {avg:.4f}"
        print(row)
        prop_avgs.append((pk, avg))

    print("\n" + "=" * 90)
    print("WALK-FORWARD BACKTEST SUMMARY — Hit Rate by Year")
    print("(What % of games the prop actually hit — baseline to compare your threshold accuracy against)")
    print("=" * 90)
    print(hdr.replace("AUC", "HR "))
    print("-" * 90)
    for pk in prop_keys:
        row_df = df[df["prop_key"] == pk]
        row = f"{pk:<18}"
        for yr in eval_years:
            yr_row = row_df[row_df["eval_year"] == yr]
            if yr_row.empty:
                row += f"  {'—':>6}"
            else:
                hr = yr_row["hit_rate"].values[0]
                row += f"  {hr:.3f} "
        print(row)

    print("\n" + "=" * 90)
    print("THRESHOLD ACCURACY — At 60%+ Model Confidence (across all eval years)")
    print("est_roi assumes standard -110 juice (win $100 to risk $110)")
    print("=" * 90)
    print(f"{'Prop':<18}  {'Bets':>6}  {'Hit%':>7}  {'Est ROI':>9}  {'Base HR':>8}")
    print("-" * 90)
    for pk in prop_keys:
        row_df = df[df["prop_key"] == pk]
        all_thresh = []
        base_hrs = []
        for _, r in row_df.iterrows():
            base_hrs.append(r["hit_rate"])
            for t in r["thresholds"]:
                if abs(t["threshold"] - 0.60) < 0.01:
                    all_thresh.append(t)
        if not all_thresh:
            continue
        total_bets = sum(t["n_bets"] for t in all_thresh)
        # Weighted average hit rate
        weighted_hits = sum(t["hit_rate"] * t["n_bets"] for t in all_thresh)
        agg_hit = weighted_hits / total_bets if total_bets else 0
        roi = (agg_hit * 100/110) - (1 - agg_hit)
        base = np.mean(base_hrs)
        print(f"{pk:<18}  {total_bets:>6,}  {agg_hit*100:>6.1f}%  {roi*100:>+8.1f}%  {base*100:>7.1f}%")

    print("\n" + "=" * 90)
    print("PROP RANKINGS by Average AUC (best → worst)")
    print("=" * 90)
    for rank, (pk, avg) in enumerate(sorted(prop_avgs, key=lambda x: -x[1]), 1):
        bar = "█" * int(avg * 20)
        print(f"  {rank:>2}. {pk:<18}  {avg:.4f}  {bar}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-year walk-forward backtest")
    p.add_argument("--db-path",      default="data/baseball.duckdb")
    p.add_argument("--first-year",   type=int, default=None,
                   help="First year to evaluate (default: auto, min 2019)")
    p.add_argument("--last-year",    type=int, default=None,
                   help="Last year to evaluate (default: auto, latest full season)")
    p.add_argument("--prop-keys",    nargs="+", default=None,
                   help="Subset of props to test (default: all 29)")
    p.add_argument("--min-samples",  type=int, default=500)
    p.add_argument("--out",          default=None,
                   help="Save full results JSON to this path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root    = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[backtest] DB not found: {db_path}")
        return

    conn = duckdb.connect(str(db_path), read_only=True)

    # Ensure optional tables exist
    # (read_only mode — just check they exist, don't create)
    try:
        conn.execute("select 1 from fact_historical_prop_odds limit 1")
    except Exception:
        # Table missing — reconnect read-write to create stub, then go read-only
        conn.close()
        conn = duckdb.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fact_historical_prop_odds (
                player_name VARCHAR, game_date VARCHAR,
                market VARCHAR, book_implied_prob DOUBLE
            )
        """)
        conn.close()
        conn = duckdb.connect(str(db_path), read_only=True)

    prop_keys = args.prop_keys or list(ALL_PROPS.keys())
    unknown = [k for k in prop_keys if k not in ALL_PROPS]
    if unknown:
        print(f"[backtest] Unknown props: {unknown}")
        return

    # Determine year range
    try:
        seasons_row = conn.execute(
            "SELECT MIN(CAST(SUBSTR(game_date,1,4) AS INTEGER)), "
            "       MAX(CAST(SUBSTR(game_date,1,4) AS INTEGER)) "
            "FROM feat_player_game_props"
        ).fetchone()
        min_season, max_season = seasons_row
    except Exception:
        min_season, max_season = 2016, 2024

    # Need at least 3 years of training data before first eval
    first_eval = args.first_year or max(min_season + 3, 2019)
    # Don't evaluate current partial season
    last_eval  = args.last_year  or (max_season - 1 if max_season >= 2025 else max_season)
    last_eval  = min(last_eval, 2024)  # 2025 is in-progress

    print(f"[backtest] DB: {db_path}")
    print(f"[backtest] Props: {len(prop_keys)}  |  Eval years: {first_eval}–{last_eval}")
    print(f"[backtest] Training data available: {min_season}–{max_season}\n")

    results = run_backtest(
        conn=conn,
        prop_keys=prop_keys,
        first_eval_year=first_eval,
        last_eval_year=last_eval,
        min_train_samples=args.min_samples,
    )

    conn.close()

    print_summary(results)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, default=str))
        print(f"\n[backtest] Full results saved → {out_path}")
    else:
        # Default: save next to script
        default_out = root / "data" / "backtest_walkforward_results.json"
        default_out.parent.mkdir(parents=True, exist_ok=True)
        default_out.write_text(json.dumps(results, indent=2, default=str))
        print(f"\n[backtest] Full results saved → {default_out}")


if __name__ == "__main__":
    main()
