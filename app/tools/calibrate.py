"""
calibrate.py
============
Model calibration and drift analysis against fact_prediction_outcomes.

Answers three core questions over your live prediction history:

  1. PROBABILITY CALIBRATION
     Are 60-65% model predictions actually winning ~62% of the time?
     A well-calibrated model should track its own confidence intervals.
     Systematic over- or under-confidence here = retrain signal.

  2. CONFIDENCE TIER ANALYSIS
     Are STRONG picks outperforming GOOD outperforming LEAN?
     Over time, higher-confidence tiers should show higher win rates
     AND better EV — if LEAN beats STRONG consistently, something is
     wrong with the confidence thresholds or the model itself.

  3. SEASONAL DRIFT
     Is the model drifting as the season progresses?
     A model trained on prior seasons may degrade after the trade
     deadline, when rosters shift. This check surfaces that before
     it bleeds into your bankroll.

Usage
-----
  python tools/calibrate.py                          # all three checks
  python tools/calibrate.py --check calibration      # just #1
  python tools/calibrate.py --check tiers            # just #2
  python tools/calibrate.py --check drift            # just #3
  python tools/calibrate.py --prop-key hit_1plus     # filter by prop
  python tools/calibrate.py --min-season 2025        # only 2025 data
  python tools/calibrate.py --out report.json        # write JSON report

GUI note
--------
These three checks are intended to be individual buttons in a future
dashboard. Each check maps to one function: run_calibration_check(),
run_tier_check(), run_drift_check(). The --out JSON output is the
data contract for the GUI to consume.

  Button 1: "Probability Calibration"  → run_calibration_check()
  Button 2: "Confidence Tier Analysis" → run_tier_check()
  Button 3: "Seasonal Drift"           → run_drift_check()
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pct(n: float | None, d: float | None) -> float | None:
    if not n or not d:
        return None
    return round(n / d * 100, 1)


def _fmt_pct(v: float | None) -> str:
    return f"{v:.1f}%" if v is not None else "n/a"


def _where_clauses(prop_key: str | None, min_season: int | None) -> tuple[str, list[Any]]:
    """Build optional WHERE fragments and params for filtering."""
    clauses: list[str] = ["outcome IS NOT NULL", "insufficient_chances = 0"]
    params: list[Any] = []
    if prop_key:
        clauses.append("prop_key = ?")
        params.append(prop_key)
    if min_season:
        clauses.append("CAST(substr(game_date, 1, 4) AS INTEGER) >= ?")
        params.append(min_season)
    return " AND ".join(clauses), params


# ---------------------------------------------------------------------------
# Check 1: Probability Calibration
# ---------------------------------------------------------------------------

def run_calibration_check(
    conn: duckdb.DuckDBPyConnection,
    prop_key: str | None = None,
    min_season: int | None = None,
) -> dict[str, Any]:
    """
    Bucket predictions by model probability (final_prob) in 5-point increments.
    For each bucket, compare the actual win rate to the midpoint of that bucket.
    A perfectly calibrated model would show actual_win_pct ≈ bucket_midpoint.

    Calibration error = mean absolute deviation between predicted and actual.
    < 3%  = excellent
    3-6%  = acceptable
    > 6%  = consider retraining
    """
    where, params = _where_clauses(prop_key, min_season)

    rows = conn.execute(
        f"""
        SELECT
            CAST(FLOOR(final_prob * 20) * 5 AS INTEGER)  AS bucket_lo,
            CAST(FLOOR(final_prob * 20) * 5 + 5 AS INTEGER) AS bucket_hi,
            count(*)                                      AS n,
            sum(outcome)                                  AS hits,
            round(avg(final_prob) * 100, 1)               AS avg_pred_pct,
            round(avg(outcome) * 100, 1)                  AS actual_win_pct
        FROM fact_prediction_outcomes
        WHERE {where}
          AND final_prob IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1
        """,
        params,
    ).fetchall()

    buckets = []
    total_abs_err = 0.0
    total_n = 0
    for lo, hi, n, hits, avg_pred, actual in rows:
        err = abs((avg_pred or 0) - (actual or 0))
        buckets.append({
            "bucket":         f"{lo}-{hi}%",
            "n":              n,
            "hits":           int(hits or 0),
            "avg_predicted":  avg_pred,
            "actual_win_pct": actual,
            "error_pct":      round(err, 1),
            "status":         "✓ good" if err < 3 else ("⚠ watch" if err < 6 else "✗ retrain"),
        })
        total_abs_err += err * n
        total_n += n

    mean_cal_error = round(total_abs_err / total_n, 2) if total_n else None
    overall_status = (
        "excellent (< 3%)" if mean_cal_error and mean_cal_error < 3 else
        "acceptable (3-6%)" if mean_cal_error and mean_cal_error < 6 else
        "degraded (> 6%) — consider retraining"
    ) if mean_cal_error else "insufficient data"

    return {
        "check":              "probability_calibration",
        "buckets":            buckets,
        "mean_cal_error_pct": mean_cal_error,
        "overall_status":     overall_status,
        "total_predictions":  total_n,
    }


# ---------------------------------------------------------------------------
# Check 2: Confidence Tier Analysis
# ---------------------------------------------------------------------------

def run_tier_check(
    conn: duckdb.DuckDBPyConnection,
    prop_key: str | None = None,
    min_season: int | None = None,
) -> dict[str, Any]:
    """
    Compare win rate, EV, and bet quality score across LEAN / GOOD / STRONG tiers.

    Expected healthy pattern:
      - Win rate:  STRONG > GOOD > LEAN
      - Avg EV:    STRONG > GOOD > LEAN  (if you have odds data)

    If LEAN beats STRONG on win rate for > 50 samples, the confidence
    thresholds in generate_predictions.py need recalibration.
    """
    where, params = _where_clauses(prop_key, min_season)

    rows = conn.execute(
        f"""
        SELECT
            confidence,
            count(*)                            AS n,
            sum(outcome)                        AS hits,
            round(avg(outcome) * 100, 1)        AS win_pct,
            round(avg(CASE WHEN ev IS NOT NULL THEN ev * 100 END), 2) AS avg_ev_per_100,
            round(avg(bet_quality_score), 3)    AS avg_quality,
            sum(CASE WHEN near_miss = 1 THEN 1 ELSE 0 END) AS near_misses
        FROM fact_prediction_outcomes
        WHERE {where}
          AND confidence IS NOT NULL
        GROUP BY 1
        ORDER BY
            CASE confidence
                WHEN 'STRONG' THEN 1
                WHEN 'GOOD'   THEN 2
                WHEN 'LEAN'   THEN 3
                ELSE 4
            END
        """,
        params,
    ).fetchall()

    tiers = []
    for conf, n, hits, win_pct, avg_ev, avg_q, near in rows:
        tiers.append({
            "tier":           conf,
            "n":              n,
            "hits":           int(hits or 0),
            "win_pct":        win_pct,
            "avg_ev_per_100": avg_ev,
            "avg_quality":    avg_q,
            "near_misses":    int(near or 0),
        })

    # Flag if LEAN is outperforming STRONG with enough sample
    tier_map = {t["tier"]: t for t in tiers}
    warning = None
    strong_n  = tier_map.get("STRONG", {}).get("n", 0) or 0
    lean_n    = tier_map.get("LEAN",   {}).get("n", 0) or 0
    strong_wp = tier_map.get("STRONG", {}).get("win_pct") or 0
    lean_wp   = tier_map.get("LEAN",   {}).get("win_pct") or 0
    if strong_n >= 50 and lean_n >= 50 and lean_wp > strong_wp:
        warning = (
            f"LEAN ({lean_wp}%) is outperforming STRONG ({strong_wp}%) "
            "with sufficient sample. Review confidence thresholds in "
            "generate_predictions.py."
        )

    return {
        "check":   "confidence_tier_analysis",
        "tiers":   tiers,
        "warning": warning,
    }


# ---------------------------------------------------------------------------
# Check 3: Seasonal Drift
# ---------------------------------------------------------------------------

def run_drift_check(
    conn: duckdb.DuckDBPyConnection,
    prop_key: str | None = None,
    min_season: int | None = None,
) -> dict[str, Any]:
    """
    Month-by-month win rate to detect model drift across the season.

    Key periods to watch:
      - March/April: small sample, model accuracy often higher due to
        conservative early-season features
      - May-July:    model should be most accurate (full rolling windows)
      - August-Sept: watch for post-trade-deadline degradation as rosters
        shift away from training data distributions

    If win rate drops > 5pp from peak across 3 consecutive months,
    schedule a mid-season retrain.
    """
    where, params = _where_clauses(prop_key, min_season)

    rows = conn.execute(
        f"""
        SELECT
            substr(game_date, 1, 4)                          AS season,
            CAST(substr(game_date, 6, 2) AS INTEGER)         AS month_num,
            count(*)                                         AS n,
            sum(outcome)                                     AS hits,
            round(avg(outcome) * 100, 1)                     AS win_pct,
            round(avg(final_prob) * 100, 1)                  AS avg_pred_pct,
            round(avg(CASE WHEN ev IS NOT NULL THEN ev * 100 END), 2) AS avg_ev_per_100
        FROM fact_prediction_outcomes
        WHERE {where}
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
        params,
    ).fetchall()

    _MONTH_NAMES = {
        3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct",
    }

    months = []
    for season, month_num, n, hits, win_pct, avg_pred, avg_ev in rows:
        months.append({
            "season":         season,
            "month":          _MONTH_NAMES.get(month_num, str(month_num)),
            "month_num":      month_num,
            "n":              n,
            "hits":           int(hits or 0),
            "win_pct":        win_pct,
            "avg_predicted":  avg_pred,
            "avg_ev_per_100": avg_ev,
        })

    # Drift detection: flag if win rate drops >= 5pp from peak for 3 consecutive months
    drift_warning = None
    if len(months) >= 3:
        win_rates = [m["win_pct"] or 0 for m in months]
        peak = max(win_rates)
        for i in range(len(win_rates) - 2):
            window = win_rates[i:i+3]
            if all(peak - w >= 5 for w in window):
                start_label = f"{months[i]['season']}-{months[i]['month']}"
                drift_warning = (
                    f"Win rate dropped ≥5pp from peak ({peak}%) for 3 consecutive "
                    f"months starting {start_label}. Consider mid-season retrain."
                )
                break

    return {
        "check":         "seasonal_drift",
        "months":        months,
        "drift_warning": drift_warning,
    }


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def _print_calibration(result: dict[str, Any]) -> None:
    print("\n" + "=" * 60)
    print("  CHECK 1: PROBABILITY CALIBRATION")
    print("  Are predicted probabilities matching actual win rates?")
    print("=" * 60)
    print(f"  Total resolved predictions: {result['total_predictions']}")
    print(f"  Mean calibration error:     {result['mean_cal_error_pct']}%  ({result['overall_status']})")
    print()
    print(f"  {'Bucket':<10} {'N':>6} {'Predicted':>10} {'Actual':>10} {'Error':>8}  Status")
    print(f"  {'-'*9:<10} {'-'*6:>6} {'-'*10:>10} {'-'*10:>10} {'-'*8:>8}  ------")
    for b in result["buckets"]:
        if b["n"] < 5:
            continue
        print(
            f"  {b['bucket']:<10} {b['n']:>6} "
            f"  {_fmt_pct(b['avg_predicted']):>9} "
            f"  {_fmt_pct(b['actual_win_pct']):>9} "
            f"  {_fmt_pct(b['error_pct']):>7}  {b['status']}"
        )


def _print_tiers(result: dict[str, Any]) -> None:
    print("\n" + "=" * 60)
    print("  CHECK 2: CONFIDENCE TIER ANALYSIS")
    print("  STRONG should outperform GOOD should outperform LEAN")
    print("=" * 60)
    print(f"  {'Tier':<8} {'N':>6} {'Win%':>7} {'Avg EV/100':>11} {'Quality':>8} {'NearMiss':>9}")
    print(f"  {'-'*7:<8} {'-'*6:>6} {'-'*7:>7} {'-'*11:>11} {'-'*8:>8} {'-'*9:>9}")
    for t in result["tiers"]:
        ev_str = f"${t['avg_ev_per_100']:.2f}" if t["avg_ev_per_100"] is not None else "n/a"
        print(
            f"  {t['tier']:<8} {t['n']:>6} "
            f"  {_fmt_pct(t['win_pct']):>6} "
            f"  {ev_str:>10} "
            f"  {t['avg_quality'] or 'n/a':>7} "
            f"  {t['near_misses']:>8}"
        )
    if result.get("warning"):
        print(f"\n  ⚠  {result['warning']}")


def _print_drift(result: dict[str, Any]) -> None:
    print("\n" + "=" * 60)
    print("  CHECK 3: SEASONAL DRIFT")
    print("  Win rate by month — watch for post-trade-deadline drops")
    print("=" * 60)
    print(f"  {'Season':<7} {'Month':<5} {'N':>6} {'Predicted':>10} {'Actual':>10} {'Avg EV/100':>11}")
    print(f"  {'-'*6:<7} {'-'*5:<5} {'-'*6:>6} {'-'*10:>10} {'-'*10:>10} {'-'*11:>11}")
    for m in result["months"]:
        if m["n"] < 5:
            continue
        ev_str = f"${m['avg_ev_per_100']:.2f}" if m["avg_ev_per_100"] is not None else "   n/a"
        print(
            f"  {m['season']:<7} {m['month']:<5} {m['n']:>6} "
            f"  {_fmt_pct(m['avg_predicted']):>9} "
            f"  {_fmt_pct(m['win_pct']):>9} "
            f"  {ev_str:>10}"
        )
    if result.get("drift_warning"):
        print(f"\n  ⚠  {result['drift_warning']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Model calibration checks against prediction outcomes")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument(
        "--check",
        choices=["calibration", "tiers", "drift", "all"],
        default="all",
        help="Which calibration check to run (default: all)",
    )
    p.add_argument("--prop-key", default=None, help="Filter to a single prop type (e.g. hit_1plus)")
    p.add_argument("--min-season", type=int, default=None, help="Only include seasons >= this year")
    p.add_argument("--out", default=None, help="Write JSON report to this path (for GUI consumption)")
    p.add_argument("--min-n", type=int, default=10,
                   help="Minimum predictions in a bucket/tier to display (default: 10)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[calibrate] DB not found: {db_path}")
        return

    conn = duckdb.connect(str(db_path), read_only=True)

    # Check that the outcomes table exists
    try:
        conn.execute("SELECT 1 FROM fact_prediction_outcomes LIMIT 1").fetchone()
    except Exception:
        print(
            "[calibrate] fact_prediction_outcomes table not found.\n"
            "  Run: python tools/track_outcomes.py\n"
            "  This populates outcomes once games have been played."
        )
        conn.close()
        return

    run_cal   = args.check in ("calibration", "all")
    run_tier  = args.check in ("tiers", "all")
    run_drift = args.check in ("drift", "all")

    report: dict[str, Any] = {
        "generated_at": datetime.utcnow().isoformat(sep=" ", timespec="seconds"),
        "filters": {
            "prop_key":   args.prop_key,
            "min_season": args.min_season,
        },
    }

    print(f"\n[calibrate] Running model calibration checks")
    if args.prop_key:
        print(f"  prop filter: {args.prop_key}")
    if args.min_season:
        print(f"  season filter: >= {args.min_season}")

    if run_cal:
        result = run_calibration_check(conn, args.prop_key, args.min_season)
        _print_calibration(result)
        report["calibration"] = result

    if run_tier:
        result = run_tier_check(conn, args.prop_key, args.min_season)
        _print_tiers(result)
        report["tiers"] = result

    if run_drift:
        result = run_drift_check(conn, args.prop_key, args.min_season)
        _print_drift(result)
        report["drift"] = result

    print()

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"[calibrate] JSON report written to {out_path}")

    conn.close()


if __name__ == "__main__":
    main()
