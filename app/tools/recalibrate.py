"""
recalibrate.py
==============
Uses resolved bet outcomes to recalibrate each model's probability outputs.

How it works
------------
The base models (GradientBoostingClassifier) were trained on historical
seasons.  As the current season accumulates resolved bets, we compare
each model's predicted probability against actual hit rates.  If the model
says 70% but the actual hit rate is 60%, it's systematically overconfident.

This script fits an isotonic regression layer on top of each base model's
raw output, creating a calibrated probability.  The calibrated model is
saved alongside the base model and used in generate_predictions.py.

Minimum data requirements
--------------------------
  < 30 resolved bets for a prop type → skip (not enough signal)
  30–99  → Platt scaling (logistic, fewer parameters)
  100+   → Isotonic regression (non-parametric, more flexible)

Calibration quality is measured via:
  - Brier score (lower = better, 0.25 = useless coin flip)
  - Expected Calibration Error (ECE)
  - Whether calibrated model beats uncalibrated

The script will refuse to apply calibration that makes things WORSE.

Readiness check
---------------
Run with --check to see how ready each model is for calibration:
  python tools/recalibrate.py --check

Apply calibration:
  python tools/recalibrate.py --save

This is called automatically after track-outcomes when enough data exists.
"""
from __future__ import annotations

import argparse
import json
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

warnings.filterwarnings("ignore")


MIN_BETS_PLATT     = 30
MIN_BETS_ISOTONIC  = 100


# ---------------------------------------------------------------------------
# Load outcome data from DB
# ---------------------------------------------------------------------------

def _load_outcomes(conn: duckdb.DuckDBPyConnection) -> dict[str, dict]:
    """
    Returns { prop_key: { 'probs': [...], 'outcomes': [...] } }
    Only includes resolved ★ BET rows with recommendation='bet'.
    """
    try:
        conn.execute("SELECT 1 FROM fact_prediction_outcomes LIMIT 1")
    except Exception:
        return {}

    try:
        rows = conn.execute("""
            SELECT prop_key, final_prob, outcome
            FROM fact_prediction_outcomes
            WHERE recommendation = 'bet'
              AND outcome IS NOT NULL
              AND final_prob IS NOT NULL
              AND insufficient_chances = 0
        """).fetchall()
    except Exception:
        return {}

    result: dict[str, dict] = {}
    for prop_key, prob, outcome in rows:
        if prop_key not in result:
            result[prop_key] = {"probs": [], "outcomes": []}
        result[prop_key]["probs"].append(float(prob))
        result[prop_key]["outcomes"].append(int(outcome))
    return result


# ---------------------------------------------------------------------------
# Calibration quality
# ---------------------------------------------------------------------------

def _brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probs - outcomes) ** 2))


def _expected_calibration_error(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n   = len(probs)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        avg_conf = probs[mask].mean()
        avg_acc  = outcomes[mask].mean()
        ece += mask.sum() / n * abs(avg_conf - avg_acc)
    return float(ece)


def _calibration_summary(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> list[dict]:
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        rows.append({
            "bin":        f"{lo:.1f}–{hi:.1f}",
            "n":          n,
            "model_avg":  round(float(probs[mask].mean()), 3),
            "actual_rate": round(float(outcomes[mask].mean()), 3),
            "error":      round(abs(float(probs[mask].mean()) - float(outcomes[mask].mean())), 3),
        })
    return rows


# ---------------------------------------------------------------------------
# Fit calibration
# ---------------------------------------------------------------------------

def _fit_calibration(probs: np.ndarray, outcomes: np.ndarray) -> Any:
    """Fit the best calibration method given sample size."""
    n = len(probs)
    if n < MIN_BETS_PLATT:
        return None

    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    if n >= MIN_BETS_ISOTONIC:
        # Isotonic regression: non-parametric, flexible
        cal = IsotonicRegression(out_of_bounds="clip")
        cal.fit(probs, outcomes)
        method = "isotonic"
    else:
        # Platt scaling: logistic on the raw probabilities
        cal = LogisticRegression(C=1.0)
        cal.fit(probs.reshape(-1, 1), outcomes)
        method = "platt"

    return cal, method


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Report readiness without saving")
    parser.add_argument("--save",  action="store_true", help="Save calibration layers")
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    args = parser.parse_args()

    root       = Path(__file__).resolve().parents[1]
    db_path    = root / args.db_path
    models_dir = root / "data" / "models"

    if not db_path.exists():
        print(f"[recalibrate] DB not found: {db_path}")
        return

    conn = duckdb.connect(str(db_path), read_only=True)
    outcomes_by_prop = _load_outcomes(conn)
    conn.close()

    if not outcomes_by_prop:
        print("[recalibrate] No resolved bet outcomes found.")
        print("  Run track-outcomes after games finish to accumulate data.")
        return

    total_bets = sum(len(v["outcomes"]) for v in outcomes_by_prop.values())
    print(f"[recalibrate] {total_bets} resolved ★ bets across {len(outcomes_by_prop)} prop types")
    print(f"  Date: {date.today().isoformat()}")
    print()

    results = []

    for prop_key, data in sorted(outcomes_by_prop.items()):
        probs    = np.array(data["probs"])
        outcomes = np.array(data["outcomes"])
        n        = len(probs)

        brier_raw = _brier_score(probs, outcomes)
        ece_raw   = _expected_calibration_error(probs, outcomes)
        actual_rate = outcomes.mean()

        status = "READY" if n >= MIN_BETS_PLATT else f"NEED {MIN_BETS_PLATT - n} more"
        method = "isotonic" if n >= MIN_BETS_ISOTONIC else ("platt" if n >= MIN_BETS_PLATT else "—")

        print(f"  {prop_key:<20}  n={n:>4}  actual={actual_rate:.1%}  "
              f"brier={brier_raw:.4f}  ECE={ece_raw:.4f}  [{status} / {method}]")

        if n >= MIN_BETS_PLATT and (args.save or args.check):
            fit = _fit_calibration(probs, outcomes)
            if fit is None:
                continue
            cal_model, cal_method = fit

            # Calibrated probabilities
            if cal_method == "isotonic":
                cal_probs = cal_model.predict(probs)
            else:
                cal_probs = cal_model.predict_proba(probs.reshape(-1, 1))[:, 1]

            brier_cal = _brier_score(cal_probs, outcomes)
            ece_cal   = _expected_calibration_error(cal_probs, outcomes)

            improvement = brier_raw - brier_cal  # positive = better
            print(f"    → calibrated brier={brier_cal:.4f} (Δ{improvement:+.4f})  ECE={ece_cal:.4f}")

            if improvement < -0.001:
                print(f"    → SKIPPING: calibration made it worse")
                continue

            if args.save:
                try:
                    import joblib
                except ImportError:
                    from sklearn.externals import joblib

                out_path = models_dir / f"calibration_layer_{prop_key}.joblib"
                joblib.dump({"model": cal_model, "method": cal_method}, str(out_path))

                # Also write a human-readable report
                report = {
                    "prop_key":       prop_key,
                    "calibrated_at":  date.today().isoformat(),
                    "n_samples":      n,
                    "method":         cal_method,
                    "brier_raw":      round(brier_raw, 5),
                    "brier_cal":      round(brier_cal, 5),
                    "ece_raw":        round(ece_raw, 5),
                    "ece_cal":        round(ece_cal, 5),
                    "bins":           _calibration_summary(probs, outcomes),
                }
                report_path = models_dir / f"calibration_layer_{prop_key}.json"
                report_path.write_text(json.dumps(report, indent=2))
                print(f"    → Saved: {out_path.name}")

        results.append({
            "prop_key": prop_key, "n": n, "brier": brier_raw,
            "ece": ece_raw, "ready": n >= MIN_BETS_PLATT,
        })

    # Summary
    ready     = [r for r in results if r["ready"]]
    not_ready = [r for r in results if not r["ready"]]
    total_needed = sum(MIN_BETS_PLATT - r["n"] for r in not_ready)

    print()
    print(f"{'─'*60}")
    print(f"  {len(ready)} prop types ready for calibration")
    print(f"  {len(not_ready)} prop types need more data ({total_needed} more resolved bets needed total)")

    if not_ready:
        print(f"  Props needing most data: " +
              ", ".join(f"{r['prop_key']}({MIN_BETS_PLATT - r['n']})" for r in
                        sorted(not_ready, key=lambda x: -(MIN_BETS_PLATT - x["n"]))[:5]))

    if not args.save and not args.check:
        print()
        print("  Run with --check to see calibration quality.")
        print("  Run with --save to apply calibration layers.")


if __name__ == "__main__":
    main()
