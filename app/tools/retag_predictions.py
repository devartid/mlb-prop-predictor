"""
retag_predictions.py
====================
Retroactively fixes all historical prediction JSON files:

  1. Re-selects best book / odds from stored book_odds snapshot using the
     books currently in config/books.yaml (not just Hard Rock).
  2. Recomputes EV / edge / Kelly for those odds.
  3. Re-tags recommendation using the stricter rule:
       ★ BET   → edge > 0  AND  ev >= min_ev   (model edge + line beats fair value)
       ◇ WATCH → edge > 0  OR   ev >= min_ev   (one condition met)
       skip    → neither

This fixes predictions that were generated when only one book was configured
and/or when the old looser EV-only rule was in effect.

Usage
-----
  python tools/retag_predictions.py              # dry-run (prints changes, saves nothing)
  python tools/retag_predictions.py --save       # saves updated JSONs in place
  python tools/retag_predictions.py --save --dates 2026-03-26,2026-03-27
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _american_to_decimal(odds: int | float | None) -> float | None:
    if odds is None:
        return None
    try:
        o = int(odds)
    except (TypeError, ValueError):
        return None
    if o == 0:
        return None
    return (1.0 + o / 100.0) if o > 0 else (1.0 + 100.0 / abs(o))


_META_BOOKS = {"consensus", "open"}


def _best_book(book_odds: dict, available: list[str]) -> tuple[str | None, int | None]:
    candidates = {
        b: v for b, v in book_odds.items()
        if b in available and b not in _META_BOOKS and v is not None
    }
    if not candidates:
        return None, None
    best = max(candidates, key=lambda b: _american_to_decimal(candidates[b]) or 0)
    return best, candidates[best]


def _recompute(pred: dict, available: list[str], kelly_fraction: float, min_ev: float) -> dict:
    p = dict(pred)
    book_odds: dict = p.get("book_odds") or {}

    book, odds = _best_book(book_odds, available)
    p["best_book"]   = book
    p["market_odds"] = odds

    final_prob = float(p.get("final_prob") or 0)
    fair_prob  = p.get("fair_prob")

    if odds is not None:
        dec = _american_to_decimal(odds) or 1.0
        ev  = (final_prob * (dec - 1.0) - (1.0 - final_prob)) * 100.0
        p["ev_per_100"] = round(ev, 2)
        b = dec - 1.0
        if b > 0:
            kelly_full = (b * final_prob - (1.0 - final_prob)) / b
            p["kelly_pct"] = round(max(0.0, kelly_full) * kelly_fraction * 100.0, 2)
        else:
            p["kelly_pct"] = 0.0
    else:
        p["ev_per_100"] = None
        p["kelly_pct"]  = None

    if fair_prob is not None:
        p["edge_pct"] = round((final_prob - float(fair_prob)) * 100.0, 2)

    edge = p.get("edge_pct") or 0
    ev   = p.get("ev_per_100") or 0

    if edge > 0 and ev >= min_ev:
        p["recommendation"] = "bet"
    elif edge > 0 or ev >= min_ev:
        p["recommendation"] = "watch"
    else:
        p["recommendation"] = "skip"

    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save",   action="store_true", help="Write updated JSONs (default: dry-run)")
    parser.add_argument("--dates",  default=None, help="Comma-separated dates to process (default: all)")
    args = parser.parse_args()

    root       = Path(__file__).resolve().parents[1]
    pred_dir   = root / "data" / "predictions"
    books_yaml = root / "config" / "books.yaml"

    # Load config
    try:
        import yaml
        cfg = yaml.safe_load(books_yaml.read_text()) or {}
    except Exception:
        cfg = {}
    available     = cfg.get("available_books") or ["draftkings"]
    kelly_fraction = float(cfg.get("kelly_fraction", 0.25))
    min_ev         = float(cfg.get("min_ev_per_100", 1.0))

    print(f"Books in config:  {', '.join(available)}")
    print(f"Min EV threshold: {min_ev}%")
    print(f"Kelly fraction:   {kelly_fraction}")
    print(f"Mode:             {'SAVE' if args.save else 'DRY-RUN (pass --save to write)'}")
    print()

    # Choose files
    if args.dates:
        dates = [d.strip() for d in args.dates.split(",")]
        files = [pred_dir / f"predictions_{d}.json" for d in dates]
        files = [f for f in files if f.exists()]
    else:
        files = sorted(pred_dir.glob("predictions_*.json"))

    if not files:
        print("No prediction files found.")
        return

    total_changed = 0

    for f in files:
        date_str = f.stem.replace("predictions_", "")
        preds    = json.loads(f.read_text())

        updated    = []
        n_changed  = 0
        n_bet_old  = sum(1 for p in preds if p.get("recommendation") == "bet")

        for pred in preds:
            new_pred  = _recompute(pred, available, kelly_fraction, min_ev)
            if (new_pred.get("recommendation")   != pred.get("recommendation") or
                new_pred.get("best_book")         != pred.get("best_book") or
                new_pred.get("market_odds")       != pred.get("market_odds")):
                n_changed += 1
            updated.append(new_pred)

        n_bet_new = sum(1 for p in updated if p.get("recommendation") == "bet")
        total_changed += n_changed

        print(f"  {date_str}:  {len(preds)} predictions  |  ★ BET: {n_bet_old} → {n_bet_new}  |  {n_changed} rows changed")

        if args.save:
            f.write_text(json.dumps(updated, indent=2, default=str))

    print()
    if args.save:
        print(f"✓ Updated {len(files)} files ({total_changed} rows changed).")
        print()
        print("Next step: re-run track-outcomes to sync the database:")
        print("  python tools/run_pipeline.py track-outcomes")
        print("  (or add --force to reprocess all dates)")
    else:
        print(f"Dry-run complete. {total_changed} rows would change across {len(files)} files.")
        print("Run with --save to apply changes.")


if __name__ == "__main__":
    main()
