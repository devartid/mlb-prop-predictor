"""
betting_record.py
=================
All-time and windowed W/L record for model-recommended bets.

Reads from fact_prediction_outcomes (populated by track_outcomes.py).
Only counts rows where recommendation = 'bet' — the ★ positive-EV bets
the model actually flagged. Watch-only (◇) and skipped bets are excluded.

ROI is computed using the books currently listed in config/books.yaml.
For each bet, the best odds among your configured books are used — so if
you only have Hard Rock enabled, ROI uses Hard Rock's line even if another
book had better odds.  With multiple books, the best available payout among
your configured books is used for each individual bet.

Old rows without a book_odds_json snapshot fall back to market_odds_at_bet
(the best-book line recorded at prediction time).

Time windows reported:
  All time | This season | Last 12 months | Last 6 months |
  Last 3 months | Last 30 days | Last 7 days

Each window shows:
  Bets  W   L   D(raw)  Win%  Avg EV%  ROI%  Profit(K%)

Usage
-----
  python tools/betting_record.py
  python tools/betting_record.py --prop-key hit_1plus
  python tools/betting_record.py --confidence STRONG
  python tools/betting_record.py --min-season 2025
  python tools/betting_record.py --out record.json

GUI note
--------
This is the data source for the "Betting Record" dashboard panel.
The --out JSON format is the data contract for the GUI:
  {
    "windows": [
      { "label": "All Time", "bets": 412, "wins": 248, "losses": 159,
        "draws": 5, "win_pct": 60.9, "avg_ev_pct": 8.3, "roi_pct": 12.1,
        "profit_units": 49.8 },
      ...
    ],
    "by_prop": [...],
    "by_confidence": [...],
  }
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb


# ---------------------------------------------------------------------------
# Time windows
# ---------------------------------------------------------------------------

def _windows() -> list[tuple[str, str | None]]:
    """Return (label, cutoff_date_str) pairs. None = no cutoff (all time)."""
    today = date.today()
    yesterday = today - timedelta(days=1)
    season_start = date(today.year, 3, 1)
    return [
        ("All Time",        None),
        ("This Season",     season_start.isoformat()),
        ("Last 3 Months",   (today - timedelta(days=91)).isoformat()),
        ("Last 60 Days",    (today - timedelta(days=60)).isoformat()),
        ("Last 30 Days",    (today - timedelta(days=30)).isoformat()),
        ("Last 14 Days",    (today - timedelta(days=14)).isoformat()),
        ("Last 7 Days",     (today - timedelta(days=7)).isoformat()),
        ("Last 3 Days",     (today - timedelta(days=3)).isoformat()),
        ("Yesterday",       yesterday.isoformat()),
    ]


# ---------------------------------------------------------------------------
# Odds helpers (inline so betting_record.py has no import dependency)
# ---------------------------------------------------------------------------

def _american_to_decimal(odds: int | float | None) -> float | None:
    """Convert American odds to decimal payout multiplier (stake included)."""
    if odds is None:
        return None
    try:
        o = int(odds)
    except (TypeError, ValueError):
        return None
    if o == 0:
        return None
    return (1.0 + o / 100.0) if o > 0 else (1.0 + 100.0 / abs(o))


def _best_odds_for_bet(
    book_odds_json: str | None,
    available_books: list[str],
    fallback_odds: int | None,
) -> int | None:
    """
    Given a per-book odds snapshot JSON and the user's configured book list,
    return the American odds for the best available book.

    Logic:
      - Parse book_odds_json → {book: odds}
      - Filter to available_books (case-insensitive)
      - Pick highest decimal payout (best for bettor)
      - Fall back to fallback_odds if no configured book has a line

    This is the core of the config-aware ROI: only books in your config count,
    and you always get credit for the best line you actually had access to.
    """
    if book_odds_json and available_books:
        try:
            book_odds: dict[str, int] = json.loads(book_odds_json)
        except (json.JSONDecodeError, TypeError):
            book_odds = {}

        available_lower = {b.lower() for b in available_books}
        candidates = {
            b: o for b, o in book_odds.items()
            if b.lower() in available_lower and o is not None
        }
        if candidates:
            best = max(candidates, key=lambda b: _american_to_decimal(candidates[b]) or 0)
            return candidates[best]

    # No book_odds_json (old row pre-feature) or none of our books had a line
    return fallback_odds


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

def _fetch_raw_rows(
    conn: duckdb.DuckDBPyConnection,
    cutoff: str | None = None,
    prop_key: str | None = None,
    confidence: str | None = None,
    min_season: int | None = None,
) -> list[tuple]:
    """
    Fetch one row per resolved ★ bet.  All ROI math is done in Python so
    we can apply the caller's current books config to the stored per-book
    odds snapshot.

    Columns returned (by index):
      0  outcome          — 1 win / 0 loss+draw
      1  chances          — at_bats or outs (0 = push/draw)
      2  ev_at_bet        — EV% logged at prediction time
      3  kelly_pct_at_bet — Kelly % logged at prediction time (NULL = use 1.0 flat)
      4  market_odds_at_bet — best-book American odds at prediction time (fallback)
      5  book_odds_json   — {"draftkings": -115, "fanduel": +105, ...} or NULL
      6  prop_key         — for group_by='prop_key'
      7  confidence       — for group_by='confidence'
    """
    filters = ["recommendation = 'bet'", "outcome IS NOT NULL", "insufficient_chances = 0"]
    params: list[Any] = []

    if cutoff:
        filters.append("game_date >= ?")
        params.append(cutoff)
    if prop_key:
        filters.append("prop_key = ?")
        params.append(prop_key)
    if confidence:
        filters.append("confidence = ?")
        params.append(confidence)
    if min_season:
        filters.append("CAST(substr(game_date, 1, 4) AS INTEGER) >= ?")
        params.append(min_season)

    where = " AND ".join(filters)

    # Check whether book_odds_json column exists (absent on pre-migration DBs)
    has_col = conn.execute(
        """
        SELECT count(*) FROM information_schema.columns
        WHERE table_name = 'fact_prediction_outcomes'
          AND column_name = 'book_odds_json'
        """
    ).fetchone()[0] > 0

    book_odds_col = "book_odds_json" if has_col else "NULL AS book_odds_json"

    return conn.execute(
        f"""
        SELECT
            outcome,
            chances,
            ev_at_bet,
            kelly_pct_at_bet,
            market_odds_at_bet,
            {book_odds_col},
            prop_key,
            confidence
        FROM fact_prediction_outcomes
        WHERE {where}
        """,
        params,
    ).fetchall()


def _aggregate_rows(
    rows: list[tuple],
    available_books: list[str] | None,
) -> dict[str, Any]:
    """
    Aggregate a list of raw bet rows into W/L/D stats and Kelly-weighted ROI.

    ROI methodology
    ---------------
    Stake per bet = kelly_pct_at_bet  (% of bankroll; falls back to 1.0 flat unit)

    Effective odds = best odds from configured books (book_odds_json filtered to
    available_books).  Falls back to market_odds_at_bet for old rows.

    Win payout multiplier from American odds:
      +150 → 1.50×  |  -110 → 0.909×  |  NULL → 1.0× (even-money fallback)

    Per-bet profit:
      Win  :  stake × (decimal_odds − 1)
      Loss :  −stake
      Draw :  0  (stake returned; capital was still committed)

    ROI%         = sum(profit) / sum(stake) × 100
    Profit(K%)   = sum(profit) in Kelly-% units

    Win% = wins / (wins + losses)  — draws excluded (conventional reporting)
    """
    wins = losses = draws = 0
    ev_sum = 0.0
    profit_sum = 0.0
    stake_sum = 0.0

    for row in rows:
        outcome, chances, ev_at_bet, kelly_pct, market_odds, book_odds_json, _, _ = row

        is_draw = (chances is not None and chances == 0)
        is_win  = (outcome == 1 and not is_draw)
        is_loss = (outcome == 0 and not is_draw)

        if is_win:   wins   += 1
        elif is_loss: losses += 1
        elif is_draw: draws  += 1

        ev_sum += float(ev_at_bet or 0)
        stake   = float(kelly_pct or 1.0)
        stake_sum += stake

        odds = _best_odds_for_bet(book_odds_json, available_books or [], market_odds)
        dec  = _american_to_decimal(odds) or 2.0   # fallback: even money (+100)

        if is_draw:
            pass                            # stake returned → no profit
        elif is_win:
            profit_sum += stake * (dec - 1.0)
        elif is_loss:
            profit_sum -= stake

    bets = wins + losses + draws
    return {
        "bets":         bets,
        "wins":         wins,
        "losses":       losses,
        "draws":        draws,
        "win_pct":      round(wins / (wins + losses) * 100, 1) if (wins + losses) > 0 else None,
        "avg_ev_pct":   round(ev_sum / bets, 1) if bets > 0 else None,
        "roi_pct":      round(profit_sum / stake_sum * 100, 1) if stake_sum > 0 else None,
        "profit_units": round(profit_sum, 2) if bets > 0 else None,
    }


def _record_query(
    conn: duckdb.DuckDBPyConnection,
    cutoff: str | None = None,
    prop_key: str | None = None,
    confidence: str | None = None,
    min_season: int | None = None,
    group_by: str | None = None,
    available_books: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Returns W/L/D record rows with config-aware Kelly-weighted ROI.

    available_books filters the per-book odds snapshot stored in
    book_odds_json so ROI reflects only the books you actually have
    access to.  If a bet has no odds from any configured book, falls
    back to market_odds_at_bet (the best-book line at prediction time).

    group_by: None (totals only), 'prop_key', or 'confidence'
    """
    raw = _fetch_raw_rows(conn, cutoff, prop_key, confidence, min_season)

    if not raw:
        return [{"label": "Total", "bets": 0}] if not group_by else []

    if group_by:
        col_idx = 6 if group_by == "prop_key" else 7  # prop_key=6, confidence=7
        groups: dict[str, list[tuple]] = defaultdict(list)
        for row in raw:
            key = row[col_idx] or "unknown"
            groups[key].append(row)
        result = []
        for label, group_rows in groups.items():
            entry = _aggregate_rows(group_rows, available_books)
            entry["label"] = label
            result.append(entry)
        result.sort(key=lambda x: -(x["wins"] or 0))
        return result
    else:
        entry = _aggregate_rows(raw, available_books)
        entry["label"] = "Total"
        return [entry]


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def _bar(win_pct: float | None, width: int = 20) -> str:
    if win_pct is None:
        return " " * width
    filled = int((win_pct / 100) * width)
    return "█" * filled + "░" * (width - filled)


def _print_record(report: dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print("  MODEL BETTING RECORD  (★ BET recommendations only)")
    print("=" * 80)

    windows = report.get("windows", [])
    if not windows or not any(w["bets"] > 0 for w in windows):
        print("\n  No resolved ★ bets on record yet.")
        print("  Run: python tools/track_outcomes.py  (after games complete)")
        return

    # Header: Period | Bets | W | L | D | Win% | Bar | Avg EV% | ROI% | Profit(K%)
    # D = Draw (push — line exactly matched result, stake returned)
    # ROI% = Kelly-weighted: sum(profit) / sum(stake) × 100
    # Profit = net Kelly-% units gained/lost
    print(f"\n  {'Period':<16} {'Bets':>5} {'W':>5} {'L':>5} {'D':>4} {'Win%':>6}  {'Bar (Win%)':^16}  {'Avg EV%':>8}  {'ROI%':>6}  {'Profit(K%)':>10}")
    print(f"  {'─'*15:<16} {'─'*5:>5} {'─'*4:>5} {'─'*4:>5} {'─'*4:>4} {'─'*6:>6}  {'─'*16:16}  {'─'*8:>8}  {'─'*6:>6}  {'─'*10:>10}")
    for w in windows:
        if w["bets"] == 0:
            print(f"  {w['label']:<16} {'--':>5}")
            continue
        bar    = _bar(w["win_pct"], width=16)
        wp_str = f"{w['win_pct']:.1f}%" if w["win_pct"] is not None else "  n/a"
        ev_str = f"{w['avg_ev_pct']:+.1f}%" if w["avg_ev_pct"] is not None else "   n/a"
        roi_str = f"{w['roi_pct']:+.1f}%" if w["roi_pct"] is not None else "   n/a"
        pu_str = f"{w['profit_units']:+.2f}%" if w["profit_units"] is not None else "      n/a"
        print(f"  {w['label']:<16} {w['bets']:>5} {w['wins']:>5} {w['losses']:>5} {w['draws']:>4} {wp_str:>6}  {bar:16}  {ev_str:>8}  {roi_str:>6}  {pu_str:>10}")

    # By confidence tier
    by_conf = report.get("by_confidence", [])
    if by_conf and any(r["bets"] > 0 for r in by_conf):
        print(f"\n  BY CONFIDENCE TIER (All Time)")
        print(f"  {'Tier':<8} {'Bets':>5} {'W':>5} {'L':>5} {'D':>4} {'Win%':>6}  {'Avg EV%':>8}  {'ROI%':>6}  {'Profit(K%)':>10}")
        print(f"  {'─'*7:<8} {'─'*5:>5} {'─'*4:>5} {'─'*4:>5} {'─'*4:>4} {'─'*6:>6}  {'─'*8:>8}  {'─'*6:>6}  {'─'*10:>10}")
        order = {"STRONG": 0, "GOOD": 1, "LEAN": 2}
        for r in sorted(by_conf, key=lambda x: order.get(x["label"], 9)):
            if r["bets"] == 0:
                continue
            wp_str  = f"{r['win_pct']:.1f}%" if r["win_pct"] is not None else "  n/a"
            ev_str  = f"{r['avg_ev_pct']:+.1f}%" if r["avg_ev_pct"] is not None else "   n/a"
            roi_str = f"{r['roi_pct']:+.1f}%" if r["roi_pct"] is not None else "   n/a"
            pu_str  = f"{r['profit_units']:+.2f}%" if r["profit_units"] is not None else "      n/a"
            print(f"  {r['label']:<8} {r['bets']:>5} {r['wins']:>5} {r['losses']:>5} {r['draws']:>4} {wp_str:>6}  {ev_str:>8}  {roi_str:>6}  {pu_str:>10}")

    # By prop type
    by_prop = report.get("by_prop", [])
    if by_prop and any(r["bets"] >= 5 for r in by_prop):
        print(f"\n  BY PROP TYPE (All Time, min 5 bets)")
        print(f"  {'Prop':<16} {'Bets':>5} {'W':>5} {'L':>5} {'D':>4} {'Win%':>6}  {'Avg EV%':>8}  {'ROI%':>6}  {'Profit(K%)':>10}")
        print(f"  {'─'*15:<16} {'─'*5:>5} {'─'*4:>5} {'─'*4:>5} {'─'*4:>4} {'─'*6:>6}  {'─'*8:>8}  {'─'*6:>6}  {'─'*10:>10}")
        for r in sorted(by_prop, key=lambda x: -(x["wins"] or 0)):
            if r["bets"] < 5:
                continue
            wp_str  = f"{r['win_pct']:.1f}%" if r["win_pct"] is not None else "  n/a"
            ev_str  = f"{r['avg_ev_pct']:+.1f}%" if r["avg_ev_pct"] is not None else "   n/a"
            roi_str = f"{r['roi_pct']:+.1f}%" if r["roi_pct"] is not None else "   n/a"
            pu_str  = f"{r['profit_units']:+.2f}%" if r["profit_units"] is not None else "      n/a"
            print(f"  {r['label']:<16} {r['bets']:>5} {r['wins']:>5} {r['losses']:>5} {r['draws']:>4} {wp_str:>6}  {ev_str:>8}  {roi_str:>6}  {pu_str:>10}")

    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Model betting record — W/L across time windows")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--prop-key", default=None, help="Filter to one prop type")
    p.add_argument("--confidence", choices=["LEAN", "GOOD", "STRONG"], default=None)
    p.add_argument("--min-season", type=int, default=None)
    p.add_argument("--out", default=None, help="Write JSON report to this path (for GUI)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    if not db_path.exists():
        print(f"[record] DB not found: {db_path}")
        return

    # Load books config — available_books drives which book's odds are used for ROI
    try:
        import yaml as _yaml
        _cfg_path = root / "config" / "books.yaml"
        _cfg = _yaml.safe_load(_cfg_path.read_text()) if _cfg_path.exists() else {}
    except Exception:
        _cfg = {}
    available_books: list[str] = _cfg.get("available_books") or ["draftkings"]
    books_label = ", ".join(available_books)

    conn = duckdb.connect(str(db_path), read_only=True)

    # Check table exists
    try:
        conn.execute("SELECT 1 FROM fact_prediction_outcomes LIMIT 1").fetchone()
    except Exception:
        print(
            "[record] fact_prediction_outcomes table not found.\n"
            "  Run: python tools/track_outcomes.py  (after games complete)"
        )
        conn.close()
        return

    # Check we have any 'bet' rows
    n_bet = conn.execute(
        "SELECT count(*) FROM fact_prediction_outcomes WHERE recommendation = 'bet'"
    ).fetchone()[0]

    if n_bet == 0:
        print(
            "[record] No 'bet' recommendations recorded yet.\n"
            "  Predictions made before today's update won't have recommendation tags.\n"
            "  Run: python tools/track_outcomes.py --force  to reprocess all files."
        )
        conn.close()
        return

    report: dict[str, Any] = {
        "generated_at":   date.today().isoformat(),
        "available_books": available_books,
        "filters": {"prop_key": args.prop_key, "confidence": args.confidence},
        "windows": [],
        "by_confidence": [],
        "by_prop": [],
    }

    print(f"[record] ROI computed using best odds from: {books_label}")

    # Time windows
    for label, cutoff in _windows():
        rows = _record_query(
            conn, cutoff=cutoff,
            prop_key=args.prop_key,
            confidence=args.confidence,
            min_season=args.min_season,
            available_books=available_books,
        )
        entry = rows[0] if rows else {"label": label, "bets": 0}
        entry["label"] = label
        report["windows"].append(entry)

    # By confidence (all time)
    report["by_confidence"] = _record_query(
        conn, prop_key=args.prop_key, min_season=args.min_season,
        group_by="confidence", available_books=available_books,
    )

    # By prop type (all time)
    report["by_prop"] = _record_query(
        conn, confidence=args.confidence, min_season=args.min_season,
        group_by="prop_key", available_books=available_books,
    )

    _print_record(report)

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"[record] JSON report written to {out_path}")

    conn.close()


if __name__ == "__main__":
    main()
