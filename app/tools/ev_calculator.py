"""
ev_calculator.py
================
Core expected value, devig, and Kelly math for MLB prop bets.

Public API
----------
american_to_implied(odds)            → raw implied probability (with vig)
american_to_decimal(odds)            → decimal odds
devig_additive(over, under)          → (fair_over, fair_under, vig_pct)
devig_multiplicative(over, under)    → (fair_over, fair_under, vig_pct)   [preferred]
devig_single(odds, assumed_vig)      → fair probability for single-sided props
calc_ev(model_prob, odds)            → EV per $100 wagered
kelly_stake(model_prob, odds, frac)  → fractional Kelly as % of bankroll
edge(model_prob, fair_prob)          → model edge in pct points (+ = we like it)

Odds matching
-------------
PROP_KEY_TO_DK  — maps model prop_key → (dk_prop_type, threshold, line, is_ou)
load_props_jsonl(path, game_date)    → list of scraped DK prop rows for that date
find_odds(player_name, prop_key, date, props, books)
    → dict with over_odds, under_odds, fair_prob, best_book, best_odds, edge, ev, kelly
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

try:
    import yaml as _yaml
    _YAML_OK = True
except ImportError:
    _YAML_OK = False

import json


# ---------------------------------------------------------------------------
# Odds math
# ---------------------------------------------------------------------------

def american_to_implied(odds: str | int | float | None) -> float | None:
    """Raw implied probability from American odds string (includes house vig).

    Returns None if input is missing or unparseable.
    """
    if odds is None:
        return None
    try:
        o = int(str(odds).replace("+", "").replace("\u2212", "-"))
    except (ValueError, TypeError):
        return None
    if o == 0:
        return None
    if o < 0:
        return abs(o) / (abs(o) + 100.0)
    return 100.0 / (o + 100.0)


def american_to_decimal(odds: str | int | float | None) -> float | None:
    """Convert American odds to decimal (e.g., -110 → 1.909, +150 → 2.50)."""
    if odds is None:
        return None
    try:
        o = int(str(odds).replace("+", "").replace("\u2212", "-"))
    except (ValueError, TypeError):
        return None
    if o == 0:
        return None
    if o < 0:
        return 1.0 + (100.0 / abs(o))
    return 1.0 + (o / 100.0)


def devig_additive(
    over_odds: str | int | None,
    under_odds: str | int | None,
) -> tuple[float, float, float] | None:
    """Additive (simple) devig for a two-sided market.

    Divides each raw implied probability by the total to normalize to 1.0.
    Returns (fair_over_prob, fair_under_prob, vig_pct) or None if inputs bad.
    """
    p_over  = american_to_implied(over_odds)
    p_under = american_to_implied(under_odds)
    if p_over is None or p_under is None:
        return None
    total = p_over + p_under
    if total <= 0:
        return None
    vig = (total - 1.0) * 100.0   # percentage points
    return p_over / total, p_under / total, round(vig, 3)


def devig_multiplicative(
    over_odds: str | int | None,
    under_odds: str | int | None,
) -> tuple[float, float, float] | None:
    """Multiplicative devig — more accurate than additive for skewed markets.

    Each side's decimal odds are scaled so the product of (fair_over * fair_under)
    equals the product of the raw implied probabilities after normalizing.
    In practice: fair_p = raw_p / (raw_over * raw_under) ^ 0.5
    Reference: Joseph Buchdahl "Squares & Sharps"
    Returns (fair_over_prob, fair_under_prob, vig_pct) or None.
    """
    p_over  = american_to_implied(over_odds)
    p_under = american_to_implied(under_odds)
    if p_over is None or p_under is None:
        return None
    total = p_over + p_under
    if total <= 0:
        return None
    vig = (total - 1.0) * 100.0
    # Geometric normalization
    geom = math.sqrt(p_over * p_under)
    denom = math.sqrt(total * total - total + 1.0) if total >= 1 else total
    # Simpler multiplicative formula used in practice:
    # scale each raw implied by (1 / total), then apply a slight geometric correction
    # Equivalent: fair_p = (p / total) / sqrt(p_over/total * p_under/total) * p/total
    # We use the standard multiplicative form:
    fair_over  = p_over  ** 2 / (p_over ** 2 + p_under ** 2) if (p_over ** 2 + p_under ** 2) > 0 else 0.5
    fair_under = p_under ** 2 / (p_over ** 2 + p_under ** 2) if (p_over ** 2 + p_under ** 2) > 0 else 0.5
    # Fallback to additive if result is degenerate
    if not (0.01 < fair_over < 0.99):
        fair_over  = p_over  / total
        fair_under = p_under / total
    return round(fair_over, 5), round(fair_under, 5), round(vig, 3)


def devig_single(
    odds: str | int | None,
    assumed_vig: float = 0.05,
) -> float | None:
    """Fair probability for a single-sided prop (no complementary quote).

    Used for DraftKings batter milestone props ("1+", "2+") where the book
    only lists one side.  We assume the standard house margin is assumed_vig
    (default 5%) and divide the raw implied probability by (1 + assumed_vig).
    This is an approximation; the actual vig varies by market.

    Returns fair probability or None if odds are missing.
    """
    p = american_to_implied(odds)
    if p is None:
        return None
    return min(0.99, p / (1.0 + assumed_vig))


def calc_ev(model_prob: float, odds: str | int | None) -> float | None:
    """Expected value per $100 wagered.

    EV = (model_prob × net_win) - ((1 - model_prob) × 100)

    Positive EV = we expect profit on this bet.
    Returns None if odds unavailable.
    """
    if odds is None:
        return None
    dec = american_to_decimal(odds)
    if dec is None:
        return None
    net_win = (dec - 1.0) * 100.0      # profit if $100 wins
    ev = (model_prob * net_win) - ((1.0 - model_prob) * 100.0)
    return round(ev, 2)


def kelly_stake(
    model_prob: float,
    odds: str | int | None,
    fraction: float = 0.25,
) -> float | None:
    """Fractional Kelly stake as a percentage of bankroll.

    Full Kelly: f = (b*p - q) / b
      b = decimal_odds - 1
      p = model probability of winning
      q = 1 - p

    fraction=0.25 means quarter-Kelly (recommended for sports betting;
    reduces variance significantly while preserving most EV).

    Returns percentage (0-100) of bankroll to wager, or None.
    Negative Kelly (negative EV bet) returns 0.0 — don't bet.
    """
    if odds is None:
        return None
    dec = american_to_decimal(odds)
    if dec is None:
        return None
    b = dec - 1.0
    if b <= 0:
        return None
    q = 1.0 - model_prob
    full_kelly = (b * model_prob - q) / b
    frac_kelly = full_kelly * fraction
    # Negative Kelly = the bet has negative EV → don't bet
    return round(max(0.0, frac_kelly) * 100.0, 2)   # return as percentage


def edge(model_prob: float, fair_prob: float) -> float:
    """Edge in percentage points. Positive = model likes the over."""
    return round((model_prob - fair_prob) * 100.0, 2)


# ---------------------------------------------------------------------------
# Book availability config
# ---------------------------------------------------------------------------

_DEFAULT_BOOKS_CONFIG = {
    "available_books": ["draftkings"],
    "min_edge_pct": 0.0,
    "kelly_fraction": 0.25,
    "bankroll": 1000,
}


def load_books_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load sportsbook availability config from YAML.

    Falls back to defaults (DraftKings only) if file not found or YAML not installed.
    """
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "config" / "books.yaml"

    if not config_path.exists() or not _YAML_OK:
        return dict(_DEFAULT_BOOKS_CONFIG)

    try:
        with open(config_path) as f:
            data = _yaml.safe_load(f) or {}
        merged = dict(_DEFAULT_BOOKS_CONFIG)
        merged.update(data)
        return merged
    except Exception:
        return dict(_DEFAULT_BOOKS_CONFIG)


# ---------------------------------------------------------------------------
# Prop-key → DK market mapping
# ---------------------------------------------------------------------------

# (dk_prop_type, threshold_label, line_value, is_over_under)
# is_over_under=True  → two-sided O/U market → can devig properly
# is_over_under=False → single-sided milestone → use devig_single

PROP_KEY_TO_DK: dict[str, tuple[str, str, float | int, bool]] = {
    # Batter milestone props (single-sided)
    "hit_1plus":     ("Hits",          "1+",  1,    False),
    "hit_2plus":     ("Hits",          "2+",  2,    False),
    "hit_3plus":     ("Hits",          "3+",  3,    False),
    "tb_2plus":      ("Total Bases",   "2+",  2,    False),
    "tb_3plus":      ("Total Bases",   "3+",  3,    False),
    "tb_4plus":      ("Total Bases",   "4+",  4,    False),
    "hr_1plus":      ("Home Runs",     "1+",  1,    False),
    "hr_2plus":      ("Home Runs",     "2+",  2,    False),
    "rbi_1plus":     ("RBIs",          "1+",  1,    False),
    "rbi_2plus":     ("RBIs",          "2+",  2,    False),
    "hrr_2plus":     ("H+R+RBI",       "2+",  2,    False),
    "hrr_3plus":     ("H+R+RBI",       "3+",  3,    False),
    "hrr_4plus":     ("H+R+RBI",       "4+",  4,    False),
    "sb_1plus":      ("Stolen Bases",  "1+",  1,    False),
    # Pitcher O/U props — matched by line value (N_plus ↔ Over N-0.5)
    "k_3plus":       ("Pitcher Strikeouts", "Over",  2.5,  True),
    "k_4plus":       ("Pitcher Strikeouts", "Over",  3.5,  True),
    "k_5plus":       ("Pitcher Strikeouts", "Over",  4.5,  True),
    "k_6plus":       ("Pitcher Strikeouts", "Over",  5.5,  True),
    "k_7plus":       ("Pitcher Strikeouts", "Over",  6.5,  True),
    "outs_12plus":   ("Outs Recorded",      "Over", 11.5,  True),
    "outs_15plus":   ("Outs Recorded",      "Over", 14.5,  True),
    "outs_18plus":   ("Outs Recorded",      "Over", 17.5,  True),
    "outs_21plus":   ("Outs Recorded",      "Over", 20.5,  True),
}


# ---------------------------------------------------------------------------
# Load scraped props from JSONL
# ---------------------------------------------------------------------------

def load_props_jsonl(
    jsonl_path: Path,
    game_date: str,
) -> list[dict[str, Any]]:
    """Load DK player prop rows for a specific game date from the JSONL snapshot."""
    if not jsonl_path.exists():
        return []
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("game_date") == game_date:
                rows.append(r)
    return rows


def _normalize_name(name: str) -> str:
    """Lowercase, strip accents/punctuation for fuzzy name matching."""
    import unicodedata
    n = unicodedata.normalize("NFD", name.lower().strip())
    n = "".join(c for c in n if unicodedata.category(c) != "Mn")
    # Remove common suffixes that differ between sources
    for sfx in (" jr.", " sr.", " ii", " iii", " iv"):
        n = n.replace(sfx, "")
    return n.strip()


def _name_match(a: str, b: str) -> bool:
    """True if two player name strings refer to the same player."""
    na, nb = _normalize_name(a), _normalize_name(b)
    if na == nb:
        return True
    # Last-name fallback
    la = na.split()[-1] if na.split() else na
    lb = nb.split()[-1] if nb.split() else nb
    # First + last
    pa = na.split()
    pb = nb.split()
    if len(pa) >= 2 and len(pb) >= 2:
        return pa[0] == pb[0] and pa[-1] == pb[-1]
    return la == lb


# ---------------------------------------------------------------------------
# Core: match a prediction to best available odds
# ---------------------------------------------------------------------------

def find_odds(
    player_name: str,
    prop_key: str,
    game_date: str,
    props: list[dict[str, Any]],
    available_books: list[str],
    kelly_fraction: float = 0.25,
    model_prob: float | None = None,
) -> dict[str, Any] | None:
    """Find market odds for a prediction and compute EV metrics.

    Parameters
    ----------
    player_name   : name from prediction
    prop_key      : e.g. "hit_1plus", "k_7plus"
    game_date     : "YYYY-MM-DD"
    props         : list of rows from load_props_jsonl()
    available_books : user's accessible books (from config)
    kelly_fraction : fractional Kelly (default 0.25)
    model_prob    : if provided, compute edge/EV/Kelly vs market

    Returns dict with odds details or None if no match found.
    """
    mapping = PROP_KEY_TO_DK.get(prop_key)
    if not mapping:
        return None

    dk_prop_type, threshold, line_val, is_ou = mapping

    # Filter props to matching player + prop type
    candidates = [
        r for r in props
        if r.get("prop_type") == dk_prop_type
        and r.get("bookmaker", "").lower() in [b.lower() for b in available_books]
        and _name_match(r.get("player_name", ""), player_name)
    ]

    if not candidates:
        return None

    result: dict[str, Any] = {
        "prop_key":      prop_key,
        "dk_prop_type":  dk_prop_type,
        "line":          line_val,
        "is_ou":         is_ou,
        "over_odds":     None,
        "under_odds":    None,
        "best_book":     None,
        "best_odds":     None,
        "fair_prob":     None,
        "edge_pct":      None,
        "ev_per_100":    None,
        "kelly_pct":     None,
        "all_books":     [],
    }

    if is_ou:
        # Pitcher O/U: find all Over and Under rows for this line across all available books
        over_rows  = [r for r in candidates if r.get("threshold", "").lower() == "over"  and r.get("line") == line_val]
        under_rows = [r for r in candidates if r.get("threshold", "").lower() == "under" and r.get("line") == line_val]

        if not over_rows:
            return None   # can't price without at least the over

        # Pick the book offering the best (highest payout) over odds
        over_row = max(over_rows, key=lambda r: american_to_decimal(r.get("odds")) or 0)
        # Pick any under for devigging (best under odds)
        under_row = max(under_rows, key=lambda r: american_to_decimal(r.get("odds")) or 0) if under_rows else None

        result["over_odds"]  = over_row.get("odds")
        result["under_odds"] = under_row.get("odds") if under_row else None
        result["best_book"]  = over_row.get("bookmaker", "draftkings")
        result["best_odds"]  = result["over_odds"]
        result["bet_side"]   = "Over"

        # Devig using best available over + under
        if result["under_odds"] is not None:
            dv = devig_multiplicative(result["over_odds"], result["under_odds"])
            if dv:
                result["fair_prob"] = round(dv[0], 4)
                result["vig_pct"]   = dv[2]
        else:
            result["fair_prob"] = devig_single(result["over_odds"])

    else:
        # Batter milestone: collect all rows matching threshold label (and line if set)
        matched = [
            r for r in candidates
            if r.get("threshold") == threshold
            and (r.get("line") == line_val or r.get("line") == int(line_val) if isinstance(line_val, float) else True)
        ]
        if not matched:
            # Looser match: just threshold label
            matched = [r for r in candidates if r.get("threshold") == threshold]
        if not matched:
            return None

        # Best odds = highest payout (highest decimal) across all available books
        row = max(matched, key=lambda r: american_to_decimal(r.get("odds")) or 0)

        result["over_odds"]  = row.get("odds")
        result["best_book"]  = row.get("bookmaker", "draftkings")
        result["best_odds"]  = result["over_odds"]
        result["bet_side"]   = threshold
        result["fair_prob"]  = devig_single(result["over_odds"])

    if result["fair_prob"] is None:
        return None

    # Collect all available book odds for this market
    for r in candidates:
        thresh_match = (
            (is_ou     and r.get("threshold", "").lower() == "over" and r.get("line") == line_val) or
            (not is_ou and r.get("threshold") == threshold)
        )
        if thresh_match and r.get("odds"):
            result["all_books"].append({
                "book":  r.get("bookmaker", "?"),
                "odds":  r.get("odds"),
                "line":  r.get("line"),
            })

    # EV and Kelly if model probability provided
    if model_prob is not None:
        result["edge_pct"]   = edge(model_prob, result["fair_prob"])
        result["ev_per_100"] = calc_ev(model_prob, result["best_odds"])
        result["kelly_pct"]  = kelly_stake(model_prob, result["best_odds"], fraction=kelly_fraction)

    return result


# ---------------------------------------------------------------------------
# Best-book selector (across multiple scraped sources)
# ---------------------------------------------------------------------------

def best_book_for_side(
    player_name: str,
    prop_key: str,
    props: list[dict[str, Any]],
    available_books: list[str],
) -> dict[str, Any] | None:
    """Return the book offering the best (highest payout) odds for the over side.

    Useful for displaying "if you want to take the over, DraftKings at -115 is
    better than FanDuel at -120".
    """
    mapping = PROP_KEY_TO_DK.get(prop_key)
    if not mapping:
        return None

    dk_prop_type, threshold, line_val, is_ou = mapping
    side = "over" if is_ou else threshold

    candidates = [
        r for r in props
        if r.get("prop_type") == dk_prop_type
        and r.get("bookmaker", "").lower() in [b.lower() for b in available_books]
        and _name_match(r.get("player_name", ""), player_name)
        and (
            (is_ou     and r.get("threshold", "").lower() == "over" and r.get("line") == line_val) or
            (not is_ou and r.get("threshold") == threshold)
        )
        and r.get("odds") is not None
    ]

    if not candidates:
        return None

    # Best odds = highest decimal (pays most per dollar wagered)
    best = max(
        candidates,
        key=lambda r: american_to_decimal(r.get("odds")) or 0,
    )
    return {
        "book":  best.get("bookmaker"),
        "odds":  best.get("odds"),
        "line":  best.get("line"),
        "all":   [{"book": r.get("bookmaker"), "odds": r.get("odds")} for r in candidates],
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_odds(odds: str | int | None) -> str:
    if odds is None:
        return "N/A"
    s = str(odds)
    if not s.startswith("-") and not s.startswith("+"):
        try:
            o = int(s)
            return f"+{o}" if o > 0 else s
        except ValueError:
            pass
    return s


def fmt_ev(ev: float | None) -> str:
    if ev is None:
        return "  N/A  "
    sign = "+" if ev >= 0 else ""
    return f"{sign}{ev:.1f}%"


def fmt_kelly(k: float | None) -> str:
    if k is None or k == 0:
        return "  --  "
    return f"{k:.2f}%"


def fmt_edge(e: float | None) -> str:
    if e is None:
        return "  N/A "
    sign = "+" if e >= 0 else ""
    return f"{sign}{e:.1f}%"


def prob_to_american(p: float | None) -> str:
    """Convert a fair probability (0–1) to American odds string.

    E.g. 0.60 → -150, 0.40 → +150, 0.50 → +100
    """
    if p is None or p <= 0 or p >= 1:
        return "N/A"
    if p >= 0.5:
        o = -round(p / (1 - p) * 100)
        return str(o)
    else:
        o = round((1 - p) / p * 100)
        return f"+{o}"
