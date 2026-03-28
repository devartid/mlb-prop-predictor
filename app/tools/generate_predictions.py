"""
generate_predictions.py
========================
AI prediction engine for MLB prop bets.

For each regular-season game today the engine:
 1. Reads confirmed/probable lineups from ``fact_daily_lineup``.
 2. Filters to Active players only (``dim_player_status``).
 3. Loads historical feature tables to build a multi-factor score
    for each supported prop type.
 4. Applies adjustment multipliers for:
      - recent form (7/15/30-game rolling windows)
      - matchup (career vs today's opponent team)
      - pitcher-handedness platoon advantage
      - park factors (HR factor, run factor, altitude)
      - weather (temp, wind speed)
      - home/away split
      - lineup quality (lineup RBI opportunity context)
      - days of rest
 5. Outputs ranked bet recommendations to:
      - console (human-readable table)
      - data/predictions/predictions_YYYY-MM-DD.json
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

try:
    import joblib as _joblib
    _JOBLIB_AVAILABLE = True
except ImportError:
    _JOBLIB_AVAILABLE = False

_MLB_BASE = "https://statsapi.mlb.com/api/v1"


# prop_key → (stat_type, stat_name, threshold)
_PROP_STAT_MAP: dict[str, tuple[str, str, int]] = {
    "hit_1plus":     ("batting",  "hits",        1),
    "hit_2plus":     ("batting",  "hits",        2),
    "hit_3plus":     ("batting",  "hits",        3),
    "singles_1plus": ("batting",  "singles",     1),
    "singles_2plus": ("batting",  "singles",     2),
    "doubles_1plus": ("batting",  "doubles",     1),
    "triples_1plus": ("batting",  "triples",     1),
    "tb_2plus":      ("batting",  "totalBases",  2),
    "tb_3plus":      ("batting",  "totalBases",  3),
    "tb_4plus":      ("batting",  "totalBases",  4),
    "hr_1plus":      ("batting",  "homeRuns",    1),
    "hr_2plus":      ("batting",  "homeRuns",    2),
    "bb_1plus":      ("batting",  "baseOnBalls", 1),
    "bb_2plus":      ("batting",  "baseOnBalls", 2),
    "k_1plus":       ("batting",  "strikeOuts",  1),
    "k_2plus":       ("batting",  "strikeOuts",  2),
    "sb_1plus":      ("batting",  "stolenBases", 1),
    "runs_1plus":    ("batting",  "runs",        1),
    "runs_2plus":    ("batting",  "runs",        2),
    "hrr_2plus":     ("batting",  "hrr",         2),
    "hrr_3plus":     ("batting",  "hrr",         3),
    "hrr_4plus":     ("batting",  "hrr",         4),
    "k_3plus":       ("pitching", "strikeOuts",  3),
    "k_4plus":       ("pitching", "strikeOuts",  4),
    "k_5plus":       ("pitching", "strikeOuts",  5),
    "k_6plus":       ("pitching", "strikeOuts",  6),
    "k_7plus":       ("pitching", "strikeOuts",  7),
    "outs_12plus":   ("pitching", "outs",        12),
    "outs_15plus":   ("pitching", "outs",        15),
    "outs_18plus":   ("pitching", "outs",        18),
    "outs_21plus":   ("pitching", "outs",        21),
}


def _fetch_game_statuses_and_stats(game_date: str) -> dict[int, dict]:
    """Return {game_id: {status, batting, pitching}} for all games on game_date.

    status: 'upcoming' | 'live' | 'final'
    batting:  {player_id: {hits, doubles, triples, homeRuns, singles, rbi, runs,
                           baseOnBalls, strikeOuts, stolenBases, totalBases}}
    pitching: {player_id: {strikeOuts, outs, hits, earnedRuns}}

    Falls back to empty dict on any error — caller treats missing as no status.
    """
    try:
        import requests as _req

        # 1. Fetch schedule to get game statuses and start times
        resp = _req.get(f"{_MLB_BASE}/schedule", params={
            "sportId": "1",
            "date": game_date,
            "fields": "dates,games,gamePk,gameDate,status,abstractGameState",
        }, timeout=8)
        data = resp.json()

        now_utc = datetime.now(timezone.utc)
        result: dict[int, dict] = {}
        final_ids: list[int] = []

        for date_block in data.get("dates", []):
            for g in date_block.get("games", []):
                gid = g.get("gamePk")
                if not gid:
                    continue
                gid = int(gid)
                abstract = (g.get("status") or {}).get("abstractGameState", "Preview")
                gdt = g.get("gameDate", "")
                try:
                    start_utc = datetime.fromisoformat(gdt.replace("Z", "+00:00"))
                except Exception:
                    start_utc = None

                if abstract == "Final":
                    status = "final"
                    final_ids.append(gid)
                elif abstract == "Live" or (start_utc and start_utc <= now_utc):
                    status = "live"
                else:
                    status = "upcoming"

                result[gid] = {"status": status, "batting": {}, "pitching": {}}

        # 2. Fetch box scores for finished AND live games
        # Live games need stats so we can mark over-threshold bets as WON early
        live_ids = [gid for gid, g in result.items() if g["status"] == "live"]
        for gid in final_ids + live_ids:
            try:
                bs = _req.get(f"{_MLB_BASE}/game/{gid}/boxscore", timeout=8).json()
                batting: dict[int, dict] = {}
                pitching: dict[int, dict] = {}
                for side in ("home", "away"):
                    players = (bs.get("teams", {}).get(side, {}).get("players", {}))
                    for _, pd in players.items():
                        pid = (pd.get("person") or {}).get("id")
                        if not pid:
                            continue
                        pid = int(pid)
                        b = (pd.get("stats") or {}).get("batting") or {}
                        p = (pd.get("stats") or {}).get("pitching") or {}
                        if b:
                            h  = int(b.get("hits",        0) or 0)
                            d  = int(b.get("doubles",     0) or 0)
                            t  = int(b.get("triples",     0) or 0)
                            hr = int(b.get("homeRuns",    0) or 0)
                            batting[pid] = {
                                "hits":        h,
                                "doubles":     d,
                                "triples":     t,
                                "homeRuns":    hr,
                                "singles":     max(0, h - d - t - hr),
                                "rbi":         int(b.get("rbi",          0) or 0),
                                "runs":        int(b.get("runs",         0) or 0),
                                "baseOnBalls": int(b.get("baseOnBalls",  0) or 0),
                                "strikeOuts":  int(b.get("strikeOuts",   0) or 0),
                                "stolenBases": int(b.get("stolenBases",  0) or 0),
                                "totalBases":  int(b.get("totalBases",   0) or 0),
                            }
                        if p:
                            pitching[pid] = {
                                "strikeOuts": int(p.get("strikeOuts",  0) or 0),
                                "outs":       int(p.get("outs",        0) or 0),
                                "hits":       int(p.get("hits",        0) or 0),
                                "earnedRuns": int(p.get("earnedRuns",  0) or 0),
                            }
                result[gid]["batting"]  = batting
                result[gid]["pitching"] = pitching
            except Exception:
                pass

        return result
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# ML model loader
# ---------------------------------------------------------------------------

def _load_ml_models(models_dir: Path) -> dict[str, Any]:
    """Load all trained prop models + any calibration layers from data/models/."""
    models: dict[str, Any] = {}
    cal_layers: dict[str, Any] = {}
    if not _JOBLIB_AVAILABLE or not models_dir.exists():
        return models
    for path in models_dir.glob("model_*.joblib"):
        prop_key = path.stem[len("model_"):]
        try:
            models[prop_key] = _joblib.load(str(path))
        except Exception:
            pass
    # Load outcome-based calibration layers if they exist
    for path in models_dir.glob("calibration_layer_*.joblib"):
        prop_key = path.stem[len("calibration_layer_"):]
        try:
            cal_layers[prop_key] = _joblib.load(str(path))
        except Exception:
            pass
    if models:
        n_cal = len(cal_layers)
        cal_note = f", {n_cal} with outcome calibration" if n_cal else ""
        print(f"[predict] loaded {len(models)} ML models{cal_note}: {sorted(models)}")
    # Attach calibration layers to the models dict under a special key
    models["_cal_layers"] = cal_layers
    return models


def _apply_calibration(raw_prob: float, prop_key: str, cal_layers: dict) -> float:
    """Apply outcome-based calibration layer if one exists for this prop."""
    layer_data = cal_layers.get(prop_key)
    if layer_data is None:
        return raw_prob
    cal_model = layer_data["model"]
    method    = layer_data.get("method", "isotonic")
    try:
        import numpy as np
        if method == "isotonic":
            return float(cal_model.predict([raw_prob])[0])
        else:  # platt
            return float(cal_model.predict_proba([[raw_prob]])[0, 1])
    except Exception:
        return raw_prob


def _ml_blend(
    rule_prob: float,
    prop_key: str,
    feature_vec: list[float | None],
    models: dict[str, Any],
    blend_weight: float = 0.40,
) -> float:
    """Blend rule-based probability with ML model prediction, then apply calibration.

    blend_weight: 0=rule-only, 1=ML-only.
    Default 0.40 = 40% ML, 60% rule-based — conservative until model is well-calibrated.
    Once calibration layers accumulate from outcome data, probabilities self-correct.
    """
    model      = models.get(prop_key)
    cal_layers = models.get("_cal_layers") or {}

    if model is None:
        # No ML model — still try calibration on rule prob
        return _apply_calibration(rule_prob, prop_key, cal_layers)
    try:
        import numpy as np
        X = np.array(feature_vec, dtype=float).reshape(1, -1)
        ml_prob = float(model.predict_proba(X)[0, 1])
        blended = (1 - blend_weight) * rule_prob + blend_weight * ml_prob
        # Apply outcome-based calibration on top of the blended probability
        calibrated = _apply_calibration(_clamp(blended), prop_key, cal_layers)
        return _clamp(calibrated)
    except Exception:
        return rule_prob


# ---------------------------------------------------------------------------
# Score bound helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float = 0.01, hi: float = 0.99) -> float:
    return max(lo, min(hi, value))


def _logit(p: float) -> float:
    p = _clamp(p)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _adjusted_prob(base_prob: float, log_odds_adjustments: list[float]) -> float:
    """Apply a list of log-odds deltas to a base probability."""
    lo = _logit(base_prob)
    for adj in log_odds_adjustments:
        lo += adj
    return _sigmoid(lo)


# ---------------------------------------------------------------------------
# Factor calculators (all return a log-odds delta)
# ---------------------------------------------------------------------------

def _form_factor(roll_rate: float | None, career_rate: float | None) -> float:
    """Recent form vs career.  Positive ⟹ performing above career rate."""
    if roll_rate is None or career_rate is None or career_rate <= 0:
        return 0.0
    ratio = roll_rate / career_rate
    # Cap at ±0.6 log-odds so outliers don't dominate
    return max(-0.6, min(0.6, math.log(max(ratio, 0.01))))


def _matchup_factor(matchup_rate: float | None, career_rate: float | None) -> float:
    """Career performance vs today's opponent, relative to overall career rate."""
    if matchup_rate is None or career_rate is None or career_rate <= 0:
        return 0.0
    ratio = matchup_rate / career_rate
    return max(-0.5, min(0.5, math.log(max(ratio, 0.01))))


def _platoon_factor(has_platoon_adv: int | None) -> float:
    """Platoon advantage: batter opposite-hand vs pitcher."""
    if has_platoon_adv == 1:
        return 0.12   # ~3% lift at 50% base
    if has_platoon_adv == 0:
        return -0.08  # same-hand less favorable
    return 0.0


def _park_hr_factor(hr_factor: int | None) -> float:
    """Park HR factor: 100 = league average, >100 = hitter friendly."""
    if hr_factor is None:
        return 0.0
    normalized = (hr_factor - 100) / 100.0  # e.g. 110 → +0.10
    return max(-0.3, min(0.3, normalized * 1.5))


def _park_run_factor(run_factor: int | None) -> float:
    """Park run factor: affects hit/RBI props."""
    if run_factor is None:
        return 0.0
    normalized = (run_factor - 100) / 100.0
    return max(-0.2, min(0.2, normalized))


def _altitude_factor(altitude_carry: float | None) -> float:
    """Ball carries further at altitude (Coors Field effect)."""
    if altitude_carry is None:
        return 0.0
    return max(-0.1, min(0.3, (altitude_carry - 1.0) * 2.0))


def _weather_factor(temp_f: float | None, wind_speed_mph: float | None, is_indoor: int | None) -> float:
    """Cold weather suppresses offense; strong wind can help or hurt."""
    if is_indoor == 1 or (temp_f is None and wind_speed_mph is None):
        return 0.0
    adj = 0.0
    if temp_f is not None:
        # Below 65°F starts hurting offense slightly; very cold (<45°F) is penalized more
        if temp_f < 45:
            adj -= 0.18
        elif temp_f < 55:
            adj -= 0.08
        elif temp_f < 65:
            adj -= 0.03
        elif temp_f > 85:
            adj -= 0.02  # very hot can slightly reduce HR carry in humid air
    if wind_speed_mph is not None:
        # High wind (>15 mph) adds variance but suppresses average offense
        if wind_speed_mph > 20:
            adj -= 0.10
        elif wind_speed_mph > 15:
            adj -= 0.05
        elif wind_speed_mph > 10:
            adj -= 0.02
    return adj


def _solar_batter_factor(
    glare_now: float | None,
    glare_delta_hit: float | None,
    glare_delta_k: float | None,
    prop_key: str,
) -> float:
    """Handedness-aware sun glare adjustment for batter props.

    glare_now: current game glare index (0-1) for this batter side.
    glare_delta_hit/k: player's historical delta under high glare vs low glare.
    """
    if glare_now is None:
        return 0.0
    if glare_now < 0.35:
        return 0.0

    # Convert current glare to intensity above threshold [0, 1].
    intensity = min(1.0, max(0.0, (glare_now - 0.35) / 0.65))

    if prop_key in ("hit_1plus", "hit_2plus", "hit_3plus", "tb_2plus", "tb_3plus", "tb_4plus", "hr_1plus"):
        # Negative hit delta in glare should reduce hit/power props; positive should boost.
        hist = 0.0 if glare_delta_hit is None else glare_delta_hit
        return max(-0.12, min(0.10, hist * intensity * 0.9))

    if prop_key == "k_1plus":
        # Positive K delta in glare increases batter K prop probability.
        hist = 0.0 if glare_delta_k is None else glare_delta_k
        return max(-0.10, min(0.12, hist * intensity * 0.9))

    return 0.0


def _solar_pitcher_factor(
    pitcher_glare_peak: float | None,
    delta_k_high_vs_low_glare: float | None,
    prop_key: str,
) -> float:
    """Sun glare adjustment for pitcher K/outs props using historical split deltas."""
    if pitcher_glare_peak is None or pitcher_glare_peak < 0.35:
        return 0.0

    intensity = min(1.0, max(0.0, (pitcher_glare_peak - 0.35) / 0.65))
    hist = 0.0 if delta_k_high_vs_low_glare is None else delta_k_high_vs_low_glare

    # If pitcher historically loses K performance in glare (negative delta), reduce K props.
    if prop_key.startswith("k_"):
        return max(-0.12, min(0.10, hist * intensity * 0.9))

    # Outs props are weakly impacted by glare via command/efficiency.
    if prop_key.startswith("outs_"):
        return max(-0.07, min(0.06, hist * intensity * 0.5))

    return 0.0


def _home_away_factor(career_rate: float | None, split_rate: float | None) -> float:
    """Home vs away split factor."""
    if career_rate is None or split_rate is None or career_rate <= 0:
        return 0.0
    ratio = split_rate / career_rate
    return max(-0.25, min(0.25, math.log(max(ratio, 0.01))))


def _batting_order_factor(batting_order: int | None, prop_type: str) -> float:
    """Batting order position affects RBI opportunity more than hits."""
    if batting_order is None:
        return 0.0
    if prop_type in ("rbi_1plus", "rbi_2plus"):
        # Cleanup spots (3-5) have most RBI opportunities
        if batting_order in (3, 4, 5):
            return 0.15
        if batting_order in (1, 2):
            return -0.10  # leadoff has fewer runners on
        if batting_order >= 7:
            return -0.15
    if prop_type in ("hit_1plus", "hit_2plus", "tb_2plus", "tb_3plus"):
        # Leadoff hitters get slightly more PA
        if batting_order == 1:
            return 0.05
    return 0.0


def _age_curve_factor(age: float | None, had_major_injury_last_season: int | None) -> float:
    """Log-odds adjustment for player age trajectory and injury-return uncertainty.

    Algorithm:
      - Under 24: player is likely still improving → small positive boost
      - 24-28: peak age window, no adjustment
      - 29-33: mild decline phase (arm/bat speed erosion)
      - 34+: steeper decline
      - had_major_injury_last_season=1: additional penalty applied on top — we have
        less confidence in any projection for a player coming back from a season-ending
        injury (their sabermetric numbers are stale and recovery is uncertain).

    The factor is intentionally modest (capped at ±0.10) so it nudges rather than
    dominates. It acts on top of the rolling-form and injury-recency signals.
    """
    if age is None or (hasattr(age, '__class__') and type(age).__name__ == 'NAType'):
        return 0.0
    age = float(age)

    if age <= 23:
        base = (24.0 - age) * 0.015    # young/improving: up to +0.045 for a 21yo
    elif age <= 28:
        base = 0.0                      # peak age, no adjustment
    elif age <= 33:
        base = (age - 28.0) * (-0.012) # mild decline: -0.06 max at 33
    else:
        base = -0.060 + (age - 33.0) * (-0.018)  # steeper: -0.078 at 34, -0.096 at 35+

    # Season-ending injury return: shrink the estimate toward the prior.
    # We know less about how the player will perform, so reduce both upside and downside.
    if had_major_injury_last_season == 1:
        base -= 0.07  # pull base probability toward 50% (reduce confidence)

    return round(max(-0.18, min(0.08, base)), 4)


def _confidence_label(prob: float) -> str:
    if prob >= 0.80:
        return "STRONG"
    if prob >= 0.70:
        return "GOOD"
    if prob >= 0.60:
        return "LEAN"
    return "SKIP"


def _injury_recency_factor(
    days_since_activation: int | None,
    role: str,
    as_opponent: bool = False,
    multiplier: float = 1.0,
) -> float:
    """Return log-odds adjustment for players coming off injury.

    Interpretation:
      - role='pitcher' and as_opponent=False : pitcher prop penalty after return
      - role='pitcher' and as_opponent=True  : batter boost vs recently-returned SP
      - role='batter' and as_opponent=False  : batter rust penalty right after return

    multiplier scales the base delta for prop-type sensitivity
    (e.g. HR props get a larger batter rust penalty than walk props).
    """
    try:
        import pandas as _pd
        if days_since_activation is None or _pd.isna(days_since_activation):
            return 0.0
    except (TypeError, ValueError):
        if days_since_activation is None:
            return 0.0

    # Fresh off IL return: biggest uncertainty/rust window.
    if days_since_activation <= 3:
        if role == "pitcher":
            base = 0.22 if as_opponent else -0.28
        else:
            base = -0.20
    elif days_since_activation <= 7:
        if role == "pitcher":
            base = 0.15 if as_opponent else -0.18
        else:
            base = -0.12
    elif days_since_activation <= 14:
        if role == "pitcher":
            base = 0.08 if as_opponent else -0.10
        else:
            base = -0.06
    elif days_since_activation <= 30:
        if role == "pitcher":
            base = 0.03 if as_opponent else -0.04
        else:
            base = -0.03
    else:
        return 0.0

    return base * multiplier


# ---------------------------------------------------------------------------
# Sabermetric scoring factors
# ---------------------------------------------------------------------------
# Each function returns a log-odds delta to add to the adjustments list.
# All return 0.0 when the required stat is unavailable (None).

def _wrc_plus_factor(wrc_plus: float | None) -> float:
    """Log-odds adjustment based on career wRC+ vs league average (100).

    Scales at ±1% per 5 points of wRC+ deviation from 100.
    Range: roughly ±0.08 for top/bottom-quartile hitters.
    Applied to all batting props as a quality modifier.
    """
    if wrc_plus is None:
        return 0.0
    return (wrc_plus - 100.0) / 500.0


def _xwoba_factor(xwoba: float | None, woba: float | None = None) -> float:
    """Log-odds delta from xwOBA vs league average (~0.315).

    xwOBA uses Statcast physics to remove luck from contact outcomes,
    making it more predictive than wOBA in small samples.
    Regression signal: batter performing above xwOBA → slight downward
    pressure; below xwOBA → slight upward pressure.
    """
    if xwoba is None:
        return 0.0
    league_xwoba = 0.315
    base_delta = (xwoba - league_xwoba) * 0.8
    # If wOBA is also available, the gap (wOBA - xwOBA) > 0 means current
    # performance is luck-inflated → dampen slightly.
    if woba is not None:
        luck_gap = woba - xwoba
        base_delta -= luck_gap * 0.3
    return round(base_delta, 4)


def _barrel_rate_factor(barrel_pct: float | None) -> float:
    """Log-odds boost for HR/TB props based on career barrel rate.

    League average barrel rate is ~7.5%; elite hitters are 12%+.
    Each percent above/below average adds roughly ±0.03 log-odds.
    """
    if barrel_pct is None:
        return 0.0
    league_avg = 0.075
    return (barrel_pct - league_avg) * 2.5


def _batter_swstr_factor(swstr_pct: float | None, contact_pct: float | None) -> float:
    """Log-odds signal for batter strikeout props from SwStr% and Contact%.

    High SwStr% → batter whiffs a lot → K props go up.
    High Contact% → batter puts more balls in play → K props go down.
    League SwStr% average ~11.5%, Contact% ~77%.
    """
    if swstr_pct is None and contact_pct is None:
        return 0.0
    delta = 0.0
    if swstr_pct is not None:
        delta += (swstr_pct - 0.115) * 1.5    # +swing miss → more K
    if contact_pct is not None:
        delta -= (contact_pct - 0.770) * 1.0  # +contact → fewer K
    return round(delta, 4)


def _fip_era_factor(fip: float | None, era: float | None) -> float:
    """Log-odds adjustment from FIP vs ERA divergence for pitcher props.

    ERA > FIP → pitcher is pitching better than results; ERA < FIP →
    pitcher's results are better than true talent.
    The gap scales expected regression of future results.
    """
    if fip is None or era is None:
        return 0.0
    gap = era - fip  # positive = pitching better than ERA suggests
    return round(gap * (-0.04), 4)


def _pitcher_k_pct_factor(k_pct: float | None) -> float:
    """Log-odds boost for pitcher K props from career K%.

    K% is more sample-stable than K/9 (independent of opposing lineup K rate).
    League average K% is ~22.5%; elite is 28%+.
    """
    if k_pct is None:
        return 0.0
    league_avg = 0.225
    return round((k_pct - league_avg) * 1.2, 4)


def _pitcher_swstr_factor(swstr_pct: float | None) -> float:
    """Strongest single predictor of pitcher K rate — swing-and-miss rate.

    SwStr% above ~11.5% MLB average meaningfully predicts K prop outcomes.
    Elite pitchers (DeGrom, Scherzer era) ran 14%+.
    """
    if swstr_pct is None:
        return 0.0
    league_avg = 0.115
    return round((swstr_pct - league_avg) * 2.0, 4)


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def _load_todays_lineups(conn: duckdb.DuckDBPyConnection, game_date: str) -> pd.DataFrame:
    try:
        return conn.execute(
            f"""
            select dl.game_id, dl.game_date, dl.team_id, dl.team_name,
                   dl.player_id, dl.player_name, dl.batting_order,
                   dl.position, dl.is_starting_pitcher, dl.lineup_confirmed,
                   dl.side,
                   coalesce(ps.status, 'Unknown') as player_status,
                   tg.opponent_team_id,
                   tg.opponent_team_name,
                   tg.is_home
            from fact_daily_lineup dl
            left join (
                select player_id, season, status,
                       row_number() over (partition by player_id, season order by updated_date desc) as rn
                from dim_player_status
            ) ps
                on ps.player_id = dl.player_id
                and ps.season = cast(substr(dl.game_date, 1, 4) as integer)
                and ps.rn = 1
            left join fact_team_game tg
                on tg.game_id = dl.game_id and tg.team_id = dl.team_id
            where dl.game_date = '{game_date}'
            """
        ).fetchdf()
    except Exception as e:
        print(f"  [predict] lineup query failed: {e}")
        return pd.DataFrame()


def _load_feature_tables(conn: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for tbl in [
        "feat_career_batter_prop_rates",
        "feat_player_rolling_averages",
        "feat_home_away_splits",
        "feat_batter_vs_team",
        "feat_batter_platoon_splits",
        "feat_batter_solar_splits",
        "feat_career_pitcher_prop_rates",
        "feat_pitcher_rolling_averages",
        "feat_pitcher_vs_team",
        "feat_pitcher_platoon_splits",
        "feat_pitcher_solar_splits",
        "dim_park_factors",
        "dim_park_dimensions",
        "fact_game_weather",
        "fact_game_metadata",
        "dim_handedness",
        "dim_player_injury_snapshot",
        # Phase 2-4 advanced feature tables
        "feat_predicted_pa",
        "feat_batter_vs_pitcher",
        "feat_pitcher_workload",
        "feat_opp_lineup_k_rate",
        # New: bullpen profile + conditional probabilities
        "feat_bullpen_profile",
        "cond_prob_common",
    ]:
        try:
            tables[tbl] = conn.execute(f"select * from {tbl}").fetchdf()
        except Exception:
            tables[tbl] = pd.DataFrame()
    return tables


def _get_latest(df: pd.DataFrame, player_id: int, sort_col: str = "game_date") -> pd.Series | None:
    """Return the most-recent row for a player from a feature table."""
    if df.empty or "player_id" not in df.columns:
        return None
    rows = df[df["player_id"] == player_id]
    if rows.empty:
        return None
    if sort_col in rows.columns:
        rows = rows.sort_values(sort_col, ascending=False)
    return rows.iloc[0]


def _val(row: pd.Series | None, col: str, default: Any = None) -> Any:
    if row is None:
        return default
    v = row.get(col, default)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return default
    return v


# ---------------------------------------------------------------------------
# Batter prop scorer
# ---------------------------------------------------------------------------

BATTER_PROPS = [
    # (prop_key, career_rate_col, display_label, line_description)
    ("hit_1plus",    "pct_hit_1plus",    "Hits O0.5",    "Hit in game"),
    ("hit_2plus",    "pct_hit_2plus",    "Hits O1.5",    "2+ Hits"),
    ("hit_3plus",    "pct_hit_3plus",    "Hits O2.5",    "3+ Hits"),
    ("singles_1plus","pct_singles_1plus","Singles O0.5", "Single in game"),
    ("singles_2plus","pct_singles_2plus","Singles O1.5", "2+ Singles"),
    ("doubles_1plus","pct_doubles_1plus","Doubles O0.5", "Double in game"),
    ("triples_1plus","pct_triples_1plus","Triples O0.5", "Triple in game"),
    ("tb_2plus",     "pct_tb_2plus",     "TB O1.5",      "2+ Total Bases"),
    ("tb_3plus",     "pct_tb_3plus",     "TB O2.5",      "3+ Total Bases"),
    ("tb_4plus",     "pct_tb_4plus",     "TB O3.5",      "4+ Total Bases"),
    ("hr_1plus",     "pct_hr_1plus",     "HR O0.5",      "Home Run"),
    ("hr_2plus",     "pct_hr_2plus",     "HR O1.5",      "2+ Home Runs"),
    ("rbi_1plus",    "pct_rbi_1plus",    "RBI O0.5",     "1+ RBI"),
    ("rbi_2plus",    "pct_rbi_2plus",    "RBI O1.5",     "2+ RBI"),
    ("runs_1plus",   "pct_runs_1plus",   "Runs O0.5",    "Run scored"),
    ("runs_2plus",   "pct_runs_2plus",   "Runs O1.5",    "2+ Runs scored"),
    ("hrr_2plus",    "pct_hrr_2plus",    "H+R+RBI O1.5", "2+ Hits+Runs+RBI"),
    ("hrr_3plus",    "pct_hrr_3plus",    "H+R+RBI O2.5", "3+ Hits+Runs+RBI"),
    ("hrr_4plus",    "pct_hrr_4plus",    "H+R+RBI O3.5", "4+ Hits+Runs+RBI"),
    ("bb_1plus",     "pct_bb_1plus",     "BB O0.5",      "Walk"),
    ("bb_2plus",     "pct_bb_2plus",     "BB O1.5",      "2+ Walks"),
    ("k_1plus",      "pct_k_1plus",      "K O0.5",       "Strikeout (batter)"),
    ("k_2plus",      "pct_k_2plus",      "K O1.5",       "2+ Strikeouts (batter)"),
    ("sb_1plus",     "pct_sb_1plus",     "SB O0.5",      "Stolen Base"),
]

# Rolling-window rate columns for each prop (7-game, 15-game, 30-game)
_BATTER_ROLL_COLS: dict[str, tuple[str | None, str | None, str | None]] = {
    "hit_1plus":    ("hits_pg_7",  "hits_pg_15",  "hits_pg_30"),
    "hit_2plus":    ("hits_pg_7",  "hits_pg_15",  "hits_pg_30"),
    "hit_3plus":    ("hits_pg_7",  "hits_pg_15",  "hits_pg_30"),
    "singles_1plus":("hits_pg_7",  "hits_pg_15",  "hits_pg_30"),  # hits as proxy
    "singles_2plus":("hits_pg_7",  "hits_pg_15",  "hits_pg_30"),
    "doubles_1plus":(None,         None,          None),          # no dedicated rolling col
    "triples_1plus":(None,         None,          None),
    "tb_2plus":     ("tb_pg_7",    "tb_pg_15",    "tb_pg_30"),
    "tb_3plus":     ("tb_pg_7",    "tb_pg_15",    "tb_pg_30"),
    "tb_4plus":     ("tb_pg_7",    "tb_pg_15",    "tb_pg_30"),
    "hr_1plus":     ("hr_pg_7",    "hr_pg_15",    "hr_pg_30"),
    "hr_2plus":     ("hr_pg_7",    "hr_pg_15",    "hr_pg_30"),
    "rbi_1plus":    ("rbi_pg_7",   "rbi_pg_15",   "rbi_pg_30"),
    "rbi_2plus":    ("rbi_pg_7",   "rbi_pg_15",   "rbi_pg_30"),
    "runs_1plus":   ("rbi_pg_7",   "rbi_pg_15",   "rbi_pg_30"),   # rbi as proxy
    "runs_2plus":   ("rbi_pg_7",   "rbi_pg_15",   "rbi_pg_30"),
    "hrr_2plus":    ("hits_pg_7",  "hits_pg_15",  "hits_pg_30"),   # hits as proxy
    "hrr_3plus":    ("hits_pg_7",  "hits_pg_15",  "hits_pg_30"),
    "hrr_4plus":    ("hits_pg_7",  "hits_pg_15",  "hits_pg_30"),
    "bb_1plus":     ("bb_pg_7",    "bb_pg_15",    "bb_pg_30"),
    "bb_2plus":     ("bb_pg_7",    "bb_pg_15",    "bb_pg_30"),
    "k_1plus":      ("k_pg_7",     "k_pg_15",     "k_pg_30"),
    "k_2plus":      ("k_pg_7",     "k_pg_15",     "k_pg_30"),
    "sb_1plus":     (None,         None,           None),          # no rolling col
}

# Career average rate columns used for rolling comparison
_BATTER_CAREER_AVG_COLS: dict[str, str] = {
    "hit_1plus":    "avg_hits_pg",
    "hit_2plus":    "avg_hits_pg",
    "hit_3plus":    "avg_hits_pg",
    "singles_1plus":"avg_singles_pg",
    "singles_2plus":"avg_singles_pg",
    "doubles_1plus":"avg_hits_pg",   # hits as proxy (no dedicated doubles_pg col)
    "triples_1plus":"avg_hits_pg",
    "tb_2plus":     "avg_tb_pg",
    "tb_3plus":     "avg_tb_pg",
    "tb_4plus":     "avg_tb_pg",
    "hr_1plus":     "avg_hr_pg",
    "hr_2plus":     "avg_hr_pg",
    "rbi_1plus":    "avg_rbi_pg",
    "rbi_2plus":    "avg_rbi_pg",
    "runs_1plus":   "avg_runs_pg",
    "runs_2plus":   "avg_runs_pg",
    "hrr_2plus":    "avg_hits_pg",
    "hrr_3plus":    "avg_hits_pg",
    "hrr_4plus":    "avg_hits_pg",
    "bb_1plus":     "avg_bb_pg",
    "bb_2plus":     "avg_bb_pg",
    "k_1plus":      "avg_k_pg",
    "k_2plus":      "avg_k_pg",
    "sb_1plus":     "avg_sb_pg",
}

# Matchup rate columns in feat_batter_vs_team (lifetime vs opponent)
_BATTER_MATCHUP_COLS: dict[str, str] = {
    "hit_1plus":    "avg",
    "hit_2plus":    "avg",
    "hit_3plus":    "avg",
    "singles_1plus":"avg",
    "singles_2plus":"avg",
    "doubles_1plus":"avg",
    "triples_1plus":"avg",
    "tb_2plus":     "slg",
    "tb_3plus":     "slg",
    "tb_4plus":     "slg",
    "hr_1plus":     "hr_rate",
    "hr_2plus":     "hr_rate",
    "rbi_1plus":    "avg",
    "rbi_2plus":    "avg",
    "runs_1plus":   "avg",
    "runs_2plus":   "avg",
    "hrr_2plus":    "avg",
    "hrr_3plus":    "avg",
    "hrr_4plus":    "avg",
    "bb_1plus":     "avg",
    "bb_2plus":     "avg",
    "k_1plus":      "k_rate",
    "k_2plus":      "k_rate",
    "sb_1plus":     "avg",
}


def score_batter_props(
    player_row: pd.Series,
    feat: dict[str, pd.DataFrame],
    game_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    player_id  = int(player_row["player_id"])
    opp_tid    = player_row.get("opponent_team_id")
    is_home    = player_row.get("is_home", 1)
    bat_order  = player_row.get("batting_order")

    career_row  = _get_latest(feat["feat_career_batter_prop_rates"], player_id)
    rolling_row = _get_latest(feat["feat_player_rolling_averages"], player_id, "game_date")
    solar_row   = _get_latest(feat.get("feat_batter_solar_splits", pd.DataFrame()), player_id)
    batter_hand = game_meta.get("batter_hand")

    # Home/away split
    has_df = feat["feat_home_away_splits"]
    has_row: pd.Series | None = None
    if not has_df.empty and "player_id" in has_df.columns:
        sub = has_df[(has_df["player_id"] == player_id) & (has_df["is_home"] == is_home)]
        if not sub.empty:
            has_row = sub.iloc[0]

    # Lifetime vs opponent
    vs_team_row: pd.Series | None = None
    if opp_tid is not None:
        vt_df = feat["feat_batter_vs_team"]
        if not vt_df.empty and "player_id" in vt_df.columns:
            sub = vt_df[(vt_df["player_id"] == player_id) & (vt_df["opponent_team_id"] == opp_tid)]
            if not sub.empty:
                vs_team_row = sub.iloc[0]

    # Platoon advantage
    platoon_row: pd.Series | None = None
    opp_start_hand = game_meta.get("opp_starter_hand")
    if opp_start_hand is not None:
        pl_df = feat["feat_batter_platoon_splits"]
        if not pl_df.empty and "player_id" in pl_df.columns:
            sub = pl_df[(pl_df["player_id"] == player_id) & (pl_df["vs_pitcher_hand"] == opp_start_hand)]
            if not sub.empty:
                platoon_row = sub.iloc[0]

    # Injury context: batter + opposing starting pitcher injury recency
    injury_df = feat.get("dim_player_injury_snapshot", pd.DataFrame())
    batter_injury_row = _get_latest(injury_df, player_id, "last_il_activated_date")
    opp_starter_id = game_meta.get("opp_starter_player_id")
    opp_pitcher_injury_row = None
    if opp_starter_id is not None:
        try:
            opp_pitcher_injury_row = _get_latest(injury_df, int(opp_starter_id), "last_il_activated_date")
        except Exception:
            opp_pitcher_injury_row = None

    # Park and weather
    home_tid     = game_meta.get("home_team_id")
    park_row     = _lookup_team(feat["dim_park_factors"], home_tid, "team_id")
    parkdim_row  = _lookup_team(feat["dim_park_dimensions"], home_tid, "team_id")
    weather_row  = game_meta.get("weather_row")

    results: list[dict[str, Any]] = []
    for prop_key, career_col, label, desc in BATTER_PROPS:
        base_prob = _val(career_row, career_col)
        if base_prob is None or base_prob <= 0:
            continue

        roll_c7, roll_c15, roll_c30 = _BATTER_ROLL_COLS[prop_key]
        career_avg_col = _BATTER_CAREER_AVG_COLS[prop_key]
        career_avg     = _val(career_row, career_avg_col)

        # Rolling form: blend 7 > 15 > 30 (shorter window = higher recency weight)
        r7  = _val(rolling_row, roll_c7)
        r15 = _val(rolling_row, roll_c15)
        r30 = _val(rolling_row, roll_c30)

        # Weighted blend of rolling windows (prefer most recent with enough games)
        g7  = _val(rolling_row, "g7",  0)
        g15 = _val(rolling_row, "g15", 0)

        if g7 and g7 >= 5 and r7 is not None:
            roll_rate = r7
        elif g15 and g15 >= 10 and r15 is not None:
            roll_rate = r15
        else:
            roll_rate = r30

        batter_days_since_return = _val(batter_injury_row, "days_since_last_activation")
        opp_pitcher_days_since_return = _val(opp_pitcher_injury_row, "days_since_last_activation")

        # Sabermetric signals from career_row (FanGraphs recency-weighted season data)
        career_wrc_plus  = _val(career_row, "career_wrc_plus")
        career_xwoba     = _val(career_row, "career_xwoba")
        career_woba      = _val(career_row, "career_woba")
        career_barrel    = _val(career_row, "career_barrel_pct")
        career_swstr     = _val(career_row, "career_swstr_pct")
        career_contact   = _val(career_row, "career_contact_pct")
        # Age curve and injury-return context
        batter_age                   = _val(career_row, "latest_age")
        had_major_injury_last_season = _val(career_row, "had_major_injury_last_season", 0)

        # Current-game solar glare (handedness-aware) from fact_game_weather row.
        weather_row = game_meta.get("weather_row")
        glare_now = None
        if weather_row is not None:
            bh = str(batter_hand or "").upper()
            if bh == "L":
                glare_now = _val(weather_row, "sun_glare_lhb_peak")
            elif bh == "R":
                glare_now = _val(weather_row, "sun_glare_rhb_peak")
            else:
                glare_now = max(
                    _val(weather_row, "sun_glare_lhb_peak", 0.0) or 0.0,
                    _val(weather_row, "sun_glare_rhb_peak", 0.0) or 0.0,
                )

        solar_hit_delta = _val(solar_row, "delta_hit_high_vs_low_glare")
        solar_k_delta = _val(solar_row, "delta_k_high_vs_low_glare")

        adjustments = [
            _form_factor(roll_rate, career_avg) * 0.8,  # recent form
            _matchup_factor(
                _val(vs_team_row, _BATTER_MATCHUP_COLS[prop_key]),
                career_avg,
            ) * 0.5,
            _platoon_factor(_val(platoon_row, "has_platoon_adv")),
            _batting_order_factor(bat_order, prop_key),
            _home_away_factor(career_avg, _val(has_row, _HA_COL.get(prop_key, "avg"))),
            # Batter's own return-from-IL rust penalty (heavier for power props).
            _injury_recency_factor(
                batter_days_since_return, role="batter", as_opponent=False,
                multiplier=_BATTER_INJURY_MULT_OWN.get(prop_key, 1.0),
            ),
            # Facing pitcher recently back from IL can increase batter outcomes.
            # HR/TB props get the biggest lift; batter-K prop get the smallest.
            _injury_recency_factor(
                opp_pitcher_days_since_return, role="pitcher", as_opponent=True,
                multiplier=_BATTER_INJURY_MULT_OPP.get(prop_key, 1.0),
            ),
            # wRC+ quality modifier — applied to all props
            _wrc_plus_factor(career_wrc_plus),
            # Solar glare / sun-angle impact (player historical response + current glare).
            _solar_batter_factor(glare_now, solar_hit_delta, solar_k_delta, prop_key),
            # Age trajectory + injury-return uncertainty.
            # Young players may be improving; older players declining; returning-from-injury
            # players carry extra uncertainty regardless of sabermetric career numbers.
            _age_curve_factor(batter_age, had_major_injury_last_season),
        ]

        # Prop-type-specific sabermetric signals
        if prop_key in ("hit_1plus", "hit_2plus", "hit_3plus",
                         "singles_1plus", "singles_2plus",
                         "tb_2plus", "tb_3plus", "tb_4plus",
                         "rbi_1plus", "rbi_2plus", "runs_1plus", "runs_2plus",
                         "hrr_2plus", "hrr_3plus", "hrr_4plus"):
            # xwOBA is the best quality predictor for contact/on-base outcomes.
            adjustments.append(_xwoba_factor(career_xwoba, career_woba))

        if prop_key in ("hr_1plus", "hr_2plus"):
            # Barrel rate is the strongest HR predictor.
            adjustments.append(_barrel_rate_factor(career_barrel))
            adjustments.append(_xwoba_factor(career_xwoba, career_woba) * 0.5)

        if prop_key in ("tb_3plus", "tb_4plus"):
            # Extra-base-heavy TB thresholds also benefit from barrel rate.
            adjustments.append(_barrel_rate_factor(career_barrel) * 0.6)

        if prop_key in ("k_1plus", "k_2plus"):
            # SwStr% and Contact% are the strongest batter K predictors.
            adjustments.append(_batter_swstr_factor(career_swstr, career_contact))

        # Park factor adjustments (HR-specific props vs hit/TB props)
        if prop_key in ("hr_1plus", "hr_2plus"):
            adjustments.append(_park_hr_factor(_val(park_row, "hr_factor")))
            adjustments.append(_altitude_factor(_val(parkdim_row, "altitude_carry_factor")))
        else:
            adjustments.append(_park_run_factor(_val(park_row, "run_factor")))

        # Weather
        is_indoor = _val(park_row, "is_indoor", 0)
        temp_f    = _val(weather_row, "temp_f") if weather_row is not None else None
        wind      = _val(weather_row, "wind_speed_mph") if weather_row is not None else None
        adjustments.append(_weather_factor(temp_f, wind, is_indoor))

        final_prob = _adjusted_prob(base_prob, adjustments)

        results.append({
            "player_id":    player_id,
            "player_name":  player_row["player_name"],
            "team_name":    player_row.get("team_name", ""),
            "opp_name":     player_row.get("opponent_team_name", ""),
            "side":         player_row.get("side", ""),
            "batting_order": bat_order,
            "prop_type":    "batter",
            "prop_key":     prop_key,
            "prop_label":   label,
            "description":  desc,
            "base_prob":    round(base_prob, 4),
            "final_prob":   round(final_prob, 4),
            "confidence":   _confidence_label(final_prob),
            "career_games": _val(rolling_row, "career_games", 0),
            "recent_form":  round(roll_rate, 4) if roll_rate is not None else None,
            "days_since_player_il_activation": batter_days_since_return,
            "days_since_opp_starter_il_activation": opp_pitcher_days_since_return,
            "lineup_confirmed": int(player_row.get("lineup_confirmed") or 0),
            # Context fields needed by ML blend lookups
            "opponent_team_id":      player_row.get("opponent_team_id"),
            "is_home":               int(0 if pd.isna(player_row.get("is_home", 0)) else player_row.get("is_home", 0)),
            "opp_starter_hand":      game_meta.get("opp_starter_hand"),
            "opp_starter_player_id": game_meta.get("opp_starter_player_id"),
            "batter_hand":           game_meta.get("batter_hand"),
        })

    return results


# Mapping prop_key → feat_home_away_splits column
_HA_COL: dict[str, str] = {
    "hit_1plus":    "avg",
    "hit_2plus":    "avg",
    "hit_3plus":    "avg",
    "singles_1plus":"avg",
    "singles_2plus":"avg",
    "doubles_1plus":"avg",
    "triples_1plus":"avg",
    "tb_2plus":     "slg",
    "tb_3plus":     "slg",
    "tb_4plus":     "slg",
    "hr_1plus":     "avg",
    "hr_2plus":     "avg",
    "rbi_1plus":    "avg",
    "rbi_2plus":    "avg",
    "runs_1plus":   "avg",
    "runs_2plus":   "avg",
    "hrr_2plus":    "avg",
    "hrr_3plus":    "avg",
    "hrr_4plus":    "avg",
    "bb_1plus":     "avg",
    "bb_2plus":     "avg",
    "k_1plus":      "avg",
    "k_2plus":      "avg",
    "sb_1plus":     "avg",
}


# ---------------------------------------------------------------------------
# Pitcher prop scorer
# ---------------------------------------------------------------------------

PITCHER_PROPS = [
    ("k_3plus",    "pct_k_3plus",   "K O2.5",   "3+ Strikeouts"),
    ("k_4plus",    "pct_k_4plus",   "K O3.5",   "4+ Strikeouts"),
    ("k_5plus",    "pct_k_5plus",   "K O4.5",   "5+ Strikeouts"),
    ("k_6plus",    "pct_k_6plus",   "K O5.5",   "6+ Strikeouts"),
    ("k_7plus",    "pct_k_7plus",   "K O6.5",   "7+ Strikeouts"),
    ("k_8plus",    "pct_k_8plus",   "K O7.5",   "8+ Strikeouts"),
    ("k_9plus",    "pct_k_9plus",   "K O8.5",   "9+ Strikeouts"),
    ("outs_12plus","pct_outs_12plus","Outs O11.5","12+ Outs Recorded"),
    ("outs_15plus","pct_outs_15plus","Outs O14.5","15+ Outs Recorded"),
    ("outs_18plus","pct_outs_18plus","Outs O17.5","18+ Outs Recorded"),
    ("outs_21plus","pct_outs_21plus","Outs O20.5","21+ Outs Recorded"),
]

# ---------------------------------------------------------------------------
# Per-prop injury multipliers
# ---------------------------------------------------------------------------
# Scale the base _injury_recency_factor delta up/down per prop type.
# Values > 1.0 mean the prop is MORE sensitive to injury rust;
# values < 1.0 mean it's LESS sensitive.

# Batter returning from OWN IL activation (rust penalty, negative direction).
# Power props (HR, TB) take longest to return; contact/walks recover faster.
_BATTER_INJURY_MULT_OWN: dict[str, float] = {
    "hit_1plus":  0.70,   # contact returns quicker than power
    "hit_2plus":  0.75,
    "hit_3plus":  0.80,
    "tb_2plus":   1.20,   # extra-base power involved
    "tb_3plus":   1.30,
    "tb_4plus":   1.40,
    "hr_1plus":   1.60,   # power is last to return from injury
    "rbi_1plus":  0.90,   # follows hits/situations; moderate
    "rbi_2plus":  1.00,
    "bb_1plus":   0.50,   # plate discipline is least physical
    "k_1plus":    0.70,   # batter strikeout probability less affected
}

# Batter boost when OPPOSING starting pitcher just returned from IL.
# Power/extra-base outcomes are most elevated vs a rusty/capped-pitch-count SP.
_BATTER_INJURY_MULT_OPP: dict[str, float] = {
    "hit_1plus":  0.90,   # moderate lift across the board
    "hit_2plus":  1.00,
    "hit_3plus":  1.00,
    "tb_2plus":   1.20,
    "tb_3plus":   1.30,
    "tb_4plus":   1.40,
    "hr_1plus":   1.50,   # most boosted — rusty pitchers give up more hard contact
    "rbi_1plus":  1.00,
    "rbi_2plus":  1.10,
    "bb_1plus":   1.20,   # rusty pitchers walk more batters
    "k_1plus":    0.50,   # rusty/capped pitcher may struggle to miss bats but batter K rate ↓
}

# Pitcher returning from OWN IL activation (rust penalty, negative direction).
# Outs props (workload depth) are hit far harder than raw K props because
# teams will pull returning starters early regardless of Ks.
_PITCHER_INJURY_MULT_OWN: dict[str, float] = {
    "k_3plus":    0.80,   # easy K threshold; most pitchers still reach
    "k_5plus":    0.90,
    "k_6plus":    1.00,
    "k_7plus":    1.10,
    "k_8plus":    1.30,   # elite K thresholds; command must be sharp
    "k_9plus":    1.40,
    "outs_15plus": 1.70,  # 5 innings = team/manager will pull returning starters early
    "outs_18plus": 2.00,  # 6 innings right after IL is extremely unlikely
}


def score_pitcher_props(
    player_row: pd.Series,
    feat: dict[str, pd.DataFrame],
    game_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    player_id = int(player_row["player_id"])
    opp_tid   = player_row.get("opponent_team_id")
    is_home   = player_row.get("is_home", 1)

    career_row  = _get_latest(feat["feat_career_pitcher_prop_rates"], player_id)
    rolling_row = _get_latest(feat["feat_pitcher_rolling_averages"], player_id, "game_date")
    solar_row   = _get_latest(feat.get("feat_pitcher_solar_splits", pd.DataFrame()), player_id)

    # Platoon — if opponent bats majority LHB vs RHP, etc. (simplified)
    pit_hand    = _val(career_row, "pitcher_hand")
    platoon_row: pd.Series | None = None
    opp_bat_hand = "L" if pit_hand == "R" else ("R" if pit_hand == "L" else None)
    if opp_bat_hand:
        pp_df = feat["feat_pitcher_platoon_splits"]
        if not pp_df.empty and "player_id" in pp_df.columns:
            sub = pp_df[(pp_df["player_id"] == player_id) & (pp_df["vs_batter_hand"] == opp_bat_hand)]
            if not sub.empty:
                platoon_row = sub.iloc[0]

    # Vs opponent team
    vs_team_row: pd.Series | None = None
    if opp_tid is not None:
        vt_df = feat["feat_pitcher_vs_team"]
        if not vt_df.empty and "player_id" in vt_df.columns:
            sub = vt_df[(vt_df["player_id"] == player_id) & (vt_df["opponent_team_id"] == opp_tid)]
            if not sub.empty:
                vs_team_row = sub.iloc[0]

    injury_df = feat.get("dim_player_injury_snapshot", pd.DataFrame())
    pitcher_injury_row = _get_latest(injury_df, player_id, "last_il_activated_date")
    pitcher_days_since_return = _val(pitcher_injury_row, "days_since_last_activation")

    # Age trajectory and injury-return context from recency-weighted career table
    pitcher_age                  = _val(career_row, "latest_age")
    pitcher_had_major_injury     = _val(career_row, "had_major_injury_last_season", 0)

    home_tid    = game_meta.get("home_team_id")
    park_row    = _lookup_team(feat["dim_park_factors"], home_tid, "team_id")
    parkdim_row = _lookup_team(feat["dim_park_dimensions"], home_tid, "team_id")
    weather_row = game_meta.get("weather_row")

    results: list[dict[str, Any]] = []
    for prop_key, career_col, label, desc in PITCHER_PROPS:
        base_prob = _val(career_row, career_col)
        if base_prob is None or base_prob <= 0:
            continue

        career_k = _val(career_row, "avg_k_pg")

        # Rolling form
        g3 = _val(rolling_row, "g3", 0)
        g5 = _val(rolling_row, "g5", 0)
        r3 = _val(rolling_row, "k_pg_3")
        r5 = _val(rolling_row, "k_pg_5")
        r10 = _val(rolling_row, "k_pg_10")

        if g3 and g3 >= 2 and r3 is not None:
            roll_k = r3
        elif g5 and g5 >= 3 and r5 is not None:
            roll_k = r5
        else:
            roll_k = r10

        # Matchup K rate vs opponent
        matchup_k = _val(vs_team_row, "k_per_9")
        matchup_base = (matchup_k / 9) if matchup_k else None  # convert to per-game fraction

        adjustments = [
            _form_factor(roll_k, career_k) * 0.7,
            _matchup_factor(matchup_base, career_k) * 0.4 if matchup_base else 0.0,
            # Opposing lineup strikeout rate feeds into this via platoon
            _platoon_factor(_val(platoon_row, "has_platoon_adv")),
            # Indoor parks can slightly increase Ks (consistent conditions)
            _park_run_factor(_val(park_row, "run_factor")) * (-0.5),  # run-friendly parks = fewer Ks
            # Pitchers returning from IL usually have capped workload / rust.
            # Outs props (workload depth) get the heaviest penalty; K3 gets the lightest.
            _injury_recency_factor(
                pitcher_days_since_return, role="pitcher", as_opponent=False,
                multiplier=_PITCHER_INJURY_MULT_OWN.get(prop_key, 1.0),
            ),
            # SwStr% is the single strongest predictor of pitcher K rate.
            _pitcher_swstr_factor(_val(career_row, "career_swstr_pct")),
            # K% is sample-stable and confirms true strikeout talent.
            _pitcher_k_pct_factor(_val(career_row, "career_k_pct")),
            # FIP vs ERA gap: regression signal for future performance.
            _fip_era_factor(_val(career_row, "career_fip"), _val(career_row, "career_era")),
            # Solar glare effect based on this game's sun angle and pitcher split history.
            _solar_pitcher_factor(
                _val(weather_row, "sun_glare_pitcher_peak") if weather_row is not None else None,
                _val(solar_row, "delta_k_high_vs_low_glare"),
                prop_key,
            ),
            # Pitcher age trajectory (peak ~26-27) and injury-return uncertainty.
            _age_curve_factor(pitcher_age, pitcher_had_major_injury),
        ]

        is_indoor = _val(park_row, "is_indoor", 0)
        temp_f    = _val(weather_row, "temp_f") if weather_row is not None else None
        wind      = _val(weather_row, "wind_speed_mph") if weather_row is not None else None
        # Cold weather slightly decreases velocity → fewer Ks
        adjustments.append(_weather_factor(temp_f, wind, is_indoor) * 0.5)

        final_prob = _adjusted_prob(base_prob, adjustments)

        results.append({
            "player_id":    player_id,
            "player_name":  player_row["player_name"],
            "team_name":    player_row.get("team_name", ""),
            "opp_name":     player_row.get("opponent_team_name", ""),
            "side":         player_row.get("side", ""),
            "batting_order": None,
            "prop_type":    "pitcher",
            "prop_key":     prop_key,
            "prop_label":   label,
            "description":  desc,
            "base_prob":    round(base_prob, 4),
            "final_prob":   round(final_prob, 4),
            "confidence":   _confidence_label(final_prob),
            "career_games": _val(rolling_row, "career_starts", 0),
            "recent_form":  round(roll_k, 4) if roll_k is not None else None,
            "days_since_player_il_activation": pitcher_days_since_return,
            "lineup_confirmed": int(player_row.get("lineup_confirmed") or 0),
            # Context fields needed by ML blend lookups
            "opponent_team_id": player_row.get("opponent_team_id"),
            "is_home":          int(0 if pd.isna(player_row.get("is_home", 0)) else player_row.get("is_home", 0)),
        })

    return results


def _lookup_team(df: pd.DataFrame, team_id: Any, key_col: str) -> pd.Series | None:
    if df.empty or team_id is None or key_col not in df.columns:
        return None
    sub = df[df[key_col] == team_id]
    return sub.iloc[0] if not sub.empty else None


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def _enrich_bet_status(recs: list[dict], game_date: str, verbose: bool = False) -> bool:
    """Fetch live/final box scores and update bet_status + bet_actual in-place.
    Returns True if any games are still live (caller can decide to keep watching)."""
    game_info = _fetch_game_statuses_and_stats(game_date)
    if not game_info:
        return False
    if verbose:
        n_final = sum(1 for g in game_info.values() if g["status"] == "final")
        n_live  = sum(1 for g in game_info.values() if g["status"] == "live")
        print(f"[predict] game status: {n_final} final, {n_live} live, "
              f"{len(game_info)-n_final-n_live} upcoming")
    for r in recs:
        # Reset so stale won/lost from a prior pass doesn't persist
        r.pop("bet_status", None)
        r.pop("bet_actual", None)
        gid = r.get("game_id")
        gi  = game_info.get(int(gid)) if gid else None
        if gi is None:
            r["bet_status"] = "upcoming"
            continue
        r["bet_status"] = gi["status"]
        if gi["status"] in ("final", "live"):
            stat_info = _PROP_STAT_MAP.get(r["prop_key"])
            pid = r.get("player_id")
            if stat_info and pid:
                stat_type, stat_name, threshold = stat_info
                pstats = gi[stat_type].get(int(pid), {})
                if pstats:
                    if stat_name == "hrr":
                        actual = (pstats.get("hits", 0)
                                  + pstats.get("runs", 0)
                                  + pstats.get("rbi",  0))
                    else:
                        actual = pstats.get(stat_name, 0)
                    r["bet_actual"] = actual
                    if actual >= threshold:
                        r["bet_status"] = "won"
                    elif gi["status"] == "final":
                        r["bet_status"] = "lost"
    return any(g["status"] == "live" for g in game_info.values())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate MLB prop-bet predictions for today")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--date", default=None, help="YYYY-MM-DD (defaults to today)")
    p.add_argument("--min-confidence", choices=["LEAN", "GOOD", "STRONG"], default="LEAN")
    p.add_argument("--min-career-games", type=int, default=30,
                   help="Minimum career games to include a player (default 30)")
    p.add_argument("--out-dir", default="data/predictions")
    p.add_argument("--models-dir", default="data/models",
                   help="Directory containing trained .joblib ML models")
    p.add_argument("--ml-blend", type=float, default=0.40,
                   help="ML model blend weight [0=rule-only, 1=ML-only] (default 0.40)")
    p.add_argument("--odds-dir", default="data/odds",
                   help="Directory containing player_props_snapshots.jsonl (default data/odds)")
    p.add_argument("--books-config", default=None,
                   help="Path to books.yaml config (default config/books.yaml)")
    p.add_argument("--min-edge", type=float, default=None,
                   help="Override min_edge_pct from books.yaml (e.g. 2.0 for 2%% minimum edge)")
    p.add_argument("--min-ev", type=float, default=None,
                   help="Override min_ev_per_100 from books.yaml (e.g. 1.0 to require $1 EV per $100 bet)")
    p.add_argument("--ev-only", action="store_true",
                   help="Only show bets where EV > 0 (model has positive edge over fair market)")
    p.add_argument("--watch", action="store_true",
                   help="Continuously refresh bet statuses from live box scores (today only)")
    p.add_argument("--watch-interval", type=int, default=2,
                   help="Refresh interval in minutes for --watch mode (default: 2)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path
    out_dir = root / args.out_dir
    models_dir = root / args.models_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load ML models if available
    ml_models = _load_ml_models(models_dir)
    ml_blend_weight = getattr(args, "ml_blend", 0.40)

    game_date = args.date or date.today().isoformat()
    print(f"[predict] generating predictions for {game_date}")

    confidence_order = {"STRONG": 0, "GOOD": 1, "LEAN": 2, "SKIP": 3}
    min_conf_rank = confidence_order[args.min_confidence]

    with duckdb.connect(str(db_path), read_only=True) as conn:
        lineup_df = _load_todays_lineups(conn, game_date)
        feat = _load_feature_tables(conn)

        # Supplement lineup with sportsbook players even when lineups aren't posted yet.
        # Any player with AN prop odds today is likely playing — use them as a fallback roster.
        try:
            an_players = conn.execute(
                """
                SELECT DISTINCT
                    ap.player_name,
                    ap.player_id  AS an_player_id,
                    ap.team_id,
                    ap.an_event_id,
                    CASE WHEN prop_type IN ('pitcher_ks','pitching_outs','earned_runs','hits_allowed')
                         THEN 1 ELSE 0 END AS is_pitcher
                FROM fact_an_prop_odds ap
                WHERE ap.game_date = ?
                """,
                [game_date],
            ).fetchdf()
        except Exception:
            an_players = pd.DataFrame()

        if not an_players.empty:
            # Match AN players to our dim tables to get proper player_id
            # dim_player or career stats are keyed by player_id — try to join by name
            career_batters  = feat.get("feat_career_batter_prop_rates",  pd.DataFrame())
            career_pitchers = feat.get("feat_career_pitcher_prop_rates", pd.DataFrame())
            hand_df         = feat.get("dim_handedness", pd.DataFrame())

            # Build name→player_id map from our own data
            name_to_pid: dict[str, int] = {}
            for df in [career_batters, career_pitchers, hand_df]:
                if df.empty or "player_name" not in df.columns or "player_id" not in df.columns:
                    continue
                for _, row in df.iterrows():
                    if row["player_name"] and row["player_id"]:
                        name_to_pid[str(row["player_name"]).lower()] = int(row["player_id"])

            # Build game_id lookup from fact_team_game
            try:
                tg_df = conn.execute(
                    "SELECT game_id, team_id, opponent_team_id, is_home FROM fact_team_game WHERE game_date = ?",
                    [game_date],
                ).fetchdf()
            except Exception:
                tg_df = pd.DataFrame()

            team_to_game:     dict[int, int] = {}
            team_to_opp:      dict[int, int] = {}
            team_to_is_home:  dict[int, int] = {}
            if not tg_df.empty:
                for _, row in tg_df.iterrows():
                    tid = int(row["team_id"])
                    team_to_game[tid]    = int(row["game_id"])
                    team_to_opp[tid]     = int(row["opponent_team_id"]) if row["opponent_team_id"] is not None else 0
                    team_to_is_home[tid] = int(row["is_home"])

            # If fact_team_game is empty for this date (e.g. only roster ingest ran),
            # fall back to building team→game from lineup_df which always has game_id+team_id
            if not team_to_game and not lineup_df.empty:
                game_teams = lineup_df[["game_id", "team_id", "side"]].drop_duplicates()
                # Pair up home/away teams per game to derive opponent
                for gid, grp in game_teams.groupby("game_id"):
                    tids = grp["team_id"].tolist()
                    sides = grp["side"].tolist()
                    for i, tid in enumerate(tids):
                        if tid is None: continue
                        tid = int(tid)
                        opp = int(tids[1 - i]) if len(tids) == 2 else 0
                        team_to_game[tid]    = int(gid)
                        team_to_opp[tid]     = opp
                        team_to_is_home[tid] = 1 if sides[i] == "home" else 0

            # Fallback: pid → team_id from dim_player_status when AN team_id is missing/zero
            pid_to_team: dict[int, int] = {}
            try:
                pt_df = conn.execute(
                    """
                    SELECT player_id, team_id
                    FROM (
                        SELECT player_id, team_id,
                               row_number() over (partition by player_id order by updated_date desc) as rn
                        FROM dim_player_status WHERE season = ?
                    ) WHERE rn = 1 AND team_id IS NOT NULL AND team_id != 0
                    """,
                    [int(game_date[:4])],
                ).fetchdf()
                for _, row in pt_df.iterrows():
                    pid_to_team[int(row["player_id"])] = int(row["team_id"])
            except Exception:
                pass

            synthetic_rows = []
            for _, ap in an_players.iterrows():
                pname = str(ap["player_name"])
                pid   = name_to_pid.get(pname.lower())
                if pid is None:
                    continue  # can't score without historical data
                tid  = int(ap["team_id"]) if ap["team_id"] else None
                if not tid:
                    tid = pid_to_team.get(pid)  # fall back to known team from player status
                if tid is None:
                    continue
                gid  = team_to_game.get(tid)
                if gid is None:
                    continue
                # Skip if already in lineup_df
                if not lineup_df.empty and pid in lineup_df["player_id"].values:
                    continue
                synthetic_rows.append({
                    "game_id":           gid,
                    "game_date":         game_date,
                    "team_id":           tid,
                    "team_name":         "",
                    "player_id":         pid,
                    "player_name":       pname,
                    "batting_order":     None,   # unknown — model uses career average
                    "position":          "SP" if int(ap["is_pitcher"]) else "?",
                    "is_starting_pitcher": int(ap["is_pitcher"]),
                    "lineup_confirmed":  0,
                    "side":              "home" if team_to_is_home.get(tid, 0) else "away",
                    "player_status":     "Unknown",
                    "opponent_team_id":  team_to_opp.get(tid),
                    "opponent_team_name": "",
                    "is_home":           team_to_is_home.get(tid, 0),
                })

            # Also pull players from the DK JSONL props — covers games AN may have missed
            try:
                from ev_calculator import load_props_jsonl as _load_props
                from pathlib import Path as _Path
                _odds_dir  = Path(__file__).resolve().parents[1] / "data" / "odds"
                _props_path = _odds_dir / "player_props_snapshots.jsonl"
                _dk_props = _load_props(_props_path, game_date) if _props_path.exists() else []
                _seen_pnames = {str(ap["player_name"]).lower() for _, ap in an_players.iterrows()}
                for _prop in _dk_props:
                    pname = _prop.get("player_name", "")
                    if not pname or pname.lower() in _seen_pnames:
                        continue
                    pid = name_to_pid.get(pname.lower())
                    if pid is None:
                        continue
                    if not lineup_df.empty and pid in lineup_df["player_id"].values:
                        continue
                    tid = pid_to_team.get(pid)
                    if tid is None:
                        continue
                    gid = team_to_game.get(tid)
                    if gid is None:
                        continue
                    _seen_pnames.add(pname.lower())
                    # Determine if pitcher from prop_type
                    _is_pitcher = 1 if _prop.get("prop_type","") in ("Strikeouts","Pitching Outs","Earned Runs","Hits Allowed") else 0
                    synthetic_rows.append({
                        "game_id":             gid,
                        "game_date":           game_date,
                        "team_id":             tid,
                        "team_name":           "",
                        "player_id":           pid,
                        "player_name":         pname,
                        "batting_order":       None,
                        "position":            "SP" if _is_pitcher else "?",
                        "is_starting_pitcher": _is_pitcher,
                        "lineup_confirmed":    0,
                        "side":                "home" if team_to_is_home.get(tid, 0) else "away",
                        "player_status":       "Unknown",
                        "opponent_team_id":    team_to_opp.get(tid),
                        "opponent_team_name":  "",
                        "is_home":             team_to_is_home.get(tid, 0),
                    })
            except Exception:
                pass

            if synthetic_rows:
                syn_df = pd.DataFrame(synthetic_rows)
                lineup_df = pd.concat([lineup_df, syn_df], ignore_index=True)
                n_confirmed = 0 if lineup_df.empty else int(lineup_df["lineup_confirmed"].fillna(0).sum())
                print(f"[predict] lineup: {n_confirmed} confirmed + {len(synthetic_rows)} from sportsbook props")

        if lineup_df.empty:
            print("[predict] no players found — run ingest-lineups or ingest_actionnetwork_props first")
            return

        # Load today's game weather keyed by game_id
        weather_by_game: dict[int, dict] = {}
        if not feat["fact_game_weather"].empty:
            for _, wr in feat["fact_game_weather"].iterrows():
                weather_by_game[int(wr["game_id"])] = wr.to_dict()

        # Load today's game metadata keyed by game_id
        meta_by_game: dict[int, dict] = {}
        if not feat["fact_game_metadata"].empty:
            for _, mr in feat["fact_game_metadata"].iterrows():
                meta_by_game[int(mr["game_id"])] = mr.to_dict()

        # Pre-load AN prop odds for line shopping enrichment (must happen inside conn block)
        try:
            an_rows_df = conn.execute(
                "SELECT player_name, prop_type, line, book, over_odds, under_odds FROM fact_an_prop_odds WHERE game_date = ?",
                [game_date],
            ).fetchdf()
        except Exception:
            an_rows_df = pd.DataFrame()

    # Filter: only Active players
    eligible_statuses = {"Active", "Unknown"}  # Unknown = no status data, assume eligible
    lineup_df = lineup_df[
        lineup_df["player_status"].isin(eligible_statuses)
    ].copy()

    if lineup_df.empty:
        print("[predict] no active players found in today's lineup")
        return

    all_recs: list[dict[str, Any]] = []
    game_ids = lineup_df["game_id"].unique()

    for game_id in sorted(game_ids):
        game_rows = lineup_df[lineup_df["game_id"] == game_id]

        # Determine home team for park/weather lookups
        home_rows = game_rows[game_rows["side"] == "home"]
        home_team_id = int(home_rows["team_id"].iloc[0]) if not home_rows.empty else None

        # Find opposing starting pitcher (pitcher row for opposing team)
        # We'll get pitcher hand from dim_handedness for the probable starter
        opp_starter_hand: dict[int, str | None] = {}  # team_id -> opponent starter hand
        opp_starter_player_id: dict[int, int | None] = {}  # team_id -> opponent starter player id
        pitcher_rows = game_rows[game_rows["is_starting_pitcher"] == 1]
        for _, pr in pitcher_rows.iterrows():
            pid = int(pr["player_id"]) if pr["player_id"] is not None else None
            if pid is None:
                continue
            hand_df = feat["dim_handedness"]
            ph = None
            if not hand_df.empty and "player_id" in hand_df.columns:
                sub = hand_df[hand_df["player_id"] == pid]
                if not sub.empty:
                    ph = sub.iloc[0].get("pitch_hand")
            # This pitcher is the starter for pr["team_id"], so
            # their hand is the opposing pitcher for the other team's batters
            opp_tid = int(pr["team_id"]) if pr["team_id"] is not None else None
            opp_starter_hand[opp_tid] = ph
            opp_starter_player_id[opp_tid] = pid

        weather_row = weather_by_game.get(int(game_id))

        hand_df = feat.get("dim_handedness", pd.DataFrame())
        batter_hand_map: dict[int, str | None] = {}
        if not hand_df.empty and "player_id" in hand_df.columns:
            for _, hr in hand_df.iterrows():
                try:
                    batter_hand_map[int(hr["player_id"])] = hr.get("bat_side")
                except Exception:
                    continue

        # Score batters — include players without a confirmed batting order
        # (sportsbook-sourced players won't have batting_order yet)
        batter_rows = game_rows[
            (game_rows["is_starting_pitcher"] == 0) &
            (game_rows["player_id"].notna())
        ]
        for _, br in batter_rows.iterrows():
            tid = int(br["team_id"]) if br["team_id"] is not None else None
            # Opponent starter is the pitcher from the OTHER team
            def _safe_int_na(v):
                if v is None:
                    return None
                try:
                    import pandas as _pd
                    if _pd.isna(v):
                        return None
                except (TypeError, ValueError):
                    pass
                try:
                    return int(v)
                except (TypeError, ValueError):
                    return None
            opp_hand = opp_starter_hand.get(_safe_int_na(br.get("opponent_team_id")))
            opp_sp_id = opp_starter_player_id.get(_safe_int_na(br.get("opponent_team_id")))
            game_meta = {
                "home_team_id":     home_team_id,
                "opp_starter_hand": opp_hand,
                "opp_starter_player_id": opp_sp_id,
                "weather_row":      weather_row,
                "batter_hand":      batter_hand_map.get(int(br["player_id"])) if br.get("player_id") is not None else None,
            }
            recs = score_batter_props(br, feat, game_meta)
            for r in recs:
                r["game_id"] = int(game_id)
            all_recs.extend(recs)

        # Score starting pitchers
        for _, pr in pitcher_rows.iterrows():
            if pr.get("player_id") is None:
                continue
            _opp_tid_raw = pr.get("opponent_team_id")
            opp_tid_for_pitcher = int(_opp_tid_raw) if _opp_tid_raw is not None and str(_opp_tid_raw) != "<NA>" and str(_opp_tid_raw) != "nan" else None
            game_meta = {
                "home_team_id":     home_team_id,
                "opp_starter_hand": None,  # not used for pitchers
                "weather_row":      weather_row,
            }
            # Attach opponent_team_id from lineup row
            pitcher_series = pr.copy()
            recs = score_pitcher_props(pitcher_series, feat, game_meta)
            for r in recs:
                r["game_id"] = int(game_id)
            all_recs.extend(recs)

    if not all_recs:
        print("[predict] no props scored — check that feature tables are built")
        return

    # Apply ML model blend if models are available
    if ml_models:
        career_batter_df  = feat.get("feat_career_batter_prop_rates", pd.DataFrame())
        career_pitcher_df = feat.get("feat_career_pitcher_prop_rates", pd.DataFrame())
        rolling_df        = feat.get("feat_player_rolling_averages", pd.DataFrame())

        from train_model import BATTER_FEATURE_COLS, PITCHER_FEATURE_COLS  # lazy import
        import numpy as _np

        ml_applied = 0
        for r in all_recs:
            pk = r.get("prop_key", "")
            if pk not in ml_models:
                continue

            pid = r.get("player_id")
            is_pitcher = r.get("prop_type") == "pitcher"
            feature_cols = PITCHER_FEATURE_COLS if is_pitcher else BATTER_FEATURE_COLS

            # Pull career row
            cr_df = career_pitcher_df if is_pitcher else career_batter_df
            cr_row = None
            if not cr_df.empty and "player_id" in cr_df.columns:
                sub = cr_df[cr_df["player_id"] == pid]
                if not sub.empty:
                    cr_row = sub.iloc[0]

            # Pull rolling averages row
            roll_row = None
            if not rolling_df.empty and "player_id" in rolling_df.columns:
                sub = rolling_df[rolling_df["player_id"] == pid]
                if not sub.empty:
                    roll_row = sub.sort_values("game_date", ascending=False).iloc[0] if "game_date" in rolling_df.columns else sub.iloc[0]

            # Build feature vector (NaN for unavailable features; imputer fills median)
            def _f(col: str) -> float:
                import pandas as _pd
                def _is_missing(v) -> bool:
                    if v is None:
                        return True
                    try:
                        return bool(_pd.isna(v))
                    except (TypeError, ValueError):
                        return False
                val = None
                if cr_row is not None:
                    v = cr_row.get(col)
                    if not _is_missing(v):
                        try:
                            val = float(v)
                        except (TypeError, ValueError):
                            pass
                if val is None and roll_row is not None:
                    v = roll_row.get(col)
                    if not _is_missing(v):
                        try:
                            val = float(v)
                        except (TypeError, ValueError):
                            pass
                return val if val is not None else float("nan")

            # ── Phase 2: predicted PA lookup ────────────────────────────────
            predicted_pa = float("nan")
            pa_df = feat.get("feat_predicted_pa", pd.DataFrame())
            if not pa_df.empty and not is_pitcher:
                bat_order = r.get("batting_order")
                game_total_val = r.get("game_total")
                opp_k_val = _f("career_k_pct") if is_pitcher else float("nan")
                # Determine buckets
                if game_total_val is not None and not (isinstance(game_total_val, float) and math.isnan(game_total_val)):
                    try:
                        gt = float(game_total_val)
                        gt_bucket = "low" if gt < 7.5 else ("medium" if gt < 9.0 else "high")
                    except (TypeError, ValueError):
                        gt_bucket = "medium"
                else:
                    gt_bucket = "medium"
                # Use opposing starter K% to determine opp_k_bucket
                opp_k_pct = float("nan")
                if cr_row is not None:
                    v = cr_row.get("career_k_pct")
                    if v is not None:
                        try:
                            opp_k_pct = float(v)
                        except (TypeError, ValueError):
                            pass
                opp_k_bucket = "low_k" if (not math.isnan(opp_k_pct) and opp_k_pct < 0.21) else ("high_k" if (not math.isnan(opp_k_pct) and opp_k_pct >= 0.26) else "mid_k")
                if bat_order is not None:
                    try:
                        pa_sub = pa_df[
                            (pa_df["batting_order"] == int(bat_order)) &
                            (pa_df["game_total_bucket"] == gt_bucket) &
                            (pa_df["opp_k_bucket"] == opp_k_bucket)
                        ]
                        if not pa_sub.empty:
                            predicted_pa = float(pa_sub.iloc[0]["avg_pa"])
                        else:
                            # Fallback: just slot-based average
                            pa_sub2 = pa_df[pa_df["batting_order"] == int(bat_order)]
                            if not pa_sub2.empty:
                                predicted_pa = float(pa_sub2["avg_pa"].mean())
                    except (TypeError, ValueError, KeyError):
                        pass

            # ── Phase 4a: head-to-head vs opposing starter ───────────────────
            h2h_ba = float("nan")
            h2h_k_rate = float("nan")
            h2h_games_val = 0.0
            h2h_ab_val = 0.0
            h2h_df = feat.get("feat_batter_vs_pitcher", pd.DataFrame())
            if not h2h_df.empty and not is_pitcher and pid:
                opp_sp_id = r.get("opp_starter_player_id")
                if opp_sp_id is not None:
                    try:
                        h2h_sub = h2h_df[
                            (h2h_df["batter_id"] == int(pid)) &
                            (h2h_df["pitcher_id"] == int(opp_sp_id))
                        ]
                        if not h2h_sub.empty:
                            h2h_row = h2h_sub.iloc[0]
                            h2h_ba = float(h2h_row.get("h2h_ba", float("nan")))
                            h2h_k_rate = float(h2h_row.get("h2h_k_rate", float("nan")))
                            h2h_games_val = float(h2h_row.get("h2h_games", 0))
                            h2h_ab_val = float(h2h_row.get("h2h_ab", 0))
                    except (TypeError, ValueError, KeyError):
                        pass

            # ── Phase 4b: pitcher workload ────────────────────────────────────
            pitches_last_start = float("nan")
            ip_last_3 = float("nan")
            pitches_ytd = float("nan")
            wl_df = feat.get("feat_pitcher_workload", pd.DataFrame())
            if not wl_df.empty and is_pitcher and pid:
                wl_sub = wl_df[wl_df["player_id"] == int(pid)]
                if not wl_sub.empty:
                    wl_row = wl_sub.sort_values("game_date", ascending=False).iloc[0]
                    pitches_last_start = float(wl_row.get("pitches_last_start", float("nan")))
                    ip_last_3 = float(wl_row.get("ip_last_3_starts", float("nan")))
                    pitches_ytd = float(wl_row.get("pitches_season_ytd", float("nan")))

            # ── Phase 4d: opponent lineup K-rate ────────────────────────────
            opp_team_k_rate = float("nan")
            ok_df = feat.get("feat_opp_lineup_k_rate", pd.DataFrame())
            if not ok_df.empty and is_pitcher:
                opp_tid = r.get("opponent_team_id")
                if opp_tid is not None:
                    try:
                        ok_sub = ok_df[ok_df["opponent_team_id"] == int(opp_tid)]
                        if not ok_sub.empty:
                            opp_team_k_rate = float(ok_sub.iloc[0]["opp_team_avg_k_allowed"])
                    except (TypeError, ValueError, KeyError):
                        pass

            # ── Phase 3: hot-streak indicators from recent game log ──────────
            hit_prev_1 = float("nan")
            hit_prev_2 = float("nan")
            hr_prev_1 = float("nan")
            k5_prev_1 = float("nan")
            k5_prev_2 = float("nan")
            if not is_pitcher and roll_row is not None:
                # hits_pg_3 is avg over last 3 games; use it as a proxy
                # (true LAG values would require game-by-game log lookup)
                h3 = roll_row.get("hits_pg_3") if hasattr(roll_row, "get") else None
                if h3 is not None:
                    try:
                        hit_prev_1 = 1.0 if float(h3) > 0.5 else 0.0
                        hit_prev_2 = 1.0 if float(h3) > 0.7 else 0.0
                    except (TypeError, ValueError):
                        pass
            if is_pitcher and roll_row is not None:
                k3 = roll_row.get("k_pg_3") if hasattr(roll_row, "get") else None
                if k3 is not None:
                    try:
                        k5_prev_1 = 1.0 if float(k3) >= 5.0 else 0.0
                        k5_prev_2 = 1.0 if float(k3) >= 5.5 else 0.0
                    except (TypeError, ValueError):
                        pass

            # ── New feature lookups ──────────────────────────────────────────
            def _fv(row: pd.Series | None, col: str, default: float = float("nan")) -> float:
                """Safe float extraction from a Series row."""
                if row is None:
                    return default
                v = row.get(col)
                if v is None:
                    return default
                try:
                    f = float(v)
                    return default if math.isnan(f) else f
                except (TypeError, ValueError):
                    return default

            # Batter platoon splits vs today's starter hand
            plat_avg = plat_slg = plat_hr_rate = plat_k_rate = float("nan")
            if not is_pitcher:
                opp_hand_ml = r.get("opp_starter_hand")
                pl_df = feat.get("feat_batter_platoon_splits", pd.DataFrame())
                if not pl_df.empty and opp_hand_ml and pid:
                    sub = pl_df[(pl_df["player_id"] == pid) & (pl_df["vs_pitcher_hand"] == opp_hand_ml)]
                    if not sub.empty:
                        row_pl = sub.iloc[0]
                        plat_avg     = _fv(row_pl, "avg")
                        plat_slg     = _fv(row_pl, "slg")
                        plat_hr_rate = _fv(row_pl, "hr_rate")
                        plat_k_rate  = _fv(row_pl, "k_rate")

            # Opposing starter's platoon splits vs batter hand
            sp_plat_k_per_9 = sp_plat_era = sp_plat_whip = float("nan")
            if not is_pitcher:
                osp_id    = r.get("opp_starter_player_id")
                bhand_ml  = r.get("batter_hand")
                pps_df    = feat.get("feat_pitcher_platoon_splits", pd.DataFrame())
                if not pps_df.empty and osp_id and bhand_ml:
                    try:
                        sub = pps_df[(pps_df["player_id"] == int(osp_id)) & (pps_df["vs_batter_hand"] == bhand_ml)]
                        if not sub.empty:
                            rp = sub.iloc[0]
                            sp_plat_k_per_9 = _fv(rp, "k_per_9")
                            sp_plat_era     = _fv(rp, "era")
                            sp_plat_whip    = _fv(rp, "whip")
                    except (TypeError, ValueError):
                        pass

            # Batter/pitcher vs opponent franchise
            vs_team_avg = vs_team_slg = vs_team_hr_rate = vs_team_k_rate = float("nan")
            vs_team_k_per_9 = vs_team_era = float("nan")
            opp_tid_ml = r.get("opponent_team_id")
            if opp_tid_ml is not None:
                try:
                    opp_tid_int = int(opp_tid_ml)
                    if not is_pitcher:
                        bvt_df = feat.get("feat_batter_vs_team", pd.DataFrame())
                        if not bvt_df.empty and pid:
                            sub = bvt_df[(bvt_df["player_id"] == pid) & (bvt_df["opponent_team_id"] == opp_tid_int)]
                            if not sub.empty:
                                rv = sub.iloc[0]
                                vs_team_avg     = _fv(rv, "avg")
                                vs_team_slg     = _fv(rv, "slg")
                                vs_team_hr_rate = _fv(rv, "hr_rate")
                                vs_team_k_rate  = _fv(rv, "k_rate")
                    else:
                        pvt_df = feat.get("feat_pitcher_vs_team", pd.DataFrame())
                        if not pvt_df.empty and pid:
                            sub = pvt_df[(pvt_df["player_id"] == pid) & (pvt_df["opponent_team_id"] == opp_tid_int)]
                            if not sub.empty:
                                rv = sub.iloc[0]
                                vs_team_k_per_9 = _fv(rv, "k_per_9")
                                vs_team_era     = _fv(rv, "era")
                except (TypeError, ValueError):
                    pass

            # Rolling 7/15-game windows (batters) — from roll_row already loaded
            hits_pg_7_prior    = _fv(roll_row, "hits_pg_7")
            hr_pg_7_prior      = _fv(roll_row, "hr_pg_7")
            tb_pg_7_prior      = _fv(roll_row, "tb_pg_7")
            hits_pg_15_prior   = _fv(roll_row, "hits_pg_15")
            hit_games_l7_prior = _fv(roll_row, "hit_games_l7")
            # Rolling 10-start window (pitchers)
            k_pg_10_prior = _fv(roll_row, "k_pg_10")
            ip_pg_3_prior = _fv(roll_row, "ip_pg_3")

            # Solar glare
            delta_hit_glare      = float("nan")
            delta_k_glare_pitcher = float("nan")
            if not is_pitcher:
                sol_df = feat.get("feat_batter_solar_splits", pd.DataFrame())
                if not sol_df.empty and pid:
                    sub = sol_df[sol_df["player_id"] == pid]
                    if not sub.empty:
                        delta_hit_glare = _fv(sub.iloc[0], "delta_hit_high_vs_low_glare", 0.0)
            else:
                psol_df = feat.get("feat_pitcher_solar_splits", pd.DataFrame())
                if not psol_df.empty and pid:
                    sub = psol_df[psol_df["player_id"] == pid]
                    if not sub.empty:
                        delta_k_glare_pitcher = _fv(sub.iloc[0], "delta_k_high_vs_low_glare", 0.0)

            # Opponent bullpen quality
            opp_bullpen_k_rate = opp_bullpen_fatigue = float("nan")
            if not is_pitcher and opp_tid_ml is not None:
                bp_df = feat.get("feat_bullpen_profile", pd.DataFrame())
                game_id_ml = r.get("game_id")
                if not bp_df.empty and game_id_ml:
                    try:
                        sub = bp_df[
                            (bp_df["game_id"] == int(game_id_ml)) &
                            (bp_df["team_id"] == int(opp_tid_ml)) &
                            (bp_df["likely_available"] == 1)
                        ]
                        if not sub.empty:
                            opp_bullpen_k_rate  = float(sub["career_k_rate"].mean())
                            opp_bullpen_fatigue = float(sub["high_workload_flag"].mean())
                    except (TypeError, ValueError, KeyError):
                        pass

            # Conditional streak probabilities
            cond_p_hit_cold = cond_p_hit_hot = float("nan")
            if not is_pitcher and pid:
                cp_df = feat.get("cond_prob_common", pd.DataFrame())
                if not cp_df.empty and "player_id" in cp_df.columns:
                    cold_sub = cp_df[(cp_df["player_id"] == pid) & (cp_df["event_name"] == "hit_1plus") & (cp_df["condition_name"] == "no_hit_prev_2")]
                    if not cold_sub.empty:
                        cond_p_hit_cold = float(cold_sub.iloc[0]["conditional_probability"])
                    hot_sub = cp_df[(cp_df["player_id"] == pid) & (cp_df["event_name"] == "hit_1plus") & (cp_df["condition_name"] == "hit_prev_2")]
                    if not hot_sub.empty:
                        cond_p_hit_hot = float(hot_sub.iloc[0]["conditional_probability"])

            # Home/away splits
            ha_hits_pg = ha_hr_rate = ha_avg = float("nan")
            if not is_pitcher and pid:
                is_home_ml = bool(r.get("is_home", 1))
                ha_df = feat.get("feat_home_away_splits", pd.DataFrame())
                if not ha_df.empty and "player_id" in ha_df.columns:
                    sub = ha_df[(ha_df["player_id"] == pid) & (ha_df["is_home"] == is_home_ml)]
                    if not sub.empty:
                        rh = sub.iloc[0]
                        ha_hits_pg = _fv(rh, "hits_pg")
                        ha_hr_rate = _fv(rh, "hr_rate")
                        ha_avg     = _fv(rh, "avg")

            col_map: dict[str, float] = {
                "career_hit_rate":    _f("pct_hit_1plus"),
                "career_hr_rate":     _f("pct_hr_1plus"),
                "career_bb_rate":     _f("pct_bb_1plus"),
                "career_ba":          _f("ba"),
                "career_obp":         _f("obp"),
                "career_slg":         _f("slg"),
                "career_iso":         _f("iso"),
                "career_woba":        _f("woba"),
                "career_avg_hits_pg": _f("avg_hits_pg"),
                "career_avg_hr_pg":   _f("avg_hr_pg"),
                "career_avg_tb_pg":   _f("avg_tb_pg"),
                "player_age":         _f("latest_age"),
                "had_major_injury":   _f("had_major_injury_last_season"),
                "age_curve_factor":   _f("age_curve_factor"),
                "career_k3_rate":     _f("pct_k_3plus"),
                "career_k5_rate":     _f("pct_k_5plus"),
                "career_k6_rate":     _f("pct_k_6plus"),
                "career_avg_k_pg":    _f("avg_k_pg"),
                "career_k_pct":       _f("k_pct"),
                "career_swstr_pct":   _f("swstr_pct"),
                "career_bb_pct":      _f("bb_pct"),
                "hits_avg_3_prior":   _f("hits_pg_7"),
                "hits_avg_5_prior":   _f("hits_pg_15"),
                "hr_avg_10_prior":    _f("hr_pg_30"),
                "k_avg_3_prior":      _f("k_pg_7"),
                "k_avg_5_prior":      _f("k_pg_15"),
                "game_month":         float(int(game_date[5:7])) if game_date else float("nan"),
                # Phase 2
                "predicted_pa":       predicted_pa,
                # Phase 3: hot-streak
                "hit_prev_1":         hit_prev_1,
                "hit_prev_2":         hit_prev_2,
                "hr_prev_1":          hr_prev_1,
                "k5_prev_1":          k5_prev_1,
                "k5_prev_2":          k5_prev_2,
                # Phase 4a: H2H
                "h2h_ba":             h2h_ba,
                "h2h_k_rate":         h2h_k_rate,
                "h2h_games":          h2h_games_val,
                "h2h_ab":             h2h_ab_val,
                # Phase 4b: pitcher workload
                "pitches_last_start": pitches_last_start,
                "ip_last_3_starts":   ip_last_3,
                "pitches_season_ytd": pitches_ytd,
                # Phase 4c: advanced stats
                "career_barrel_pct":  _f("career_barrel_pct"),
                "career_xwoba":       _f("career_xwoba"),
                # Phase 4d: opp lineup K-rate
                "opp_team_k_rate":    opp_team_k_rate,
                # Platoon splits vs today's starter hand
                "plat_avg":            plat_avg,
                "plat_slg":            plat_slg,
                "plat_hr_rate":        plat_hr_rate,
                "plat_k_rate":         plat_k_rate,
                # Opposing starter's platoon splits vs batter hand
                "sp_plat_k_per_9":     sp_plat_k_per_9,
                "sp_plat_era":         sp_plat_era,
                "sp_plat_whip":        sp_plat_whip,
                # Career stats vs today's franchise
                "vs_team_avg":         vs_team_avg,
                "vs_team_slg":         vs_team_slg,
                "vs_team_hr_rate":     vs_team_hr_rate,
                "vs_team_k_rate":      vs_team_k_rate,
                "vs_team_k_per_9":     vs_team_k_per_9,
                "vs_team_era":         vs_team_era,
                # Rolling 7/15-game windows (batters)
                "hits_pg_7_prior":     hits_pg_7_prior,
                "hr_pg_7_prior":       hr_pg_7_prior,
                "tb_pg_7_prior":       tb_pg_7_prior,
                "hits_pg_15_prior":    hits_pg_15_prior,
                "hit_games_l7_prior":  hit_games_l7_prior,
                # Rolling 10-start window (pitchers)
                "k_pg_10_prior":       k_pg_10_prior,
                "ip_pg_3_prior":       ip_pg_3_prior,
                # Solar glare
                "delta_hit_glare":        delta_hit_glare,
                "delta_k_glare_pitcher":  delta_k_glare_pitcher,
                # Opponent bullpen quality
                "opp_bullpen_k_rate":  opp_bullpen_k_rate,
                "opp_bullpen_fatigue": opp_bullpen_fatigue,
                # Conditional streak probabilities
                "cond_p_hit_cold":     cond_p_hit_cold,
                "cond_p_hit_hot":      cond_p_hit_hot,
                # Home/away splits
                "ha_hits_pg":          ha_hits_pg,
                "ha_hr_rate":          ha_hr_rate,
                "ha_avg":              ha_avg,
            }
            fvec = [col_map.get(c, float("nan")) for c in feature_cols]
            blended = _ml_blend(r["final_prob"], pk, fvec, ml_models, ml_blend_weight)
            r["rule_prob"]  = r["final_prob"]  # preserve original rule-based prob
            r["final_prob"] = round(blended, 4)
            r["confidence"] = _confidence_label(blended)
            ml_applied += 1

        if ml_applied:
            print(f"[predict] ML blend applied to {ml_applied} predictions")

    # -----------------------------------------------------------------------
    # EV enrichment — match predictions to market odds and compute edge/EV
    # -----------------------------------------------------------------------

    # Always load config first — before any try/except — so every value
    # comes from books.yaml regardless of whether ev_calculator imports.
    try:
        from ev_calculator import load_books_config as _load_cfg
        _books_cfg_path = (root / args.books_config) if getattr(args, "books_config", None) else None
        books_cfg = _load_cfg(_books_cfg_path)
    except ImportError:
        import yaml as _yaml
        _cfg_path = root / "config" / "books.yaml"
        books_cfg = _yaml.safe_load(_cfg_path.read_text()) if _cfg_path.exists() else {}

    available_books = books_cfg.get("available_books", ["draftkings"])
    kelly_frac      = books_cfg.get("kelly_fraction", 0.25)
    min_edge        = getattr(args, "min_edge", None)
    if min_edge is None:
        min_edge = books_cfg.get("min_edge_pct", 0.0)
    min_ev = getattr(args, "min_ev", None)
    if min_ev is None:
        min_ev = books_cfg.get("min_ev_per_100", 1.0)
    bankroll = books_cfg.get("bankroll", 1000)

    try:
        from ev_calculator import load_props_jsonl, find_odds

        odds_dir   = root / getattr(args, "odds_dir", "data/odds")
        props_path = odds_dir / "player_props_snapshots.jsonl"
        props_data = load_props_jsonl(props_path, game_date)

        if props_data:
            print(f"[predict/ev] loaded {len(props_data)} prop rows for {game_date}")
            ev_matched = 0
            for r in all_recs:
                odds_info = find_odds(
                    player_name     = r["player_name"],
                    prop_key        = r["prop_key"],
                    game_date       = game_date,
                    props           = props_data,
                    available_books = available_books,
                    kelly_fraction  = kelly_frac,
                    model_prob      = r["final_prob"],
                )
                if odds_info:
                    r["odds_info"]   = odds_info
                    r["market_odds"] = odds_info.get("best_odds")
                    r["fair_prob"]   = odds_info.get("fair_prob")
                    r["edge_pct"]    = odds_info.get("edge_pct")
                    r["ev_per_100"]  = odds_info.get("ev_per_100")
                    r["kelly_pct"]   = odds_info.get("kelly_pct")
                    r["best_book"]   = odds_info.get("best_book")
                    r["bet_side"]    = odds_info.get("bet_side")
                    r["market_line"] = odds_info.get("line")
                    r["all_books"]   = odds_info.get("all_books", [])
                    ev_matched += 1
            print(f"[predict/ev] matched {ev_matched}/{len(all_recs)} predictions to market odds")
        else:
            print(f"[predict/ev] no prop odds found for {game_date} — run scrape-odds first")
    except ImportError as exc:
        print(f"[predict/ev] ev_calculator not available: {exc}")

    # -----------------------------------------------------------------------
    # AN line shopping enrichment — attach per-book odds from fact_an_prop_odds
    # -----------------------------------------------------------------------
    # Prop key → (AN prop_type, line) mapping
    _AN_PROP_MAP: dict[str, tuple[str, float]] = {
        "hit_1plus":     ("hits",          0.5),
        "hit_2plus":     ("hits",          1.5),
        "hit_3plus":     ("hits",          2.5),
        "tb_2plus":      ("total_bases",   1.5),
        "tb_3plus":      ("total_bases",   2.5),
        "tb_4plus":      ("total_bases",   3.5),
        "singles_1plus": ("singles",        0.5),
        "singles_2plus": ("singles",        1.5),
        "doubles_1plus": ("doubles",        0.5),
        "triples_1plus": ("triples",        0.5),
        "hr_1plus":      ("home_runs",     0.5),
        "hr_2plus":      ("home_runs",     1.5),
        "bb_1plus":      ("walks",         0.5),
        "bb_2plus":      ("walks",         1.5),
        "k_1plus":       ("batter_ks",     0.5),
        "k_2plus":       ("batter_ks",     1.5),
        "sb_1plus":      ("stolen_bases",  0.5),
        "runs_1plus":    ("runs",          0.5),
        "runs_2plus":    ("runs",          1.5),
        "k_3plus":       ("pitcher_ks",    2.5),
        "k_4plus":       ("pitcher_ks",    3.5),
        "k_5plus":       ("pitcher_ks",    4.5),
        "k_6plus":       ("pitcher_ks",    5.5),
        "k_7plus":       ("pitcher_ks",    6.5),
        "outs_12plus":   ("pitching_outs", 11.5),
        "outs_15plus":   ("pitching_outs", 14.5),
        "outs_18plus":   ("pitching_outs", 17.5),
        "outs_21plus":   ("pitching_outs", 20.5),
    }

    try:
        an_rows = an_rows_df  # loaded earlier inside the conn block

        if not an_rows.empty:
            # Build lookup: (player_name_lower, prop_type, line) → list of {book, over_odds, under_odds}
            from collections import defaultdict
            an_lookup: dict[tuple, list[dict]] = defaultdict(list)
            for _, row in an_rows.iterrows():
                key = (row["player_name"].lower(), row["prop_type"], float(row["line"]))
                an_lookup[key].append({
                    "book":       row["book"],
                    "over_odds":  int(row["over_odds"])  if row["over_odds"]  is not None and not pd.isna(row["over_odds"])  else None,
                    "under_odds": int(row["under_odds"]) if row["under_odds"] is not None and not pd.isna(row["under_odds"]) else None,
                })

            an_matched = 0
            for r in all_recs:
                an_info = _AN_PROP_MAP.get(r["prop_key"])
                if not an_info:
                    continue
                prop_type, line = an_info
                key = (r["player_name"].lower(), prop_type, line)
                book_entries = an_lookup.get(key, [])
                if not book_entries:
                    continue

                # Attach full per-book line shopping data
                r["an_book_odds"] = book_entries

                # Best over/under odds filtered to the user's available books (for betting)
                over_entries  = [(e["book"], e["over_odds"])  for e in book_entries if e["over_odds"]  is not None and e["book"] in available_books]
                under_entries = [(e["book"], e["under_odds"]) for e in book_entries if e["under_odds"] is not None and e["book"] in available_books]

                # All-books over/under for fair_prob devigging (market consensus, not filtered)
                all_over_entries  = [(e["book"], e["over_odds"])  for e in book_entries if e["over_odds"]  is not None]
                all_under_entries = [(e["book"], e["under_odds"]) for e in book_entries if e["under_odds"] is not None]

                if over_entries:
                    best_over_book, best_over = max(over_entries, key=lambda x: x[1])
                    r["an_best_over_odds"] = best_over
                    r["an_best_over_book"] = best_over_book
                if under_entries:
                    best_under_book, best_under = max(under_entries, key=lambda x: x[1])
                    r["an_best_under_odds"] = best_under
                    r["an_best_under_book"] = best_under_book

                # If ev_calculator found no odds for this book config, compute fair_prob
                # and edge from AN data so the bet is still scored and displayed correctly.
                # Use all-books consensus for devigging (fair_prob = market truth, not your
                # book access), then compute edge vs model probability.
                if r.get("fair_prob") is None and all_over_entries:
                    try:
                        from ev_calculator import devig_multiplicative, devig_single
                        from ev_calculator import edge as _ev_edge
                        _ao = int(max(all_over_entries,  key=lambda x: x[1])[1])
                        _au = int(max(all_under_entries, key=lambda x: x[1])[1]) if all_under_entries else None
                        _fp = None
                        if _au is not None:
                            _dv = devig_multiplicative(_ao, _au)
                            if _dv:
                                _fp = _dv[0]
                        if _fp is None:
                            _fp = devig_single(_ao)
                        if _fp is not None:
                            r["fair_prob"] = _fp
                            r["edge_pct"]  = _ev_edge(r["final_prob"], _fp)
                    except Exception:
                        pass

                # Use AN best over odds if they pay better than what ev_calculator found
                # (ev_calculator only sees the DK props JSONL; AN has all books).
                # Higher American odds = better payout. Cast to int to ensure numeric compare.
                current_odds = r.get("market_odds")
                if over_entries:
                    _an_best_int = int(best_over)
                    _cur_int     = int(current_odds) if current_odds is not None else None
                    if _cur_int is None or _an_best_int > _cur_int:
                        r["market_odds"] = _an_best_int
                        r["best_book"]   = best_over_book
                        # Recalculate EV% and Kelly stake with the actual best-book odds
                        fp = r.get("final_prob")
                        if fp is not None and _an_best_int != 0:
                            _bo  = float(_an_best_int)
                            _dec = 1.0 + _bo / 100.0 if _bo > 0 else 1.0 + 100.0 / abs(_bo)
                            _b   = _dec - 1.0
                            if _b > 0:
                                r["ev_per_100"] = round(fp * _b * 100.0 - (1.0 - fp) * 100.0, 2)
                                _fk = (_b * fp - (1.0 - fp)) / _b
                                r["kelly_pct"]  = round(max(0.0, _fk * kelly_frac) * 100.0, 2)

                # Arb detection: sum of best over + best under implied probs < 1.0
                if over_entries and under_entries:
                    def _to_implied(odds: int) -> float:
                        o = float(odds)
                        return abs(o) / (abs(o) + 100) if o < 0 else 100 / (o + 100)

                    best_over_val  = max(over_entries,  key=lambda x: x[1])[1]
                    best_under_val = max(under_entries, key=lambda x: x[1])[1]
                    impl_over  = _to_implied(best_over_val)
                    impl_under = _to_implied(best_under_val)
                    total_impl = impl_over + impl_under
                    if total_impl < 1.0:
                        arb_margin = (1.0 - total_impl) * 100  # guaranteed profit %
                        # Optimal stake split: bet proportional to 1/decimal on each side
                        # decimal = 1 + (odds/100) for positive, 1 + (100/|odds|) for negative
                        def _to_decimal(odds: int) -> float:
                            o = float(odds)
                            return 1 + o / 100 if o > 0 else 1 + 100 / abs(o)
                        dec_over  = _to_decimal(best_over_val)
                        dec_under = _to_decimal(best_under_val)
                        # Stake on over = 1/dec_over / (1/dec_over + 1/dec_under)
                        w_over  = (1 / dec_over)  / (1 / dec_over + 1 / dec_under)
                        w_under = (1 / dec_under) / (1 / dec_over + 1 / dec_under)
                        r["arb_margin"]       = round(arb_margin, 2)
                        r["arb_over_book"]    = max(over_entries,  key=lambda x: x[1])[0]
                        r["arb_under_book"]   = max(under_entries, key=lambda x: x[1])[0]
                        r["arb_over_odds"]    = best_over_val
                        r["arb_under_odds"]   = best_under_val
                        r["arb_over_stake"]   = round(w_over  * bankroll, 1)
                        r["arb_under_stake"]  = round(w_under * bankroll, 1)

                an_matched += 1

            print(f"[predict/an] matched {an_matched}/{len(all_recs)} predictions to ActionNetwork line shopping data")
        else:
            print(f"[predict/an] no AN prop odds for {game_date} — run ingest_actionnetwork_props.py first")
    except Exception as e:
        print(f"[predict/an] line shopping enrichment skipped: {e}")

    # Filter by min confidence and min career games
    all_recs = [
        r for r in all_recs
        if confidence_order.get(r["confidence"], 99) <= min_conf_rank
        and (r.get("career_games") or 0) >= args.min_career_games
    ]

    # If --ev-only, drop bets where we have odds but edge is negative or zero
    if getattr(args, "ev_only", False):
        all_recs = [
            r for r in all_recs
            if r.get("edge_pct") is None or r["edge_pct"] > 0
        ]

    # Apply min_edge filter (only to bets where we have market data)
    if min_edge and min_edge > 0:
        all_recs = [
            r for r in all_recs
            if r.get("edge_pct") is None or r["edge_pct"] >= min_edge
        ]

    # Sort: Kelly% descending (optimal bet size = best bet), then EV% as tiebreaker, then edge
    # Kelly already encodes both model probability AND odds quality simultaneously.
    # For bets with no Kelly (no market odds), fall back to edge% vs consensus.
    def _sort_key(r: dict) -> tuple:
        has_edge   = r.get("edge_pct") is not None
        kelly_val  = -(r.get("kelly_pct") or 0)       # negate: highest Kelly sorts first
        ev_val     = -(r.get("ev_per_100") or 0)       # tiebreaker: highest EV next
        edge_val   = -(r.get("edge_pct") or 0)         # fallback for no-odds bets
        conf_rank  = confidence_order[r["confidence"]]
        return (not has_edge, kelly_val, ev_val, edge_val, conf_rank, -r["final_prob"])

    all_recs.sort(key=_sort_key)

    # Enrich with live game status + final outcomes (today only)
    if game_date == date.today().isoformat():
        _enrich_bet_status(all_recs, game_date, verbose=True)

    # Build per-book odds snapshot for record keeping.
    # Merges AN scraper data (all books, over+under) with ev_calculator's all_books list.
    # Stored as {"draftkings": -115, "fanduel": +105, ...} — over/bet side only.
    # track_outcomes.py reads this to compute config-aware ROI later.
    for r in all_recs:
        book_odds: dict[str, int] = {}
        # AN scraper has the most comprehensive per-book coverage
        for entry in r.get("an_book_odds") or []:
            book = entry.get("book")
            odds = entry.get("over_odds")
            if book and odds is not None:
                book_odds[book] = int(odds)
        # ev_calculator's all_books fills in any gaps (e.g. books not in AN)
        for entry in r.get("all_books") or []:
            book = entry.get("book")
            odds = entry.get("odds")
            if book and odds is not None and book not in book_odds:
                book_odds[book] = int(odds)
        r["book_odds"] = book_odds

    # Tag each record with its recommendation tier before saving.
    # Both edge > 0 AND ev >= min_ev required for a ★ BET recommendation.
    # Positive edge alone (overpriced) or positive EV alone (soft book, model below consensus)
    # both land in ◇ WATCH — worth monitoring but not actionable until both conditions met.
    for r in all_recs:
        edge = r.get("edge_pct") or 0
        ev   = r.get("ev_per_100") or 0
        if edge > 0 and ev >= min_ev:
            r["recommendation"] = "bet"
        elif edge > 0 or ev >= min_ev:
            r["recommendation"] = "watch"
        else:
            r["recommendation"] = "skip"

    # Write JSON
    out_path = out_dir / f"predictions_{game_date}.json"
    out_path.write_text(json.dumps(all_recs, indent=2, default=str))
    print(f"[predict] wrote {len(all_recs)} predictions → {out_path}")

    _print_recommendations(all_recs, game_date, available_books=available_books, min_ev=min_ev, bankroll=bankroll)

    # --watch: keep refreshing box scores until all games finish
    if getattr(args, "watch", False) and game_date == date.today().isoformat():
        import time, os
        interval = args.watch_interval * 60
        while True:
            time.sleep(interval)
            still_live = _enrich_bet_status(all_recs, game_date, verbose=False)
            os.system("clear")
            now_str = datetime.now().strftime("%H:%M:%S")
            print(f"[watch] refreshed at {now_str}  (every {args.watch_interval}m — Ctrl+C to stop)\n")
            _print_recommendations(all_recs, game_date, available_books=available_books, min_ev=min_ev, bankroll=bankroll)
            if not still_live:
                print("[watch] all games final — stopping.\n")
                break


def _print_recommendations(recs: list[dict], game_date: str, available_books: list[str] | None = None, min_ev: float = 1.0, bankroll: float = 1000) -> None:
    if available_books is None:
        available_books = ["draftkings"]
    try:
        from ev_calculator import fmt_odds, fmt_ev, fmt_kelly, fmt_edge, prob_to_american
    except ImportError:
        def fmt_odds(o):  return str(o) if o else "N/A"   # type: ignore[misc]
        def fmt_ev(e):    return f"{e:+.2f}" if e else "N/A"   # type: ignore[misc]
        def fmt_kelly(k): return f"{k:.2f}%" if k else "--"   # type: ignore[misc]
        def fmt_edge(e):  return f"{e:+.1f}%" if e else "N/A"   # type: ignore[misc]
        def prob_to_american(p): return "N/A"   # type: ignore[misc]

    has_ev = any(r.get("edge_pct") is not None for r in recs)

    W = 120
    print(f"\n{'='*W}")
    print(f"  MLB PROP BET RECOMMENDATIONS — {game_date}")
    print(f"{'='*W}")

    # Deduplicate arbs: one entry per (player, prop_label) — same arb shows up across prop_keys
    _seen_arbs: set[tuple] = set()
    arb_bets: list[dict] = []
    for r in recs:
        if r.get("arb_margin") is not None:
            dedup_key = (r["player_name"], r.get("prop_label", ""), r["arb_over_book"], r["arb_under_book"])
            if dedup_key not in _seen_arbs:
                _seen_arbs.add(dedup_key)
                arb_bets.append(r)
    arb_bets.sort(key=lambda r: -(r.get("arb_margin") or 0))

    # Separate into display tiers.
    # ★ BET:       edge > 0 AND ev >= min_ev — model has real edge AND line beats fair value.
    # ◇ WATCH:     edge > 0 OR ev >= min_ev (but not both) — one condition met, monitor only.
    # ⊖ AVAILABLE: has market odds but neither condition met — reference only.
    pos_ev_bets = [r for r in recs
                   if r.get("edge_pct") is not None
                   and (r.get("edge_pct") or 0) > 0
                   and (r.get("ev_per_100") or 0) >= min_ev]
    juiced_bets = [r for r in recs
                   if r.get("edge_pct") is not None
                   and r not in pos_ev_bets
                   and ((r.get("edge_pct") or 0) > 0 or (r.get("ev_per_100") or 0) >= min_ev)]
    _remaining = [r for r in recs
                  if r.get("edge_pct") is not None
                  and r not in pos_ev_bets
                  and r not in juiced_bets]
    no_edge_has_odds = [r for r in _remaining if r.get("market_odds") is not None]
    no_edge_no_odds  = [r for r in _remaining if r.get("market_odds") is None]
    no_odds          = [r for r in recs if r.get("edge_pct") is None]
    no_edge          = _remaining  # kept for hidden count

    def _print_header(title: str) -> None:
        print(f"\n  ── {title} ──")
        if has_ev:
            print(f"  {'Conf':<6} {'Player':<22} {'Slot':<4} {'Prop':<12} "
                  f"{'Model%':>7} {'Fair%':>7} {'FairOdds':>9} {'Edge':>7} {'Odds':>7} "
                  f"{'EV%':>7} {'Kelly ($'+str(int(bankroll))+')':>12} {'Book':<14} {'Status':<10}")
            print(f"  {'─'*6} {'─'*22} {'─'*4} {'─'*12} "
                  f"{'─'*7} {'─'*7} {'─'*9} {'─'*7} {'─'*7} "
                  f"{'─'*7} {'─'*12} {'─'*14} {'─'*10}")
        else:
            print(f"  {'Conf':<6} {'Player':<22} {'Slot':<4} {'Prop':<12} "
                  f"{'Model%':>7} {'Base%':>7} {'L7':>6}  {'Status':<10}")
            print(f"  {'─'*6} {'─'*22} {'─'*4} {'─'*12} {'─'*7} {'─'*7} {'─'*6}  {'─'*10}")

    _BOOK_ABBREV: dict[str, str] = {
        "draftkings":   "DK",
        "fanduel":      "FD",
        "betmgm":       "MGM",
        "caesars":      "CZS",
        "bet365":       "365",
        "betrivers":    "RIV",
        "pointsbet":    "PB",
        "barstool":     "BAR",
        "fanatics":     "FAN",
        "espnbet":      "ESPN",
        "pinnacle":     "PIN",
        "williamhill":  "WH",
        "unibet":       "UNI",
        "bovada":       "BOV",
        "superbook":    "SBK",
        "hard_rock_bet":"HRB",
        "fliff":        "FLF",
    }

    _STATUS_BADGE = {
        "won":      "  WON ✓",
        "lost":     " LOST ✗",
        "live":     " LIVE ●",
        "final":    "  FINAL",   # final but outcome unknown (no stat data)
        "upcoming": "       ",
    }

    def _print_row(r: dict) -> None:
        conf_flag   = r["confidence"]
        prob_pct    = f"{r['final_prob']*100:.1f}%"
        is_pitcher  = r.get("prop_type") == "pitcher"
        batting_ord = r.get("batting_order")
        slot_str    = "SP" if is_pitcher else (f"#{batting_ord}" if batting_ord else " ?")
        prop_lbl    = r.get("prop_label", "")[:12]
        unconfirmed = not (r.get("lineup_confirmed") or 0)
        status      = r.get("bet_status", "")
        badge       = _STATUS_BADGE.get(status, "       ")
        actual_str  = (f" ({r['bet_actual']})" if r.get("bet_actual") is not None else "")

        if r.get("edge_pct") is not None:
            fair_prob = r.get("fair_prob")
            fair_pct  = f"{fair_prob*100:.1f}%" if fair_prob else "  N/A"
            fair_odds = prob_to_american(fair_prob) if fair_prob else "  N/A"
            edge_str  = fmt_edge(r.get("edge_pct"))
            odds_str  = fmt_odds(r.get("market_odds"))
            ev_str    = fmt_ev(r.get("ev_per_100"))
            kpct      = r.get("kelly_pct")
            kdollar   = f"~${(kpct/100)*bankroll:.0f}" if kpct else ""
            kel_str   = f"{fmt_kelly(kpct)} {kdollar}" if kdollar else fmt_kelly(kpct)
            book_str  = (r.get("best_book") or r.get("an_best_over_book") or "")[:14]
            ev_marker  = " ★" if (r.get("ev_per_100") or 0) >= min_ev else (" ◇" if (r.get("edge_pct") or 0) > 0 else "  ")
            unc_marker = "~" if unconfirmed else " "
            print(
                f"{ev_marker}[{conf_flag:<6}]{unc_marker}{r['player_name']:<22} {slot_str:<4} {prop_lbl:<12} "
                f"{prob_pct:>7} {fair_pct:>7} {fair_odds:>9} {edge_str:>7} {odds_str:>7} "
                f"{ev_str:>7} {kel_str:<12} {book_str:<14} {badge}{actual_str}"
            )
        else:
            base_pct   = f"{r['base_prob']*100:.1f}%"
            form_str   = f"{r['recent_form']:.2f}" if r.get("recent_form") is not None else "  N/A"
            unc_marker = "~" if unconfirmed else " "
            print(
                f"  [{conf_flag:<6}]{unc_marker}{r['player_name']:<22} {slot_str:<4} {prop_lbl:<12} "
                f"{prob_pct:>7} {base_pct:>7} {form_str:>6}  {badge}{actual_str}"
            )
        # Show line shopping row if AN data available
        an_books = r.get("an_book_odds", [])
        if an_books:
            best_over_bk  = r.get("an_best_over_book", "")
            best_under_bk = r.get("an_best_under_book", "")
            best_over     = r.get("an_best_over_odds")
            best_under    = r.get("an_best_under_odds")

            # Build per-book parts sorted best→worst over odds (available books only)
            over_parts = []
            for entry in sorted(an_books, key=lambda x: x.get("over_odds") or -9999, reverse=True):
                if entry["book"] not in available_books:
                    continue
                ov = entry.get("over_odds")
                if ov is None:
                    continue
                abbr   = _BOOK_ABBREV.get(entry["book"], entry["book"][:4].upper())
                marker = "★" if entry["book"] == best_over_bk else " "
                over_parts.append(f"{marker}{abbr}{ov:+d}")

            if over_parts:
                over_str  = "  ".join(over_parts)
                under_str = (f"  best u: {best_under:+d}@{_BOOK_ABBREV.get(best_under_bk, best_under_bk)}"
                             if best_under is not None else "")
                arb_tag   = (f"  ⚡ARB {r['arb_margin']:.2f}%" if r.get("arb_margin") is not None else "")
                print(f"           └ {over_str}{under_str}{arb_tag}")

    if arb_bets:
        print(f"\n  ── ⚡  ARBITRAGE OPPORTUNITIES ({len(arb_bets)}) — Guaranteed profit, bet BOTH sides ──")
        print(f"  {'Player':<22} {'Prop':<14} {'Over':>16} {'Under':>16} {'Margin':>8}  Stake split (per ${bankroll:,.0f})")
        print(f"  {'─'*22} {'─'*14} {'─'*16} {'─'*16} {'─'*8}  {'─'*30}")
        for r in arb_bets:
            ov_abbr  = _BOOK_ABBREV.get(r["arb_over_book"],  r["arb_over_book"][:4].upper())
            un_abbr  = _BOOK_ABBREV.get(r["arb_under_book"], r["arb_under_book"][:4].upper())
            ov_str   = f"★{ov_abbr} {r['arb_over_odds']:+d}"
            un_str   = f"★{un_abbr} {r['arb_under_odds']:+d}"
            margin   = f"{r['arb_margin']:.2f}%"
            split    = f"${r['arb_over_stake']:.0f} over ({ov_abbr}) / ${r['arb_under_stake']:.0f} under ({un_abbr})"
            print(f"  {r['player_name']:<22} {r.get('prop_label',''):<14} {ov_str:>16} {un_str:>16} {margin:>8}  {split}")
        print()

    if pos_ev_bets:
        _print_header(f"★  POSITIVE EV BETS ({len(pos_ev_bets)}) — Model edge AND line beats fair value — BET THESE")
        for r in pos_ev_bets:
            _print_row(r)

    if juiced_bets:
        _print_header(f"◇  MODEL EDGE, LINE TOO JUICED ({len(juiced_bets)}) — Model likes it but no book offers fair value — WATCH ONLY")
        for r in juiced_bets:
            _print_row(r)

    if no_edge_has_odds:
        no_edge_has_odds.sort(key=lambda r: (-(r.get("ev_per_100") or -9999), -(r.get("edge_pct") or -9999)))
        _print_header(f"⊖  AVAILABLE ON YOUR BOOKS — NO MODEL EDGE ({len(no_edge_has_odds)}) — Model probability ≤ fair value — reference only")
        for r in no_edge_has_odds:
            _print_row(r)

    # Summary
    print(f"\n{'─'*110}")
    if pos_ev_bets:
        total_ev  = sum(r.get("ev_per_100") or 0 for r in pos_ev_bets)
        avg_edge  = sum(r.get("edge_pct") or 0 for r in pos_ev_bets) / len(pos_ev_bets)
        print(f"  ★ {len(pos_ev_bets)} positive-EV bets | avg edge: {avg_edge:+.1f}% | avg EV: {total_ev/len(pos_ev_bets):+.1f}%")
        top = max(pos_ev_bets, key=lambda r: r.get("kelly_pct") or 0)
        if top.get("kelly_pct"):
            dollar_bet = (top["kelly_pct"] / 100) * bankroll
            print(f"  Top Kelly: {top['player_name']} {top.get('prop_label','')} "
                  f"— {top['kelly_pct']:.2f}% of bankroll "
                  f"(~${dollar_bet:.0f} on ${bankroll:,.0f} bankroll) at {fmt_odds(top.get('market_odds'))}")
    if juiced_bets:
        avg_edge_j = sum(r.get("edge_pct") or 0 for r in juiced_bets) / len(juiced_bets)
        print(f"  ◇ {len(juiced_bets)} model-edge-only bets (avg edge {avg_edge_j:+.1f}%) — vig exceeds edge, EV negative, do not bet")
    if no_edge_has_odds:
        print(f"  ⊖ {len(no_edge_has_odds)} available on your books but model probability ≤ fair value — reference only")
    if arb_bets:
        print(f"  ⚡ {len(arb_bets)} arb opportunities | best margin: {arb_bets[0]['arb_margin']:.2f}% ({arb_bets[0]['player_name']} {arb_bets[0].get('prop_label','')})")
    # Today's record (positive EV bets only)
    shown = pos_ev_bets
    n_won      = sum(1 for r in shown if r.get("bet_status") == "won")
    n_lost     = sum(1 for r in shown if r.get("bet_status") == "lost")
    n_live     = sum(1 for r in shown if r.get("bet_status") == "live")
    n_upcoming = sum(1 for r in shown if r.get("bet_status") in ("upcoming", None, ""))
    if n_won or n_lost or n_live:
        win_pct = f"  ({n_won/(n_won+n_lost)*100:.0f}% hit rate)" if (n_won + n_lost) > 0 else ""
        print(f"  Today's record (★ bets): {n_won} WON ✓ | {n_lost} LOST ✗ | {n_live} live | {n_upcoming} upcoming{win_pct}")
    n_unconfirmed = sum(1 for r in shown if not (r.get("lineup_confirmed") or 0))
    total_hidden  = len(no_edge_no_odds) + len(no_odds)
    print(f"  Showing {len(pos_ev_bets)} actionable bets + {len(juiced_bets)} watch-only + {len(no_edge_has_odds)} available-no-edge"
          f"  ({n_unconfirmed} ~ lineup not yet confirmed)  |  {total_hidden} predictions hidden (no market odds)")
    print(f"{'='*110}\n")


if __name__ == "__main__":
    main()
