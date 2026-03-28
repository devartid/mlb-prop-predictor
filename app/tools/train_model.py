"""
train_model.py
==============
Trains one Gradient Boosting classifier per supported prop type using
historical game data from DuckDB.

Feature set
-----------
  Batter models: career rates, lagged rolling averages, park factors,
                 weather, opponent quality, handedness, age/injury context
  Pitcher models: career rates, lagged rolling averages, park factors,
                  weather, opponent quality, age/injury context

Anti-leakage design
-------------------
The rolling-average columns in feat_player_game_props (hits_avg_3, etc.)
are computed INCLUDING the current game.  This script applies LAG(1) over
the per-player game sequence before using them as features, so the model
only sees information that was knowable BEFORE the game started.

Model artifacts
---------------
  data/models/model_{prop_key}.joblib   — trained sklearn Pipeline
  data/models/calibration_{prop_key}.json — per-bucket calibration report

Walk-forward backtest mode
--------------------------
  --train-through-season 2020   trains on 2016-2020, evaluates on 2021+
  This simulates how the model would have performed had it been deployed
  in 2021 without any future data — the proper way to measure prediction quality.

Usage
-----
  python tools/train_model.py                          # train all props
  python tools/train_model.py --prop-keys hit_1plus k_3plus
  python tools/train_model.py --test-season 2024      # hold out 2024
  python tools/train_model.py --train-through-season 2020  # walk-forward backtest
"""
from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import joblib
except ImportError:
    from sklearn.externals import joblib  # older sklearn fallback

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Prop registry
# Format: prop_key → (table, outcome_col)
# ---------------------------------------------------------------------------

BATTER_PROPS: dict[str, tuple[str, str]] = {
    "hit_1plus":      ("feat_player_game_props",  "hit_1_plus"),
    "hit_2plus":      ("feat_player_game_props",  "hit_2_plus"),
    "hit_3plus":      ("feat_player_game_props",  "hit_3_plus"),
    "singles_1plus":  ("feat_player_game_props",  "singles_1_plus"),
    "singles_2plus":  ("feat_player_game_props",  "singles_2_plus"),
    "doubles_1plus":  ("feat_player_game_props",  "doubles_1_plus"),
    "triples_1plus":  ("feat_player_game_props",  "triples_1_plus"),
    "tb_2plus":       ("feat_player_game_props",  "total_bases_2_plus"),
    "tb_3plus":       ("feat_player_game_props",  "total_bases_3_plus"),
    "tb_4plus":       ("feat_player_game_props",  "total_bases_4_plus"),
    "hr_1plus":       ("feat_player_game_props",  "home_runs_1_plus"),
    "hr_2plus":       ("feat_player_game_props",  "home_runs_2_plus"),
    "bb_1plus":       ("feat_player_game_props",  "walks_1_plus"),
    "bb_2plus":       ("feat_player_game_props",  "walks_2_plus"),
    "k_1plus":        ("feat_player_game_props",  "batter_strikeouts_1_plus"),
    "k_2plus":        ("feat_player_game_props",  "batter_strikeouts_2_plus"),
    "sb_1plus":       ("feat_player_game_props",  "sb_1_plus"),
    "runs_1plus":     ("feat_player_game_props",  "runs_1_plus"),
    "runs_2plus":     ("feat_player_game_props",  "runs_2_plus"),
    "hrr_2plus":      ("feat_player_game_props",  "hrr_2_plus"),
    "hrr_3plus":      ("feat_player_game_props",  "hrr_3_plus"),
    "hrr_4plus":      ("feat_player_game_props",  "hrr_4_plus"),
}

PITCHER_PROPS: dict[str, tuple[str, str]] = {
    "k_3plus":     ("feat_pitcher_game_props", "strikeouts_3_plus"),
    "k_4plus":     ("feat_pitcher_game_props", "strikeouts_4_plus"),
    "k_5plus":     ("feat_pitcher_game_props", "strikeouts_5_plus"),
    "k_6plus":     ("feat_pitcher_game_props", "strikeouts_6_plus"),
    "k_7plus":     ("feat_pitcher_game_props", "strikeouts_7_plus"),
    "outs_12plus": ("feat_pitcher_game_props", "outs_12_plus"),
    "outs_15plus": ("feat_pitcher_game_props", "outs_15_plus"),
    "outs_18plus": ("feat_pitcher_game_props", "outs_18_plus"),
    "outs_21plus": ("feat_pitcher_game_props", "outs_21_plus"),
}

ALL_PROPS = {**BATTER_PROPS, **PITCHER_PROPS}


# ---------------------------------------------------------------------------
# SQL builders
# ---------------------------------------------------------------------------

_BATTER_FEATURE_SQL = """
WITH ranked AS (
    SELECT
        p.player_id,
        p.game_id,
        p.game_date,
        CAST(SUBSTR(p.game_date, 1, 4) AS INTEGER) AS season,
        CAST(SUBSTR(p.game_date, 6, 2) AS INTEGER) AS game_month,
        p.{outcome_col}                              AS outcome,
        p.at_bats,
        p.hits,
        p.home_runs,
        p.total_bases,
        p.is_postseason,
        -- Lag features computed via window (hits_l1 etc. not pre-stored in table)
        COALESCE(LAG(p.hits,       1) OVER w, 0) AS hits_l1,
        COALESCE(LAG(p.hits,       2) OVER w, 0) AS hits_l2,
        COALESCE(LAG(p.hits,       3) OVER w, 0) AS hits_l3,
        COALESCE(LAG(p.home_runs,  1) OVER w, 0) AS hr_l1,
        COALESCE(LAG(p.total_bases,1) OVER w, 0) AS tb_l1,
        COALESCE(p.no_hit_prev_1, 0)    AS no_hit_prev_1,
        COALESCE(p.no_hit_prev_2, 0)    AS no_hit_prev_2,
        COALESCE(p.no_hit_prev_3, 0)    AS no_hit_prev_3,
        COALESCE(p.no_hr_prev_2, 0)     AS no_hr_prev_2,
        -- Rolling averages including current game → apply LAG to prevent leakage
        LAG(p.hits_avg_3,  1) OVER w    AS hits_avg_3_prior,
        LAG(p.hits_avg_5,  1) OVER w    AS hits_avg_5_prior,
        LAG(p.tb_avg_3,    1) OVER w    AS tb_avg_3_prior,
        LAG(p.tb_avg_5,    1) OVER w    AS tb_avg_5_prior,
        LAG(p.hr_avg_10,   1) OVER w    AS hr_avg_10_prior,
        -- Context from feat_matchup_context
        COALESCE(mc.is_home,            0)   AS is_home,
        COALESCE(mc.hr_factor,        100)   AS hr_factor,
        COALESCE(mc.run_factor,       100)   AS run_factor,
        COALESCE(mc.hr_factor_for_batter, 100) AS hr_factor_for_batter,
        mc.temp_f,
        mc.wind_speed_mph,
        COALESCE(mc.weather_is_factor,  0)   AS weather_is_factor,
        COALESCE(mc.opp_weak_defense,   0)   AS opp_weak_defense,
        COALESCE(mc.day_night,          0)   AS is_night_game,
        -- Platoon advantage: batter hand vs opposing starter hand
        CASE
            WHEN mc.batter_hand = 'L' AND mc.opp_starter_hand = 'R' THEN 1
            WHEN mc.batter_hand = 'R' AND mc.opp_starter_hand = 'L' THEN 1
            WHEN mc.batter_hand = 'S' THEN 1
            ELSE 0
        END                                  AS platoon_advantage,
        -- Career rates
        COALESCE(cr.pct_hit_1plus,   0.25)  AS career_hit_rate,
        COALESCE(cr.pct_hr_1plus,    0.04)  AS career_hr_rate,
        COALESCE(cr.pct_bb_1plus,    0.09)  AS career_bb_rate,
        COALESCE(cr.career_iso,      0.150) AS career_iso,
        COALESCE(cr.career_woba,     0.320) AS career_woba,
        COALESCE(cr.career_k_pct,    0.21)  AS career_k_pct,
        COALESCE(cr.career_bb_pct,   0.08)  AS career_bb_pct,
        COALESCE(cr.career_swstr_pct,0.115) AS career_swstr_pct,
        COALESCE(cr.avg_hits_pg,     0.75)  AS career_avg_hits_pg,
        COALESCE(cr.avg_hr_pg,       0.04)  AS career_avg_hr_pg,
        COALESCE(cr.avg_tb_pg,       1.0)   AS career_avg_tb_pg,
        COALESCE(cr.latest_age,      28)    AS player_age,
        COALESCE(cr.had_major_injury_last_season, 0) AS had_major_injury,
        COALESCE(cr.age_curve_factor, 0.0)  AS age_curve_factor,
        -- Phase 3: positive hot-streak indicators (LAG'd = no leakage)
        CAST(COALESCE(LAG(p.hits,       1) OVER w >= 1, FALSE) AS INTEGER) AS hit_prev_1,
        CAST(
            COALESCE(LAG(p.hits, 1) OVER w >= 1, FALSE)
            AND COALESCE(LAG(p.hits, 2) OVER w >= 1, FALSE)
            AS INTEGER
        )                                                                    AS hit_prev_2,
        CAST(COALESCE(LAG(p.home_runs,  1) OVER w >= 1, FALSE) AS INTEGER) AS hr_prev_1,
        -- Phase 4a: head-to-head vs today's opposing starter
        COALESCE(h2h.h2h_ba,     cr.pct_hit_1plus * 0.8) AS h2h_ba,
        COALESCE(h2h.h2h_k_rate, cr.career_k_pct)        AS h2h_k_rate,
        COALESCE(h2h.h2h_games,  0)                       AS h2h_games,
        COALESCE(h2h.h2h_ab,     0)                       AS h2h_ab,
        -- Phase 2: predicted plate appearances for this slot/game-total/opp-K combo
        COALESCE(pa_tbl.avg_pa, 3.5) AS predicted_pa,
        -- Phase 4c: additional advanced career stats
        COALESCE(cr.career_barrel_pct, 0.065) AS career_barrel_pct,
        COALESCE(cr.career_xwoba,      0.315) AS career_xwoba,
        -- Sportsbook implied probability from historical prop odds (if available)
        po.book_implied_prob,
        -- ESPN BET game-level market signals
        eo.over_under                                AS game_total,
        eo.home_win_implied_prob,
        -- Platoon splits vs today's starter hand (granular vs binary platoon_advantage flag)
        COALESCE(bps.avg,     0.260) AS plat_avg,
        COALESCE(bps.slg,     0.400) AS plat_slg,
        COALESCE(bps.hr_rate, 0.040) AS plat_hr_rate,
        COALESCE(bps.k_rate,  0.220) AS plat_k_rate,
        -- Opposing starter's splits vs today's batter hand
        COALESCE(pps.k_per_9, 8.5)   AS sp_plat_k_per_9,
        COALESCE(pps.era,     4.00)  AS sp_plat_era,
        COALESCE(pps.whip,    1.25)  AS sp_plat_whip,
        -- Batter career stats vs today's opponent franchise
        COALESCE(bvt.avg,     0.260) AS vs_team_avg,
        COALESCE(bvt.slg,     0.400) AS vs_team_slg,
        COALESCE(bvt.hr_rate, 0.040) AS vs_team_hr_rate,
        COALESCE(bvt.k_rate,  0.220) AS vs_team_k_rate,
        -- Rolling 7/15-game windows (LAGged to prevent leakage)
        LAG(ra.hits_pg_7,  1) OVER w                       AS hits_pg_7_prior,
        LAG(ra.hr_pg_7,    1) OVER w                       AS hr_pg_7_prior,
        LAG(ra.tb_pg_7,    1) OVER w                       AS tb_pg_7_prior,
        LAG(ra.hits_pg_15, 1) OVER w                       AS hits_pg_15_prior,
        LAG(CAST(ra.hit_games_l7 AS DOUBLE), 1) OVER w     AS hit_games_l7_prior,
        -- Solar glare impact (batter, day games)
        COALESCE(sol.delta_hit_high_vs_low_glare, 0.0)     AS delta_hit_glare,
        -- Opponent bullpen quality (available relievers for this game)
        COALESCE(opp_bp.avg_bullpen_k_rate,  0.220)        AS opp_bullpen_k_rate,
        COALESCE(opp_bp.avg_bullpen_fatigue, 0.150)        AS opp_bullpen_fatigue,
        -- Player-specific conditional streak probabilities
        COALESCE(cp_cold.conditional_probability, COALESCE(cr.pct_hit_1plus, 0.25)) AS cond_p_hit_cold,
        COALESCE(cp_hot.conditional_probability,  COALESCE(cr.pct_hit_1plus, 0.25)) AS cond_p_hit_hot,
        -- Home/away performance splits (personalized, vs binary is_home flag)
        COALESCE(ha.hits_pg,  COALESCE(cr.avg_hits_pg,  0.75)) AS ha_hits_pg,
        COALESCE(ha.hr_rate,  COALESCE(cr.pct_hr_1plus, 0.04)) AS ha_hr_rate,
        COALESCE(ha.avg,      0.260)                            AS ha_avg
    FROM feat_player_game_props p
    LEFT JOIN feat_matchup_context mc
        ON p.game_id = mc.game_id AND p.player_id = mc.player_id
    LEFT JOIN feat_career_batter_prop_rates cr
        ON p.player_id = cr.player_id
    -- Phase 4a: head-to-head vs opposing starting pitcher
    LEFT JOIN (
        SELECT
            game_id,
            team_id   AS pitching_team_id,
            player_id AS pitcher_id
        FROM feat_pitcher_game_props
        WHERE innings_pitched >= 3
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY game_id, team_id ORDER BY innings_pitched DESC
        ) = 1
    ) sp ON sp.game_id = p.game_id AND sp.pitching_team_id != p.team_id
    LEFT JOIN feat_batter_vs_pitcher h2h
        ON h2h.batter_id  = p.player_id
        AND h2h.pitcher_id = sp.pitcher_id
    -- Opposing starter career rates (needed for pa_tbl opp_k_bucket)
    LEFT JOIN feat_career_pitcher_prop_rates sp_cr
        ON sp_cr.player_id = sp.pitcher_id
    -- ESPN BET game-level: totals + implied win probability from moneyline
    LEFT JOIN (
        SELECT
            mlb_game_id,
            over_under,
            CASE
                WHEN home_ml < 0 THEN CAST(ABS(home_ml) AS DOUBLE) / (ABS(home_ml) + 100.0)
                WHEN home_ml > 0 THEN 100.0 / (home_ml + 100.0)
                ELSE NULL
            END AS home_win_implied_prob
        FROM fact_espn_game_odds
        WHERE mlb_game_id IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (PARTITION BY mlb_game_id ORDER BY provider_id) = 1
    ) eo ON p.game_id = eo.mlb_game_id
    -- Phase 2: predicted PA lookup
    -- batting_order in feat_player_game_props is 100/200/.../900; feat_predicted_pa uses 1-9
    LEFT JOIN feat_predicted_pa pa_tbl
        ON pa_tbl.batting_order = CAST(FLOOR(p.batting_order / 100) AS INTEGER)
        AND pa_tbl.game_total_bucket = CASE
            WHEN eo.over_under < 7.5  THEN 'low'
            WHEN eo.over_under < 9.0  THEN 'medium'
            WHEN eo.over_under IS NOT NULL THEN 'high'
            ELSE 'medium'
        END
        AND pa_tbl.opp_k_bucket = CASE
            WHEN sp_cr.career_k_pct < 0.21 THEN 'low_k'
            WHEN sp_cr.career_k_pct < 0.26 THEN 'mid_k'
            ELSE 'high_k'
        END
    -- Join historical prop odds via player name + game date (best effort)
    LEFT JOIN (
        SELECT DISTINCT
            lower(player_name) AS player_name_lower,
            game_date,
            market,
            book_implied_prob
        FROM fact_historical_prop_odds
        WHERE book_implied_prob IS NOT NULL
    ) po ON lower(p.player_name) = po.player_name_lower
         AND p.game_date = po.game_date
    -- Batter platoon splits vs today's starter hand
    LEFT JOIN feat_batter_platoon_splits bps
        ON bps.player_id = p.player_id
        AND bps.vs_pitcher_hand = mc.opp_starter_hand
    -- Opposing starter's splits vs today's batter hand
    LEFT JOIN feat_pitcher_platoon_splits pps
        ON pps.player_id = sp.pitcher_id
        AND pps.vs_batter_hand = mc.batter_hand
    -- Batter career stats vs today's opponent franchise
    LEFT JOIN feat_batter_vs_team bvt
        ON bvt.player_id = p.player_id
        AND bvt.opponent_team_id = sp.pitching_team_id
    -- Batter rolling window averages (7/15/30-game windows)
    LEFT JOIN feat_player_rolling_averages ra
        ON ra.player_id = p.player_id
        AND ra.game_id = p.game_id
    -- Batter solar glare career splits
    LEFT JOIN feat_batter_solar_splits sol
        ON sol.player_id = p.player_id
    -- Opponent bullpen quality (available relievers for this game)
    LEFT JOIN (
        SELECT
            game_id,
            team_id,
            AVG(career_k_rate)                      AS avg_bullpen_k_rate,
            AVG(CAST(high_workload_flag AS DOUBLE))  AS avg_bullpen_fatigue
        FROM feat_bullpen_profile
        WHERE likely_available = 1
        GROUP BY game_id, team_id
    ) opp_bp ON opp_bp.game_id = p.game_id AND opp_bp.team_id = sp.pitching_team_id
    -- Conditional probability: hit rate given cold streak (bounce-back signal)
    LEFT JOIN (
        SELECT player_id, conditional_probability
        FROM cond_prob_common
        WHERE event_name = 'hit_1plus' AND condition_name = 'no_hit_prev_2'
    ) cp_cold ON cp_cold.player_id = p.player_id
    -- Conditional probability: hit rate given hot streak (continuation signal)
    LEFT JOIN (
        SELECT player_id, conditional_probability
        FROM cond_prob_common
        WHERE event_name = 'hit_1plus' AND condition_name = 'hit_prev_2'
    ) cp_hot ON cp_hot.player_id = p.player_id
    -- Home/away performance splits
    LEFT JOIN feat_home_away_splits ha
        ON ha.player_id = p.player_id
        AND ha.is_home = CASE WHEN mc.is_home = 1 THEN TRUE ELSE FALSE END
    WHERE p.{outcome_col} IS NOT NULL
      AND p.at_bats > 0
    WINDOW w AS (PARTITION BY p.player_id ORDER BY p.game_date, p.game_id)
)
SELECT * FROM ranked
-- After LAG, first row per player has NULLs for lagged rolling cols — exclude
WHERE hits_avg_3_prior IS NOT NULL
"""

_PITCHER_FEATURE_SQL = """
WITH ranked AS (
    SELECT
        p.player_id,
        p.game_id,
        p.game_date,
        CAST(SUBSTR(p.game_date, 1, 4) AS INTEGER) AS season,
        CAST(SUBSTR(p.game_date, 6, 2) AS INTEGER) AS game_month,
        p.{outcome_col}                              AS outcome,
        p.innings_pitched,
        p.outs_recorded,
        p.strikeouts,
        p.pitches,
        p.batters_faced,
        COALESCE(p.rest_days, 5)                    AS rest_days,
        COALESCE(p.k_l1, 0)                         AS k_l1,
        -- Rolling averages including current → LAG for leakage safety
        LAG(p.k_avg_3, 1) OVER w                    AS k_avg_3_prior,
        LAG(p.k_avg_5, 1) OVER w                    AS k_avg_5_prior,
        -- Context
        COALESCE(mc.is_home,          0)            AS is_home,
        COALESCE(mc.hr_factor,      100)            AS hr_factor,
        COALESCE(mc.run_factor,     100)            AS run_factor,
        mc.temp_f,
        mc.wind_speed_mph,
        COALESCE(mc.weather_is_factor, 0)           AS weather_is_factor,
        COALESCE(mc.day_night,         0)           AS is_night_game,
        -- Phase 3: positive K-streak indicators
        CAST(COALESCE(LAG(p.strikeouts, 1) OVER w >= 5, FALSE) AS INTEGER) AS k5_prev_1,
        CAST(
            COALESCE(LAG(p.strikeouts, 1) OVER w >= 5, FALSE)
            AND COALESCE(LAG(p.strikeouts, 2) OVER w >= 5, FALSE)
            AS INTEGER
        )                                                                    AS k5_prev_2,
        -- Phase 4b: workload/fatigue
        COALESCE(wl.pitches_last_start,  90)  AS pitches_last_start,
        COALESCE(wl.ip_last_3_starts,    18)  AS ip_last_3_starts,
        COALESCE(wl.pitches_season_ytd,   0)  AS pitches_season_ytd,
        -- Phase 4d: opposing lineup K-rate (how strikeout-prone is this offense?)
        COALESCE(opp_k.opp_team_avg_k_allowed, 5.5) AS opp_team_k_rate,
        -- Career rates
        COALESCE(cr.pct_k_3plus, 0.30)             AS career_k3_rate,
        COALESCE(cr.pct_k_5plus, 0.45)             AS career_k5_rate,
        COALESCE(cr.pct_k_6plus, 0.30)             AS career_k6_rate,
        COALESCE(cr.avg_k_pg,        4.5)   AS career_avg_k_pg,
        COALESCE(cr.career_k_pct,   0.22)  AS career_k_pct,
        COALESCE(cr.career_swstr_pct,0.115)AS career_swstr_pct,
        COALESCE(cr.career_bb_pct,  0.08)  AS career_bb_pct,
        COALESCE(cr.latest_age,  28)               AS player_age,
        COALESCE(cr.had_major_injury_last_season, 0) AS had_major_injury,
        COALESCE(cr.age_curve_factor, 0.0)         AS age_curve_factor,
        -- ESPN BET game-level signals
        eo.over_under                              AS game_total,
        eo.home_win_implied_prob,
        -- Rolling 10-start K/game window and recent IP pacing (LAGged)
        LAG(pra.k_pg_10, 1) OVER w                AS k_pg_10_prior,
        LAG(pra.ip_pg_3,  1) OVER w               AS ip_pg_3_prior,
        -- Pitcher career stats vs today's opponent franchise
        COALESCE(pvt.k_per_9, 8.0)                AS vs_team_k_per_9,
        COALESCE(pvt.era,     4.00)               AS vs_team_era,
        -- Solar glare impact on pitcher (day games)
        COALESCE(psol.delta_k_high_vs_low_glare, 0.0) AS delta_k_glare_pitcher
    FROM feat_pitcher_game_props p
    LEFT JOIN (
        SELECT * FROM feat_matchup_context WHERE player_id IS NOT NULL
    ) mc ON p.game_id = mc.game_id AND p.player_id = mc.player_id
    LEFT JOIN feat_career_pitcher_prop_rates cr
        ON p.player_id = cr.player_id
    -- Phase 4b: workload features
    LEFT JOIN feat_pitcher_workload wl
        ON wl.game_id = p.game_id AND wl.player_id = p.player_id
    -- Phase 4d: opposing lineup K-rate
    LEFT JOIN feat_opp_lineup_k_rate opp_k
        ON opp_k.opponent_team_id = p.opponent_team_id
    LEFT JOIN (
        SELECT
            mlb_game_id,
            over_under,
            CASE
                WHEN home_ml < 0 THEN CAST(ABS(home_ml) AS DOUBLE) / (ABS(home_ml) + 100.0)
                WHEN home_ml > 0 THEN 100.0 / (home_ml + 100.0)
                ELSE NULL
            END AS home_win_implied_prob
        FROM fact_espn_game_odds
        WHERE mlb_game_id IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (PARTITION BY mlb_game_id ORDER BY provider_id) = 1
    ) eo ON p.game_id = eo.mlb_game_id
    -- Pitcher rolling averages (10-start window)
    LEFT JOIN feat_pitcher_rolling_averages pra
        ON pra.player_id = p.player_id
        AND pra.game_id = p.game_id
    -- Pitcher career stats vs today's opponent franchise
    LEFT JOIN feat_pitcher_vs_team pvt
        ON pvt.player_id = p.player_id
        AND pvt.opponent_team_id = p.opponent_team_id
    -- Pitcher solar glare splits
    LEFT JOIN feat_pitcher_solar_splits psol
        ON psol.player_id = p.player_id
    WHERE p.{outcome_col} IS NOT NULL
      AND p.outs_recorded >= 3
    WINDOW w AS (PARTITION BY p.player_id ORDER BY p.game_date, p.game_id)
)
SELECT * FROM ranked
WHERE k_avg_3_prior IS NOT NULL
"""


def _build_query(prop_key: str, outcome_col: str, is_pitcher: bool, **_kwargs) -> str:
    template = _PITCHER_FEATURE_SQL if is_pitcher else _BATTER_FEATURE_SQL
    return template.format(outcome_col=outcome_col)


# ---------------------------------------------------------------------------
# Feature column lists
# ---------------------------------------------------------------------------

BATTER_FEATURE_COLS = [
    # Core game context
    "at_bats", "is_postseason",
    # Lagged per-game stats (no leakage)
    "hits_l1", "hits_l2", "hits_l3", "hr_l1", "tb_l1",
    # Cold streak flags (existing)
    "no_hit_prev_1", "no_hit_prev_2", "no_hit_prev_3", "no_hr_prev_2",
    # Phase 3: positive hot-streak indicators
    "hit_prev_1", "hit_prev_2", "hr_prev_1",
    # Rolling averages (prior games only)
    "hits_avg_3_prior", "hits_avg_5_prior",
    "tb_avg_3_prior", "tb_avg_5_prior", "hr_avg_10_prior",
    # Game environment
    "is_home", "hr_factor", "run_factor", "hr_factor_for_batter",
    "temp_f", "wind_speed_mph", "weather_is_factor",
    "opp_weak_defense", "is_night_game", "platoon_advantage",
    # Career rates
    "career_hit_rate", "career_hr_rate", "career_bb_rate",
    "career_iso", "career_woba", "career_k_pct", "career_bb_pct", "career_swstr_pct",
    "career_avg_hits_pg", "career_avg_hr_pg", "career_avg_tb_pg",
    # Phase 4c: additional advanced stats
    "career_barrel_pct", "career_xwoba",
    # Age/injury
    "player_age", "had_major_injury", "age_curve_factor",
    "game_month",
    # Phase 4a: head-to-head vs today's starter
    "h2h_ba", "h2h_k_rate", "h2h_games", "h2h_ab",
    # Phase 2: expected plate appearances
    "predicted_pa",
    # Sportsbook signals
    "book_implied_prob",       # player-level prop odds (strongest single feature)
    "game_total",              # ESPN BET over/under (run environment proxy)
    "home_win_implied_prob",   # ESPN BET ML-derived home win prob
    # Platoon splits vs today's starter hand (granular rates, not just binary flag)
    "plat_avg", "plat_slg", "plat_hr_rate", "plat_k_rate",
    # Opposing starter's splits vs batter hand
    "sp_plat_k_per_9", "sp_plat_era", "sp_plat_whip",
    # Batter career stats vs today's opponent franchise
    "vs_team_avg", "vs_team_slg", "vs_team_hr_rate", "vs_team_k_rate",
    # Rolling 7/15-game windows (richer recency signal beyond 3/5/10-game)
    "hits_pg_7_prior", "hr_pg_7_prior", "tb_pg_7_prior",
    "hits_pg_15_prior", "hit_games_l7_prior",
    # Solar glare impact (day games)
    "delta_hit_glare",
    # Opponent bullpen quality
    "opp_bullpen_k_rate", "opp_bullpen_fatigue",
    # Player-specific conditional streak probabilities
    "cond_p_hit_cold", "cond_p_hit_hot",
    # Home/away performance splits (personalized, not just park factor)
    "ha_hits_pg", "ha_hr_rate", "ha_avg",
]

PITCHER_FEATURE_COLS = [
    # Core
    "rest_days", "k_l1",
    "k_avg_3_prior", "k_avg_5_prior",
    # Phase 3: positive K-streak
    "k5_prev_1", "k5_prev_2",
    # Phase 4b: workload/fatigue
    "pitches_last_start", "ip_last_3_starts", "pitches_season_ytd",
    # Phase 4d: opposing lineup K-rate
    "opp_team_k_rate",
    # Game environment
    "is_home", "hr_factor", "run_factor",
    "temp_f", "wind_speed_mph", "weather_is_factor", "is_night_game",
    # Career rates
    "career_k3_rate", "career_k5_rate", "career_k6_rate",
    "career_avg_k_pg", "career_k_pct", "career_swstr_pct", "career_bb_pct",
    # Age/injury
    "player_age", "had_major_injury", "age_curve_factor",
    "game_month",
    # Sportsbook signals
    "book_implied_prob",
    "game_total",
    "home_win_implied_prob",
    # Rolling 10-start window and recent IP pacing
    "k_pg_10_prior", "ip_pg_3_prior",
    # Pitcher career stats vs today's opponent franchise
    "vs_team_k_per_9", "vs_team_era",
    # Solar glare impact (day games)
    "delta_k_glare_pitcher",
]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _build_pipeline() -> Pipeline:
    """sklearn Pipeline: impute → scale → GBM."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("model",  GradientBoostingClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=30,
            random_state=42,
        )),
    ])


def _calibration_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Bin predictions and compute actual hit rate per bin."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    report = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        actual = float(y_true[mask].mean())
        predicted = float(y_prob[mask].mean())
        report.append({
            "bin_low": round(lo, 2),
            "bin_high": round(hi, 2),
            "n": n,
            "actual_rate": round(actual, 4),
            "predicted_rate": round(predicted, 4),
            "calibration_error": round(abs(actual - predicted), 4),
        })
    return report


def train_prop(
    prop_key: str,
    conn: duckdb.DuckDBPyConnection,
    models_dir: Path,
    min_samples: int,
    test_season: int | None,
    train_through_season: int | None = None,
) -> dict[str, Any] | None:
    """Train one model for prop_key.  Returns a metrics dict or None."""
    is_pitcher = prop_key in PITCHER_PROPS
    prop_table, outcome_col = ALL_PROPS[prop_key]
    feature_cols = PITCHER_FEATURE_COLS if is_pitcher else BATTER_FEATURE_COLS

    sql = _build_query(prop_key, outcome_col, is_pitcher)

    try:
        df = conn.execute(sql).fetchdf()
    except Exception as e:
        print(f"  [{prop_key}] query failed: {e}")
        return None

    if df.empty:
        print(f"  [{prop_key}] no data — run build-db and build-features first")
        return None

    n_total = len(df)
    if n_total < min_samples:
        print(f"  [{prop_key}] only {n_total} rows (need {min_samples}) — skipping")
        return None

    # Walk-forward: use train_through_season as the train cutoff, next season as test
    # NOTE: do NOT filter df before splitting — the test season must remain in df
    if train_through_season is not None:
        if test_season is None:
            test_season = train_through_season + 1
        train_df = df[df["season"] <= train_through_season].copy()
        test_df  = df[df["season"] == test_season].copy()
        if len(train_df) < min_samples:
            print(f"  [{prop_key}] insufficient data through {train_through_season}")
            return None
    else:
        # Determine test season automatically (hold out latest full season)
        if test_season is None:
            max_season = int(df["season"].max())
            season_counts = df["season"].value_counts()
            prev_season_count = season_counts.get(max_season - 1, 0)
            max_season_count  = season_counts.get(max_season, 0)
            if max_season_count > 0.4 * prev_season_count:
                test_season = max_season
            else:
                test_season = max_season - 1
        train_df = df[df["season"] < test_season].copy()
        test_df  = df[df["season"] == test_season].copy()

    if len(train_df) < min_samples:
        print(f"  [{prop_key}] insufficient training rows ({len(train_df)}) after season split")
        return None

    # Features and targets
    # Only keep columns that exist in the dataframe
    available_cols = [c for c in feature_cols if c in df.columns]
    X_train = train_df[available_cols].values.astype(float)
    y_train = train_df["outcome"].values.astype(int)

    pipe = _build_pipeline()
    pipe.fit(X_train, y_train)

    metrics: dict[str, Any] = {
        "prop_key": prop_key,
        "prop_type": "pitcher" if is_pitcher else "batter",
        "n_train": len(train_df),
        "n_test":  len(test_df),
        "test_season": test_season,
        "feature_cols": available_cols,
    }

    # Evaluate on test set
    if len(test_df) > 50:
        X_test = test_df[available_cols].values.astype(float)
        y_test = test_df["outcome"].values.astype(int)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics["test_auc"]    = round(float(roc_auc_score(y_test, y_prob)), 4)
        metrics["test_logloss"] = round(float(log_loss(y_test, y_prob)), 4)
        metrics["test_brier"]  = round(float(brier_score_loss(y_test, y_prob)), 4)
        metrics["test_hit_rate"] = round(float(y_test.mean()), 4)
        metrics["test_calibration"] = _calibration_report(y_test, y_prob)

        # Feature importance
        gbm = pipe.named_steps["model"]
        fi = sorted(
            zip(available_cols, gbm.feature_importances_),
            key=lambda x: -x[1],
        )[:15]
        metrics["top_features"] = [{"col": c, "importance": round(float(v), 5)} for c, v in fi]

        print(
            f"  [{prop_key}] train={len(train_df):,} test={len(test_df):,} "
            f"AUC={metrics['test_auc']:.4f} LogLoss={metrics['test_logloss']:.4f}"
        )
    else:
        print(f"  [{prop_key}] train={len(train_df):,} (test season too small to evaluate)")

    # Save model
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"model_{prop_key}.joblib"
    joblib.dump(pipe, str(model_path))

    cal_path = models_dir / f"calibration_{prop_key}.json"
    cal_path.write_text(json.dumps(metrics, indent=2, default=str))

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ML prop-bet models")
    p.add_argument("--db-path", default="data/baseball.duckdb")
    p.add_argument("--models-dir", default="data/models")
    p.add_argument("--min-samples", type=int, default=500,
                   help="Min rows required per prop before training (default: 500)")
    p.add_argument("--test-season", type=int, default=None,
                   help="Hold out this season for evaluation (default: auto-select latest full season)")
    p.add_argument("--train-through-season", type=int, default=None,
                   help="Walk-forward mode: only train on seasons UP TO and INCLUDING this year. "
                        "E.g. --train-through-season 2020 trains on 2016-2020, evaluates on 2021+. "
                        "Simulates predicting future seasons without leaking future data.")
    p.add_argument("--prop-keys", nargs="+", default=None,
                   help="Only train these prop keys (default: all)")
    p.add_argument("--auto-retrain-threshold", type=int, default=None,
                   help="Only retrain if at least N new outcome rows since last training "
                        "(used by auto_update.py for self-teaching loop)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path
    models_dir = root / args.models_dir
    # Walk-forward mode: save to a separate subdirectory so production models are untouched
    if getattr(args, "train_through_season", None):
        models_dir = models_dir / f"walkforward_{args.train_through_season}"

    if not db_path.exists():
        print(f"[train] DB not found: {db_path}")
        print("[train] Run: python tools/run_pipeline.py build-db && python tools/run_pipeline.py build-features")
        return

    prop_keys = args.prop_keys or list(ALL_PROPS.keys())
    unknown = [k for k in prop_keys if k not in ALL_PROPS]
    if unknown:
        print(f"[train] Unknown prop keys: {unknown}")
        print(f"[train] Valid keys: {list(ALL_PROPS.keys())}")
        return

    conn = duckdb.connect(str(db_path))

    # Ensure optional tables exist so JOINs don't fail (they'll just return NULLs)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fact_historical_prop_odds (
            player_name      VARCHAR,
            game_date        VARCHAR,
            market           VARCHAR,
            book_implied_prob DOUBLE
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fact_espn_game_odds (
            mlb_game_id         INTEGER,
            home_ml             INTEGER,
            over_under          DOUBLE,
            provider_id         TEXT
        )
    """)

    # Auto-retrain threshold: skip if not enough new outcomes since last run
    if args.auto_retrain_threshold:
        try:
            # Check timestamp of most recent model file
            newest_model = max(
                (models_dir.glob("model_*.joblib")),
                key=lambda p: p.stat().st_mtime,
                default=None,
            ) if models_dir.exists() else None

            if newest_model:
                import os as _os
                last_train_ts = newest_model.stat().st_mtime
                last_train_dt = datetime.fromtimestamp(last_train_ts).isoformat()
                # Count new outcomes since last training
                try:
                    new_count = conn.execute(
                        "SELECT count(*) FROM fact_prediction_outcomes WHERE recorded_at > ?",
                        [last_train_dt],
                    ).fetchone()[0]
                    if new_count < args.auto_retrain_threshold:
                        print(f"[train] Only {new_count} new outcomes since last training "
                              f"(threshold: {args.auto_retrain_threshold}). Skipping retrain.")
                        conn.close()
                        return
                    print(f"[train] {new_count} new outcomes → retraining")
                except Exception:
                    pass  # table doesn't exist yet, proceed with training
        except Exception:
            pass

    # Walk-forward mode: cap training data at a specific season
    if args.train_through_season:
        print(f"[train] Walk-forward mode: training through {args.train_through_season} season")
        # Override test_season to be the year after train_through_season
        if args.test_season is None:
            args.test_season = args.train_through_season + 1

    results = []
    for pk in prop_keys:
        print(f"\n[train] Training {pk} ...")
        r = train_prop(pk, conn, models_dir, args.min_samples, args.test_season,
                       train_through_season=getattr(args, "train_through_season", None))
        if r:
            results.append(r)

    conn.close()

    print(f"\n[train] Done — {len(results)}/{len(prop_keys)} models trained → {models_dir}/")

    if results:
        # Print summary table
        print(f"\n{'Prop':<14} {'Train':>7} {'Test':>6} {'AUC':>6} {'LogLoss':>8}")
        print("-" * 46)
        for r in results:
            auc  = r.get("test_auc", "—")
            ll   = r.get("test_logloss", "—")
            print(
                f"{r['prop_key']:<14} {r['n_train']:>7,} {r['n_test']:>6,} "
                f"{auc!s:>6} {ll!s:>8}"
            )


if __name__ == "__main__":
    main()
