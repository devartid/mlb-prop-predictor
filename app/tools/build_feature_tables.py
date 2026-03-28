from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build feature and matchup tables for modeling")
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    with duckdb.connect(str(db_path)) as conn:

        # Ensure support tables exist so joins succeed even before ingest scripts run
        conn.execute(
            """
            create table if not exists dim_handedness (
                player_id    integer primary key,
                full_name    text,
                bat_side     text,
                pitch_hand   text,
                updated_date text
            )
            """
        )
        conn.execute(
            """
            create table if not exists dim_park_factors (
                team_id                integer primary key,
                team_abbr              text,
                park_name              text,
                lat                    double,
                lon                    double,
                is_indoor              integer,
                hr_factor              integer,
                run_factor             integer,
                handedness_hr_factor_l integer,
                handedness_hr_factor_r integer
            )
            """
        )
        conn.execute(
            """
            create table if not exists fact_game_weather (
                game_id          integer primary key,
                game_date        text,
                home_team_id     integer,
                is_indoor        integer,
                temp_f           double,
                wind_speed_mph   double,
                wind_dir_deg     double,
                wind_dir_label   text,
                precipitation_in double,
                weather_source   text
            )
            """
        )
        conn.execute(
            """
            create table if not exists dim_park_dimensions (
                team_id               integer primary key,
                team_abbr             text,
                park_name             text,
                city                  text,
                state                 text,
                dist_lf               integer,
                dist_lcf              integer,
                dist_cf               integer,
                dist_rcf              integer,
                dist_rf               integer,
                wall_height_lf        integer,
                wall_height_cf        integer,
                wall_height_rf        integer,
                altitude_ft           integer,
                altitude_carry_factor double,
                surface               text,
                roof_type             text,
                built_year            integer,
                dimensions_note       text
            )
            """
        )
        conn.execute(
            """
            create table if not exists season_player_fielding (
                season               integer,
                player_name          text,
                team                 text,
                fangraphs_id         text,
                age                  double,
                position             text,
                games                double,
                games_started        double,
                innings              double,
                assists              double,
                errors               double,
                fielding_errors      double,
                throwing_errors      double,
                double_plays         double,
                drs                  double,
                uzr                  double,
                uzr_150              double,
                def_runs             double,
                oaa                  double,
                arm                  double,
                range_runs           double,
                error_runs           double,
                rdrs                 double,
                dpr                  double,
                source               text,
                position_season_rank double,
                def_tier             text
            )
            """
        )
        conn.execute(
            """
            create table if not exists fact_game_metadata (
                game_id                   integer,
                game_date                 text,
                venue_id                  integer,
                venue_name                text,
                day_night                 text,
                game_type                 text,
                attendance                integer,
                game_duration             text,
                official_weather_condition text,
                official_temp_f           integer,
                official_wind             text,
                weather_delay             integer,
                postponed                 integer
            )
            """
        )

        conn.execute(
            """
            create table if not exists fact_player_injury_events (
                event_id               integer,
                event_date             text,
                player_id              integer,
                player_name            text,
                team_id                integer,
                team_name              text,
                event_kind             text,
                transaction_type_code  text,
                transaction_type_desc  text,
                description            text,
                il_days                integer,
                injury_text            text,
                source                 text
            )
            """
        )

        conn.execute(
            """
            create or replace table feat_player_game_props as
            with base as (
                select
                    b.*,
                    try_cast(b.game_date as date) as game_date_d,
                    cast(coalesce(b.hits, 0) as integer) as hits_i,
                    cast(coalesce(b.doubles, 0) as integer) as doubles_i,
                    cast(coalesce(b.triples, 0) as integer) as triples_i,
                    cast(coalesce(b.home_runs, 0) as integer) as home_runs_i,
                    cast(coalesce(b.walks, 0) as integer) as walks_i,
                    cast(coalesce(b.strikeouts, 0) as integer) as strikeouts_i,
                    cast(coalesce(b.rbi, 0) as integer) as rbi_i,
                    cast(coalesce(b.at_bats, 0) as integer) as at_bats_i,
                    cast(coalesce(b.stolen_bases, 0) as integer) as sb_i,
                    cast(coalesce(b.runs, 0) as integer) as runs_i,
                    -- Postseason flag: F=Wild Card, D=Division, L=Championship, W=World Series
                    case when cast(gm.game_type as varchar) in ('F','D','L','W') then 1 else 0 end as is_postseason
                from fact_player_game_batting b
                left join fact_game_metadata gm on b.game_id = gm.game_id
                where b.player_id is not null
                -- Keep only the most-active appearance for a player in a game
                -- (edge case: Danny Jansen 2024-06-26 appeared in boxscore for both teams)
                qualify row_number() over (partition by b.player_id, b.game_id order by coalesce(b.at_bats, 0) desc) = 1
            ),
            enriched as (
                select
                    *,
                    (hits_i - doubles_i - triples_i - home_runs_i) as singles_i,
                    (hits_i + doubles_i + (2 * triples_i) + (3 * home_runs_i)) as total_bases_i,
                    -- Hits + Runs + RBI (combo prop common on DraftKings/FanDuel)
                    (hits_i + runs_i + rbi_i) as hrr_i,
                    lag(hits_i, 1) over w as hits_l1,
                    lag(hits_i, 2) over w as hits_l2,
                    lag(hits_i, 3) over w as hits_l3,
                    lag(hits_i, 4) over w as hits_l4,
                    lag(hits_i, 5) over w as hits_l5,
                    lag(home_runs_i, 1) over w as hr_l1,
                    lag(home_runs_i, 2) over w as hr_l2,
                    lag(total_bases_i, 1) over w as tb_l1,
                    lag(total_bases_i, 2) over w as tb_l2,
                    lag(total_bases_i, 3) over w as tb_l3,
                    avg(hits_i) over (w rows between 2 preceding and current row) as hits_avg_3,
                    avg(hits_i) over (w rows between 4 preceding and current row) as hits_avg_5,
                    avg(total_bases_i) over (w rows between 2 preceding and current row) as tb_avg_3,
                    avg(total_bases_i) over (w rows between 4 preceding and current row) as tb_avg_5,
                    avg(home_runs_i) over (w rows between 9 preceding and current row) as hr_avg_10
                from base
                window w as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id)
            )
            select
                game_id,
                game_date,
                game_date_d,
                team_id,
                is_home,
                player_id,
                player_name,
                batting_order,
                position,
                at_bats_i as at_bats,
                hits_i as hits,
                doubles_i as doubles,
                triples_i as triples,
                home_runs_i as home_runs,
                rbi_i as rbi,
                walks_i as walks,
                strikeouts_i as strikeouts,
                singles_i as singles,
                sb_i as stolen_bases,
                runs_i as runs,
                total_bases_i as total_bases,
                hrr_i as hits_runs_rbi,
                case when hits_i >= 1 then 1 else 0 end as hit_1_plus,
                case when hits_i >= 2 then 1 else 0 end as hit_2_plus,
                case when hits_i >= 3 then 1 else 0 end as hit_3_plus,
                case when hits_i >= 4 then 1 else 0 end as hit_4_plus,
                case when total_bases_i >= 2 then 1 else 0 end as total_bases_2_plus,
                case when total_bases_i >= 3 then 1 else 0 end as total_bases_3_plus,
                case when total_bases_i >= 4 then 1 else 0 end as total_bases_4_plus,
                case when doubles_i >= 1 then 1 else 0 end as doubles_1_plus,
                case when triples_i >= 1 then 1 else 0 end as triples_1_plus,
                case when home_runs_i >= 1 then 1 else 0 end as home_runs_1_plus,
                case when home_runs_i >= 2 then 1 else 0 end as home_runs_2_plus,
                case when walks_i >= 1 then 1 else 0 end as walks_1_plus,
                case when walks_i >= 2 then 1 else 0 end as walks_2_plus,
                case when strikeouts_i >= 1 then 1 else 0 end as batter_strikeouts_1_plus,
                case when strikeouts_i >= 2 then 1 else 0 end as batter_strikeouts_2_plus,
                -- New prop types: singles, stolen bases, runs scored, H+R+RBI combo
                case when singles_i >= 1 then 1 else 0 end as singles_1_plus,
                case when singles_i >= 2 then 1 else 0 end as singles_2_plus,
                case when sb_i >= 1 then 1 else 0 end as sb_1_plus,
                case when runs_i >= 1 then 1 else 0 end as runs_1_plus,
                case when runs_i >= 2 then 1 else 0 end as runs_2_plus,
                case when hrr_i >= 2 then 1 else 0 end as hrr_2_plus,
                case when hrr_i >= 3 then 1 else 0 end as hrr_3_plus,
                case when hrr_i >= 4 then 1 else 0 end as hrr_4_plus,
                case when hrr_i >= 5 then 1 else 0 end as hrr_5_plus,
                case when coalesce(hits_l1, 0) = 0 then 1 else 0 end as no_hit_prev_1,
                case when coalesce(hits_l1, 0) = 0 and coalesce(hits_l2, 0) = 0 then 1 else 0 end as no_hit_prev_2,
                case when coalesce(hits_l1, 0) = 0 and coalesce(hits_l2, 0) = 0 and coalesce(hits_l3, 0) = 0 then 1 else 0 end as no_hit_prev_3,
                case when coalesce(hr_l1, 0) = 0 and coalesce(hr_l2, 0) = 0 then 1 else 0 end as no_hr_prev_2,
                hits_avg_3,
                hits_avg_5,
                tb_avg_3,
                tb_avg_5,
                hr_avg_10,
                is_postseason
            from enriched
            """
        )

        conn.execute(
            """
            create or replace table feat_pitcher_game_props as
            with base as (
                select
                    p.*,
                    try_cast(p.game_date as date) as game_date_d,
                    cast(coalesce(p.strikeouts, 0) as integer) as strikeouts_i,
                    cast(coalesce(p.walks, 0) as integer) as walks_i,
                    cast(coalesce(p.hits_allowed, 0) as integer) as hits_allowed_i,
                    cast(coalesce(p.earned_runs, 0) as integer) as earned_runs_i,
                    cast(coalesce(p.pitches, 0) as integer) as pitches_i,
                    cast(coalesce(p.batters_faced, 0) as integer) as batters_faced_i,
                    cast(coalesce(p.innings_pitched, 0) as double) as innings_pitched_f,
                    tg.opponent_team_id,
                    tg.opponent_team_name,
                    dh.pitch_hand as pitcher_hand
                from fact_player_game_pitching p
                left join fact_team_game tg
                    on tg.game_id = p.game_id and tg.team_id = p.team_id
                left join dim_handedness dh
                    on dh.player_id = p.player_id
                where p.player_id is not null
            ),
            enriched as (
                select
                    *,
                    cast(floor(innings_pitched_f) * 3 + round((innings_pitched_f - floor(innings_pitched_f)) * 10) as integer) as outs_recorded,
                    lag(game_date_d, 1) over w as prev_game_date,
                    lag(strikeouts_i, 1) over w as k_l1,
                    avg(strikeouts_i) over (w rows between 2 preceding and current row) as k_avg_3,
                    avg(strikeouts_i) over (w rows between 4 preceding and current row) as k_avg_5
                from base
                window w as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id)
            )
            select
                game_id,
                game_date,
                game_date_d,
                team_id,
                is_home,
                player_id,
                player_name,
                position,
                opponent_team_id,
                opponent_team_name,
                pitcher_hand,
                innings_pitched_f as innings_pitched,
                outs_recorded,
                strikeouts_i as strikeouts,
                walks_i as walks,
                hits_allowed_i as hits_allowed,
                cast(coalesce(home_runs_allowed, 0) as integer) as home_runs_allowed,
                earned_runs_i as earned_runs,
                pitches_i as pitches,
                batters_faced_i as batters_faced,
                case when strikeouts_i >= 1 then 1 else 0 end as strikeouts_1_plus,
                case when strikeouts_i >= 3 then 1 else 0 end as strikeouts_3_plus,
                case when strikeouts_i >= 4 then 1 else 0 end as strikeouts_4_plus,
                case when strikeouts_i >= 5 then 1 else 0 end as strikeouts_5_plus,
                case when strikeouts_i >= 6 then 1 else 0 end as strikeouts_6_plus,
                case when strikeouts_i >= 7 then 1 else 0 end as strikeouts_7_plus,
                case when strikeouts_i >= 8 then 1 else 0 end as strikeouts_8_plus,
                case when strikeouts_i >= 9 then 1 else 0 end as strikeouts_9_plus,
                case when outs_recorded >= 12 then 1 else 0 end as outs_12_plus,
                case when outs_recorded >= 15 then 1 else 0 end as outs_15_plus,
                case when outs_recorded >= 18 then 1 else 0 end as outs_18_plus,
                case when outs_recorded >= 21 then 1 else 0 end as outs_21_plus,
                -- hits allowed props
                case when hits_allowed_i >= 1 then 1 else 0 end as hits_allowed_1_plus,
                case when hits_allowed_i >= 4 then 1 else 0 end as hits_allowed_4_plus,
                case when hits_allowed_i >= 6 then 1 else 0 end as hits_allowed_6_plus,
                -- walks allowed props
                case when walks_i >= 1 then 1 else 0 end as walks_allowed_1_plus,
                case when walks_i >= 2 then 1 else 0 end as walks_allowed_2_plus,
                case when walks_i >= 3 then 1 else 0 end as walks_allowed_3_plus,
                -- earned runs props
                case when earned_runs_i >= 1 then 1 else 0 end as earned_runs_1_plus,
                case when earned_runs_i >= 2 then 1 else 0 end as earned_runs_2_plus,
                case when earned_runs_i >= 3 then 1 else 0 end as earned_runs_3_plus,
                case
                    when prev_game_date is null then null
                    else datediff('day', prev_game_date, game_date_d)
                end as rest_days,
                k_avg_3,
                k_avg_5,
                k_l1
            from enriched
            """
        )

        conn.execute(
            """
            create or replace table feat_team_pitching_usage as
            select
                game_id,
                game_date,
                try_cast(game_date as date) as game_date_d,
                team_id,
                count(*) as pitchers_used,
                sum(case when coalesce(innings_pitched, 0) < 3 then 1 else 0 end) as relievers_used,
                sum(coalesce(pitches, 0)) as total_pitch_count,
                avg(rest_days) as avg_pitcher_rest_days,
                min(rest_days) as min_pitcher_rest_days,
                max(rest_days) as max_pitcher_rest_days,
                sum(strikeouts) as team_pitching_strikeouts,
                sum(walks) as team_pitching_walks,
                sum(hits_allowed) as team_hits_allowed
            from feat_pitcher_game_props
            group by 1,2,3,4
            """
        )

        # ------------------------------------------------------------------ #
        # feat_bullpen_profile — per-pitcher per-game bullpen profile        #
        # Tracks role, recent workload, fatigue, and availability status.    #
        # ------------------------------------------------------------------ #
        conn.execute(
            """
            create or replace table feat_bullpen_profile as
            with pitcher_games as (
                select
                    p.player_id,
                    p.player_name,
                    p.team_id,
                    p.game_id,
                    p.game_date_d,
                    p.innings_pitched,
                    p.pitches,
                    p.strikeouts,
                    p.walks,
                    p.earned_runs,
                    p.batters_faced,
                    p.rest_days,
                    -- Role classification: starters typically go 4+ innings
                    case
                        when p.innings_pitched >= 4            then 'starter'
                        when p.innings_pitched >= 1            then 'reliever'
                        when p.batters_faced   >= 1            then 'mop_up'
                        else                                        'unknown'
                    end as game_role
                from feat_pitcher_game_props p
                where p.player_id is not null
            ),
            -- Lifetime role profile per pitcher
            pitcher_profile as (
                select
                    player_id,
                    player_name,
                    count(*)                                                          as total_appearances,
                    round(avg(innings_pitched), 2)                                    as avg_innings,
                    sum(case when game_role = 'starter'  then 1 else 0 end)           as career_starts,
                    sum(case when game_role = 'reliever' then 1 else 0 end)           as career_relief_apps,
                    round(avg(cast(strikeouts as double) / nullif(batters_faced, 0)), 4) as career_k_rate,
                    -- Closer profile: no starts, average <= 1.2 innings per appearance
                    case
                        when sum(case when game_role = 'starter' then 1 else 0 end) = 0
                         and avg(innings_pitched) <= 1.2 then 1
                        else 0
                    end as is_closer_profile
                from pitcher_games
                group by 1, 2
            ),
            -- Rolling 3-day pitching workload per pitcher per game
            rolling_workload as (
                select
                    pg.player_id,
                    pg.game_id,
                    pg.game_date_d,
                    coalesce(sum(pg2.pitches), 0)   as pitches_last_3d,
                    count(pg2.game_id)               as apps_last_3d
                from pitcher_games pg
                left join pitcher_games pg2
                    on  pg.player_id   = pg2.player_id
                    and pg2.game_date_d >= pg.game_date_d - interval '3 days'
                    and pg2.game_date_d <  pg.game_date_d
                group by 1, 2, 3
            )
            select
                pg.player_id,
                pg.player_name,
                pg.team_id,
                pg.game_id,
                pg.game_date_d,
                pg.game_role,
                pg.innings_pitched,
                pg.pitches,
                pg.strikeouts,
                pg.earned_runs,
                pg.batters_faced,
                pg.rest_days,
                pp.total_appearances,
                pp.avg_innings          as career_avg_innings,
                pp.career_starts,
                pp.career_relief_apps,
                pp.career_k_rate,
                pp.is_closer_profile,
                rw.pitches_last_3d,
                rw.apps_last_3d,
                -- Availability heuristic:
                --   available if rest >= 1 full day AND recent workload is not excessive
                case
                    when pg.rest_days is null                                 then 1
                    when pg.rest_days >= 1
                     and coalesce(rw.pitches_last_3d, 0) < 60               then 1
                    else 0
                end as likely_available,
                -- High-workload flag (threw heavily in last 3 days)
                case when coalesce(rw.pitches_last_3d, 0) >= 45 then 1 else 0 end as high_workload_flag
            from pitcher_games pg
            left join pitcher_profile pp  on pg.player_id = pp.player_id
            left join rolling_workload rw on pg.player_id = rw.player_id
                                         and pg.game_id   = rw.game_id
            """
        )

        # Ensure solar columns exist on fact_game_weather (added by ingest-weather;
        # may be absent if weather has not been ingested yet — default to NULL).
        _solar_cols = [
            ("sun_alt_start_deg", "DOUBLE"), ("sun_az_start_deg", "DOUBLE"),
            ("sun_alt_mid_deg", "DOUBLE"),   ("sun_az_mid_deg", "DOUBLE"),
            ("sun_alt_end_deg", "DOUBLE"),   ("sun_az_end_deg", "DOUBLE"),
            ("sun_glare_lhb_start", "DOUBLE"),   ("sun_glare_rhb_start", "DOUBLE"),
            ("sun_glare_lhb_peak", "DOUBLE"),    ("sun_glare_rhb_peak", "DOUBLE"),
            ("sun_glare_pitcher_start", "DOUBLE"), ("sun_glare_pitcher_peak", "DOUBLE"),
            ("sun_glare_lhb_early_avg", "DOUBLE"), ("sun_glare_lhb_mid_avg", "DOUBLE"),
            ("sun_glare_lhb_late_avg", "DOUBLE"),  ("sun_glare_rhb_early_avg", "DOUBLE"),
            ("sun_glare_rhb_mid_avg", "DOUBLE"),   ("sun_glare_rhb_late_avg", "DOUBLE"),
            ("sun_glare_pitcher_early_avg", "DOUBLE"), ("sun_glare_pitcher_mid_avg", "DOUBLE"),
            ("sun_glare_pitcher_late_avg", "DOUBLE"), ("sun_daylight_fraction", "DOUBLE"),
            ("sun_transition_delta", "DOUBLE"),    ("sun_estimated_start_time", "VARCHAR"),
            ("sun_time_source", "VARCHAR"),
        ]
        for col, dtype in _solar_cols:
            try:
                conn.execute(f"ALTER TABLE fact_game_weather ADD COLUMN IF NOT EXISTS {col} {dtype}")
            except Exception:
                pass  # column may already exist

        # ------------------------------------------------------------------ #
        # feat_matchup_context — enriched with handedness, park, weather      #
        # ------------------------------------------------------------------ #
        conn.execute(
            """
            create or replace table feat_matchup_context as
            -- Identify each team's starting pitcher per game
            with opp_starters as (
                select
                    game_id,
                    team_id,
                    player_id as starter_player_id,
                    player_name as starter_name,
                    innings_pitched as starter_ip,
                    pitches as starter_pitches,
                    strikeouts as starter_strikeouts
                from (
                    select
                        game_id,
                        team_id,
                        player_id,
                        player_name,
                        innings_pitched,
                        pitches,
                        strikeouts,
                        row_number() over (
                            partition by game_id, team_id
                            order by innings_pitched desc, batters_faced desc
                        ) as rn
                    from feat_pitcher_game_props
                    where player_id is not null
                )
                where rn = 1
            ),
            -- Home team for each game (used for park factor / dimension lookup)
            home_teams as (
                select game_id, team_id as home_team_id
                from fact_team_game
                where is_home = 1
            ),
            -- Opponent season fielding: for each game, look up the fielding
            -- defensive rankings from season_player_fielding for the game's
            -- season (using batting season year for the fielding lookup)
            -- Team-aggregated def_runs by position — gives avg defensive quality
            -- of the fielders that batter will face
            opp_team_defense as (
                select
                    tg.game_id,
                    tg.team_id,
                    round(avg(case when spf.position in ('1B') then spf.def_runs end), 2) as opp_def_1b,
                    round(avg(case when spf.position in ('2B') then spf.def_runs end), 2) as opp_def_2b,
                    round(avg(case when spf.position in ('3B') then spf.def_runs end), 2) as opp_def_3b,
                    round(avg(case when spf.position in ('SS') then spf.def_runs end), 2) as opp_def_ss,
                    round(avg(case when spf.position in ('LF') then spf.def_runs end), 2) as opp_def_lf,
                    round(avg(case when spf.position in ('CF') then spf.def_runs end), 2) as opp_def_cf,
                    round(avg(case when spf.position in ('RF') then spf.def_runs end), 2) as opp_def_rf,
                    round(avg(spf.def_runs), 2) as opp_avg_def_runs,
                    -- Overall team defensive quality: positive = above avg (fewer hits)
                    -- Negative = below avg (more hits expected)
                    round(sum(spf.def_runs), 2) as opp_total_def_runs
                from fact_team_game tg
                join season_player_fielding spf
                    on spf.team = (
                        select dt.team_name from dim_teams dt where dt.team_id = tg.team_id LIMIT 1
                    )
                    -- Match by season year extracted from game_date
                    and spf.season = cast(substr(coalesce(cast(tg.game_date as varchar), '0'), 1, 4) as integer)
                where tg.game_date is not null
                group by 1, 2
            )
            select
                b.game_id,
                b.game_date,
                b.game_date_d,
                b.player_id,
                b.player_name,
                b.team_id,
                b.is_home,
                b.batting_order,
                b.position,
                b.at_bats,
                b.hits,
                b.singles,
                b.doubles,
                b.triples,
                b.total_bases,
                b.home_runs,
                b.rbi,
                b.walks,
                b.strikeouts,
                b.hit_1_plus,
                b.hit_2_plus,
                b.hit_3_plus,
                b.hit_4_plus,
                b.total_bases_2_plus,
                b.total_bases_3_plus,
                b.total_bases_4_plus,
                b.home_runs_1_plus,
                b.home_runs_2_plus,
                b.doubles_1_plus,
                b.triples_1_plus,
                b.walks_1_plus,
                b.walks_2_plus,
                b.batter_strikeouts_1_plus,
                b.batter_strikeouts_2_plus,
                b.singles_1_plus,
                b.singles_2_plus,
                b.sb_1_plus,
                b.runs_1_plus,
                b.runs_2_plus,
                b.hrr_2_plus,
                b.hrr_3_plus,
                b.hrr_4_plus,
                b.hrr_5_plus,
                b.no_hit_prev_1,
                b.no_hit_prev_2,
                b.no_hit_prev_3,
                b.no_hr_prev_2,
                b.hits_avg_3,
                b.hits_avg_5,
                b.tb_avg_3,
                b.tb_avg_5,
                b.hr_avg_10,
                -- ---- Handedness ----------------------------------------
                dh_bat.bat_side                                  as batter_hand,
                opp_s.starter_name                               as opp_starter_name,
                opp_s.starter_ip                                 as opp_starter_ip,
                opp_s.starter_pitches                            as opp_starter_pitches,
                opp_s.starter_strikeouts                         as opp_starter_strikeouts,
                dh_pit.pitch_hand                                as opp_starter_hand,
                case
                    when dh_bat.bat_side = 'S'                                  then 1
                    when dh_bat.bat_side = 'L' and dh_pit.pitch_hand = 'R'     then 1
                    when dh_bat.bat_side = 'R' and dh_pit.pitch_hand = 'L'     then 1
                    else 0
                end                                              as platoon_advantage,
                -- ---- Opponent pitching context -------------------------
                tg.opponent_team_id,
                tg.opponent_team_name,
                opp.pitchers_used            as opp_pitchers_used,
                opp.relievers_used           as opp_relievers_used,
                opp.total_pitch_count        as opp_total_pitch_count,
                opp.avg_pitcher_rest_days    as opp_avg_pitcher_rest_days,
                opp.min_pitcher_rest_days    as opp_min_pitcher_rest_days,
                opp.max_pitcher_rest_days    as opp_max_pitcher_rest_days,
                opp.team_pitching_strikeouts as opp_team_pitching_strikeouts,
                opp.team_pitching_walks      as opp_team_pitching_walks,
                opp.team_hits_allowed        as opp_team_hits_allowed,
                -- ---- Opponent fielding defense -------------------------
                otd.opp_def_1b,
                otd.opp_def_2b,
                otd.opp_def_3b,
                otd.opp_def_ss,
                otd.opp_def_lf,
                otd.opp_def_cf,
                otd.opp_def_rf,
                otd.opp_avg_def_runs,
                otd.opp_total_def_runs,
                -- Below-avg defense flag: negative total def_runs means batters
                -- face a defensively weak team → slight hit probability boost
                case when coalesce(otd.opp_total_def_runs, 0) < -5 then 1 else 0 end as opp_weak_defense,
                -- ---- Game result context --------------------------------
                tg.runs           as team_runs_scored,
                tg.hits           as team_hits,
                tg.errors         as team_errors,
                tg.left_on_base   as team_lob,
                -- ---- Game metadata (day/night, weather delay) ----------
                gm.day_night,
                gm.game_type,
                gm.attendance,
                gm.official_weather_condition,
                gm.official_temp_f,
                gm.official_wind,
                coalesce(gm.weather_delay, 0) as weather_delay,
                coalesce(gm.postponed, 0)     as postponed,
                -- ---- Park factors (home team's ballpark) ---------------
                ht.home_team_id                                  as game_home_team_id,
                pf.park_name,
                pf.is_indoor,
                pf.hr_factor,
                pf.run_factor,
                case
                    when dh_bat.bat_side = 'L' then pf.handedness_hr_factor_l
                    when dh_bat.bat_side = 'R' then pf.handedness_hr_factor_r
                    else pf.hr_factor
                end                                              as hr_factor_for_batter,
                -- ---- Park dimensions -----------------------------------
                pd.dist_lf,
                pd.dist_lcf,
                pd.dist_cf,
                pd.dist_rcf,
                pd.dist_rf,
                pd.wall_height_lf,
                pd.wall_height_cf,
                pd.wall_height_rf,
                pd.altitude_ft,
                pd.altitude_carry_factor,
                pd.surface,
                pd.roof_type,
                -- ---- Weather (outdoor parks only) ----------------------
                gw.temp_f,
                gw.wind_speed_mph,
                gw.wind_dir_deg,
                gw.wind_dir_label,
                gw.precipitation_in,
                gw.weather_source,
                -- ---- Solar geometry / glare ---------------------------
                gw.sun_alt_start_deg,
                gw.sun_az_start_deg,
                gw.sun_alt_mid_deg,
                gw.sun_az_mid_deg,
                gw.sun_alt_end_deg,
                gw.sun_az_end_deg,
                gw.sun_glare_lhb_start,
                gw.sun_glare_rhb_start,
                gw.sun_glare_lhb_peak,
                gw.sun_glare_rhb_peak,
                gw.sun_glare_pitcher_start,
                gw.sun_glare_pitcher_peak,
                gw.sun_glare_lhb_early_avg,
                gw.sun_glare_lhb_mid_avg,
                gw.sun_glare_lhb_late_avg,
                gw.sun_glare_rhb_early_avg,
                gw.sun_glare_rhb_mid_avg,
                gw.sun_glare_rhb_late_avg,
                gw.sun_glare_pitcher_early_avg,
                gw.sun_glare_pitcher_mid_avg,
                gw.sun_glare_pitcher_late_avg,
                gw.sun_daylight_fraction,
                gw.sun_transition_delta,
                gw.sun_estimated_start_time,
                gw.sun_time_source,
                -- ---- Weather usability flag ----------------------------
                -- Only use weather as a predictor if game was NOT delayed/postponed
                -- and park is outdoor
                case
                    when coalesce(gm.weather_delay, 0) = 1 then 0
                    when coalesce(gm.postponed, 0) = 1     then 0
                    when coalesce(pf.is_indoor, 0) = 1     then 0
                    when gw.temp_f is not null              then 1
                    else 0
                end                                              as weather_is_factor
            from feat_player_game_props b
            join fact_team_game tg
              on b.game_id = tg.game_id and b.team_id = tg.team_id
            left join feat_team_pitching_usage opp
              on tg.game_id = opp.game_id and tg.opponent_team_id = opp.team_id
            -- Opposing starting pitcher
            left join opp_starters opp_s
              on tg.game_id = opp_s.game_id and tg.opponent_team_id = opp_s.team_id
            -- Batter handedness
            left join dim_handedness dh_bat
              on b.player_id = dh_bat.player_id
            -- Starter handedness
            left join dim_handedness dh_pit
              on opp_s.starter_player_id = dh_pit.player_id
            -- Park factors (keyed to home team)
            left join home_teams ht
              on b.game_id = ht.game_id
            left join dim_park_factors pf
              on ht.home_team_id = pf.team_id
            -- Park dimensions (keyed to home team)
            left join dim_park_dimensions pd
              on ht.home_team_id = pd.team_id
            -- Opponent fielding defense
            left join opp_team_defense otd
              on tg.game_id = otd.game_id and tg.opponent_team_id = otd.team_id
            -- Weather
            left join fact_game_weather gw
              on b.game_id = gw.game_id
            -- Game metadata
            left join fact_game_metadata gm
              on b.game_id = gm.game_id
            """
        )

        conn.execute(
            """
            create or replace table cond_prob_common as
            with events as (
                select
                    player_id,
                    player_name,
                    game_date_d,
                    hit_1_plus,
                    hit_2_plus,
                    home_runs_1_plus,
                    total_bases_2_plus,
                    no_hit_prev_2,
                    no_hit_prev_3,
                    no_hr_prev_2
                from feat_player_game_props
                where player_id is not null
            ),
            agg as (
                select
                    player_id,
                    player_name,
                    'hit_1_plus' as event_name,
                    'no_hit_prev_2' as condition_name,
                    sum(case when no_hit_prev_2 = 1 then 1 else 0 end) as sample_size,
                    sum(case when no_hit_prev_2 = 1 and hit_1_plus = 1 then 1 else 0 end) as successes
                from events
                group by 1,2
                union all
                select
                    player_id,
                    player_name,
                    'hit_1_plus' as event_name,
                    'no_hit_prev_3' as condition_name,
                    sum(case when no_hit_prev_3 = 1 then 1 else 0 end) as sample_size,
                    sum(case when no_hit_prev_3 = 1 and hit_1_plus = 1 then 1 else 0 end) as successes
                from events
                group by 1,2
                union all
                select
                    player_id,
                    player_name,
                    'home_runs_1_plus' as event_name,
                    'no_hr_prev_2' as condition_name,
                    sum(case when no_hr_prev_2 = 1 then 1 else 0 end) as sample_size,
                    sum(case when no_hr_prev_2 = 1 and home_runs_1_plus = 1 then 1 else 0 end) as successes
                from events
                group by 1,2
                union all
                select
                    player_id,
                    player_name,
                    'hit_2_plus' as event_name,
                    'no_hit_prev_2' as condition_name,
                    sum(case when no_hit_prev_2 = 1 then 1 else 0 end) as sample_size,
                    sum(case when no_hit_prev_2 = 1 and hit_2_plus = 1 then 1 else 0 end) as successes
                from events
                group by 1,2
                union all
                select
                    player_id,
                    player_name,
                    'total_bases_2_plus' as event_name,
                    'no_hit_prev_2' as condition_name,
                    sum(case when no_hit_prev_2 = 1 then 1 else 0 end) as sample_size,
                    sum(case when no_hit_prev_2 = 1 and total_bases_2_plus = 1 then 1 else 0 end) as successes
                from events
                group by 1,2
            )
            select
                player_id,
                player_name,
                event_name,
                condition_name,
                sample_size,
                successes,
                case when sample_size > 0 then cast(successes as double) / sample_size else null end as conditional_probability
            from agg
            where sample_size > 0
            """
        )

        # ------------------------------------------------------------------ #
        # Sun-position impact tables (player-level historical splits)         #
        # ------------------------------------------------------------------ #
        conn.execute(
            """
            create or replace table feat_batter_solar_splits as
            with base as (
                select
                    player_id,
                    player_name,
                    batter_hand,
                    batting_order,
                    hit_1_plus,
                    total_bases_2_plus,
                    home_runs_1_plus,
                    batter_strikeouts_1_plus,
                    case
                        when batter_hand = 'L' then sun_glare_lhb_peak
                        when batter_hand = 'R' then sun_glare_rhb_peak
                        else greatest(coalesce(sun_glare_lhb_peak, 0), coalesce(sun_glare_rhb_peak, 0))
                    end as batter_glare_peak,
                    case
                        when batter_hand = 'L' then sun_glare_lhb_early_avg
                        when batter_hand = 'R' then sun_glare_rhb_early_avg
                        else greatest(coalesce(sun_glare_lhb_early_avg, 0), coalesce(sun_glare_rhb_early_avg, 0))
                    end as batter_glare_early,
                    case
                        when batter_hand = 'L' then sun_glare_lhb_mid_avg
                        when batter_hand = 'R' then sun_glare_rhb_mid_avg
                        else greatest(coalesce(sun_glare_lhb_mid_avg, 0), coalesce(sun_glare_rhb_mid_avg, 0))
                    end as batter_glare_mid,
                    case
                        when batter_hand = 'L' then sun_glare_lhb_late_avg
                        when batter_hand = 'R' then sun_glare_rhb_late_avg
                        else greatest(coalesce(sun_glare_lhb_late_avg, 0), coalesce(sun_glare_rhb_late_avg, 0))
                    end as batter_glare_late,
                    sun_transition_delta,
                    sun_daylight_fraction
                from feat_matchup_context
                where player_id is not null
                  and weather_is_factor = 1
            ),
            weighted as (
                select
                    *,
                    -- Inning-level glare exposure weighted by likely PA timing by lineup spot.
                    -- Top order sees more early innings; bottom order sees more mid/late innings.
                    case
                        when batting_order between 1 and 3
                            then coalesce(batter_glare_early, 0) * 0.50
                               + coalesce(batter_glare_mid, 0)   * 0.35
                               + coalesce(batter_glare_late, 0)  * 0.15
                        when batting_order between 4 and 6
                            then coalesce(batter_glare_early, 0) * 0.35
                               + coalesce(batter_glare_mid, 0)   * 0.40
                               + coalesce(batter_glare_late, 0)  * 0.25
                        when batting_order between 7 and 9
                            then coalesce(batter_glare_early, 0) * 0.25
                               + coalesce(batter_glare_mid, 0)   * 0.35
                               + coalesce(batter_glare_late, 0)  * 0.40
                        else coalesce(batter_glare_peak, 0)
                    end as batter_glare_weighted
                from base
            )
            select
                player_id,
                player_name,
                count(*) as solar_games,
                round(avg(coalesce(batter_glare_peak, 0)), 4) as avg_batter_glare_peak,
                round(avg(coalesce(batter_glare_weighted, 0)), 4) as avg_batter_glare_weighted,
                round(avg(coalesce(batter_glare_early, 0)), 4) as avg_batter_glare_early,
                round(avg(coalesce(batter_glare_mid, 0)), 4) as avg_batter_glare_mid,
                round(avg(coalesce(batter_glare_late, 0)), 4) as avg_batter_glare_late,
                round(avg(coalesce(sun_daylight_fraction, 0)), 4) as avg_daylight_fraction,
                -- Performance under high glare (>= 0.55)
                round(avg(case when coalesce(batter_glare_weighted, 0) >= 0.55 then hit_1_plus::double end), 4) as hit_1plus_high_glare,
                round(avg(case when coalesce(batter_glare_weighted, 0) >= 0.55 then total_bases_2_plus::double end), 4) as tb_2plus_high_glare,
                round(avg(case when coalesce(batter_glare_weighted, 0) >= 0.55 then home_runs_1_plus::double end), 4) as hr_1plus_high_glare,
                round(avg(case when coalesce(batter_glare_weighted, 0) >= 0.55 then batter_strikeouts_1_plus::double end), 4) as k_1plus_high_glare,
                -- Baseline under lower glare (< 0.55)
                round(avg(case when coalesce(batter_glare_weighted, 0) < 0.55 then hit_1_plus::double end), 4) as hit_1plus_low_glare,
                round(avg(case when coalesce(batter_glare_weighted, 0) < 0.55 then total_bases_2_plus::double end), 4) as tb_2plus_low_glare,
                round(avg(case when coalesce(batter_glare_weighted, 0) < 0.55 then home_runs_1_plus::double end), 4) as hr_1plus_low_glare,
                round(avg(case when coalesce(batter_glare_weighted, 0) < 0.55 then batter_strikeouts_1_plus::double end), 4) as k_1plus_low_glare,
                -- Delta features
                round(
                    coalesce(avg(case when coalesce(batter_glare_weighted, 0) >= 0.55 then hit_1_plus::double end), 0)
                    - coalesce(avg(case when coalesce(batter_glare_weighted, 0) < 0.55 then hit_1_plus::double end), 0),
                    4
                ) as delta_hit_high_vs_low_glare,
                round(
                    coalesce(avg(case when coalesce(batter_glare_weighted, 0) >= 0.55 then batter_strikeouts_1_plus::double end), 0)
                    - coalesce(avg(case when coalesce(batter_glare_weighted, 0) < 0.55 then batter_strikeouts_1_plus::double end), 0),
                    4
                ) as delta_k_high_vs_low_glare,
                round(avg(coalesce(sun_transition_delta, 0)), 4) as avg_sun_transition_delta
            from weighted
            group by player_id, player_name
            having count(*) >= 20
            """
        )

        conn.execute(
            """
            create or replace table feat_pitcher_solar_splits as
            with solar_by_team as (
                select
                    game_id,
                    team_id,
                    max(sun_glare_pitcher_peak) as sun_glare_pitcher_peak,
                    max(sun_transition_delta) as sun_transition_delta,
                    max(sun_daylight_fraction) as sun_daylight_fraction
                from feat_matchup_context
                group by game_id, team_id
            ),
            base as (
                select
                    p.player_id,
                    p.player_name,
                    p.strikeouts_3_plus,
                    p.outs_15_plus,
                    p.outs_recorded,
                    p.earned_runs,
                    m.sun_glare_pitcher_peak,
                    m.sun_transition_delta,
                    m.sun_daylight_fraction
                from feat_pitcher_game_props p
                left join solar_by_team m
                  on p.game_id = m.game_id
                 and p.team_id = m.team_id
                where p.player_id is not null
            )
            select
                player_id,
                player_name,
                count(*) as solar_games,
                round(avg(coalesce(sun_glare_pitcher_peak, 0)), 4) as avg_pitcher_glare_peak,
                round(avg(coalesce(sun_daylight_fraction, 0)), 4) as avg_daylight_fraction,
                round(avg(case when coalesce(sun_glare_pitcher_peak, 0) >= 0.55 then strikeouts_3_plus::double end), 4) as k_3plus_high_glare,
                round(avg(case when coalesce(sun_glare_pitcher_peak, 0) < 0.55 then strikeouts_3_plus::double end), 4) as k_3plus_low_glare,
                round(
                    coalesce(avg(case when coalesce(sun_glare_pitcher_peak, 0) >= 0.55 then strikeouts_3_plus::double end), 0)
                    - coalesce(avg(case when coalesce(sun_glare_pitcher_peak, 0) < 0.55 then strikeouts_3_plus::double end), 0),
                    4
                ) as delta_k_high_vs_low_glare,
                round(avg(coalesce(sun_transition_delta, 0)), 4) as avg_sun_transition_delta
            from base
            group by player_id, player_name
            having count(*) >= 10
            """
        )

        conn.execute(
            """
            create or replace view v_cond_prob_top as
            select *
            from cond_prob_common
            where sample_size >= 5
            order by conditional_probability desc, sample_size desc
            """
        )

        # ── Batter platoon splits: performance vs LHP vs RHP ──────────────────
        conn.execute(
            """
            create or replace table feat_batter_platoon_splits as
            select
                player_id,
                player_name,
                batter_hand,
                opp_starter_hand                                           as vs_pitcher_hand,
                count(*)                                                   as games,
                sum(at_bats)                                               as total_ab,
                sum(hits)                                                  as total_hits,
                sum(home_runs)                                             as total_hr,
                sum(doubles)                                               as total_doubles,
                sum(triples)                                               as total_triples,
                sum(rbi)                                                   as total_rbi,
                sum(walks)                                                 as total_bb,
                sum(strikeouts)                                            as total_k,
                sum(total_bases)                                           as total_tb,
                round(sum(hits)::double / nullif(sum(at_bats),0), 3)      as avg,
                round(sum(total_bases)::double
                      / nullif(sum(at_bats),0), 3)                        as slg,
                round((sum(hits)+sum(walks))::double
                      / nullif(sum(at_bats)+sum(walks),0), 3)             as obp,
                round(sum(home_runs)::double
                      / nullif(sum(at_bats),0), 4)                        as hr_rate,
                round(sum(strikeouts)::double
                      / nullif(sum(at_bats),0), 3)                        as k_rate,
                -- platoon advantage flag: 1 if batter has advantage over this hand
                max(case when platoon_advantage = 1 then 1 else 0 end)    as has_platoon_adv
            from feat_matchup_context
            where at_bats > 0
              and opp_starter_hand is not null
            group by player_id, player_name, batter_hand, opp_starter_hand
            having sum(at_bats) >= 10
            """
        )

        # ── Pitcher platoon splits: performance vs LHB vs RHB ─────────────────
        conn.execute(
            """
            create or replace table feat_pitcher_platoon_splits as
            select
                p.player_id,
                p.player_name,
                p.pitcher_hand,
                mc.batter_hand                                              as vs_batter_hand,
                count(distinct p.game_id)                                  as games,
                sum(p.innings_pitched)                                     as total_ip,
                sum(p.strikeouts)                                          as total_k,
                sum(p.walks)                                               as total_bb,
                sum(p.hits_allowed)                                        as total_hits_allowed,
                sum(p.home_runs_allowed)                                   as total_hr_allowed,
                sum(p.earned_runs)                                         as total_er,
                round(sum(p.strikeouts)::double
                      / nullif(sum(p.innings_pitched),0) * 9, 2)          as k_per_9,
                round(sum(p.earned_runs)::double * 9
                      / nullif(sum(p.innings_pitched),0), 2)              as era,
                round((sum(p.walks)+sum(p.hits_allowed))::double
                      / nullif(sum(p.innings_pitched),0), 3)              as whip
            from feat_pitcher_game_props p
            join feat_matchup_context mc
                on mc.game_id = p.game_id
               and mc.opponent_team_id = p.team_id
            where p.innings_pitched > 0
              and mc.batter_hand is not null
              and p.pitcher_hand is not null
            group by p.player_id, p.player_name, p.pitcher_hand, mc.batter_hand
            having sum(p.innings_pitched) >= 3
            """
        )

        # ── Batter vs opponent team ───────────────────────────────────────────
        conn.execute(
            """
            create or replace table feat_batter_vs_team as
            select
                player_id,
                player_name,
                opponent_team_id,
                opponent_team_name,
                batter_hand,
                count(*)                                              as games,
                sum(at_bats)                                          as total_ab,
                sum(hits)                                             as total_hits,
                sum(singles)                                          as total_singles,
                sum(doubles)                                          as total_doubles,
                sum(triples)                                          as total_triples,
                sum(home_runs)                                        as total_hr,
                sum(rbi)                                              as total_rbi,
                sum(walks)                                            as total_bb,
                sum(strikeouts)                                       as total_k,
                sum(total_bases)                                      as total_tb,
                round(sum(hits)::double / nullif(sum(at_bats),0), 3) as avg,
                round(sum(total_bases)::double / nullif(sum(at_bats),0), 3) as slg,
                round((sum(hits)+sum(walks))::double
                      / nullif(sum(at_bats)+sum(walks),0), 3)         as obp,
                round(sum(home_runs)::double / nullif(sum(at_bats),0), 4) as hr_rate,
                round(sum(strikeouts)::double / nullif(sum(at_bats),0), 3) as k_rate,
                max(game_date)                                        as last_game_date
            from feat_matchup_context
            where at_bats > 0
              and opponent_team_id is not null
            group by player_id, player_name, opponent_team_id, opponent_team_name, batter_hand
            having sum(at_bats) >= 5
            """
        )

        # ── Pitcher vs opponent-team historical splits ──────────────────────────
        conn.execute(
            """
            create or replace table feat_pitcher_vs_team as
            select
                p.player_id,
                p.player_name,
                p.opponent_team_id,
                p.opponent_team_name,
                p.pitcher_hand,
                count(*)                                                       as games,
                sum(p.innings_pitched)                                         as total_ip,
                sum(p.strikeouts)                                              as total_k,
                sum(p.walks)                                                   as total_bb,
                sum(p.hits_allowed)                                            as total_hits_allowed,
                sum(p.home_runs_allowed)                                       as total_hr_allowed,
                sum(p.earned_runs)                                             as total_er,
                round(sum(p.strikeouts)::double
                      / nullif(sum(p.innings_pitched),0) * 9, 2)              as k_per_9,
                round(sum(p.walks)::double
                      / nullif(sum(p.innings_pitched),0) * 9, 2)              as bb_per_9,
                round(sum(p.hits_allowed)::double
                      / nullif(sum(p.innings_pitched),0) * 9, 2)              as h_per_9,
                round(sum(p.home_runs_allowed)::double
                      / nullif(sum(p.innings_pitched),0) * 9, 2)              as hr_per_9,
                round(sum(p.earned_runs)::double * 9
                      / nullif(sum(p.innings_pitched),0), 2)                  as era,
                round((sum(p.walks)+sum(p.hits_allowed))::double
                      / nullif(sum(p.innings_pitched),0), 3)                  as whip,
                max(p.game_date)                                               as last_game_date
            from feat_pitcher_game_props p
            where p.innings_pitched > 0
              and p.opponent_team_id is not null
            group by p.player_id, p.player_name, p.opponent_team_id,
                     p.opponent_team_name, p.pitcher_hand
            having sum(p.innings_pitched) >= 3
            """
        )

        # ───────────────────────────────────────────────────────────────────── #
        # feat_player_rolling_averages — rolling 7/15/30-game windows           #
        # Used by the prediction engine to weight recent form vs career rate.   #
        # ───────────────────────────────────────────────────────────────────── #
        conn.execute(
            """
            create or replace table feat_player_rolling_averages as
            with ordered as (
                select
                    player_id,
                    player_name,
                    game_id,
                    game_date,
                    game_date_d,
                    at_bats,
                    hits,
                    doubles,
                    triples,
                    home_runs,
                    rbi,
                    walks,
                    strikeouts,
                    total_bases,
                    singles
                from feat_player_game_props
                where player_id is not null
            )
            select
                player_id,
                player_name,
                game_id,
                game_date,
                game_date_d,
                -- career totals (all games before and including this one)
                count(*) over w_all                                                          as career_games,
                round(avg(hits::double)         over w_all, 4)                              as career_hits_pg,
                round(avg(home_runs::double)    over w_all, 4)                              as career_hr_pg,
                round(avg(total_bases::double)  over w_all, 4)                              as career_tb_pg,
                round(avg(strikeouts::double)   over w_all, 4)                              as career_k_pg,
                round(avg(walks::double)        over w_all, 4)                              as career_bb_pg,
                round(avg(rbi::double)          over w_all, 4)                              as career_rbi_pg,
                round(sum(hits::double)         over w_all
                      / nullif(sum(at_bats::double) over w_all, 0), 4)                     as career_avg,
                -- last-7 rolling window
                count(*) over w7                                                             as g7,
                round(avg(hits::double)         over w7, 4)                                 as hits_pg_7,
                round(avg(home_runs::double)    over w7, 4)                                 as hr_pg_7,
                round(avg(total_bases::double)  over w7, 4)                                 as tb_pg_7,
                round(avg(strikeouts::double)   over w7, 4)                                 as k_pg_7,
                round(avg(walks::double)        over w7, 4)                                 as bb_pg_7,
                round(avg(rbi::double)          over w7, 4)                                 as rbi_pg_7,
                -- last-15 rolling window
                count(*) over w15                                                            as g15,
                round(avg(hits::double)         over w15, 4)                                as hits_pg_15,
                round(avg(home_runs::double)    over w15, 4)                                as hr_pg_15,
                round(avg(total_bases::double)  over w15, 4)                                as tb_pg_15,
                round(avg(strikeouts::double)   over w15, 4)                                as k_pg_15,
                round(avg(walks::double)        over w15, 4)                                as bb_pg_15,
                round(avg(rbi::double)          over w15, 4)                                as rbi_pg_15,
                -- last-30 rolling window
                count(*) over w30                                                            as g30,
                round(avg(hits::double)         over w30, 4)                                as hits_pg_30,
                round(avg(home_runs::double)    over w30, 4)                                as hr_pg_30,
                round(avg(total_bases::double)  over w30, 4)                                as tb_pg_30,
                round(avg(strikeouts::double)   over w30, 4)                                as k_pg_30,
                round(avg(walks::double)        over w30, 4)                                as bb_pg_30,
                round(avg(rbi::double)          over w30, 4)                                as rbi_pg_30,
                -- hit streak helpers
                sum(case when hits > 0 then 1 else 0 end) over w7                           as hit_games_l7,
                sum(case when hits > 0 then 1 else 0 end) over w15                          as hit_games_l15
            from ordered
            window
                w_all as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id
                          rows between unbounded preceding and current row),
                w7    as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id
                          rows between 6 preceding and current row),
                w15   as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id
                          rows between 14 preceding and current row),
                w30   as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id
                          rows between 29 preceding and current row)
            """
        )

        # ───────────────────────────────────────────────────────────────────── #
        # feat_pitcher_rolling_averages — rolling 3/5/10-start windows         #
        # ───────────────────────────────────────────────────────────────────── #
        conn.execute(
            """
            create or replace table feat_pitcher_rolling_averages as
            with starters as (
                select
                    player_id,
                    player_name,
                    game_id,
                    game_date,
                    game_date_d,
                    innings_pitched,
                    strikeouts,
                    walks,
                    hits_allowed,
                    earned_runs,
                    pitches,
                    batters_faced
                from feat_pitcher_game_props
                where player_id is not null
                  and innings_pitched >= 1   -- starters + long relievers only
            )
            select
                player_id,
                player_name,
                game_id,
                game_date,
                game_date_d,
                -- career
                count(*) over w_all                                                           as career_starts,
                round(avg(strikeouts::double)    over w_all, 3)                               as career_k_pg,
                round(avg(innings_pitched)       over w_all, 3)                               as career_ip_pg,
                round(sum(strikeouts::double)    over w_all
                      / nullif(sum(innings_pitched) over w_all, 0) * 9, 3)                   as career_k_per_9,
                round(sum(earned_runs::double)   over w_all * 9
                      / nullif(sum(innings_pitched) over w_all, 0), 3)                       as career_era,
                -- last-3
                count(*) over w3                                                              as g3,
                round(avg(strikeouts::double)    over w3, 3)                                  as k_pg_3,
                round(avg(innings_pitched)       over w3, 3)                                  as ip_pg_3,
                -- last-5
                count(*) over w5                                                              as g5,
                round(avg(strikeouts::double)    over w5, 3)                                  as k_pg_5,
                round(avg(innings_pitched)       over w5, 3)                                  as ip_pg_5,
                -- last-10
                count(*) over w10                                                             as g10,
                round(avg(strikeouts::double)    over w10, 3)                                 as k_pg_10,
                round(avg(innings_pitched)       over w10, 3)                                 as ip_pg_10
            from starters
            window
                w_all as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id
                          rows between unbounded preceding and current row),
                w3    as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id
                          rows between 2 preceding and current row),
                w5    as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id
                          rows between 4 preceding and current row),
                w10   as (partition by player_id order by coalesce(game_date_d, date '1900-01-01'), game_id
                          rows between 9 preceding and current row)
            """
        )

        # ───────────────────────────────────────────────────────────────────── #
        # feat_home_away_splits — lifetime home vs away splits per player       #
        # ───────────────────────────────────────────────────────────────────── #
        conn.execute(
            """
            create or replace table feat_home_away_splits as
            select
                player_id,
                player_name,
                is_home,
                count(*)                                                              as games,
                sum(at_bats)                                                          as total_ab,
                sum(hits)                                                             as total_hits,
                sum(home_runs)                                                        as total_hr,
                sum(doubles + triples)                                                as total_xbh,
                sum(rbi)                                                              as total_rbi,
                sum(walks)                                                            as total_bb,
                sum(strikeouts)                                                       as total_k,
                sum(total_bases)                                                      as total_tb,
                round(sum(hits::double) / nullif(sum(at_bats),0), 3)                as avg,
                round(sum(total_bases::double) / nullif(sum(at_bats),0), 3)         as slg,
                round((sum(hits)+sum(walks))::double
                      / nullif(sum(at_bats)+sum(walks),0), 3)                        as obp,
                round(sum(home_runs::double) / nullif(sum(at_bats),0), 4)           as hr_rate,
                round(sum(strikeouts::double) / nullif(sum(at_bats),0), 3)          as k_rate,
                round(avg(hits::double), 3)                                          as hits_pg,
                round(avg(total_bases::double), 3)                                   as tb_pg
            from feat_player_game_props
            where player_id is not null
              and at_bats > 0
            group by player_id, player_name, is_home
            having count(*) >= 10
            """
        )

        # ───────────────────────────────────────────────────────────────────── #
        # feat_lineup_synergy — how a player performs with specific teammates   #
        # Captures "does Player A hit better when Player B bats in front/behind"#
        # Pairs are (player_id, teammate_id) sharing the same game.            #
        # ───────────────────────────────────────────────────────────────────── #
        conn.execute(
            """
            create or replace table feat_lineup_synergy as
            with pairs as (
                select
                    a.player_id,
                    a.player_name,
                    b.player_id                                   as teammate_id,
                    b.player_name                                 as teammate_name,
                    a.game_id,
                    a.game_date_d,
                    a.hits,
                    a.home_runs,
                    a.total_bases,
                    a.rbi,
                    a.strikeouts,
                    a.at_bats
                from feat_player_game_props a
                join feat_player_game_props b
                    on  a.game_id   = b.game_id
                    and a.team_id   = b.team_id
                    and a.player_id <> b.player_id
                where a.player_id is not null
                  and b.player_id is not null
                  and a.at_bats > 0
            )
            select
                player_id,
                player_name,
                teammate_id,
                teammate_name,
                count(*)                                                    as games_together,
                round(avg(hits::double),    4)                              as avg_hits_with,
                round(avg(home_runs::double),4)                             as avg_hr_with,
                round(avg(total_bases::double),4)                           as avg_tb_with,
                round(avg(rbi::double),     4)                              as avg_rbi_with,
                round(avg(strikeouts::double),4)                            as avg_k_with,
                round(sum(hits::double)
                      / nullif(sum(at_bats),0), 4)                         as avg_with
            from pairs
            group by player_id, player_name, teammate_id, teammate_name
            having count(*) >= 20          -- only stable combinations
            """
        )

        # ───────────────────────────────────────────────────────────────────── #
        # feat_career_batter_prop_rates — one row per player, career prop rates #
        # Powers the prediction engine's base-rate estimates.                   #
        # ───────────────────────────────────────────────────────────────────── #
        conn.execute(
            """
            create or replace table feat_career_batter_prop_rates as
            with career_saber as (
                -- Recency + injury + sample-size weighted career sabermetrics from FanGraphs season data.
                --
                -- Weight formula per (player, season):
                --   recency_w  = 0.65 ^ seasons_ago          (exponential decay; previous season = 0.65x current)
                --   sample_w   = sqrt(min(pa / 550, 1.0))    (full-season PA ~550; penalises tiny samples)
                --   injury_w   = discount by IL days placed that season
                --                  0-20 IL days  → 1.00 (healthy)
                --                  21-60 IL days → 0.85 (mild)
                --                  61-120 days   → 0.65 (significant)
                --                  121+ days     → 0.40 (season-ending)
                --   total_w    = recency_w * sample_w * injury_w
                --
                -- Also surfaces latest_age and had_major_injury_last_season for the prediction engine.
                with max_s as (
                    select max(season) as max_season from season_player_batting
                ),
                season_il as (
                    -- Total IL days placed per player per season (joined via dim_handedness name lookup)
                    select
                        lower(dh.full_name)                              as name_lower,
                        cast(substr(ile.event_date, 1, 4) as integer)   as il_season,
                        sum(coalesce(ile.il_days, 15))                  as total_il_days
                    from fact_player_injury_events ile
                    join dim_handedness dh on dh.player_id = ile.player_id
                    where ile.event_kind = 'il_placed'
                      and ile.event_date is not null
                    group by 1, 2
                ),
                weighted as (
                    select
                        s.player_name,
                        -- combined season weight
                        power(0.65, m.max_season - s.season)
                            * sqrt(least(coalesce(s.pa, 0) / 550.0, 1.0))
                            * case
                                when coalesce(ili.total_il_days, 0) >= 121 then 0.40
                                when coalesce(ili.total_il_days, 0) >= 61  then 0.65
                                when coalesce(ili.total_il_days, 0) >= 21  then 0.85
                                else 1.0
                              end as total_weight,
                        -- had a major injury (60+ IL days) in the MOST RECENT season?
                        case
                            when s.season = m.max_season
                             and coalesce(ili.total_il_days, 0) >= 60 then 1
                            else 0
                        end as recent_season_injury_flag,
                        -- carry age only for most-recent season row
                        case when s.season = m.max_season then s.age else null end as current_age,
                        s.pa, s.games,
                        s.woba, s.wrc_plus, s.babip, s.iso, s.k_pct, s.bb_pct,
                        s.xwoba, s.barrel_pct, s.hard_pct, s.hardhit_pct,
                        s.exit_velocity, s.swstr_pct, s.contact_pct
                    from season_player_batting s
                    cross join max_s m
                    left join season_il ili
                        on lower(s.player_name) = ili.name_lower
                        and s.season = ili.il_season
                    where s.pa > 0
                )
                select
                    player_name,
                    round(
                        sum(case when woba        is not null then total_weight * woba        else 0 end)
                        / nullif(sum(case when woba        is not null then total_weight else 0 end), 0), 4
                    ) as career_woba,
                    round(
                        sum(case when wrc_plus    is not null then total_weight * wrc_plus    else 0 end)
                        / nullif(sum(case when wrc_plus    is not null then total_weight else 0 end), 0), 1
                    ) as career_wrc_plus,
                    round(
                        sum(case when babip       is not null then total_weight * babip       else 0 end)
                        / nullif(sum(case when babip       is not null then total_weight else 0 end), 0), 4
                    ) as career_babip,
                    round(
                        sum(case when iso         is not null then total_weight * iso         else 0 end)
                        / nullif(sum(case when iso         is not null then total_weight else 0 end), 0), 4
                    ) as career_iso,
                    round(
                        sum(case when k_pct       is not null then total_weight * k_pct       else 0 end)
                        / nullif(sum(case when k_pct       is not null then total_weight else 0 end), 0), 4
                    ) as career_k_pct,
                    round(
                        sum(case when bb_pct      is not null then total_weight * bb_pct      else 0 end)
                        / nullif(sum(case when bb_pct      is not null then total_weight else 0 end), 0), 4
                    ) as career_bb_pct,
                    round(
                        sum(case when xwoba       is not null then total_weight * xwoba       else 0 end)
                        / nullif(sum(case when xwoba       is not null then total_weight else 0 end), 0), 4
                    ) as career_xwoba,
                    round(
                        sum(case when barrel_pct  is not null then total_weight * barrel_pct  else 0 end)
                        / nullif(sum(case when barrel_pct  is not null then total_weight else 0 end), 0), 4
                    ) as career_barrel_pct,
                    round(
                        sum(case when hard_pct    is not null then total_weight * hard_pct    else 0 end)
                        / nullif(sum(case when hard_pct    is not null then total_weight else 0 end), 0), 4
                    ) as career_hard_pct,
                    round(
                        sum(case when hardhit_pct is not null then total_weight * hardhit_pct else 0 end)
                        / nullif(sum(case when hardhit_pct is not null then total_weight else 0 end), 0), 4
                    ) as career_hardhit_pct,
                    round(
                        sum(case when exit_velocity is not null then total_weight * exit_velocity else 0 end)
                        / nullif(sum(case when exit_velocity is not null then total_weight else 0 end), 0), 1
                    ) as career_ev,
                    round(
                        sum(case when swstr_pct   is not null then total_weight * swstr_pct   else 0 end)
                        / nullif(sum(case when swstr_pct   is not null then total_weight else 0 end), 0), 4
                    ) as career_swstr_pct,
                    round(
                        sum(case when contact_pct is not null then total_weight * contact_pct else 0 end)
                        / nullif(sum(case when contact_pct is not null then total_weight else 0 end), 0), 4
                    ) as career_contact_pct,
                    max(current_age)               as latest_age,
                    max(recent_season_injury_flag) as had_major_injury_last_season
                from weighted
                group by player_name
            )
            select
                p.player_id,
                p.player_name,
                count(*)                                                                 as total_games,
                -- hit props
                round(avg(hit_1_plus::double),    4)                                    as pct_hit_1plus,
                round(avg(hit_2_plus::double),    4)                                    as pct_hit_2plus,
                round(avg(hit_3_plus::double),    4)                                    as pct_hit_3plus,
                -- total bases
                round(avg(total_bases_2_plus::double), 4)                               as pct_tb_2plus,
                round(avg(total_bases_3_plus::double), 4)                               as pct_tb_3plus,
                round(avg(total_bases_4_plus::double), 4)                               as pct_tb_4plus,
                -- home runs
                round(avg(home_runs_1_plus::double), 4)                                as pct_hr_1plus,
                round(avg(home_runs_2_plus::double), 4)                                as pct_hr_2plus,
                -- doubles/triples
                round(avg(doubles_1_plus::double), 4)                                   as pct_2b_1plus,
                round(avg(triples_1_plus::double), 4)                                   as pct_3b_1plus,
                -- rbi (derived: rbi >= 1)
                round(avg(case when rbi >= 1 then 1 else 0 end::double), 4)            as pct_rbi_1plus,
                round(avg(case when rbi >= 2 then 1 else 0 end::double), 4)            as pct_rbi_2plus,
                -- walks
                round(avg(walks_1_plus::double), 4)                                     as pct_bb_1plus,
                round(avg(walks_2_plus::double), 4)                                     as pct_bb_2plus,
                -- strikeouts (batter)
                round(avg(batter_strikeouts_1_plus::double), 4)                         as pct_k_1plus,
                round(avg(batter_strikeouts_2_plus::double), 4)                         as pct_k_2plus,
                -- singles
                round(avg(singles_1_plus::double), 4)                                   as pct_singles_1plus,
                round(avg(singles_2_plus::double), 4)                                   as pct_singles_2plus,
                -- stolen bases
                round(avg(sb_1_plus::double), 4)                                        as pct_sb_1plus,
                -- runs scored
                round(avg(runs_1_plus::double), 4)                                      as pct_runs_1plus,
                round(avg(runs_2_plus::double), 4)                                      as pct_runs_2plus,
                -- H+R+RBI combo props (popular on DK/FD alt lines)
                round(avg(hrr_2_plus::double), 4)                                       as pct_hrr_2plus,
                round(avg(hrr_3_plus::double), 4)                                       as pct_hrr_3plus,
                round(avg(hrr_4_plus::double), 4)                                       as pct_hrr_4plus,
                round(avg(hrr_5_plus::double), 4)                                       as pct_hrr_5plus,
                -- averages
                round(avg(hits::double),       4)                                       as avg_hits_pg,
                round(avg(home_runs::double),  4)                                       as avg_hr_pg,
                round(avg(total_bases::double),4)                                       as avg_tb_pg,
                round(avg(rbi::double),        4)                                       as avg_rbi_pg,
                round(avg(walks::double),      4)                                       as avg_bb_pg,
                round(avg(strikeouts::double), 4)                                       as avg_k_pg,
                round(avg(singles::double),    4)                                       as avg_singles_pg,
                round(avg(stolen_bases::double), 4)                                     as avg_sb_pg,
                round(avg(runs::double),       4)                                       as avg_runs_pg,
                -- sabermetric season averages (PA-weighted career from FanGraphs)
                max(s.career_woba)        as career_woba,
                max(s.career_wrc_plus)    as career_wrc_plus,
                max(s.career_babip)       as career_babip,
                max(s.career_iso)         as career_iso,
                max(s.career_k_pct)       as career_k_pct,
                max(s.career_bb_pct)      as career_bb_pct,
                max(s.career_xwoba)       as career_xwoba,
                max(s.career_barrel_pct)  as career_barrel_pct,
                max(s.career_hard_pct)    as career_hard_pct,
                max(s.career_hardhit_pct) as career_hardhit_pct,
                max(s.career_ev)          as career_ev,
                max(s.career_swstr_pct)   as career_swstr_pct,
                max(s.career_contact_pct) as career_contact_pct,
                -- Age and injury context (from recency-weighted career_saber)
                max(s.latest_age)                   as latest_age,
                max(s.had_major_injury_last_season) as had_major_injury_last_season,
                -- Age curve factor (log-odds delta for prediction engine):
                --   < 24  → positive (still improving)
                --   24-28 → 0.0 (peak)
                --   29-33 → mild negative (early decline)
                --   34+   → steeper negative + injury-return penalty if applicable
                round(
                    case
                        when max(s.latest_age) is null then 0.0
                        when max(s.latest_age) <= 23   then (24.0 - max(s.latest_age)) * 0.025
                        when max(s.latest_age) <= 28   then 0.0
                        when max(s.latest_age) <= 33   then (max(s.latest_age) - 28.0) * (-0.015)
                        else -0.075 + (max(s.latest_age) - 33.0) * (-0.025)
                    end, 4
                ) as age_curve_factor,
                max(p.game_date_d)                                                      as last_game_date
            from feat_player_game_props p
            left join career_saber s on lower(cast(s.player_name as varchar)) = lower(cast(p.player_name as varchar))
            where p.player_id is not null
              and p.at_bats >= 1
            group by p.player_id, p.player_name
            having count(*) >= 20
            """
        )

        # ───────────────────────────────────────────────────────────────────── #
        # feat_career_pitcher_prop_rates                                         #
        # ───────────────────────────────────────────────────────────────────── #
        conn.execute(
            """
            create or replace table feat_career_pitcher_prop_rates as
            with career_saber_p as (
                -- Recency + injury + sample-size weighted career sabermetrics for pitchers.
                -- Same weighting philosophy as batters:
                --   recency_w = 0.65^seasons_ago, sample_w = sqrt(min(ip/180,1)), injury_w from IL days.
                with max_s as (
                    select max(season) as max_season from season_player_pitching
                ),
                season_il as (
                    select
                        lower(dh.full_name)                              as name_lower,
                        cast(substr(ile.event_date, 1, 4) as integer)   as il_season,
                        sum(coalesce(ile.il_days, 15))                  as total_il_days
                    from fact_player_injury_events ile
                    join dim_handedness dh on dh.player_id = ile.player_id
                    where ile.event_kind = 'il_placed'
                      and ile.event_date is not null
                    group by 1, 2
                ),
                weighted as (
                    select
                        s.player_name,
                        -- 180 IP ≈ full starter season; relievers get proportional sample credit
                        power(0.65, m.max_season - s.season)
                            * sqrt(least(coalesce(s.innings_pitched, 0) / 180.0, 1.0))
                            * case
                                when coalesce(ili.total_il_days, 0) >= 121 then 0.40
                                when coalesce(ili.total_il_days, 0) >= 61  then 0.65
                                when coalesce(ili.total_il_days, 0) >= 21  then 0.85
                                else 1.0
                              end as total_weight,
                        case
                            when s.season = m.max_season
                             and coalesce(ili.total_il_days, 0) >= 60 then 1
                            else 0
                        end as recent_season_injury_flag,
                        case when s.season = m.max_season then s.age else null end as current_age,
                        s.innings_pitched,
                        s.fip, s.xfip, s.siera, s.era, s.babip, s.lob_pct,
                        s.k_pct, s.bb_pct, s.k_bb_pct, s.swstr_pct,
                        s.barrel_pct, s.hard_pct, s.hardhit_pct
                    from season_player_pitching s
                    cross join max_s m
                    left join season_il ili
                        on lower(s.player_name) = ili.name_lower
                        and s.season = ili.il_season
                    where s.innings_pitched > 0
                )
                select
                    player_name,
                    round(
                        sum(case when fip        is not null then total_weight * fip        else 0 end)
                        / nullif(sum(case when fip        is not null then total_weight else 0 end), 0), 2
                    ) as career_fip,
                    round(
                        sum(case when xfip       is not null then total_weight * xfip       else 0 end)
                        / nullif(sum(case when xfip       is not null then total_weight else 0 end), 0), 2
                    ) as career_xfip,
                    round(
                        sum(case when siera      is not null then total_weight * siera      else 0 end)
                        / nullif(sum(case when siera      is not null then total_weight else 0 end), 0), 2
                    ) as career_siera,
                    round(
                        sum(case when era        is not null then total_weight * era        else 0 end)
                        / nullif(sum(case when era        is not null then total_weight else 0 end), 0), 2
                    ) as career_era,
                    round(
                        sum(case when babip      is not null then total_weight * babip      else 0 end)
                        / nullif(sum(case when babip      is not null then total_weight else 0 end), 0), 4
                    ) as career_babip,
                    round(
                        sum(case when lob_pct    is not null then total_weight * lob_pct    else 0 end)
                        / nullif(sum(case when lob_pct    is not null then total_weight else 0 end), 0), 4
                    ) as career_lob_pct,
                    round(
                        sum(case when k_pct      is not null then total_weight * k_pct      else 0 end)
                        / nullif(sum(case when k_pct      is not null then total_weight else 0 end), 0), 4
                    ) as career_k_pct,
                    round(
                        sum(case when bb_pct     is not null then total_weight * bb_pct     else 0 end)
                        / nullif(sum(case when bb_pct     is not null then total_weight else 0 end), 0), 4
                    ) as career_bb_pct,
                    round(
                        sum(case when k_bb_pct   is not null then total_weight * k_bb_pct   else 0 end)
                        / nullif(sum(case when k_bb_pct   is not null then total_weight else 0 end), 0), 4
                    ) as career_k_bb_pct,
                    round(
                        sum(case when swstr_pct  is not null then total_weight * swstr_pct  else 0 end)
                        / nullif(sum(case when swstr_pct  is not null then total_weight else 0 end), 0), 4
                    ) as career_swstr_pct,
                    round(
                        sum(case when barrel_pct is not null then total_weight * barrel_pct else 0 end)
                        / nullif(sum(case when barrel_pct is not null then total_weight else 0 end), 0), 4
                    ) as career_barrel_pct,
                    round(
                        sum(case when hard_pct   is not null then total_weight * hard_pct   else 0 end)
                        / nullif(sum(case when hard_pct   is not null then total_weight else 0 end), 0), 4
                    ) as career_hard_pct,
                    round(
                        sum(case when hardhit_pct is not null then total_weight * hardhit_pct else 0 end)
                        / nullif(sum(case when hardhit_pct is not null then total_weight else 0 end), 0), 4
                    ) as career_hardhit_pct,
                    max(current_age)               as latest_age,
                    max(recent_season_injury_flag) as had_major_injury_last_season
                from weighted
                group by player_name
            )
            select
                p.player_id,
                p.player_name,
                p.pitcher_hand,
                count(*)                                                              as total_starts,
                -- strikeout props
                round(avg(strikeouts_1_plus::double),  4)                            as pct_k_1plus,
                round(avg(strikeouts_3_plus::double),  4)                            as pct_k_3plus,
                round(avg(strikeouts_4_plus::double),  4)                            as pct_k_4plus,
                round(avg(strikeouts_5_plus::double),  4)                            as pct_k_5plus,
                round(avg(case when strikeouts >=  6 then 1 else 0 end::double), 4) as pct_k_6plus,
                round(avg(case when strikeouts >=  7 then 1 else 0 end::double), 4) as pct_k_7plus,
                round(avg(case when strikeouts >=  8 then 1 else 0 end::double), 4) as pct_k_8plus,
                round(avg(case when strikeouts >=  9 then 1 else 0 end::double), 4) as pct_k_9plus,
                -- outs (innings * 3)
                round(avg(outs_12_plus::double), 4)                                  as pct_outs_12plus,
                round(avg(outs_15_plus::double), 4)                                  as pct_outs_15plus,
                round(avg(case when outs_recorded >= 18 then 1 else 0 end::double), 4) as pct_outs_18plus,
                round(avg(case when outs_recorded >= 21 then 1 else 0 end::double), 4) as pct_outs_21plus,
                -- averages per start
                round(avg(strikeouts::double),     4)                                as avg_k_pg,
                round(avg(innings_pitched::double),4)                                as avg_ip_pg,
                round(avg(walks::double),          4)                                as avg_bb_pg,
                round(avg(hits_allowed::double),   4)                                as avg_h_pg,
                round(avg(earned_runs::double),    4)                                as avg_er_pg,
                -- sabermetric season averages (IP-weighted career from FanGraphs)
                max(s.career_fip)          as career_fip,
                max(s.career_xfip)         as career_xfip,
                max(s.career_siera)        as career_siera,
                max(s.career_era)          as career_era,
                max(s.career_babip)        as career_babip,
                max(s.career_lob_pct)      as career_lob_pct,
                max(s.career_k_pct)        as career_k_pct,
                max(s.career_bb_pct)       as career_bb_pct,
                max(s.career_k_bb_pct)     as career_k_bb_pct,
                max(s.career_swstr_pct)    as career_swstr_pct,
                max(s.career_barrel_pct)   as career_barrel_pct,
                max(s.career_hard_pct)     as career_hard_pct,
                max(s.career_hardhit_pct)  as career_hardhit_pct,
                -- Age and injury context
                max(s.latest_age)                   as latest_age,
                max(s.had_major_injury_last_season) as had_major_injury_last_season,
                -- Pitcher age curve: peak ~26-27, earlier decline than hitters due to arm stress
                round(
                    case
                        when max(s.latest_age) is null then 0.0
                        when max(s.latest_age) <= 23   then (24.0 - max(s.latest_age)) * 0.020
                        when max(s.latest_age) <= 27   then 0.0
                        when max(s.latest_age) <= 32   then (max(s.latest_age) - 27.0) * (-0.018)
                        else -0.090 + (max(s.latest_age) - 32.0) * (-0.028)
                    end, 4
                ) as age_curve_factor,
                max(p.game_date_d)                                                    as last_start_date
            from feat_pitcher_game_props p
            left join career_saber_p s on lower(cast(s.player_name as varchar)) = lower(cast(p.player_name as varchar))
            where p.player_id is not null
              and p.innings_pitched >= 1
            group by p.player_id, p.player_name, p.pitcher_hand
            having count(*) >= 5
            """
        )

        # ── Phase 2: Predicted PA model ─────────────────────────────────────────
        # Empirical plate appearances by batting order slot × game total bucket
        # × opposing starter K-rate bucket.  Used to feed a better at_bats
        # estimate into batter models at prediction time.
        conn.execute("drop table if exists feat_predicted_pa")
        conn.execute("""
            create table feat_predicted_pa as
            with sp_k as (
                -- one row per (game_id, opponent_team_id) = starting pitcher's career K%
                select
                    pg.game_id,
                    pg.team_id                              as pitcher_team_id,
                    coalesce(cr.career_k_pct, 0.22)        as starter_k_pct
                from feat_pitcher_game_props pg
                left join feat_career_pitcher_prop_rates cr on pg.player_id = cr.player_id
                where pg.innings_pitched >= 3
                qualify row_number() over (
                    partition by pg.game_id, pg.team_id
                    order by pg.innings_pitched desc
                ) = 1
            ),
            slot_pa as (
                select
                    -- batting_order is stored as 100=slot1, 200=slot2, ... 900=slot9
                    cast(floor(b.batting_order / 100) as integer) as batting_order,
                    case
                        when e.over_under < 7.5  then 'low'
                        when e.over_under < 9.0  then 'medium'
                        when e.over_under is not null then 'high'
                        else 'medium'
                    end                                     as game_total_bucket,
                    case
                        when sk.starter_k_pct < 0.21 then 'low_k'
                        when sk.starter_k_pct < 0.26 then 'mid_k'
                        else 'high_k'
                    end                                     as opp_k_bucket,
                    coalesce(b.plate_appearances, b.at_bats + b.walks) as pa
                from fact_player_game_batting b
                left join (
                    select mlb_game_id, over_under
                    from fact_espn_game_odds
                    qualify row_number() over (partition by mlb_game_id order by provider_id) = 1
                ) e on e.mlb_game_id = b.game_id
                left join sp_k sk
                    on sk.game_id = b.game_id
                    and sk.pitcher_team_id != b.team_id
                where floor(b.batting_order / 100) between 1 and 9
                  and coalesce(b.plate_appearances, b.at_bats) > 0
            )
            select
                batting_order,
                game_total_bucket,
                opp_k_bucket,
                round(avg(pa), 3)     as avg_pa,
                round(stddev(pa), 3)  as std_pa,
                count(*)              as sample_size
            from slot_pa
            group by 1, 2, 3
            having count(*) >= 20
        """)

        # ── Phase 3/4: Batter vs specific pitcher (head-to-head history) ────────
        conn.execute("drop table if exists feat_batter_vs_pitcher")
        conn.execute("""
            create table feat_batter_vs_pitcher as
            with sp_per_game as (
                -- identify the starting pitcher (most IP) for each team per game
                select
                    game_id,
                    team_id      as pitching_team_id,
                    player_id    as pitcher_id,
                    player_name  as pitcher_name
                from feat_pitcher_game_props
                where innings_pitched >= 3
                qualify row_number() over (
                    partition by game_id, team_id
                    order by innings_pitched desc
                ) = 1
            )
            select
                b.player_id                                          as batter_id,
                b.player_name                                        as batter_name,
                sp.pitcher_id,
                sp.pitcher_name,
                count(*)                                             as h2h_games,
                sum(b.at_bats)                                       as h2h_ab,
                sum(b.hits)                                          as h2h_hits,
                sum(b.home_runs)                                     as h2h_hr,
                sum(b.strikeouts)                                    as h2h_k,
                sum(b.walks)                                         as h2h_bb,
                round(sum(b.hits)::double
                      / nullif(sum(b.at_bats), 0), 4)               as h2h_ba,
                round((sum(b.hits) + sum(b.walks))::double
                      / nullif(sum(b.at_bats) + sum(b.walks), 0), 4) as h2h_obp,
                round(sum(b.strikeouts)::double
                      / nullif(sum(b.at_bats), 0), 4)               as h2h_k_rate
            from fact_player_game_batting b
            join sp_per_game sp
                on  sp.game_id         = b.game_id
                and sp.pitching_team_id != b.team_id
            where b.at_bats > 0
            group by 1, 2, 3, 4
            having count(*) >= 3
        """)

        # ── Phase 4: Pitcher workload / fatigue features ─────────────────────────
        conn.execute("drop table if exists feat_pitcher_workload")
        conn.execute("""
            create table feat_pitcher_workload as
            select
                player_id,
                player_name,
                game_id,
                game_date,
                pitches                                                     as pitches_this_start,
                coalesce(
                    lag(pitches, 1) over w, 90
                )                                                           as pitches_last_start,
                coalesce(
                    avg(pitches::double) over (
                        partition by player_id
                        order by game_date, game_id
                        rows between 3 preceding and 1 preceding
                    ), 90
                )                                                           as pitches_avg_last_3,
                coalesce(
                    sum(innings_pitched) over (
                        partition by player_id
                        order by game_date, game_id
                        rows between 3 preceding and 1 preceding
                    ), 0
                )                                                           as ip_last_3_starts,
                coalesce(
                    sum(innings_pitched) over (
                        partition by player_id
                        order by game_date, game_id
                        rows between 5 preceding and 1 preceding
                    ), 0
                )                                                           as ip_last_5_starts,
                coalesce(
                    sum(pitches) over (
                        partition by player_id,
                            cast(substr(game_date, 1, 4) as integer)
                        order by game_date, game_id
                        rows between unbounded preceding and 1 preceding
                    ), 0
                )                                                           as pitches_season_ytd,
                rest_days
            from feat_pitcher_game_props
            where innings_pitched >= 3
            window w as (
                partition by player_id
                order by game_date, game_id
            )
        """)

        # ── Phase 4: Opposing-lineup strikeout rate for pitcher K props ──────────
        # How many Ks per game do pitchers record AGAINST each team (as a batter)?
        # This captures lineup-level swing-and-miss tendencies.
        conn.execute("drop table if exists feat_opp_lineup_k_rate")
        conn.execute("""
            create table feat_opp_lineup_k_rate as
            select
                opponent_team_id,
                round(avg(strikeouts::double), 4) as opp_team_avg_k_allowed,
                count(*)                          as sample_starts
            from feat_pitcher_game_props
            where innings_pitched >= 3
              and opponent_team_id is not null
            group by opponent_team_id
            having count(*) >= 10
        """)

        counts = {
            "feat_player_game_props":           conn.execute("select count(*) from feat_player_game_props").fetchone()[0],
            "feat_pitcher_game_props":           conn.execute("select count(*) from feat_pitcher_game_props").fetchone()[0],
            "feat_matchup_context":              conn.execute("select count(*) from feat_matchup_context").fetchone()[0],
            "feat_batter_vs_team":               conn.execute("select count(*) from feat_batter_vs_team").fetchone()[0],
            "feat_pitcher_vs_team":              conn.execute("select count(*) from feat_pitcher_vs_team").fetchone()[0],
            "feat_batter_platoon_splits":         conn.execute("select count(*) from feat_batter_platoon_splits").fetchone()[0],
            "feat_pitcher_platoon_splits":        conn.execute("select count(*) from feat_pitcher_platoon_splits").fetchone()[0],
            "feat_player_rolling_averages":       conn.execute("select count(*) from feat_player_rolling_averages").fetchone()[0],
            "feat_pitcher_rolling_averages":      conn.execute("select count(*) from feat_pitcher_rolling_averages").fetchone()[0],
            "feat_home_away_splits":              conn.execute("select count(*) from feat_home_away_splits").fetchone()[0],
            "feat_lineup_synergy":                conn.execute("select count(*) from feat_lineup_synergy").fetchone()[0],
            "feat_career_batter_prop_rates":      conn.execute("select count(*) from feat_career_batter_prop_rates").fetchone()[0],
            "feat_career_pitcher_prop_rates":     conn.execute("select count(*) from feat_career_pitcher_prop_rates").fetchone()[0],
            "feat_batter_solar_splits":           conn.execute("select count(*) from feat_batter_solar_splits").fetchone()[0],
            "feat_pitcher_solar_splits":          conn.execute("select count(*) from feat_pitcher_solar_splits").fetchone()[0],
            "cond_prob_common":                   conn.execute("select count(*) from cond_prob_common").fetchone()[0],
            "feat_predicted_pa":                  conn.execute("select count(*) from feat_predicted_pa").fetchone()[0],
            "feat_batter_vs_pitcher":             conn.execute("select count(*) from feat_batter_vs_pitcher").fetchone()[0],
            "feat_pitcher_workload":              conn.execute("select count(*) from feat_pitcher_workload").fetchone()[0],
            "feat_opp_lineup_k_rate":             conn.execute("select count(*) from feat_opp_lineup_k_rate").fetchone()[0],
        }

    print("[features] built feature tables")
    print(
        "[features] row counts | "
        + ", ".join(f"{k}={v}" for k, v in counts.items())
    )


if __name__ == "__main__":
    main()
