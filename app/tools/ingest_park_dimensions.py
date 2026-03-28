"""Comprehensive MLB ballpark dimensions table.

Creates dim_park_dimensions in DuckDB with:
  - Foul-line distances (LF, RF)
  - Power-alley distances (LC, RC)
  - Center field distance
  - Wall heights by section
  - Altitude (affects ball carry — Coors is 5,280 ft)
  - Surface type
  - Orientation / roof type
  - Direction standing batters hit (affects wind factor)

All distances in feet. Wall heights in feet.

Run standalone:
    python tools/ingest_park_dimensions.py
Or via pipeline:
    python tools/run_pipeline.py ingest-park-dimensions
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


# ---------------------------------------------------------------------------
# Comprehensive park dimensions — all 30 current MLB stadiums
# Sources: MLB official media guides, Chadwick Bureau, Green Cathedrals
#
# wall_height_lf/cf/rf: approximate in feet
# orientation: angle of field (affects sun & wind)
# altitude_ft: elevation above sea level (key for home-run carry)
# ---------------------------------------------------------------------------
PARK_DIMENSIONS: list[dict[str, Any]] = [
    {
        "team_id": 108, "team_abbr": "LAA", "park_name": "Angel Stadium of Anaheim",
        "city": "Anaheim", "state": "CA",
        "dist_lf": 330, "dist_lcf": 370, "dist_cf": 400, "dist_rcf": 370, "dist_rf": 330,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 160, "surface": "grass", "roof_type": "open",
        "built_year": 1966, "dimensions_note": "Power alleys equal; symmetric park"
    },
    {
        "team_id": 109, "team_abbr": "ARI", "park_name": "Chase Field",
        "city": "Phoenix", "state": "AZ",
        "dist_lf": 330, "dist_lcf": 374, "dist_cf": 407, "dist_rcf": 374, "dist_rf": 334,
        "wall_height_lf": 7, "wall_height_cf": 8, "wall_height_rf": 25,
        "altitude_ft": 1082, "surface": "artificial", "roof_type": "retractable",
        "built_year": 1998, "dimensions_note": "High RF wall (25ft); elevated altitude moderately boosts carry"
    },
    {
        "team_id": 110, "team_abbr": "BAL", "park_name": "Oriole Park at Camden Yards",
        "city": "Baltimore", "state": "MD",
        "dist_lf": 333, "dist_lcf": 364, "dist_cf": 400, "dist_rcf": 373, "dist_rf": 318,
        "wall_height_lf": 7, "wall_height_cf": 7, "wall_height_rf": 7,
        "altitude_ft": 39, "surface": "grass", "roof_type": "open",
        "built_year": 1992, "dimensions_note": "Short RF (318ft) boosts LHB HR; quirky warehouse beyond RF"
    },
    {
        "team_id": 111, "team_abbr": "BOS", "park_name": "Fenway Park",
        "city": "Boston", "state": "MA",
        "dist_lf": 310, "dist_lcf": 379, "dist_cf": 390, "dist_rcf": 380, "dist_rf": 302,
        "wall_height_lf": 37, "wall_height_cf": 17, "wall_height_rf": 5,
        "altitude_ft": 20, "surface": "grass", "roof_type": "open",
        "built_year": 1912, "dimensions_note": "Green Monster (37ft LF wall) suppresses LHB HR but raises doubles; short RF corner"
    },
    {
        "team_id": 112, "team_abbr": "CHC", "park_name": "Wrigley Field",
        "city": "Chicago", "state": "IL",
        "dist_lf": 355, "dist_lcf": 368, "dist_cf": 400, "dist_rcf": 368, "dist_rf": 353,
        "wall_height_lf": 15, "wall_height_cf": 15, "wall_height_rf": 11,
        "altitude_ft": 596, "surface": "grass", "roof_type": "open",
        "built_year": 1914, "dimensions_note": "Ivy walls; wind off Lake Michigan is a huge factor — blowing out = HR paradise"
    },
    {
        "team_id": 113, "team_abbr": "CIN", "park_name": "Great American Ball Park",
        "city": "Cincinnati", "state": "OH",
        "dist_lf": 328, "dist_lcf": 370, "dist_cf": 404, "dist_rcf": 370, "dist_rf": 325,
        "wall_height_lf": 12, "wall_height_cf": 12, "wall_height_rf": 9,
        "altitude_ft": 489, "surface": "artificial", "roof_type": "open",
        "built_year": 2003, "dimensions_note": "Hitter-friendly; elevated altitude adds carry"
    },
    {
        "team_id": 114, "team_abbr": "CLE", "park_name": "Progressive Field",
        "city": "Cleveland", "state": "OH",
        "dist_lf": 325, "dist_lcf": 370, "dist_cf": 405, "dist_rcf": 375, "dist_rf": 325,
        "wall_height_lf": 19, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 659, "surface": "grass", "roof_type": "open",
        "built_year": 1994, "dimensions_note": "High LF wall (19ft 5in) suppresses RHB HR"
    },
    {
        "team_id": 115, "team_abbr": "COL", "park_name": "Coors Field",
        "city": "Denver", "state": "CO",
        "dist_lf": 347, "dist_lcf": 390, "dist_cf": 415, "dist_rcf": 375, "dist_rf": 350,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 5280, "surface": "grass", "roof_type": "open",
        "built_year": 1995, "dimensions_note": "Mile High altitude — ball travels ~9% further; largest HR factor in MLB"
    },
    {
        "team_id": 116, "team_abbr": "DET", "park_name": "Comerica Park",
        "city": "Detroit", "state": "MI",
        "dist_lf": 345, "dist_lcf": 370, "dist_cf": 420, "dist_rcf": 365, "dist_rf": 330,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 581, "surface": "grass", "roof_type": "open",
        "built_year": 2000, "dimensions_note": "Large park; deep CF (420ft) suppresses HR; pitchers park"
    },
    {
        "team_id": 117, "team_abbr": "HOU", "park_name": "Minute Maid Park",
        "city": "Houston", "state": "TX",
        "dist_lf": 315, "dist_lcf": 362, "dist_cf": 409, "dist_rcf": 373, "dist_rf": 326,
        "wall_height_lf": 19, "wall_height_cf": 10, "wall_height_rf": 7,
        "altitude_ft": 43, "surface": "artificial", "roof_type": "retractable",
        "built_year": 2000, "dimensions_note": "Tal's Hill removed 2017; LF wall (19ft) and shallow corner boost HR"
    },
    {
        "team_id": 118, "team_abbr": "KC", "park_name": "Kauffman Stadium",
        "city": "Kansas City", "state": "MO",
        "dist_lf": 330, "dist_lcf": 387, "dist_cf": 410, "dist_rcf": 387, "dist_rf": 330,
        "wall_height_lf": 9, "wall_height_cf": 9, "wall_height_rf": 9,
        "altitude_ft": 820, "surface": "artificial", "roof_type": "open",
        "built_year": 1973, "dimensions_note": "Symmetrical; moderately pitcher-friendly"
    },
    {
        "team_id": 119, "team_abbr": "LAD", "park_name": "Dodger Stadium",
        "city": "Los Angeles", "state": "CA",
        "dist_lf": 330, "dist_lcf": 375, "dist_cf": 395, "dist_rcf": 375, "dist_rf": 330,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 512, "surface": "grass", "roof_type": "open",
        "built_year": 1962, "dimensions_note": "Historically pitcher-friendly; dome-like marine layer suppresses carry at night"
    },
    {
        "team_id": 120, "team_abbr": "WSN", "park_name": "Nationals Park",
        "city": "Washington", "state": "DC",
        "dist_lf": 336, "dist_lcf": 377, "dist_cf": 402, "dist_rcf": 370, "dist_rf": 335,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 25, "surface": "grass", "roof_type": "open",
        "built_year": 2008, "dimensions_note": "Neutral park; humid DC summers slightly suppress carry"
    },
    {
        "team_id": 121, "team_abbr": "NYM", "park_name": "Citi Field",
        "city": "Queens", "state": "NY",
        "dist_lf": 335, "dist_lcf": 379, "dist_cf": 408, "dist_rcf": 375, "dist_rf": 330,
        "wall_height_lf": 16, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 30, "surface": "grass", "roof_type": "open",
        "built_year": 2009, "dimensions_note": "Marine air from Atlantic; LF wall 16ft; historically suppresses LHB HR"
    },
    {
        "team_id": 133, "team_abbr": "OAK", "park_name": "Sutter Health Park",
        "city": "Sacramento", "state": "CA",
        "dist_lf": 330, "dist_lcf": 367, "dist_cf": 400, "dist_rcf": 365, "dist_rf": 325,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 25, "surface": "grass", "roof_type": "open",
        "built_year": 1999, "dimensions_note": "A's relocated from Oakland Coliseum to Sacramento for 2025"
    },
    {
        "team_id": 134, "team_abbr": "PIT", "park_name": "PNC Park",
        "city": "Pittsburgh", "state": "PA",
        "dist_lf": 325, "dist_lcf": 383, "dist_cf": 399, "dist_rcf": 375, "dist_rf": 320,
        "wall_height_lf": 6, "wall_height_cf": 10, "wall_height_rf": 21,
        "altitude_ft": 730, "surface": "grass", "roof_type": "open",
        "built_year": 2001, "dimensions_note": "High RF wall (21ft) suppresses LHB HR; generally pitchers' park"
    },
    {
        "team_id": 135, "team_abbr": "SD", "park_name": "Petco Park",
        "city": "San Diego", "state": "CA",
        "dist_lf": 336, "dist_lcf": 367, "dist_cf": 396, "dist_rcf": 391, "dist_rf": 322,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 62, "surface": "grass", "roof_type": "open",
        "built_year": 2004, "dimensions_note": "Marine layer from Pacific; perennial pitchers' park"
    },
    {
        "team_id": 136, "team_abbr": "SEA", "park_name": "T-Mobile Park",
        "city": "Seattle", "state": "WA",
        "dist_lf": 331, "dist_lcf": 378, "dist_cf": 401, "dist_rcf": 381, "dist_rf": 326,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 23, "surface": "artificial", "roof_type": "retractable",
        "built_year": 1999, "dimensions_note": "Roof closes in rain; marine damp air suppresses HR"
    },
    {
        "team_id": 137, "team_abbr": "SF", "park_name": "Oracle Park",
        "city": "San Francisco", "state": "CA",
        "dist_lf": 339, "dist_lcf": 364, "dist_cf": 399, "dist_rcf": 421, "dist_rf": 309,
        "wall_height_lf": 8, "wall_height_cf": 25, "wall_height_rf": 8,
        "altitude_ft": 12, "surface": "grass", "roof_type": "open",
        "built_year": 2000, "dimensions_note": "Deep RC and high CF wall; bay winds suppress; extreme pitchers' park"
    },
    {
        "team_id": 138, "team_abbr": "STL", "park_name": "Busch Stadium",
        "city": "St. Louis", "state": "MO",
        "dist_lf": 336, "dist_lcf": 375, "dist_cf": 400, "dist_rcf": 375, "dist_rf": 335,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 466, "surface": "grass", "roof_type": "open",
        "built_year": 2006, "dimensions_note": "Neutral symmetric park; St. Louis summer heat helps some carry"
    },
    {
        "team_id": 139, "team_abbr": "TB", "park_name": "Tropicana Field",
        "city": "St. Petersburg", "state": "FL",
        "dist_lf": 315, "dist_lcf": 370, "dist_cf": 404, "dist_rcf": 370, "dist_rf": 322,
        "wall_height_lf": 11, "wall_height_cf": 10, "wall_height_rf": 5,
        "altitude_ft": 12, "surface": "artificial", "roof_type": "fixed_dome",
        "built_year": 1990, "dimensions_note": "Fixed dome; catwalk rules unique; artificial turf speeds up ground balls"
    },
    {
        "team_id": 140, "team_abbr": "TEX", "park_name": "Globe Life Field",
        "city": "Arlington", "state": "TX",
        "dist_lf": 329, "dist_lcf": 372, "dist_cf": 407, "dist_rcf": 374, "dist_rf": 326,
        "wall_height_lf": 8, "wall_height_cf": 14, "wall_height_rf": 8,
        "altitude_ft": 551, "surface": "artificial", "roof_type": "retractable",
        "built_year": 2020, "dimensions_note": "Climate-controlled eliminates Texas heat factor; moderate HR environment"
    },
    {
        "team_id": 141, "team_abbr": "TOR", "park_name": "Rogers Centre",
        "city": "Toronto", "state": "ON",
        "dist_lf": 328, "dist_lcf": 375, "dist_cf": 400, "dist_rcf": 375, "dist_rf": 328,
        "wall_height_lf": 10, "wall_height_cf": 10, "wall_height_rf": 10,
        "altitude_ft": 243, "surface": "artificial", "roof_type": "retractable",
        "built_year": 1989, "dimensions_note": "Hard artificial turf; controlled environment; elevated slightly helps carry"
    },
    {
        "team_id": 142, "team_abbr": "MIN", "park_name": "Target Field",
        "city": "Minneapolis", "state": "MN",
        "dist_lf": 339, "dist_lcf": 377, "dist_cf": 404, "dist_rcf": 367, "dist_rf": 328,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 23,
        "altitude_ft": 830, "surface": "grass", "roof_type": "open",
        "built_year": 2010, "dimensions_note": "High RF wall (23ft) suppresses RHB HRs; cold MN springs/falls reduce carry"
    },
    {
        "team_id": 143, "team_abbr": "PHI", "park_name": "Citizens Bank Park",
        "city": "Philadelphia", "state": "PA",
        "dist_lf": 329, "dist_lcf": 374, "dist_cf": 401, "dist_rcf": 369, "dist_rf": 330,
        "wall_height_lf": 8, "wall_height_cf": 12, "wall_height_rf": 8,
        "altitude_ft": 43, "surface": "grass", "roof_type": "open",
        "built_year": 2004, "dimensions_note": "Hitter-friendly; humid Philadelphia summers"
    },
    {
        "team_id": 144, "team_abbr": "ATL", "park_name": "Truist Park",
        "city": "Cumberland", "state": "GA",
        "dist_lf": 335, "dist_lcf": 380, "dist_cf": 400, "dist_rcf": 375, "dist_rf": 325,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 1050, "surface": "grass", "roof_type": "open",
        "built_year": 2017, "dimensions_note": "Elevated (1050ft) boosts carry; warm humid summers"
    },
    {
        "team_id": 145, "team_abbr": "CWS", "park_name": "Guaranteed Rate Field",
        "city": "Chicago", "state": "IL",
        "dist_lf": 330, "dist_lcf": 377, "dist_cf": 400, "dist_rcf": 372, "dist_rf": 335,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 595, "surface": "grass", "roof_type": "open",
        "built_year": 1991, "dimensions_note": "Hitter-friendly; Chicago South Side winds can go either direction"
    },
    {
        "team_id": 146, "team_abbr": "MIA", "park_name": "loanDepot park",
        "city": "Miami", "state": "FL",
        "dist_lf": 344, "dist_lcf": 386, "dist_cf": 418, "dist_rcf": 392, "dist_rf": 335,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 8, "surface": "artificial", "roof_type": "retractable",
        "built_year": 2012, "dimensions_note": "Largest dimensions in NL; consistent pitchers' park; climate-controlled"
    },
    {
        "team_id": 147, "team_abbr": "NYY", "park_name": "Yankee Stadium",
        "city": "New York", "state": "NY",
        "dist_lf": 318, "dist_lcf": 399, "dist_cf": 408, "dist_rcf": 385, "dist_rf": 314,
        "wall_height_lf": 8, "wall_height_cf": 9, "wall_height_rf": 8,
        "altitude_ft": 50, "surface": "grass", "roof_type": "open",
        "built_year": 2009, "dimensions_note": "Short LF & RF corners (318/314) are extreme HR boosts for LHB and RHB power"
    },
    {
        "team_id": 158, "team_abbr": "MIL", "park_name": "American Family Field",
        "city": "Milwaukee", "state": "WI",
        "dist_lf": 344, "dist_lcf": 371, "dist_cf": 400, "dist_rcf": 374, "dist_rf": 345,
        "wall_height_lf": 8, "wall_height_cf": 8, "wall_height_rf": 8,
        "altitude_ft": 635, "surface": "artificial", "roof_type": "retractable",
        "built_year": 2001, "dimensions_note": "Retractable roof; moderate elevation; artificial turf"
    },
]

# Altitude carry adjustment: each 1000ft elevation ≈ +2.5% ball travel.
# Coors (5280ft) is ~+13% vs sea level.
def _altitude_carry_factor(altitude_ft: int) -> float:
    """Return multiplier for ball carry relative to sea level."""
    return round(1.0 + (altitude_ft / 1000) * 0.025, 4)


def upsert_park_dimensions(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        create table if not exists dim_park_dimensions (
            team_id            integer primary key,
            team_abbr          text,
            park_name          text,
            city               text,
            state              text,
            dist_lf            integer,
            dist_lcf           integer,
            dist_cf            integer,
            dist_rcf           integer,
            dist_rf            integer,
            wall_height_lf     integer,
            wall_height_cf     integer,
            wall_height_rf     integer,
            altitude_ft        integer,
            altitude_carry_factor double,
            surface            text,
            roof_type          text,
            built_year         integer,
            dimensions_note    text
        )
        """
    )

    df = pd.DataFrame(PARK_DIMENSIONS)
    df["altitude_carry_factor"] = df["altitude_ft"].apply(_altitude_carry_factor)
    df = df[[
        "team_id", "team_abbr", "park_name", "city", "state",
        "dist_lf", "dist_lcf", "dist_cf", "dist_rcf", "dist_rf",
        "wall_height_lf", "wall_height_cf", "wall_height_rf",
        "altitude_ft", "altitude_carry_factor",
        "surface", "roof_type", "built_year", "dimensions_note",
    ]]

    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ux_dim_park_dimensions_tid ON dim_park_dimensions (team_id)"
    )
    conn.execute(
        """
        insert into dim_park_dimensions
        select * from df
        on conflict (team_id) do update set
            team_abbr             = excluded.team_abbr,
            park_name             = excluded.park_name,
            city                  = excluded.city,
            state                 = excluded.state,
            dist_lf               = excluded.dist_lf,
            dist_lcf              = excluded.dist_lcf,
            dist_cf               = excluded.dist_cf,
            dist_rcf              = excluded.dist_rcf,
            dist_rf               = excluded.dist_rf,
            wall_height_lf        = excluded.wall_height_lf,
            wall_height_cf        = excluded.wall_height_cf,
            wall_height_rf        = excluded.wall_height_rf,
            altitude_ft           = excluded.altitude_ft,
            altitude_carry_factor = excluded.altitude_carry_factor,
            surface               = excluded.surface,
            roof_type             = excluded.roof_type,
            built_year            = excluded.built_year,
            dimensions_note       = excluded.dimensions_note
        """
    )
    count = conn.execute("select count(*) from dim_park_dimensions").fetchone()[0]
    print(f"[park-dimensions] dim_park_dimensions rows: {count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upsert ballpark dimensions into DuckDB")
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    with duckdb.connect(str(db_path)) as conn:
        upsert_park_dimensions(conn)


if __name__ == "__main__":
    main()
