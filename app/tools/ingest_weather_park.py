"""Ingest static park factor data + live weather from Open-Meteo (free, no API key).

Creates two DuckDB tables:
  dim_park_factors   — static park HR/run factors per MLB stadium
  fact_game_weather  — daily weather observations per game_id

Run standalone:
    python tools/ingest_weather_park.py
Or via pipeline:
    python tools/run_pipeline.py ingest-weather
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
import requests


# ---------------------------------------------------------------------------
# Static park factor data (FanGraphs 3-yr averages, updated for 2024 season)
# hr_factor and run_factor: 100 = league average; >100 favors hitters
# handedness factors split by batter side (L/R) where available
# is_indoor: 1 = fully enclosed / retractable roof (weather less relevant)
# ---------------------------------------------------------------------------
PARK_FACTORS: list[dict[str, Any]] = [
    # team_id, team_abbr, park_name, lat, lon, is_indoor, hr_factor, run_factor, hr_l, hr_r
    {"team_id": 108, "team_abbr": "LAA", "park_name": "Angel Stadium",          "lat": 33.8003,  "lon": -117.8827, "is_indoor": 0, "hr_factor": 97,  "run_factor": 99,  "handedness_hr_factor_l": 95,  "handedness_hr_factor_r": 99},
    {"team_id": 109, "team_abbr": "ARI", "park_name": "Chase Field",            "lat": 33.4453,  "lon": -112.0667, "is_indoor": 1, "hr_factor": 89,  "run_factor": 101, "handedness_hr_factor_l": 91,  "handedness_hr_factor_r": 88},
    {"team_id": 110, "team_abbr": "BAL", "park_name": "Camden Yards",           "lat": 39.2838,  "lon": -76.6218,  "is_indoor": 0, "hr_factor": 110, "run_factor": 106, "handedness_hr_factor_l": 106, "handedness_hr_factor_r": 113},
    {"team_id": 111, "team_abbr": "BOS", "park_name": "Fenway Park",            "lat": 42.3467,  "lon": -71.0972,  "is_indoor": 0, "hr_factor": 96,  "run_factor": 101, "handedness_hr_factor_l": 109, "handedness_hr_factor_r": 88},
    {"team_id": 112, "team_abbr": "CHC", "park_name": "Wrigley Field",          "lat": 41.9484,  "lon": -87.6553,  "is_indoor": 0, "hr_factor": 106, "run_factor": 101, "handedness_hr_factor_l": 103, "handedness_hr_factor_r": 108},
    {"team_id": 113, "team_abbr": "CIN", "park_name": "Great American Ball Park","lat": 39.0976, "lon": -84.5082,  "is_indoor": 0, "hr_factor": 114, "run_factor": 106, "handedness_hr_factor_l": 111, "handedness_hr_factor_r": 116},
    {"team_id": 114, "team_abbr": "CLE", "park_name": "Progressive Field",      "lat": 41.4960,  "lon": -81.6852,  "is_indoor": 0, "hr_factor": 100, "run_factor": 100, "handedness_hr_factor_l": 98,  "handedness_hr_factor_r": 102},
    {"team_id": 115, "team_abbr": "COL", "park_name": "Coors Field",            "lat": 39.7559,  "lon": -104.9942, "is_indoor": 0, "hr_factor": 136, "run_factor": 117, "handedness_hr_factor_l": 134, "handedness_hr_factor_r": 137},
    {"team_id": 116, "team_abbr": "DET", "park_name": "Comerica Park",          "lat": 42.3390,  "lon": -83.0485,  "is_indoor": 0, "hr_factor": 89,  "run_factor": 96,  "handedness_hr_factor_l": 85,  "handedness_hr_factor_r": 92},
    {"team_id": 117, "team_abbr": "HOU", "park_name": "Minute Maid Park",       "lat": 29.7573,  "lon": -95.3555,  "is_indoor": 1, "hr_factor": 109, "run_factor": 104, "handedness_hr_factor_l": 112, "handedness_hr_factor_r": 106},
    {"team_id": 118, "team_abbr": "KC",  "park_name": "Kauffman Stadium",       "lat": 39.0517,  "lon": -94.4803,  "is_indoor": 0, "hr_factor": 96,  "run_factor": 97,  "handedness_hr_factor_l": 96,  "handedness_hr_factor_r": 96},
    {"team_id": 119, "team_abbr": "LAD", "park_name": "Dodger Stadium",         "lat": 34.0739,  "lon": -118.2400, "is_indoor": 0, "hr_factor": 95,  "run_factor": 97,  "handedness_hr_factor_l": 94,  "handedness_hr_factor_r": 96},
    {"team_id": 120, "team_abbr": "WSN", "park_name": "Nationals Park",         "lat": 38.8730,  "lon": -77.0074,  "is_indoor": 0, "hr_factor": 100, "run_factor": 102, "handedness_hr_factor_l": 98,  "handedness_hr_factor_r": 101},
    {"team_id": 121, "team_abbr": "NYM", "park_name": "Citi Field",             "lat": 40.7571,  "lon": -73.8458,  "is_indoor": 0, "hr_factor": 99,  "run_factor": 100, "handedness_hr_factor_l": 95,  "handedness_hr_factor_r": 102},
    {"team_id": 133, "team_abbr": "OAK", "park_name": "Sutter Health Park",     "lat": 38.5810,  "lon": -121.5006, "is_indoor": 0, "hr_factor": 87,  "run_factor": 91,  "handedness_hr_factor_l": 85,  "handedness_hr_factor_r": 89},
    {"team_id": 134, "team_abbr": "PIT", "park_name": "PNC Park",               "lat": 40.4469,  "lon": -80.0057,  "is_indoor": 0, "hr_factor": 91,  "run_factor": 97,  "handedness_hr_factor_l": 88,  "handedness_hr_factor_r": 94},
    {"team_id": 135, "team_abbr": "SD",  "park_name": "Petco Park",             "lat": 32.7076,  "lon": -117.1570, "is_indoor": 0, "hr_factor": 89,  "run_factor": 93,  "handedness_hr_factor_l": 87,  "handedness_hr_factor_r": 91},
    {"team_id": 136, "team_abbr": "SEA", "park_name": "T-Mobile Park",          "lat": 47.5914,  "lon": -122.3325, "is_indoor": 0, "hr_factor": 87,  "run_factor": 93,  "handedness_hr_factor_l": 85,  "handedness_hr_factor_r": 89},
    {"team_id": 137, "team_abbr": "SF",  "park_name": "Oracle Park",            "lat": 37.7786,  "lon": -122.3893, "is_indoor": 0, "hr_factor": 82,  "run_factor": 91,  "handedness_hr_factor_l": 79,  "handedness_hr_factor_r": 84},
    {"team_id": 138, "team_abbr": "STL", "park_name": "Busch Stadium",          "lat": 38.6226,  "lon": -90.1928,  "is_indoor": 0, "hr_factor": 95,  "run_factor": 97,  "handedness_hr_factor_l": 93,  "handedness_hr_factor_r": 97},
    {"team_id": 139, "team_abbr": "TB",  "park_name": "Tropicana Field",        "lat": 27.7683,  "lon": -82.6534,  "is_indoor": 1, "hr_factor": 96,  "run_factor": 97,  "handedness_hr_factor_l": 96,  "handedness_hr_factor_r": 96},
    {"team_id": 140, "team_abbr": "TEX", "park_name": "Globe Life Field",       "lat": 32.7512,  "lon": -97.0832,  "is_indoor": 1, "hr_factor": 100, "run_factor": 101, "handedness_hr_factor_l": 98,  "handedness_hr_factor_r": 102},
    {"team_id": 141, "team_abbr": "TOR", "park_name": "Rogers Centre",          "lat": 43.6414,  "lon": -79.3894,  "is_indoor": 1, "hr_factor": 102, "run_factor": 101, "handedness_hr_factor_l": 100, "handedness_hr_factor_r": 104},
    {"team_id": 142, "team_abbr": "MIN", "park_name": "Target Field",           "lat": 44.9817,  "lon": -93.2778,  "is_indoor": 0, "hr_factor": 97,  "run_factor": 98,  "handedness_hr_factor_l": 96,  "handedness_hr_factor_r": 98},
    {"team_id": 143, "team_abbr": "PHI", "park_name": "Citizens Bank Park",     "lat": 39.9061,  "lon": -75.1665,  "is_indoor": 0, "hr_factor": 106, "run_factor": 103, "handedness_hr_factor_l": 104, "handedness_hr_factor_r": 108},
    {"team_id": 144, "team_abbr": "ATL", "park_name": "Truist Park",            "lat": 33.8908,  "lon": -84.4677,  "is_indoor": 0, "hr_factor": 106, "run_factor": 103, "handedness_hr_factor_l": 104, "handedness_hr_factor_r": 108},
    {"team_id": 145, "team_abbr": "CWS", "park_name": "Guaranteed Rate Field",  "lat": 41.8299,  "lon": -87.6338,  "is_indoor": 0, "hr_factor": 107, "run_factor": 103, "handedness_hr_factor_l": 105, "handedness_hr_factor_r": 109},
    {"team_id": 146, "team_abbr": "MIA", "park_name": "LoanDepot Park",         "lat": 25.7781,  "lon": -80.2198,  "is_indoor": 1, "hr_factor": 89,  "run_factor": 91,  "handedness_hr_factor_l": 88,  "handedness_hr_factor_r": 90},
    {"team_id": 147, "team_abbr": "NYY", "park_name": "Yankee Stadium",         "lat": 40.8296,  "lon": -73.9262,  "is_indoor": 0, "hr_factor": 109, "run_factor": 104, "handedness_hr_factor_l": 106, "handedness_hr_factor_r": 112},
    {"team_id": 158, "team_abbr": "MIL", "park_name": "American Family Field",  "lat": 43.0280,  "lon": -87.9712,  "is_indoor": 1, "hr_factor": 108, "run_factor": 104, "handedness_hr_factor_l": 106, "handedness_hr_factor_r": 110},
]

# Wind direction label mapping (degrees → compass label, 22.5° bins)
_WIND_LABELS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

# Approximate park field orientation (home plate -> center field), degrees from true north.
# MLB parks typically face NE; where unavailable we default to 60 deg.
_PARK_HEADING_BY_TEAM: dict[int, float] = {
    108: 62.0, 109: 51.0, 110: 61.0, 111: 53.0, 112: 52.0, 113: 59.0,
    114: 57.0, 115: 58.0, 116: 63.0, 117: 60.0, 118: 63.0, 119: 56.0,
    120: 60.0, 121: 59.0, 133: 58.0, 134: 55.0, 135: 56.0, 136: 56.0,
    137: 75.0, 138: 57.0, 139: 60.0, 140: 58.0, 141: 60.0, 142: 62.0,
    143: 59.0, 144: 61.0, 145: 60.0, 146: 59.0, 147: 59.0, 158: 60.0,
}

_TEAM_TZ_BY_TEAM: dict[int, str] = {
    108: "America/Los_Angeles", 109: "America/Phoenix", 110: "America/New_York",
    111: "America/New_York", 112: "America/Chicago", 113: "America/New_York",
    114: "America/New_York", 115: "America/Denver", 116: "America/New_York",
    117: "America/Chicago", 118: "America/Chicago", 119: "America/Los_Angeles",
    120: "America/New_York", 121: "America/New_York", 133: "America/Los_Angeles",
    134: "America/New_York", 135: "America/Los_Angeles", 136: "America/Los_Angeles",
    137: "America/Los_Angeles", 138: "America/Chicago", 139: "America/New_York",
    140: "America/Chicago", 141: "America/Toronto", 142: "America/Chicago",
    143: "America/New_York", 144: "America/New_York", 145: "America/Chicago",
    146: "America/New_York", 147: "America/New_York", 158: "America/Chicago",
}


def _wind_label(deg: float | None) -> str | None:
    if deg is None:
        return None
    idx = int((deg + 11.25) / 22.5) % 16
    return _WIND_LABELS[idx]


def _celsius_to_f(c: float) -> float:
    return round(c * 9 / 5 + 32, 1)


def _kmh_to_mph(kmh: float) -> float:
    return round(kmh * 0.621371, 1)


def _mm_to_in(mm: float) -> float:
    return round(mm / 25.4, 3)


def _parse_game_duration_minutes(game_duration: str | None) -> int:
    if not game_duration:
        return 180
    s = str(game_duration).strip()
    if ":" in s:
        try:
            h, m = s.split(":", 1)
            return max(120, min(300, int(h) * 60 + int(m)))
        except Exception:
            return 180
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        val = int(digits)
        if val >= 100:
            return max(120, min(300, val))
    return 180


def _parse_local_start_dt(game_date: str, day_night: str | None, tz_name: str) -> datetime:
    date_str = str(game_date)[:10]
    try:
        base = datetime.fromisoformat(date_str)
    except Exception:
        base = datetime.utcnow()
    dn = (day_night or "").strip().lower()
    if dn.startswith("n"):
        hh, mm = 19, 10
    elif dn.startswith("d"):
        hh, mm = 13, 10
    else:
        hh, mm = 16, 40
    return base.replace(hour=hh, minute=mm, second=0, microsecond=0, tzinfo=ZoneInfo(tz_name))


def _parse_clock_hhmm(clock_text: str | None) -> tuple[int, int] | None:
    if not clock_text:
        return None
    raw = str(clock_text).strip().lower().replace(".", "")
    ampm = None
    if raw.endswith("am"):
        ampm = "am"
        raw = raw[:-2].strip()
    elif raw.endswith("pm"):
        ampm = "pm"
        raw = raw[:-2].strip()

    if ":" not in raw:
        return None
    try:
        hh, mm = raw.split(":", 1)
        h = int("".join(ch for ch in hh if ch.isdigit()))
        m = int("".join(ch for ch in mm if ch.isdigit())[:2])
        if ampm == "pm" and h < 12:
            h += 12
        if ampm == "am" and h == 12:
            h = 0
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h, m
    except Exception:
        return None
    return None


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _solar_position_noaa(local_dt: datetime, lat_deg: float, lon_deg: float) -> tuple[float, float, float]:
    """Return (sun_alt_deg, sun_az_deg, solar_declination_deg)."""
    day_of_year = local_dt.timetuple().tm_yday
    hour = local_dt.hour + local_dt.minute / 60.0 + local_dt.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (day_of_year - 1 + (hour - 12.0) / 24.0)

    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    decl_rad = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )

    tz_offset_hours = (local_dt.utcoffset() or timedelta()).total_seconds() / 3600.0
    time_offset = eqtime + 4.0 * lon_deg - 60.0 * tz_offset_hours
    true_solar_minutes = (hour * 60.0 + time_offset) % 1440.0
    hour_angle_deg = true_solar_minutes / 4.0 - 180.0
    hour_angle_rad = math.radians(hour_angle_deg)

    lat_rad = math.radians(lat_deg)
    cos_zenith = (
        math.sin(lat_rad) * math.sin(decl_rad)
        + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(hour_angle_rad)
    )
    cos_zenith = max(-1.0, min(1.0, cos_zenith))
    zenith_rad = math.acos(cos_zenith)
    sun_alt_deg = 90.0 - math.degrees(zenith_rad)

    az_rad = math.atan2(
        math.sin(hour_angle_rad),
        math.cos(hour_angle_rad) * math.sin(lat_rad) - math.tan(decl_rad) * math.cos(lat_rad),
    )
    sun_az_deg = (math.degrees(az_rad) + 180.0) % 360.0

    return round(sun_alt_deg, 3), round(sun_az_deg, 3), round(math.degrees(decl_rad), 3)


def _sun_glare_index(
    sun_alt_deg: float,
    sun_az_deg: float,
    gaze_az_deg: float,
    cf_wall_height_ft: float,
    dist_cf_ft: float,
) -> float:
    if sun_alt_deg <= 0.0 or sun_alt_deg >= 50.0:
        return 0.0

    # Sun in eye-line strongest at low-to-mid altitudes and small azimuth offset.
    diff = _angle_diff_deg(sun_az_deg, gaze_az_deg)
    if diff > 45.0:
        return 0.0

    dir_factor = 1.0 - (diff / 45.0)
    if sun_alt_deg <= 12.0:
        alt_factor = sun_alt_deg / 12.0
    else:
        alt_factor = 1.0 - ((sun_alt_deg - 12.0) / 38.0)

    # Small shielding effect from the CF wall angle from home plate perspective.
    shield_angle_deg = math.degrees(math.atan2(max(cf_wall_height_ft, 0.0), max(dist_cf_ft, 1.0)))
    shield_factor = 0.0
    if sun_alt_deg < shield_angle_deg + 1.0 and diff < 20.0:
        shield_factor = min(0.25, (shield_angle_deg + 1.0 - sun_alt_deg) / 10.0)

    glare = dir_factor * max(0.0, alt_factor) * (1.0 - shield_factor)
    return round(max(0.0, min(1.0, glare)), 4)


def _inning_bucket_means(start_v: float, mid_v: float, end_v: float) -> tuple[float, float, float]:
    """Approximate inning-level progression buckets (1-3, 4-6, 7-9).

    We use a piecewise-linear path across game time:
      innings 1-5 interpolate start->mid, innings 6-9 interpolate mid->end.
    """
    vals: list[float] = []
    for inn in range(1, 10):
        # Map inning to fraction of game completion in [0, 1].
        frac = (inn - 1) / 8.0
        if frac <= 0.5:
            local = frac / 0.5
            v = start_v + (mid_v - start_v) * local
        else:
            local = (frac - 0.5) / 0.5
            v = mid_v + (end_v - mid_v) * local
        vals.append(v)

    early = round(sum(vals[0:3]) / 3.0, 4)
    mid = round(sum(vals[3:6]) / 3.0, 4)
    late = round(sum(vals[6:9]) / 3.0, 4)
    return early, mid, late


def _fetch_weather_open_meteo(lat: float, lon: float, game_date: str) -> dict | None:
    """Fetch daily weather from Open-Meteo archive API (free, no API key)."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": game_date,
        "end_date": game_date,
        "daily": "temperature_2m_max,windspeed_10m_max,winddirection_10m_dominant,precipitation_sum",
        "temperature_unit": "celsius",
        "windspeed_unit": "kmh",
        "precipitation_unit": "mm",
        "timezone": "America/New_York",
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        daily = data.get("daily", {})
        if not daily.get("time") or not daily["time"]:
            return None
        temp_c = (daily.get("temperature_2m_max") or [None])[0]
        wind_kmh = (daily.get("windspeed_10m_max") or [None])[0]
        wind_deg = (daily.get("winddirection_10m_dominant") or [None])[0]
        precip_mm = (daily.get("precipitation_sum") or [None])[0]
        return {
            "temp_f": _celsius_to_f(temp_c) if temp_c is not None else None,
            "wind_speed_mph": _kmh_to_mph(wind_kmh) if wind_kmh is not None else None,
            "wind_dir_deg": wind_deg,
            "wind_dir_label": _wind_label(wind_deg),
            "precipitation_in": _mm_to_in(precip_mm) if precip_mm is not None else None,
        }
    except Exception as exc:
        print(f"  open-meteo error for {game_date} ({lat},{lon}): {exc}")
        return None


def _fetch_weather_forecast(lat: float, lon: float, game_date: str) -> dict | None:
    """Fetch weather forecast for future dates (Open-Meteo forecast API, also free)."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": game_date,
        "end_date": game_date,
        "daily": "temperature_2m_max,windspeed_10m_max,winddirection_10m_dominant,precipitation_probability_max",
        "temperature_unit": "celsius",
        "windspeed_unit": "kmh",
        "timezone": "America/New_York",
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        daily = data.get("daily", {})
        if not daily.get("time") or not daily["time"]:
            return None
        temp_c = (daily.get("temperature_2m_max") or [None])[0]
        wind_kmh = (daily.get("windspeed_10m_max") or [None])[0]
        wind_deg = (daily.get("winddirection_10m_dominant") or [None])[0]
        precip_pct = (daily.get("precipitation_probability_max") or [None])[0]
        return {
            "temp_f": _celsius_to_f(temp_c) if temp_c is not None else None,
            "wind_speed_mph": _kmh_to_mph(wind_kmh) if wind_kmh is not None else None,
            "wind_dir_deg": wind_deg,
            "wind_dir_label": _wind_label(wind_deg),
            # forecasts give probability %; store as fractional inches equivalent (proxy)
            "precipitation_in": round(precip_pct / 100, 3) if precip_pct is not None else None,
        }
    except Exception as exc:
        print(f"  open-meteo forecast error for {game_date} ({lat},{lon}): {exc}")
        return None


def upsert_park_factors(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        create table if not exists dim_park_factors (
            team_id                 integer primary key,
            team_abbr               text,
            park_name               text,
            lat                     double,
            lon                     double,
            local_tz                text,
            batter_to_cf_azimuth_deg double,
            is_indoor               integer,
            hr_factor               integer,
            run_factor              integer,
            handedness_hr_factor_l  integer,
            handedness_hr_factor_r  integer
        )
        """
    )
    conn.execute("alter table dim_park_factors add column if not exists local_tz text")
    conn.execute("alter table dim_park_factors add column if not exists batter_to_cf_azimuth_deg double")

    df = pd.DataFrame(PARK_FACTORS)
    if "local_tz" not in df.columns:
        df["local_tz"] = None
    if "batter_to_cf_azimuth_deg" not in df.columns:
        df["batter_to_cf_azimuth_deg"] = None
    df["local_tz"] = df.apply(
        lambda r: r["local_tz"] if pd.notna(r["local_tz"]) else _TEAM_TZ_BY_TEAM.get(int(r["team_id"]), "America/New_York"),
        axis=1,
    )
    df["batter_to_cf_azimuth_deg"] = df.apply(
        lambda r: float(r["batter_to_cf_azimuth_deg"])
        if pd.notna(r["batter_to_cf_azimuth_deg"])
        else _PARK_HEADING_BY_TEAM.get(int(r["team_id"]), 60.0),
        axis=1,
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ux_dim_park_factors_tid ON dim_park_factors (team_id)"
    )
    conn.execute(
        """
        insert into dim_park_factors
        select * from df
        on conflict (team_id) do update set
            team_abbr              = excluded.team_abbr,
            park_name              = excluded.park_name,
            lat                    = excluded.lat,
            lon                    = excluded.lon,
            local_tz               = excluded.local_tz,
            batter_to_cf_azimuth_deg = excluded.batter_to_cf_azimuth_deg,
            is_indoor              = excluded.is_indoor,
            hr_factor              = excluded.hr_factor,
            run_factor             = excluded.run_factor,
            handedness_hr_factor_l = excluded.handedness_hr_factor_l,
            handedness_hr_factor_r = excluded.handedness_hr_factor_r
        """
    )
    count = conn.execute("select count(*) from dim_park_factors").fetchone()[0]
    print(f"[park-factors] dim_park_factors rows: {count}")


def ingest_weather(conn: duckdb.DuckDBPyConnection, max_games: int | None) -> None:
    from datetime import date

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
            weather_source   text,   -- 'archive' | 'forecast'
            -- Solar geometry (degrees) at game start / midpoint / projected end
            sun_alt_start_deg double,
            sun_az_start_deg  double,
            sun_alt_mid_deg   double,
            sun_az_mid_deg    double,
            sun_alt_end_deg   double,
            sun_az_end_deg    double,
            -- Handedness-aware batter glare (0-1) and pitcher glare (0-1)
            sun_glare_lhb_start double,
            sun_glare_rhb_start double,
            sun_glare_lhb_peak  double,
            sun_glare_rhb_peak  double,
            sun_glare_pitcher_start double,
            sun_glare_pitcher_peak  double,
            sun_glare_lhb_early_avg double,
            sun_glare_lhb_mid_avg   double,
            sun_glare_lhb_late_avg  double,
            sun_glare_rhb_early_avg double,
            sun_glare_rhb_mid_avg   double,
            sun_glare_rhb_late_avg  double,
            sun_glare_pitcher_early_avg double,
            sun_glare_pitcher_mid_avg   double,
            sun_glare_pitcher_late_avg  double,
            -- Overall exposure/trend features
            sun_daylight_fraction   double,
            sun_transition_delta    double,
            sun_estimated_start_time integer,
            sun_time_source         text
        )
        """
    )
    for col_sql in [
        "alter table fact_game_weather add column if not exists sun_alt_start_deg double",
        "alter table fact_game_weather add column if not exists sun_az_start_deg double",
        "alter table fact_game_weather add column if not exists sun_alt_mid_deg double",
        "alter table fact_game_weather add column if not exists sun_az_mid_deg double",
        "alter table fact_game_weather add column if not exists sun_alt_end_deg double",
        "alter table fact_game_weather add column if not exists sun_az_end_deg double",
        "alter table fact_game_weather add column if not exists sun_glare_lhb_start double",
        "alter table fact_game_weather add column if not exists sun_glare_rhb_start double",
        "alter table fact_game_weather add column if not exists sun_glare_lhb_peak double",
        "alter table fact_game_weather add column if not exists sun_glare_rhb_peak double",
        "alter table fact_game_weather add column if not exists sun_glare_pitcher_start double",
        "alter table fact_game_weather add column if not exists sun_glare_pitcher_peak double",
        "alter table fact_game_weather add column if not exists sun_glare_lhb_early_avg double",
        "alter table fact_game_weather add column if not exists sun_glare_lhb_mid_avg double",
        "alter table fact_game_weather add column if not exists sun_glare_lhb_late_avg double",
        "alter table fact_game_weather add column if not exists sun_glare_rhb_early_avg double",
        "alter table fact_game_weather add column if not exists sun_glare_rhb_mid_avg double",
        "alter table fact_game_weather add column if not exists sun_glare_rhb_late_avg double",
        "alter table fact_game_weather add column if not exists sun_glare_pitcher_early_avg double",
        "alter table fact_game_weather add column if not exists sun_glare_pitcher_mid_avg double",
        "alter table fact_game_weather add column if not exists sun_glare_pitcher_late_avg double",
        "alter table fact_game_weather add column if not exists sun_daylight_fraction double",
        "alter table fact_game_weather add column if not exists sun_transition_delta double",
        "alter table fact_game_weather add column if not exists sun_estimated_start_time integer",
        "alter table fact_game_weather add column if not exists sun_time_source text",
    ]:
        conn.execute(col_sql)

    # Find all home-team games that don't have weather yet and have a valid date
    existing_game_ids: set[int] = set(
        int(r) for r in conn.execute("select game_id from fact_game_weather").fetchdf()["game_id"].tolist()
    )

    pending = conn.execute(
        """
        select
            tg.game_id,
            tg.game_date,
            tg.team_id as home_team_id,
            gm.day_night,
            gm.game_duration,
            gm.game_start_time_local
        from fact_team_game tg
        left join fact_game_metadata gm
          on tg.game_id = gm.game_id
        where tg.is_home = 1
          and tg.game_date is not null
          and tg.game_id is not null
        order by tg.game_date
        """
    ).fetchdf()

    pending = pending[~pending["game_id"].astype(int).isin(existing_game_ids)]
    if max_games:
        pending = pending.head(max_games)

    if pending.empty:
        print("[weather] all games already have weather data")
        return

    # Build team_id lookup from park factors + dimensions
    park_map: dict[int, dict] = {p["team_id"]: p for p in PARK_FACTORS}
    dim_map: dict[int, dict[str, float]] = {}
    try:
        dim_df = conn.execute(
            """
            select team_id, dist_cf, wall_height_cf
            from dim_park_dimensions
            """
        ).fetchdf()
        for _, dr in dim_df.iterrows():
            tid = int(dr["team_id"])
            dim_map[tid] = {
                "dist_cf": float(dr["dist_cf"]) if dr["dist_cf"] is not None else 400.0,
                "wall_height_cf": float(dr["wall_height_cf"]) if dr["wall_height_cf"] is not None else 8.0,
            }
    except Exception:
        pass

    today_str = date.today().isoformat()
    rows = []
    fetched = 0

    for _, row in pending.iterrows():
        game_id = int(row["game_id"])
        game_date = str(row["game_date"])[:10]  # ensure YYYY-MM-DD
        home_team_id = int(row["home_team_id"])
        day_night = row.get("day_night")
        game_duration = row.get("game_duration")
        game_start_time_local = row.get("game_start_time_local")

        park = park_map.get(home_team_id)
        if park is None:
            # Unknown team — skip weather but still mark indoor=0
            rows.append({
                "game_id": game_id, "game_date": game_date, "home_team_id": home_team_id,
                "is_indoor": 0, "temp_f": None, "wind_speed_mph": None,
                "wind_dir_deg": None, "wind_dir_label": None, "precipitation_in": None,
                "weather_source": None,
                "sun_alt_start_deg": None, "sun_az_start_deg": None,
                "sun_alt_mid_deg": None, "sun_az_mid_deg": None,
                "sun_alt_end_deg": None, "sun_az_end_deg": None,
                "sun_glare_lhb_start": None, "sun_glare_rhb_start": None,
                "sun_glare_lhb_peak": None, "sun_glare_rhb_peak": None,
                "sun_glare_pitcher_start": None, "sun_glare_pitcher_peak": None,
                "sun_glare_lhb_early_avg": None, "sun_glare_lhb_mid_avg": None, "sun_glare_lhb_late_avg": None,
                "sun_glare_rhb_early_avg": None, "sun_glare_rhb_mid_avg": None, "sun_glare_rhb_late_avg": None,
                "sun_glare_pitcher_early_avg": None, "sun_glare_pitcher_mid_avg": None, "sun_glare_pitcher_late_avg": None,
                "sun_daylight_fraction": None, "sun_transition_delta": None,
                "sun_estimated_start_time": 1, "sun_time_source": "unknown",
            })
            continue

        is_indoor = park["is_indoor"]

        # Indoor parks have controlled environment — no meaningful external weather
        if is_indoor:
            rows.append({
                "game_id": game_id, "game_date": game_date, "home_team_id": home_team_id,
                "is_indoor": 1, "temp_f": None, "wind_speed_mph": None,
                "wind_dir_deg": None, "wind_dir_label": None, "precipitation_in": None,
                "weather_source": "indoor",
                "sun_alt_start_deg": None, "sun_az_start_deg": None,
                "sun_alt_mid_deg": None, "sun_az_mid_deg": None,
                "sun_alt_end_deg": None, "sun_az_end_deg": None,
                "sun_glare_lhb_start": 0.0, "sun_glare_rhb_start": 0.0,
                "sun_glare_lhb_peak": 0.0, "sun_glare_rhb_peak": 0.0,
                "sun_glare_pitcher_start": 0.0, "sun_glare_pitcher_peak": 0.0,
                "sun_glare_lhb_early_avg": 0.0, "sun_glare_lhb_mid_avg": 0.0, "sun_glare_lhb_late_avg": 0.0,
                "sun_glare_rhb_early_avg": 0.0, "sun_glare_rhb_mid_avg": 0.0, "sun_glare_rhb_late_avg": 0.0,
                "sun_glare_pitcher_early_avg": 0.0, "sun_glare_pitcher_mid_avg": 0.0, "sun_glare_pitcher_late_avg": 0.0,
                "sun_daylight_fraction": 0.0, "sun_transition_delta": 0.0,
                "sun_estimated_start_time": 0, "sun_time_source": "indoor",
            })
            continue

        lat, lon = park["lat"], park["lon"]
        tz_name = _TEAM_TZ_BY_TEAM.get(home_team_id, "America/New_York")
        park_heading = _PARK_HEADING_BY_TEAM.get(home_team_id, 60.0)
        dims = dim_map.get(home_team_id, {"dist_cf": 400.0, "wall_height_cf": 8.0})

        start_dt = _parse_local_start_dt(game_date, str(day_night) if day_night is not None else None, tz_name)
        parsed_clock = _parse_clock_hhmm(str(game_start_time_local) if game_start_time_local is not None else None)
        sun_time_source = "day_night_heuristic"
        if parsed_clock is not None:
            start_dt = start_dt.replace(hour=parsed_clock[0], minute=parsed_clock[1])
            sun_time_source = "official_local_time"
        duration_minutes = _parse_game_duration_minutes(str(game_duration) if game_duration is not None else None)
        mid_dt = start_dt + timedelta(minutes=duration_minutes // 2)
        end_dt = start_dt + timedelta(minutes=duration_minutes)

        alt_s, az_s, _decl = _solar_position_noaa(start_dt, lat, lon)
        alt_m, az_m, _ = _solar_position_noaa(mid_dt, lat, lon)
        alt_e, az_e, _ = _solar_position_noaa(end_dt, lat, lon)

        # Batter gaze toward mound ~center-field line with slight handedness stance offset.
        lhb_gaze = (park_heading - 10.0) % 360.0
        rhb_gaze = (park_heading + 10.0) % 360.0
        pitcher_gaze = (park_heading + 180.0) % 360.0

        lhb_start = _sun_glare_index(alt_s, az_s, lhb_gaze, dims["wall_height_cf"], dims["dist_cf"])
        rhb_start = _sun_glare_index(alt_s, az_s, rhb_gaze, dims["wall_height_cf"], dims["dist_cf"])
        lhb_mid = _sun_glare_index(alt_m, az_m, lhb_gaze, dims["wall_height_cf"], dims["dist_cf"])
        rhb_mid = _sun_glare_index(alt_m, az_m, rhb_gaze, dims["wall_height_cf"], dims["dist_cf"])
        lhb_end = _sun_glare_index(alt_e, az_e, lhb_gaze, dims["wall_height_cf"], dims["dist_cf"])
        rhb_end = _sun_glare_index(alt_e, az_e, rhb_gaze, dims["wall_height_cf"], dims["dist_cf"])
        pit_start = _sun_glare_index(alt_s, az_s, pitcher_gaze, dims["wall_height_cf"], dims["dist_cf"])
        pit_mid = _sun_glare_index(alt_m, az_m, pitcher_gaze, dims["wall_height_cf"], dims["dist_cf"])
        pit_end = _sun_glare_index(alt_e, az_e, pitcher_gaze, dims["wall_height_cf"], dims["dist_cf"])

        lhb_early, lhb_mid_b, lhb_late = _inning_bucket_means(lhb_start, lhb_mid, lhb_end)
        rhb_early, rhb_mid_b, rhb_late = _inning_bucket_means(rhb_start, rhb_mid, rhb_end)
        pit_early, pit_mid_b, pit_late = _inning_bucket_means(pit_start, pit_mid, pit_end)

        daylight_fraction = sum(1 for x in (alt_s, alt_m, alt_e) if x > 0.0) / 3.0
        transition_delta = ((lhb_end + rhb_end) / 2.0) - ((lhb_start + rhb_start) / 2.0)

        # Choose archive vs forecast API depending on whether game is in the past
        if game_date <= today_str:
            weather = _fetch_weather_open_meteo(lat, lon, game_date)
            source = "archive"
        else:
            weather = _fetch_weather_forecast(lat, lon, game_date)
            source = "forecast"

        if weather is None:
            weather = {}

        rows.append({
            "game_id": game_id,
            "game_date": game_date,
            "home_team_id": home_team_id,
            "is_indoor": 0,
            **weather,
            "weather_source": source,
            "sun_alt_start_deg": alt_s,
            "sun_az_start_deg": az_s,
            "sun_alt_mid_deg": alt_m,
            "sun_az_mid_deg": az_m,
            "sun_alt_end_deg": alt_e,
            "sun_az_end_deg": az_e,
            "sun_glare_lhb_start": lhb_start,
            "sun_glare_rhb_start": rhb_start,
            "sun_glare_lhb_peak": max(lhb_start, lhb_mid, lhb_end),
            "sun_glare_rhb_peak": max(rhb_start, rhb_mid, rhb_end),
            "sun_glare_pitcher_start": pit_start,
            "sun_glare_pitcher_peak": max(pit_start, pit_mid, pit_end),
            "sun_glare_lhb_early_avg": lhb_early,
            "sun_glare_lhb_mid_avg": lhb_mid_b,
            "sun_glare_lhb_late_avg": lhb_late,
            "sun_glare_rhb_early_avg": rhb_early,
            "sun_glare_rhb_mid_avg": rhb_mid_b,
            "sun_glare_rhb_late_avg": rhb_late,
            "sun_glare_pitcher_early_avg": pit_early,
            "sun_glare_pitcher_mid_avg": pit_mid_b,
            "sun_glare_pitcher_late_avg": pit_late,
            "sun_daylight_fraction": round(daylight_fraction, 3),
            "sun_transition_delta": round(transition_delta, 4),
            "sun_estimated_start_time": 0 if parsed_clock is not None else 1,
            "sun_time_source": sun_time_source,
        })

        fetched += 1
        if fetched % 20 == 0:
            print(f"  fetched weather for {fetched} games...")
        time.sleep(0.1)  # Open-Meteo recommends < 10 req/s for free tier

    if rows:
        df = pd.DataFrame(rows)
        # Ensure all expected columns exist
        for col in [
            "temp_f", "wind_speed_mph", "wind_dir_deg", "wind_dir_label", "precipitation_in", "weather_source",
            "sun_alt_start_deg", "sun_az_start_deg", "sun_alt_mid_deg", "sun_az_mid_deg", "sun_alt_end_deg", "sun_az_end_deg",
            "sun_glare_lhb_start", "sun_glare_rhb_start", "sun_glare_lhb_peak", "sun_glare_rhb_peak",
            "sun_glare_pitcher_start", "sun_glare_pitcher_peak",
            "sun_glare_lhb_early_avg", "sun_glare_lhb_mid_avg", "sun_glare_lhb_late_avg",
            "sun_glare_rhb_early_avg", "sun_glare_rhb_mid_avg", "sun_glare_rhb_late_avg",
            "sun_glare_pitcher_early_avg", "sun_glare_pitcher_mid_avg", "sun_glare_pitcher_late_avg",
            "sun_daylight_fraction", "sun_transition_delta",
            "sun_estimated_start_time", "sun_time_source",
        ]:
            if col not in df.columns:
                df[col] = None
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS ux_fact_game_weather_gid ON fact_game_weather (game_id)"
        )
        conn.execute(
            """
            insert into fact_game_weather
            select * from df
            on conflict (game_id) do update set
                game_date        = excluded.game_date,
                home_team_id     = excluded.home_team_id,
                is_indoor        = excluded.is_indoor,
                temp_f           = excluded.temp_f,
                wind_speed_mph   = excluded.wind_speed_mph,
                wind_dir_deg     = excluded.wind_dir_deg,
                wind_dir_label   = excluded.wind_dir_label,
                precipitation_in = excluded.precipitation_in,
                weather_source   = excluded.weather_source,
                sun_alt_start_deg = excluded.sun_alt_start_deg,
                sun_az_start_deg = excluded.sun_az_start_deg,
                sun_alt_mid_deg = excluded.sun_alt_mid_deg,
                sun_az_mid_deg = excluded.sun_az_mid_deg,
                sun_alt_end_deg = excluded.sun_alt_end_deg,
                sun_az_end_deg = excluded.sun_az_end_deg,
                sun_glare_lhb_start = excluded.sun_glare_lhb_start,
                sun_glare_rhb_start = excluded.sun_glare_rhb_start,
                sun_glare_lhb_peak = excluded.sun_glare_lhb_peak,
                sun_glare_rhb_peak = excluded.sun_glare_rhb_peak,
                sun_glare_pitcher_start = excluded.sun_glare_pitcher_start,
                sun_glare_pitcher_peak = excluded.sun_glare_pitcher_peak,
                sun_glare_lhb_early_avg = excluded.sun_glare_lhb_early_avg,
                sun_glare_lhb_mid_avg = excluded.sun_glare_lhb_mid_avg,
                sun_glare_lhb_late_avg = excluded.sun_glare_lhb_late_avg,
                sun_glare_rhb_early_avg = excluded.sun_glare_rhb_early_avg,
                sun_glare_rhb_mid_avg = excluded.sun_glare_rhb_mid_avg,
                sun_glare_rhb_late_avg = excluded.sun_glare_rhb_late_avg,
                sun_glare_pitcher_early_avg = excluded.sun_glare_pitcher_early_avg,
                sun_glare_pitcher_mid_avg = excluded.sun_glare_pitcher_mid_avg,
                sun_glare_pitcher_late_avg = excluded.sun_glare_pitcher_late_avg,
                sun_daylight_fraction = excluded.sun_daylight_fraction,
                sun_transition_delta = excluded.sun_transition_delta,
                sun_estimated_start_time = excluded.sun_estimated_start_time,
                sun_time_source = excluded.sun_time_source
            """
        )
        total = conn.execute("select count(*) from fact_game_weather").fetchone()[0]
        print(f"[weather] inserted {len(rows)} weather records | fact_game_weather total: {total}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest park factors and weather data")
    parser.add_argument("--db-path", default="data/baseball.duckdb")
    parser.add_argument(
        "--max-weather-games",
        type=int,
        default=None,
        help="Cap number of new games to fetch weather for per run",
    )
    parser.add_argument("--skip-weather", action="store_true", help="Only update park factors, skip weather API")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    db_path = root / args.db_path

    with duckdb.connect(str(db_path)) as conn:
        upsert_park_factors(conn)
        if not args.skip_weather:
            ingest_weather(conn, max_games=args.max_weather_games)
        else:
            print("[weather] skipped (--skip-weather)")


if __name__ == "__main__":
    main()
