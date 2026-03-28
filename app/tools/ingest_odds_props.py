from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ODDS_API_BASE = "https://api.the-odds-api.com/v4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest sportsbook odds + props snapshots")
    parser.add_argument("--sport", default="baseball_mlb")
    parser.add_argument("--regions", default="us")
    parser.add_argument("--bookmakers", default="fanduel,draftkings")
    parser.add_argument("--catalog-path", default="config/mlb_prop_catalog.json")
    return parser.parse_args()


def _load_catalog(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_market_keys(catalog: dict[str, Any]) -> list[str]:
    keys: set[str] = {"h2h", "spreads", "totals"}
    for section in ("player_batting_props", "player_pitching_props", "team_game_props"):
        for item in catalog.get(section, []):
            market_key = item.get("market_key")
            if market_key:
                keys.add(market_key)
    for key in catalog.get("alternate_markets", []):
        keys.add(key)
    return sorted(keys)


def _request_json(url: str, params: dict[str, Any]) -> Any:
    resp = requests.get(url, params=params, timeout=45)
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "odds"
    data_dir.mkdir(parents=True, exist_ok=True)

    api_key = os.getenv("ODDS_API_KEY")
    if not api_key:
        print("ODDS_API_KEY not set; skipping odds ingest")
        return

    catalog = _load_catalog(root / args.catalog_path)
    market_keys = _collect_market_keys(catalog)

    ts = datetime.now(timezone.utc).isoformat()
    snapshot_path = data_dir / "props_snapshots.jsonl"
    observed_markets_path = data_dir / "observed_market_keys.json"

    event_params = {
        "apiKey": api_key,
        "regions": args.regions,
        "bookmakers": args.bookmakers,
        "markets": "h2h,spreads,totals",
        "oddsFormat": "american",
        "dateFormat": "iso",
    }

    events = _request_json(f"{ODDS_API_BASE}/sports/{args.sport}/odds", event_params)
    if not isinstance(events, list):
        print("No events returned")
        return

    observed_markets: set[str] = set()
    writes = 0

    with snapshot_path.open("a", encoding="utf-8") as f:
        for ev in events:
            event_id = ev.get("id")
            if not event_id:
                continue

            event_params = {
                "apiKey": api_key,
                "regions": args.regions,
                "bookmakers": args.bookmakers,
                "markets": ",".join(market_keys),
                "oddsFormat": "american",
                "dateFormat": "iso",
            }

            try:
                event_odds = _request_json(
                    f"{ODDS_API_BASE}/sports/{args.sport}/events/{event_id}/odds",
                    event_params,
                )
            except requests.HTTPError as exc:
                print(f"event odds fetch failed for {event_id}: {exc}")
                continue

            bookmakers = event_odds.get("bookmakers", []) if isinstance(event_odds, dict) else []
            for bm in bookmakers:
                for market in bm.get("markets", []):
                    mk = market.get("key")
                    if mk:
                        observed_markets.add(mk)

            payload = {
                "snapshot_time": ts,
                "sport": args.sport,
                "event": event_odds,
            }
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
            writes += 1

    if observed_markets:
        observed_markets_path.write_text(
            json.dumps({"observed_market_keys": sorted(observed_markets)}, indent=2),
            encoding="utf-8",
        )

    print(f"odds snapshot ingest complete: events_written={writes}, observed_markets={len(observed_markets)}")


if __name__ == "__main__":
    main()
