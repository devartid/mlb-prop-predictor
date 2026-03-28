"""
FastAPI backend for the MLB Prop Predictor GUI.
Exposes all pipeline operations as REST endpoints consumed by the frontend.
"""

import json
import subprocess
import sys
import tempfile
import threading
import uuid
from datetime import date
from pathlib import Path
from typing import Optional

import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ---------------------------------------------------------------------------
# Paths — handle both normal run and PyInstaller frozen bundle
# ---------------------------------------------------------------------------

if getattr(sys, "frozen", False):
    # Running as a packaged .app — data lives next to the bundle
    _BUNDLE_PARENT = Path(sys.executable).parent.parent.parent.parent  # .app/../
    APP_DIR    = _BUNDLE_PARENT / "app"
    if not APP_DIR.exists():
        APP_DIR = _BUNDLE_PARENT
    FRONTEND_DIR = Path(sys._MEIPASS) / "gui" / "frontend"
else:
    APP_DIR      = Path(__file__).parent.parent          # .../app/
    FRONTEND_DIR = Path(__file__).parent / "frontend"

# Always prefer the venv Python — it has duckdb, sklearn, pybaseball, etc.
_venv_py = APP_DIR / ".venv" / "bin" / "python3"
PYTHON   = str(_venv_py) if _venv_py.exists() else sys.executable

DATA_DIR        = APP_DIR / "data"
PREDICTIONS_DIR = DATA_DIR / "predictions"
DB_PATH         = DATA_DIR / "baseball.duckdb"
BOOKS_YAML      = APP_DIR / "config" / "books.yaml"
TOOLS_DIR       = APP_DIR / "tools"

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="MLB Prop Predictor", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ---------------------------------------------------------------------------
# Pipeline task tracker
# ---------------------------------------------------------------------------

_tasks: dict[str, dict] = {}   # task_id → {running, lines, returncode, command}


def _run_task(task_id: str, cmd: list[str], command: str) -> None:
    _tasks[task_id] = {"running": True, "lines": [], "returncode": None, "command": command}
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(APP_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in iter(proc.stdout.readline, ""):
            _tasks[task_id]["lines"].append(line.rstrip())
        proc.wait()
        _tasks[task_id]["returncode"] = proc.returncode
    except Exception as e:
        _tasks[task_id]["lines"].append(f"ERROR: {e}")
        _tasks[task_id]["returncode"] = 1
    finally:
        _tasks[task_id]["running"] = False


# ---------------------------------------------------------------------------
# Routes — static
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "db": DB_PATH.exists(),
        "predictions_dir": PREDICTIONS_DIR.exists(),
    }


# ---------------------------------------------------------------------------
# Routes — predictions
# ---------------------------------------------------------------------------

@app.get("/api/predictions/dates")
def prediction_dates():
    dates = sorted(
        [f.stem.replace("predictions_", "") for f in PREDICTIONS_DIR.glob("predictions_*.json")],
        reverse=True,
    )
    return {"dates": dates}


def _american_to_decimal(odds: int | None) -> float | None:
    if odds is None:
        return None
    try:
        o = int(odds)
    except (TypeError, ValueError):
        return None
    if o == 0:
        return None
    return (1.0 + o / 100.0) if o > 0 else (1.0 + 100.0 / abs(o))


def _recompute_for_books(pred: dict, books: list[str], kelly_fraction: float) -> dict:
    """Return a copy of pred with market_odds/best_book/EV/edge/kelly recomputed
    for the given book selection, using the stored book_odds snapshot."""
    p = dict(pred)
    book_odds: dict = p.get("book_odds") or {}

    # Filter to only configured books (exclude meta entries like 'consensus'/'open')
    _meta = {"consensus", "open"}
    candidates = {
        b: v for b, v in book_odds.items()
        if b in books and b not in _meta and v is not None
    }

    if candidates:
        best_book = max(candidates, key=lambda b: _american_to_decimal(candidates[b]) or 0)
        best_odds = candidates[best_book]
    else:
        best_book = None
        best_odds = None

    p["best_book"]   = best_book
    p["market_odds"] = best_odds

    # Recompute EV and Kelly from stored fair_prob + model prob
    final_prob = p.get("final_prob") or 0.0
    fair_prob  = p.get("fair_prob")

    if best_odds is not None:
        dec = _american_to_decimal(best_odds) or 1.0
        ev  = (final_prob * (dec - 1.0) - (1.0 - final_prob)) * 100.0
        p["ev_per_100"] = round(ev, 2)

        # Kelly: f* = (b*p - q) / b  where b = dec-1
        b = dec - 1.0
        if b > 0:
            kelly_full = (b * final_prob - (1.0 - final_prob)) / b
            p["kelly_pct"] = round(max(0.0, kelly_full) * kelly_fraction * 100.0, 2)
        else:
            p["kelly_pct"] = 0.0
    else:
        p["ev_per_100"] = None
        p["kelly_pct"]  = None

    # Recompute edge (model prob vs fair_prob — doesn't depend on chosen book)
    if fair_prob is not None:
        p["edge_pct"] = round((final_prob - fair_prob) * 100.0, 2)

    # Re-derive recommendation — require BOTH edge > 0 AND ev >= min_ev for a ★ BET
    min_ev = 1.0
    try:
        cfg2 = yaml.safe_load(BOOKS_YAML.read_text()) or {}
        min_ev = float(cfg2.get("min_ev_per_100", 1.0))
    except Exception:
        pass
    edge = p.get("edge_pct") or 0
    ev   = p.get("ev_per_100") or 0
    if edge > 0 and ev >= min_ev:
        p["recommendation"] = "bet"
    elif edge > 0 or ev >= min_ev:
        p["recommendation"] = "watch"
    else:
        p["recommendation"] = "skip"

    return p


@app.get("/api/predictions")
def get_predictions(date_str: Optional[str] = None, books: Optional[str] = None):
    """Return predictions, optionally re-filtered for a specific set of books.

    books: comma-separated list, e.g. 'draftkings,fanduel,betmgm'
           If omitted, reads available_books from books.yaml.
    """
    if not date_str:
        date_str = date.today().isoformat()

    f = PREDICTIONS_DIR / f"predictions_{date_str}.json"
    if not f.exists():
        available = sorted(PREDICTIONS_DIR.glob("predictions_*.json"), reverse=True)
        if not available:
            return JSONResponse({"error": "No predictions found. Run the pipeline first."}, status_code=404)
        f = available[0]
        date_str = f.stem.replace("predictions_", "")

    preds = json.loads(f.read_text())

    # Determine which books to use
    if books:
        active_books = [b.strip() for b in books.split(",") if b.strip()]
    else:
        try:
            cfg = yaml.safe_load(BOOKS_YAML.read_text()) or {}
            active_books = cfg.get("available_books") or []
        except Exception:
            active_books = []

    kelly_fraction = 0.25
    try:
        cfg = yaml.safe_load(BOOKS_YAML.read_text()) or {}
        kelly_fraction = float(cfg.get("kelly_fraction", 0.25))
    except Exception:
        pass

    # Recompute odds/EV/Kelly for the active book set
    if active_books:
        preds = [_recompute_for_books(p, active_books, kelly_fraction) for p in preds]

    return {"date": date_str, "predictions": preds, "active_books": active_books}


# ---------------------------------------------------------------------------
# Routes — books / settings
# ---------------------------------------------------------------------------

_ALL_KNOWN_BOOKS = [
    {"id": "draftkings",   "label": "DraftKings"},
    {"id": "fanduel",      "label": "FanDuel"},
    {"id": "betmgm",       "label": "BetMGM"},
    {"id": "caesars",      "label": "Caesars"},
    {"id": "hard_rock_bet","label": "Hard Rock Bet"},
    {"id": "fanatics",     "label": "Fanatics"},
    {"id": "espnbet",      "label": "ESPN Bet"},
    {"id": "betrivers",    "label": "BetRivers"},
    {"id": "pointsbet",    "label": "PointsBet"},
    {"id": "bet365",       "label": "Bet365"},
    {"id": "pinnacle",     "label": "Pinnacle"},
    {"id": "fliff",        "label": "Fliff"},
]


@app.get("/api/books")
def get_books():
    try:
        config = yaml.safe_load(BOOKS_YAML.read_text()) or {}
        return {
            "available_books": config.get("available_books", []),
            "all_books": _ALL_KNOWN_BOOKS,
            "min_edge_pct":   config.get("min_edge_pct",   0.0),
            "min_ev_per_100": config.get("min_ev_per_100", 1.0),
            "kelly_fraction": config.get("kelly_fraction", 0.25),
            "bankroll":       config.get("bankroll",       1000),
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/books")
async def save_books(body: dict):
    try:
        config = yaml.safe_load(BOOKS_YAML.read_text()) or {}
        for key in ("available_books", "min_edge_pct", "min_ev_per_100", "kelly_fraction", "bankroll"):
            if key in body:
                config[key] = body[key]

        header = (
            "# books.yaml — Sportsbook availability config\n"
            "# Managed via the GUI Settings tab.\n\n"
        )
        BOOKS_YAML.write_text(header + yaml.dump(config, default_flow_style=False, sort_keys=False))
        return {"ok": True}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ---------------------------------------------------------------------------
# Routes — betting record
# ---------------------------------------------------------------------------

@app.get("/api/record")
def get_record(
    confidence: Optional[str] = None,
    prop_key:   Optional[str] = None,
    min_season: Optional[int] = None,
):
    import tempfile as _tf
    fd, out_path = _tf.mkstemp(suffix=".json")
    import os; os.close(fd)
    out_file = Path(out_path)

    cmd = [
        PYTHON, str(TOOLS_DIR / "betting_record.py"),
        "--db-path", str(DB_PATH),
        "--out",     str(out_file),
    ]
    if confidence: cmd += ["--confidence", confidence]
    if prop_key:   cmd += ["--prop-key", prop_key]
    if min_season: cmd += ["--min-season", str(min_season)]

    try:
        result = subprocess.run(
            cmd, cwd=str(APP_DIR),
            capture_output=True, text=True, timeout=45,
        )
        if result.returncode != 0:
            err = result.stderr or result.stdout or "Command failed"
            return JSONResponse({"error": err.strip()}, status_code=500)

        if out_file.exists() and out_file.stat().st_size > 2:
            data = json.loads(out_file.read_text())
            return data

        # Script ran OK but wrote no data (empty DB, no bet rows, etc.)
        # Return a valid empty structure so the UI shows "no bets yet"
        stdout = result.stdout or ""
        return {
            "generated_at": date.today().isoformat(),
            "windows": [],
            "by_confidence": [],
            "by_prop": [],
            "_message": stdout.strip() or "No resolved bets found. Run 'Resolve Yesterday's Results' after games finish.",
        }
    except subprocess.TimeoutExpired:
        return JSONResponse({"error": "Record query timed out (>45s)"}, status_code=500)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        out_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Routes — pipeline
# ---------------------------------------------------------------------------

_PIPELINE_CMDS: dict[str, list[str]] = {
    "update":         [PYTHON, str(TOOLS_DIR / "run_pipeline.py"), "update"],
    "scrape-odds":    [PYTHON, str(TOOLS_DIR / "run_pipeline.py"), "scrape-odds"],
    "predict":        [PYTHON, str(TOOLS_DIR / "run_pipeline.py"), "predict"],
    "track-outcomes": [PYTHON, str(TOOLS_DIR / "run_pipeline.py"), "track-outcomes"],
    "build-db":       [PYTHON, str(TOOLS_DIR / "run_pipeline.py"), "build-db"],
    "build-features": [PYTHON, str(TOOLS_DIR / "run_pipeline.py"), "build-features"],
}


def _run_refresh_task(task_id: str) -> None:
    """scrape-odds → predict, streaming both into one task log."""
    _tasks[task_id] = {"running": True, "lines": [], "returncode": None, "command": "refresh"}
    for step_cmd in [
        [PYTHON, str(TOOLS_DIR / "run_pipeline.py"), "scrape-odds"],
        [PYTHON, str(TOOLS_DIR / "run_pipeline.py"), "predict"],
    ]:
        _tasks[task_id]["lines"].append(f"── {step_cmd[-1]} ──────────────────────────")
        try:
            proc = subprocess.Popen(
                step_cmd, cwd=str(APP_DIR),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            for line in iter(proc.stdout.readline, ""):
                _tasks[task_id]["lines"].append(line.rstrip())
            proc.wait()
            if proc.returncode != 0:
                _tasks[task_id]["lines"].append(f"[step exited {proc.returncode}]")
                _tasks[task_id]["returncode"] = proc.returncode
                _tasks[task_id]["running"] = False
                return
        except Exception as e:
            _tasks[task_id]["lines"].append(f"ERROR: {e}")
            _tasks[task_id]["returncode"] = 1
            _tasks[task_id]["running"] = False
            return
    _tasks[task_id]["returncode"] = 0
    _tasks[task_id]["running"] = False


@app.post("/api/pipeline/git-pull")
def pipeline_git_pull():
    """Run git pull to fetch the latest prediction files committed by GitHub Actions."""
    import shutil
    git = shutil.which("git")
    if not git:
        return JSONResponse({"error": "git not found on PATH"}, status_code=500)

    # Check that this is a git repo
    import subprocess as _sp
    check = _sp.run([git, "-C", str(APP_DIR.parent), "rev-parse", "--git-dir"],
                    capture_output=True, text=True)
    if check.returncode != 0:
        return JSONResponse({"error": "Project folder is not a git repository. Run setup_github.sh first."}, status_code=400)

    task_id = str(uuid.uuid4())[:8]
    cmd = [git, "-C", str(APP_DIR.parent), "pull", "--ff-only"]
    threading.Thread(target=_run_task, args=(task_id, cmd, "git-pull"), daemon=True).start()
    return {"task_id": task_id, "command": "git-pull"}


@app.post("/api/pipeline/refresh")
def pipeline_refresh():
    """Scrape fresh odds then regenerate predictions in one shot."""
    for t in _tasks.values():
        if t.get("running") and t.get("command") in ("refresh", "scrape-odds", "predict"):
            return JSONResponse({"error": "A refresh is already running"}, status_code=409)
    task_id = str(uuid.uuid4())[:8]
    threading.Thread(target=_run_refresh_task, args=(task_id,), daemon=True).start()
    return {"task_id": task_id, "command": "refresh"}


@app.post("/api/pipeline/{command}")
def pipeline_run(command: str):
    if command not in _PIPELINE_CMDS:
        return JSONResponse({"error": f"Unknown command: {command}"}, status_code=400)

    # Prevent duplicate runs of the same command
    for t in _tasks.values():
        if t.get("running") and t.get("command") == command:
            return JSONResponse({"error": f"'{command}' is already running"}, status_code=409)

    task_id = str(uuid.uuid4())[:8]
    cmd     = _PIPELINE_CMDS[command]
    thread  = threading.Thread(target=_run_task, args=(task_id, cmd, command), daemon=True)
    thread.start()
    return {"task_id": task_id, "command": command}


@app.get("/api/pipeline/tasks")
def pipeline_tasks():
    return {
        tid: {"running": t["running"], "command": t["command"], "returncode": t["returncode"]}
        for tid, t in _tasks.items()
    }


@app.get("/api/pipeline/status/{task_id}")
def pipeline_status(task_id: str, offset: int = 0):
    if task_id not in _tasks:
        return JSONResponse({"error": "Unknown task_id"}, status_code=404)
    t = _tasks[task_id]
    return {
        "running":     t["running"],
        "lines":       t["lines"][offset:],
        "total_lines": len(t["lines"]),
        "returncode":  t["returncode"],
        "command":     t["command"],
    }
