/* ── Tab navigation ───────────────────────────────────────────────────────── */
document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "history")  loadRecord();
    if (btn.dataset.tab === "settings") loadSettings();
  });
});

/* ── Filter chips ─────────────────────────────────────────────────────────── */
document.querySelectorAll(".chip input").forEach(cb => {
  cb.closest(".chip").addEventListener("click", () => {
    cb.checked = !cb.checked;
    cb.closest(".chip").classList.toggle("active", cb.checked);
    renderBets();
  });
});

function activeTiers() {
  return Array.from(document.querySelectorAll("#tier-filters input:checked")).map(i => i.value);
}

/* ── Status indicator ─────────────────────────────────────────────────────── */
function setStatus(state, title = "") {
  const dot = document.getElementById("status-indicator");
  dot.className = "status-dot " + state;
  dot.title = title || state;
}

/* ── Date helpers ─────────────────────────────────────────────────────────── */
function todayStr() {
  return new Date().toISOString().split("T")[0];
}

function timeAgo(date) {
  if (!date) return "";
  const secs = Math.floor((new Date() - date) / 1000);
  if (secs < 60)  return "just now";
  if (secs < 3600) return Math.floor(secs / 60) + "m ago";
  return Math.floor(secs / 3600) + "h ago";
}

function updateHeaderDate() {
  const el = document.getElementById("header-date");
  if (!el) return;
  const d = new Date();
  el.textContent = d.toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric", year: "numeric" });
}

function setRefreshedLabel(id, date) {
  const el = document.getElementById(id);
  if (el) el.textContent = date ? "Updated " + timeAgo(date) : "";
}

/* ── Helpers ──────────────────────────────────────────────────────────────── */
function fmt(v, decimals = 1, suffix = "") {
  if (v == null || v === undefined) return "—";
  const n = parseFloat(v);
  if (isNaN(n)) return "—";
  return n.toFixed(decimals) + suffix;
}

function fmtOdds(v) {
  if (v == null) return "—";
  const n = parseInt(v);
  if (isNaN(n)) return "—";
  const cls = n > 0 ? "odds-pos" : "odds-neg";
  const str = n > 0 ? "+" + n : String(n);
  return `<span class="odds-pill ${cls}">${str}</span>`;
}

function fmtPct(v, green_above = 0) {
  if (v == null) return "—";
  const n = parseFloat(v);
  if (isNaN(n)) return "—";
  const cls = n >= green_above ? "val-pos" : (n < 0 ? "val-neg" : "val-neut");
  return `<span class="${cls}">${n >= 0 ? "+" : ""}${n.toFixed(1)}%</span>`;
}

function tierBadge(t) {
  return `<span class="tier-badge tier-${t}">${t}</span>`;
}

function propLabel(key) {
  const MAP = {
    hits: "Hits", home_runs: "HR", rbi: "RBI", runs: "Runs",
    singles: "Singles", doubles: "Doubles", triples: "Triples",
    strikeouts_pitcher: "Pitcher Ks", outs_recorded: "Outs",
    total_bases: "Total Bases", hits_runs_rbis: "H+R+RBI",
    hits_runs: "H+R", stolen_bases: "SB",
  };
  return MAP[key] || key.replace(/_/g, " ");
}

/* ── TODAY'S BETS ─────────────────────────────────────────────────────────── */
let _allPredictions = [];
let _predictDate    = "";
let _activeBooks    = [];
let _betsLoadedAt   = null;

async function loadBets(dateStr, booksOverride) {
  setStatus("running", "Loading predictions…");
  let url = "/api/predictions";
  const params = [];
  if (dateStr)      params.push(`date_str=${encodeURIComponent(dateStr)}`);
  if (booksOverride && booksOverride.length) params.push(`books=${encodeURIComponent(booksOverride.join(","))}`);
  if (params.length) url += "?" + params.join("&");

  try {
    const r = await fetch(url);
    const data = await r.json();
    if (data.error) {
      document.getElementById("bets-content").innerHTML = `<div class="error-state">${data.error}</div>`;
      document.getElementById("today-banner").innerHTML = "";
      setStatus("error", "No predictions"); return;
    }
    _allPredictions = data.predictions || [];
    _predictDate    = data.date || "";
    _activeBooks    = data.active_books || [];
    _betsLoadedAt   = new Date();
    setRefreshedLabel("bets-refreshed", _betsLoadedAt);
    _renderTodayBanner();
    renderBets();
    setStatus("idle");
  } catch (e) {
    document.getElementById("bets-content").innerHTML = `<div class="error-state">Failed to load: ${e}</div>`;
    setStatus("error");
  }
}

function _renderTodayBanner() {
  const banner = document.getElementById("today-banner");
  const today = todayStr();
  if (!_predictDate) { banner.innerHTML = ""; return; }

  if (_predictDate !== today) {
    banner.innerHTML = `
      <div class="stale-banner">
        <span>📅 Showing <strong>${_predictDate}</strong> — no predictions for <strong>${today}</strong> yet.</span>
        <button class="btn btn-accent btn-sm" onclick="runRefreshAll()">📡 Generate Today's Predictions</button>
      </div>`;
  } else {
    banner.innerHTML = `
      <div class="fresh-banner">
        ✓ Predictions for <strong>${today}</strong>
      </div>`;
  }
}

async function loadDates() {
  try {
    const r = await fetch("/api/predictions/dates");
    const data = await r.json();
    const sel = document.getElementById("date-picker");
    sel.innerHTML = "";
    (data.dates || []).forEach(d => {
      const opt = document.createElement("option");
      opt.value = d; opt.textContent = d;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", () => loadBets(sel.value));
  } catch (_) {}
}

function renderBets() {
  const tiers = activeTiers();
  const preds = _allPredictions.filter(p => tiers.includes(p.confidence || "LEAN"));
  const el = document.getElementById("bets-content");

  if (!preds.length) { el.innerHTML = '<div class="empty-state">No predictions match current filters.</div>'; return; }

  const bets    = preds.filter(p => p.recommendation === "bet");
  const watches = preds.filter(p => p.recommendation === "watch");
  const avail   = preds.filter(p => p.recommendation === "skip" && p.market_odds != null);

  let html = "";

  if (bets.length) {
    html += sectionHeader(`★ BET  —  ${bets.length} actionable`);
    html += betTable(bets);
  }
  if (watches.length) {
    html += sectionHeader(`◇ WATCH  —  ${watches.length}  (edge > 0, below EV threshold)`);
    html += betTable(watches);
  }
  if (avail.length) {
    html += sectionHeader(`⊖ AVAILABLE  —  ${avail.length}  (available on your books, no model edge)`);
    html += betTable(avail);
  }

  const hidden = preds.filter(p => !p.market_odds && p.recommendation !== "bet").length;
  if (hidden > 0) {
    html += `<div class="summary-bar">${hidden} additional predictions hidden — no market odds found on configured books.</div>`;
  }

  el.innerHTML = html;
}

function sectionHeader(label) {
  return `<div class="section-header">${label}</div>`;
}

function betTable(rows) {
  const cols = [
    { key: "player_name",   label: "Player" },
    { key: "prop_key",      label: "Prop" },
    { key: "line",          label: "Line" },
    { key: "direction",     label: "Dir" },
    { key: "final_prob",    label: "Model%" },
    { key: "fair_prob",     label: "Fair%" },
    { key: "ev_per_100",    label: "EV/100" },
    { key: "edge_pct",      label: "Edge%" },
    { key: "kelly_pct",     label: "Kelly%" },
    { key: "market_odds",   label: "Odds" },
    { key: "book",          label: "Book" },
    { key: "confidence",    label: "Tier" },
  ];

  let h = `<table class="bet-table"><thead><tr>`;
  cols.forEach(c => { h += `<th>${c.label}</th>`; });
  h += "</tr></thead><tbody>";

  rows.forEach(r => {
    h += "<tr>";
    h += `<td style="font-weight:600">${r.player_name || "—"}</td>`;
    h += `<td>${propLabel(r.prop_key || "")}</td>`;
    h += `<td>${r.line != null ? r.line : "—"}</td>`;
    h += `<td>${r.direction || "—"}</td>`;
    h += `<td>${fmt(r.final_prob * 100, 1, "%")}</td>`;
    h += `<td>${r.fair_prob != null ? fmt(r.fair_prob * 100, 1, "%") : "—"}</td>`;
    h += `<td>${fmtPct(r.ev_per_100, 1)}</td>`;
    h += `<td>${fmtPct(r.edge_pct, 0)}</td>`;
    h += `<td>${r.kelly_pct != null ? fmt(r.kelly_pct, 1, "%") : "—"}</td>`;
    h += `<td>${fmtOdds(r.market_odds)}</td>`;
    h += `<td style="font-size:11px;color:var(--text-muted)">${r.best_book || r.book || "—"}</td>`;
    h += `<td>${tierBadge(r.confidence || "LEAN")}</td>`;
    h += "</tr>";
  });

  return h + "</tbody></table>";
}

async function runPredict() {
  const btn = document.getElementById("btn-run-predict");
  btn.disabled = true; btn.textContent = "Running…";
  setStatus("running", "Generating predictions…");
  try {
    const r = await fetch("/api/pipeline/predict", { method: "POST" });
    const data = await r.json();
    if (data.task_id) {
      await pollTask(data.task_id, () => { btn.disabled = false; btn.innerHTML = "▶ Re-run Predictions"; loadBets(); });
    } else {
      btn.disabled = false; btn.innerHTML = "▶ Re-run Predictions";
    }
  } catch (e) {
    btn.disabled = false; btn.innerHTML = "▶ Re-run Predictions"; setStatus("error");
  }
}

async function runRefreshAll() {
  const btn = document.getElementById("btn-refresh-odds");
  btn.disabled = true; btn.textContent = "Refreshing…";
  setStatus("running", "Scraping fresh odds…");
  try {
    const r = await fetch("/api/pipeline/refresh", { method: "POST" });
    const data = await r.json();
    if (data.error) { showToast(data.error, true); btn.disabled = false; btn.innerHTML = "📡 Refresh Odds & Bets"; return; }
    if (data.task_id) {
      await pollTask(data.task_id, () => {
        btn.disabled = false; btn.innerHTML = "📡 Refresh Odds & Bets";
        loadBets();
      });
    }
  } catch (e) {
    btn.disabled = false; btn.innerHTML = "📡 Refresh Odds & Bets"; setStatus("error");
  }
}

/* ── BET HISTORY ──────────────────────────────────────────────────────────── */
async function loadRecord() {
  const season = document.getElementById("record-season").value;
  const el = document.getElementById("record-content");
  el.innerHTML = '<div class="empty-state">Loading…</div>';
  setStatus("running", "Loading record…");

  const params = season ? `?min_season=${season}` : "";
  try {
    const r = await fetch("/api/record" + params);
    const data = await r.json();
    if (data.error) { el.innerHTML = `<div class="error-state">${data.error}</div>`; setStatus("error"); return; }
    el.innerHTML = renderRecord(data);
    setRefreshedLabel("history-refreshed", new Date());
    setStatus("idle");
  } catch (e) {
    el.innerHTML = `<div class="error-state">Failed to load: ${e}</div>`; setStatus("error");
  }
}

function renderRecord(data) {
  // data = { windows: [...], by_confidence: [...], by_prop: [...], _message? }
  const windows   = data.windows        || [];
  const byConf    = data.by_confidence  || [];
  const byProp    = data.by_prop        || [];

  // Handle empty / no-data case gracefully
  if (!windows.length || !windows.some(w => w.bets > 0)) {
    const msg = data._message || "No resolved bets yet. After games finish, click \"Resolve Yesterday's Results\" in the Pipeline tab.";
    return `<div class="empty-state" style="flex-direction:column;gap:8px;padding:40px;text-align:center">
      <div style="font-size:32px">📊</div>
      <div style="color:var(--text)">${msg}</div>
    </div>`;
  }

  // Use "This Season" window as the headline stats (index 1), fall back to All Time (index 0)
  const headline  = windows.find(w => w.label === "This Season") || windows[0] || {};
  const allTime   = windows[0] || {};

  const winPctNum = headline.win_pct;
  const roiNum    = headline.roi_pct;
  const evNum     = headline.avg_ev_pct;

  const winPctStr = winPctNum != null ? winPctNum.toFixed(1) + "%" : "—";
  const roiStr    = roiNum    != null ? (roiNum    >= 0 ? "+" : "") + roiNum.toFixed(1)    + "%" : "—";
  const evStr     = evNum     != null ? (evNum     >= 0 ? "+" : "") + evNum.toFixed(1)     + "%" : "—";
  const profStr   = headline.profit_units != null ? (headline.profit_units >= 0 ? "+" : "") + headline.profit_units.toFixed(2) + "K%" : "—";

  let html = `<div class="stats-grid">
    <div class="stat-card"><div class="stat-label">THIS SEASON</div>
      <div class="stat-value">${headline.wins || 0}–${headline.losses || 0}</div>
      <div class="stat-sub">${headline.draws || 0} push · ${headline.bets || 0} bets</div></div>
    <div class="stat-card"><div class="stat-label">WIN RATE</div>
      <div class="stat-value" style="color:${winPctNum >= 55 ? 'var(--green)' : 'var(--text)'}">${winPctStr}</div>
      <div class="stat-sub">excl. pushes</div></div>
    <div class="stat-card"><div class="stat-label">KELLY ROI</div>
      <div class="stat-value" style="color:${roiNum >= 0 ? 'var(--green)' : 'var(--red)'}">${roiStr}</div></div>
    <div class="stat-card"><div class="stat-label">AVG EV / BET</div>
      <div class="stat-value" style="color:${evNum >= 0 ? 'var(--green)' : 'var(--red)'}">${evStr}</div></div>
    <div class="stat-card"><div class="stat-label">NET PROFIT</div>
      <div class="stat-value" style="color:${(headline.profit_units||0) >= 0 ? 'var(--green)' : 'var(--red)'}">${profStr}</div>
      <div class="stat-sub">Kelly units</div></div>
  </div>`;

  // Time windows table
  const validWindows = windows.filter(w => w.bets > 0);
  if (!validWindows.length) {
    html += '<div class="empty-state">No resolved bets yet. Run "Resolve Outcomes" after games finish.</div>';
    return html;
  }

  html += `<div style="margin-bottom:20px">
    <div style="font-size:11px;font-weight:700;color:var(--text-dim);letter-spacing:.5px;margin-bottom:8px">PERFORMANCE BY TIME PERIOD</div>
    <table class="record-table"><thead><tr>
      <th>Period</th><th>Bets</th><th>W</th><th>L</th><th>D</th>
      <th>Win%</th><th>Avg EV%</th><th>ROI%</th><th>Net (K%)</th>
    </tr></thead><tbody>`;

  windows.forEach(w => {
    if (!w.bets) { html += `<tr><td style="color:var(--text-dim)">${w.label}</td><td colspan="8" style="color:var(--text-dim)">—</td></tr>`; return; }
    const rc = (w.roi_pct || 0) >= 0 ? "val-pos" : "val-neg";
    html += `<tr>
      <td style="font-weight:500">${w.label}</td>
      <td>${w.bets}</td><td class="outcome-W">${w.wins}</td>
      <td class="outcome-L">${w.losses}</td><td style="color:var(--text-muted)">${w.draws || 0}</td>
      <td>${w.win_pct != null ? w.win_pct.toFixed(1)+"%" : "—"}</td>
      <td>${w.avg_ev_pct != null ? (w.avg_ev_pct>=0?"+":"")+w.avg_ev_pct.toFixed(1)+"%" : "—"}</td>
      <td><span class="${rc}">${w.roi_pct != null ? (w.roi_pct>=0?"+":"")+w.roi_pct.toFixed(1)+"%" : "—"}</span></td>
      <td><span class="${rc}">${w.profit_units != null ? (w.profit_units>=0?"+":"")+w.profit_units.toFixed(2)+"%" : "—"}</span></td>
    </tr>`;
  });
  html += "</tbody></table></div>";

  // By confidence tier
  if (byConf.filter(r => r.bets > 0).length) {
    html += `<div style="margin-bottom:20px">
      <div style="font-size:11px;font-weight:700;color:var(--text-dim);letter-spacing:.5px;margin-bottom:8px">BY CONFIDENCE TIER</div>
      <table class="record-table"><thead><tr>
        <th>Tier</th><th>Bets</th><th>W</th><th>L</th><th>Win%</th><th>ROI%</th>
      </tr></thead><tbody>`;
    const tierOrder = { STRONG: 0, GOOD: 1, LEAN: 2 };
    [...byConf].sort((a, b) => (tierOrder[a.label] ?? 9) - (tierOrder[b.label] ?? 9)).forEach(r => {
      if (!r.bets) return;
      const rc = (r.roi_pct || 0) >= 0 ? "val-pos" : "val-neg";
      html += `<tr>
        <td>${tierBadge(r.label)}</td><td>${r.bets}</td>
        <td class="outcome-W">${r.wins}</td><td class="outcome-L">${r.losses}</td>
        <td>${r.win_pct != null ? r.win_pct.toFixed(1)+"%" : "—"}</td>
        <td><span class="${rc}">${r.roi_pct != null ? (r.roi_pct>=0?"+":"")+r.roi_pct.toFixed(1)+"%" : "—"}</span></td>
      </tr>`;
    });
    html += "</tbody></table></div>";
  }

  // By prop type (min 3 bets)
  const propRows = byProp.filter(r => r.bets >= 3);
  if (propRows.length) {
    html += `<div>
      <div style="font-size:11px;font-weight:700;color:var(--text-dim);letter-spacing:.5px;margin-bottom:8px">BY PROP TYPE (3+ bets)</div>
      <table class="record-table"><thead><tr>
        <th>Prop</th><th>Bets</th><th>W</th><th>L</th><th>Win%</th><th>ROI%</th>
      </tr></thead><tbody>`;
    [...propRows].sort((a, b) => (b.wins||0) - (a.wins||0)).forEach(r => {
      const rc = (r.roi_pct || 0) >= 0 ? "val-pos" : "val-neg";
      html += `<tr>
        <td>${propLabel(r.label)}</td><td>${r.bets}</td>
        <td class="outcome-W">${r.wins}</td><td class="outcome-L">${r.losses}</td>
        <td>${r.win_pct != null ? r.win_pct.toFixed(1)+"%" : "—"}</td>
        <td><span class="${rc}">${r.roi_pct != null ? (r.roi_pct>=0?"+":"")+r.roi_pct.toFixed(1)+"%" : "—"}</span></td>
      </tr>`;
    });
    html += "</tbody></table></div>";
  }

  return html;
}

async function runTrackOutcomes() {
  setStatus("running", "Resolving outcomes…");
  const r = await fetch("/api/pipeline/track-outcomes", { method: "POST" });
  const data = await r.json();
  if (data.task_id) {
    await pollTask(data.task_id, () => { loadRecord(); });
  }
}

/* ── SETTINGS ─────────────────────────────────────────────────────────────── */
let _booksConfig = null;

async function loadSettings() {
  const el = document.getElementById("settings-content");
  el.innerHTML = '<div class="empty-state">Loading…</div>';
  try {
    const r = await fetch("/api/books");
    _booksConfig = await r.json();
    if (_booksConfig.error) { el.innerHTML = `<div class="error-state">${_booksConfig.error}</div>`; return; }
    el.innerHTML = renderSettings(_booksConfig);
    attachSettingsListeners();
  } catch (e) {
    el.innerHTML = `<div class="error-state">Failed to load settings: ${e}</div>`;
  }
}

function renderSettings(cfg) {
  const enabled = new Set(cfg.available_books || []);
  const allBooks = cfg.all_books || [];

  let booksHtml = '<div class="books-grid">';
  allBooks.forEach(b => {
    const checked = enabled.has(b.id);
    booksHtml += `
      <label class="book-toggle ${checked ? "checked" : ""}" data-book="${b.id}">
        <input type="checkbox" value="${b.id}" ${checked ? "checked" : ""}>
        <span>${b.label}</span>
      </label>`;
  });
  booksHtml += "</div>";

  return `
    <div class="settings-grid">
      <div class="settings-card" style="grid-column:1/-1">
        <h3>Sportsbook Availability</h3>
        ${booksHtml}
      </div>
      <div class="settings-card">
        <h3>Betting Parameters</h3>
        <div class="form-group">
          <label class="form-label">MIN EV PER 100 (★ BET threshold)</label>
          <input class="form-input" id="s-min-ev" type="number" step="0.1" value="${cfg.min_ev_per_100 ?? 1.0}">
          <div class="form-hint">Predictions with EV ≥ this value are flagged as actionable bets.</div>
        </div>
        <div class="form-group">
          <label class="form-label">MIN EDGE % (model vs fair value)</label>
          <input class="form-input" id="s-min-edge" type="number" step="0.1" value="${cfg.min_edge_pct ?? 0.0}">
        </div>
        <div class="form-group">
          <label class="form-label">KELLY FRACTION</label>
          <input class="form-input" id="s-kelly" type="number" step="0.05" min="0" max="1" value="${cfg.kelly_fraction ?? 0.25}">
          <div class="form-hint">Fraction of full Kelly to bet. 0.25 = quarter Kelly.</div>
        </div>
      </div>
      <div class="settings-card">
        <h3>Bankroll</h3>
        <div class="form-group">
          <label class="form-label">BANKROLL ($)</label>
          <input class="form-input" id="s-bankroll" type="number" step="100" value="${cfg.bankroll ?? 1000}">
          <div class="form-hint">Used to calculate suggested bet sizes via Kelly criterion.</div>
        </div>
      </div>
    </div>`;
}

function attachSettingsListeners() {
  document.querySelectorAll(".book-toggle").forEach(lbl => {
    lbl.addEventListener("click", () => {
      const cb = lbl.querySelector("input");
      cb.checked = !cb.checked;
      lbl.classList.toggle("checked", cb.checked);
      // Live-update Today's Bets with the new book selection (no save needed)
      _onBooksChanged();
    });
  });
}

function _onBooksChanged() {
  const books = Array.from(document.querySelectorAll(".book-toggle input:checked")).map(i => i.value);
  // Re-fetch predictions filtered to these books instantly (server recomputes EV/Kelly)
  loadBets(document.getElementById("date-picker")?.value || undefined, books);
}

async function saveSettings() {
  const books = Array.from(document.querySelectorAll(".book-toggle input:checked")).map(i => i.value);
  const body = {
    available_books: books,
    min_ev_per_100:  parseFloat(document.getElementById("s-min-ev")?.value)   ?? 1.0,
    min_edge_pct:    parseFloat(document.getElementById("s-min-edge")?.value)  ?? 0.0,
    kelly_fraction:  parseFloat(document.getElementById("s-kelly")?.value)     ?? 0.25,
    bankroll:        parseFloat(document.getElementById("s-bankroll")?.value)  ?? 1000,
  };
  try {
    const r = await fetch("/api/books", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body) });
    const data = await r.json();
    if (data.ok) { showToast("Settings saved."); }
    else         { showToast("Error: " + (data.error || "unknown"), true); }
  } catch (e) { showToast("Save failed: " + e, true); }
}

/* ── PIPELINE ─────────────────────────────────────────────────────────────── */
let _currentTask = null;
let _pollInterval = null;
let _logOffset = 0;

async function runPipeline(cmd) {
  if (_currentTask) return;

  logClear();
  logTitle(cmd);
  setStatus("running", `Running: ${cmd}`);
  document.getElementById("log-status").textContent = "Running…";
  document.getElementById("log-status").className = "log-status running";
  disablePipelineBtns(true);

  try {
    const r = await fetch(`/api/pipeline/${cmd}`, { method: "POST" });
    const data = await r.json();
    if (data.error) { logLine(`ERROR: ${data.error}`, "err"); finishTask("error"); return; }
    _currentTask = data.task_id;
    _logOffset = 0;
    _pollInterval = setInterval(() => pollLog(_currentTask), 500);
  } catch (e) {
    logLine(`ERROR: ${e}`, "err"); finishTask("error");
  }
}

async function pollLog(taskId) {
  try {
    const r = await fetch(`/api/pipeline/status/${taskId}?offset=${_logOffset}`);
    const data = await r.json();
    if (data.error) return;

    (data.lines || []).forEach(line => {
      const cls = /error|exception|traceback/i.test(line) ? "err"
                : /✓|success|complete|done/i.test(line)  ? "ok"
                : /^={3,}|^-{3,}|★|◇|⊖/i.test(line)    ? "hdr" : "";
      logLine(line, cls);
    });
    _logOffset = data.total_lines;

    if (!data.running) {
      clearInterval(_pollInterval); _pollInterval = null;
      const ok = data.returncode === 0;
      finishTask(ok ? "success" : "error");
      if (ok) logLine("\n✓ Finished successfully.", "ok");
      else    logLine(`\n✗ Exited with code ${data.returncode}.`, "err");
    }
  } catch (_) {}
}

function finishTask(state) {
  _currentTask = null;
  setStatus(state === "success" ? "success" : "error");
  const ls = document.getElementById("log-status");
  ls.textContent = state === "success" ? "Done" : "Failed";
  ls.className = "log-status " + (state === "success" ? "success" : "error");
  disablePipelineBtns(false);
  setTimeout(() => setStatus("idle"), 3000);
}

function disablePipelineBtns(disabled) {
  document.querySelectorAll(".btn-pipeline").forEach(b => { b.disabled = disabled; });
}

function logLine(text, cls = "") {
  const log = document.getElementById("pipeline-log");
  const div = document.createElement("div");
  div.className = "log-line" + (cls ? " log-" + cls : "");
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function logTitle(cmd) {
  const ts = new Date().toLocaleTimeString();
  logLine(`[${ts}] Starting: ${cmd}`, "hdr");
  logLine("");
}

function clearLog() {
  document.getElementById("pipeline-log").innerHTML = "";
  document.getElementById("log-status").textContent = "";
  document.getElementById("log-status").className = "log-status";
}

/* ── Poll an ad-hoc task (predict button) ─────────────────────────────────── */
async function pollTask(taskId, onDone) {
  return new Promise(resolve => {
    const iv = setInterval(async () => {
      try {
        const r = await fetch(`/api/pipeline/status/${taskId}`);
        const data = await r.json();
        if (!data.running) {
          clearInterval(iv);
          const ok = data.returncode === 0;
          setStatus(ok ? "success" : "error");
          setTimeout(() => setStatus("idle"), 3000);
          onDone && onDone();
          resolve();
        }
      } catch (_) { clearInterval(iv); resolve(); }
    }, 800);
  });
}

/* ── Toast ────────────────────────────────────────────────────────────────── */
function showToast(msg, isErr = false) {
  const t = document.createElement("div");
  t.style.cssText = `
    position:fixed;bottom:24px;right:24px;z-index:9999;
    padding:10px 18px;border-radius:8px;font-size:13px;font-weight:500;
    background:${isErr ? "#7f1d1d" : "#14532d"};
    color:${isErr ? "#fca5a5" : "#86efac"};
    border:1px solid ${isErr ? "#ef4444" : "#22c55e"};
    box-shadow:0 4px 16px rgba(0,0,0,.4);
  `;
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3000);
}

/* ── Advanced toggle ──────────────────────────────────────────────────────── */
function toggleAdvanced() {
  const grp = document.getElementById("advanced-group");
  const btn = event.currentTarget;
  const showing = grp.style.display !== "none";
  grp.style.display = showing ? "none" : "block";
  btn.textContent = showing ? "⚙ Show Advanced Options" : "⚙ Hide Advanced Options";
}

/* ── Init ─────────────────────────────────────────────────────────────────── */
async function init() {
  updateHeaderDate();
  // Refresh the header date every minute
  setInterval(updateHeaderDate, 60_000);
  await loadDates();
  await loadBets();
}

init();
