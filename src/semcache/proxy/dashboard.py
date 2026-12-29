"""Minimal zero-build live HTML dashboard for monitoring the Shadow Arena."""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>semcache — Shadow Arena Dashboard</title>
  <style>
    :root {
      --bg: #0f1117;
      --card: #171a23;
      --border: #262b38;
      --text: #e6e9f0;
      --muted: #8b93a7;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
      --blue: #3b82f6;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .wrap { max-width: 1120px; margin: 0 auto; }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 18px;
    }
    h1 { margin: 0; font-size: 20px; font-weight: 600; letter-spacing: -0.02em; }
    .sub { color: var(--muted); font-size: 13px; margin-top: 2px; }
    .controls { display: flex; align-items: center; gap: 10px; }
    button {
      background: var(--card);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 13px;
    }
    button:hover { border-color: var(--blue); }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 16px;
    }
    .grid .card { margin-bottom: 0; }
    .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
    .kpi-val { font-size: 22px; font-weight: 600; margin-top: 4px; }
    .section-title { font-size: 13px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin: 0 0 10px 0; }
    .prompt-box {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      background: #10131a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font-size: 13px;
      white-space: pre-wrap;
      word-break: break-word;
      margin: 8px 0 10px 0;
    }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.03em;
    }
    .hit { background: rgba(34,197,94,0.16); color: var(--green); }
    .shadow-hit { background: rgba(59,130,246,0.18); color: #60a5fa; }
    .miss { background: rgba(245,158,11,0.16); color: var(--amber); }
    .rec { background: rgba(34,197,94,0.18); color: var(--green); margin-left: 6px; }
    .meta { color: var(--muted); font-size: 12px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--border); }
    th:first-child, td:first-child, th.left, td.left { text-align: left; }
    th { color: var(--muted); font-weight: 500; font-size: 12px; }
    tr:last-child td { border-bottom: none; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 6px; }
    .empty { color: var(--muted); font-size: 13px; padding: 8px 0; }
    .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--green); margin-right: 6px; }
    .dot.paused { background: var(--amber); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>semcache — Shadow Arena</h1>
        <div class="sub"><span class="dot" id="liveDot"></span><span id="statusText">Connecting...</span></div>
      </div>
      <div class="controls">
        <button id="toggleBtn" onclick="togglePause()">Pause</button>
        <button onclick="refresh()">Refresh</button>
      </div>
    </header>

    <div class="grid">
      <div class="card"><div class="kpi-label">Mode</div><div class="kpi-val" id="kpiMode">—</div></div>
      <div class="card"><div class="kpi-label">Active Policy</div><div class="kpi-val" id="kpiActive">—</div></div>
      <div class="card"><div class="kpi-label">Recommended</div><div class="kpi-val" id="kpiRec" style="color:var(--green)">—</div></div>
      <div class="card"><div class="kpi-label">Clusters Used</div><div class="kpi-val" id="kpiClusters">—</div></div>
    </div>

    <div class="card">
      <div class="section-title">Latest Prompt</div>
      <div id="latestArea" class="empty">Waiting for requests to /v1/chat/completions...</div>
    </div>

    <div class="card">
      <div class="section-title">Policy Leaderboard</div>
      <div class="sub" id="pricingNote" style="margin:-4px 0 10px 0;">Est. USD figures use configured token pricing (token counts &amp; hit rates are pricing-independent).</div>
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th class="left">Policy</th>
              <th>Hit%</th>
              <th>Est. Saved/1k$</th>
              <th>Tok Saved</th>
              <th>Cache</th>
              <th>Evict</th>
              <th>Sw#</th>
              <th>AnsSim</th>
              <th>p50/p95 ms</th>
            </tr>
          </thead>
          <tbody id="leaderBody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="section-title">Recent Requests</div>
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th class="left">Status</th>
              <th class="left">Prompt</th>
              <th>Arm</th>
              <th>Dist</th>
              <th>Lookup</th>
              <th>Tokens</th>
              <th class="left">Policies</th>
            </tr>
          </thead>
          <tbody id="eventsBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    let paused = false;
    function esc(s) {
      return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
    }
    function badgeClass(status) {
      if (status === "HIT" || status === "EXACT_HIT") return "hit";
      if (status === "SHADOW_HIT" || status === "SHADOW_EXACT_HIT") return "shadow-hit";
      return "miss";
    }
    function togglePause() {
      paused = !paused;
      document.getElementById("toggleBtn").textContent = paused ? "Resume" : "Pause";
      document.getElementById("liveDot").classList.toggle("paused", paused);
      document.getElementById("statusText").textContent = paused ? "Paused" : "Live (1.5s poll)";
    }
    async function refresh() {
      try {
        const res = await fetch("/arena/live");
        const data = await res.json();
        document.getElementById("kpiMode").textContent = data.mode.toUpperCase();
        document.getElementById("kpiActive").textContent = data.active_policy;
        document.getElementById("kpiRec").textContent = data.recommended_policy;
        document.getElementById("kpiClusters").textContent = `${data.clusters_active}/${data.max_clusters}`;
        if (data.pricing) {
          const inp = Number(data.pricing.input_per_1m_usd).toFixed(2);
          const out = Number(data.pricing.output_per_1m_usd).toFixed(2);
          document.getElementById("pricingNote").textContent =
            `Illustrative USD estimates at $${inp} / 1M input and $${out} / 1M output tokens (token counts & hit rates are pricing-independent).`;
        }
        if (!paused) {
          document.getElementById("statusText").textContent = `Live • Updated ${new Date().toLocaleTimeString()}`;
        }

        const events = data.recent_events || [];
        const latestEl = document.getElementById("latestArea");
        if (events.length === 0) {
          latestEl.className = "empty";
          latestEl.textContent = "Waiting for requests to /v1/chat/completions...";
        } else {
          const e = events[0];
          const pills = Object.entries(e.per_policy || {}).map(([k, v]) =>
            `<span class="badge ${v === 'cache' ? 'hit' : 'miss'}">${esc(k)}: ${v === 'cache' ? 'HIT' : 'MISS'}</span>`
          ).join("");
          latestEl.className = "";
          latestEl.innerHTML = `
            <div class="meta">
              <span class="badge ${badgeClass(e.status)}">${esc(e.status)}</span>
              <span>Arm <strong>#${e.arm}</strong></span>
              <span>Dist <strong>${e.distance}</strong></span>
              <span>Lookup <strong>${e.lookup_ms} ms</strong></span>
              <span>Tokens <strong>${e.prompt_tokens + e.completion_tokens}</strong></span>
              <span>Est. Cost <strong>$${Number(e.cost_usd).toFixed(5)}</strong></span>
            </div>
            <div class="prompt-box">${esc(e.prompt)}</div>
            <div class="pill-row">${pills}</div>
          `;
        }

        const lb = data.leaderboard || [];
        document.getElementById("leaderBody").innerHTML = lb.map(r => {
          const isRec = r.policy === data.recommended_policy;
          const sim = r.shadow_avg_ans_sim == null ? "—" : r.shadow_avg_ans_sim.toFixed(3);
          return `
            <tr>
              <td class="left"><strong>${esc(r.policy)}</strong>${isRec ? '<span class="badge rec">REC</span>' : ''}</td>
              <td>${r.hit_rate_pct.toFixed(1)}%</td>
              <td>$${r.est_saved_per_1k_usd.toFixed(4)}</td>
              <td>${r.tokens_saved.toLocaleString()}</td>
              <td>${r.cache_size}/${r.capacity}</td>
              <td>${r.evictions}</td>
              <td>${r.switches}</td>
              <td>${sim}</td>
              <td class="mono">${r.lookup_p50_ms} / ${r.lookup_p95_ms}</td>
            </tr>
          `;
        }).join("");

        document.getElementById("eventsBody").innerHTML = events.slice(0, 25).map(e => {
          const pills = Object.entries(e.per_policy || {}).map(([k, v]) =>
            `<span class="badge ${v === 'cache' ? 'hit' : 'miss'}">${esc(k)}:${v === 'cache' ? 'H' : 'M'}</span>`
          ).join(" ");
          return `
            <tr>
              <td class="left"><span class="badge ${badgeClass(e.status)}">${esc(e.status)}</span></td>
              <td class="left mono">${esc(e.prompt.length > 72 ? e.prompt.slice(0, 72) + "…" : e.prompt)}</td>
              <td>#${e.arm}</td>
              <td class="mono">${e.distance}</td>
              <td class="mono">${e.lookup_ms}ms</td>
              <td>${e.prompt_tokens + e.completion_tokens}</td>
              <td class="left">${pills}</td>
            </tr>
          `;
        }).join("");
      } catch (err) {
        document.getElementById("statusText").textContent = "Disconnected — retrying...";
      }
    }
    refresh();
    setInterval(() => { if (!paused) refresh(); }, 1500);
  </script>
</body>
</html>
"""
