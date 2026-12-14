"""OpenAPI 3.1 schema and interactive HTML docs for COCFARM's local Agent REST API."""

from __future__ import annotations

import html
import json
from typing import Any

ENDPOINT_CATEGORIES: dict[str, tuple[str, str]] = {
    "/api": ("Telemetry", "{}"),
    "/api/v1/info": ("Telemetry", "{}"),
    "/api/v1/status": ("Telemetry", "{}"),
    "/api/v1/village": ("Telemetry", "{}"),
    "/api/v1/attacks": ("Telemetry", "{}"),
    "/api/v1/logs": ("Telemetry", "{}"),
    "/api/v1/profiles": ("Telemetry", "{}"),
    "/api/v1/config": (
        "Configuration",
        '{\n  "farm": 1,\n  "changes": {\n    "search.min_gold": 800000,\n    "search.min_elixir": 800000,\n    "search.range_enabled": true,\n    "search.range_mode": "balanced",\n    "search.range_gold": 700000,\n    "search.range_elixir": 700000,\n    "attack.placement": "tactical",\n    "attack.tactical_ai": true,\n    "attack.tactical_funnel": true,\n    "attack.tactical_spells": true\n  }\n}',
    ),
    "/api/v1/config/schema": ("Configuration", "{}"),
    "/api/v1/config/preset": ("Configuration", '{\n  "farm": 1,\n  "preset": "max_farm"\n}'),
    "/api/v1/strategies": ("Strategies", "{}"),
    "/api/v1/strategies/apply": ("Strategies", '{\n  "farm": 1,\n  "name": "zap_drags"\n}'),
    "/api/v1/thplans": ("Strategies", "{}"),
    "/api/v1/thplans/{level}": ("Strategies", '{\n  "only": ["Air Defense", "Eagle Artillery"],\n  "research_only": ["Electro Dragon", "Balloon"]\n}'),
    "/api/v1/control/{farm_id}/start": ("Control", "{}"),
    "/api/v1/control/{farm_id}/pause": ("Control", "{}"),
    "/api/v1/control/{farm_id}/resume": ("Control", "{}"),
    "/api/v1/control/{farm_id}/stop": ("Control", "{}"),
    "/api/v1/control/{farm_id}/stop_now": ("Control", "{}"),
    "/api/v1/control/{farm_id}/mode": ("Control", '{\n  "mode": "home"\n}'),
    "/api/v1/profiles/select": ("Control", '{\n  "farm": 1,\n  "profile": "(AYAZ)"\n}'),
    "/api/v1/ai/command": ("Automation", '{\n  "farm": 1,\n  "prompt": "min gold 800k, fast search on",\n  "apply": false\n}'),
    "/openapi.json": ("Meta", "{}"),
    "/docs": ("Meta", "{}"),
}


def openapi_spec(base_url: str, version: str) -> dict[str, Any]:
    """OpenAPI 3.1 specification describing every local REST API endpoint."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "COCFARM Local Agent API",
            "version": version,
            "description": (
                "100% local HTTP REST API for AI agents and automation tools to inspect, configure "
                "(including Loot Range, Attack AI, and Walls/Obstacles), apply presets/strategies/TH plans, "
                "read village exports & logs, and control COCFARM instances."
            ),
        },
        "servers": [{"url": base_url}],
        "security": [{"BearerAuth": []}, {"ApiKeyAuth": []}, {"QueryToken": []}],
        "components": {
            "securitySchemes": {
                "BearerAuth": {"type": "http", "scheme": "bearer"},
                "ApiKeyAuth": {"type": "apiKey", "in": "header", "name": "X-API-Key"},
                "QueryToken": {"type": "apiKey", "in": "query", "name": "token"},
            }
        },
        "paths": {
            "/api": {"get": {"summary": "Legacy dashboard snapshot JSON", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/info": {"get": {"summary": "Server capabilities, base URL, farm IDs, and presets", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/status": {"get": {"summary": "Live status, farms, stats, and recent attacks", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/config": {
                "get": {"summary": "Read sanitized config for a farm (query ?farm=1)", "responses": {"200": {"description": "OK"}}},
                "patch": {
                    "summary": "Validate and apply partial dotted config updates",
                    "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {"200": {"description": "Applied"}, "400": {"description": "Validation error"}},
                },
                "post": {
                    "summary": "Validate and apply partial dotted config updates",
                    "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object"}}}},
                    "responses": {"200": {"description": "Applied"}, "400": {"description": "Validation error"}},
                },
            },
            "/api/v1/config/schema": {"get": {"summary": "Full field schema (path, kind, bounds, current value) for every setting", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/config/preset": {
                "post": {
                    "summary": "Apply a 1-click preset (max_farm, dead_base_barch, bob_rush, war_push, maintain_only)",
                    "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "properties": {"farm": {"type": "integer"}, "preset": {"type": "string"}}}}}},
                    "responses": {"200": {"description": "Applied"}},
                }
            },
            "/api/v1/control/{farm_id}/start": {"post": {"summary": "Start farming on farm_id", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/control/{farm_id}/pause": {"post": {"summary": "Pause after current action", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/control/{farm_id}/resume": {"post": {"summary": "Resume a paused farm", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/control/{farm_id}/stop": {"post": {"summary": "Stop gracefully", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/control/{farm_id}/stop_now": {"post": {"summary": "Force stop immediately", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/control/{farm_id}/mode": {
                "post": {
                    "summary": "Set bot.mode (home, builder, auto)",
                    "requestBody": {"required": True, "content": {"application/json": {"schema": {"type": "object", "properties": {"mode": {"type": "string"}}}}}},
                    "responses": {"200": {"description": "OK"}},
                }
            },
            "/api/v1/profiles": {"get": {"summary": "List account profiles for a farm", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/profiles/select": {"post": {"summary": "Switch active account profile", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/village": {"get": {"summary": "Parsed village.json, timers, locked features, and upgrade advice", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/strategies": {"get": {"summary": "List built-in strategies and saved attack setups", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/strategies/apply": {"post": {"summary": "Apply a built-in strategy or saved attack setup", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/thplans": {"get": {"summary": "Get per-Town-Hall upgrade plans", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/thplans/{level}": {"put": {"summary": "Set per-Town-Hall upgrade plan (only, research_only)", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/attacks": {"get": {"summary": "Recent attacks & 7-day loot summary (?limit=50)", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/learn": {"get": {"summary": "Farm learning summary", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/learn/reset": {"post": {"summary": "Reset farm learner", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/operations": {"get": {"summary": "Check a started operation", "parameters": [{"name": "id", "in": "query", "required": True, "schema": {"type": "string"}}], "responses": {"200": {"description": "OK"}, "404": {"description": "Expired or unknown"}}}},
            "/api/v1/autotrain": {"get": {"summary": "Training readiness", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/autotrain/run": {"post": {"summary": "Preview or start verified training", "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {k: {"type": "boolean", "default": k == "dry_run"} for k in ("dry_run", "force", "promote")}}}}}, "responses": {"200": {"description": "Check ok and action"}, "400": {"description": "Invalid option"}}}},
            "/api/v1/autotrain/rollback": {"post": {"summary": "Restore the previous model", "responses": {"200": {"description": "Check ok"}}}},
            "/api/v1/logs": {"get": {"summary": "Redacted global log lines (?lines=120)", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/ai/command": {"post": {"summary": "Translate natural-language instruction to validated config changes (local parser)", "responses": {"200": {"description": "OK"}}}},
            "/openapi.json": {"get": {"summary": "OpenAPI 3.1 JSON specification", "responses": {"200": {"description": "OK"}}}},
            "/docs": {"get": {"summary": "Interactive HTML API documentation", "responses": {"200": {"description": "OK"}}}},
        },
    }


def render_docs(base_url: str, token: str, version: str) -> str:
    """Render polished interactive HTML developer portal & API playground."""
    spec = openapi_spec(base_url, version)
    rows = []
    endpoints_js = []
    for path, methods in spec["paths"].items():
        cat, sample_body = ENDPOINT_CATEGORIES.get(path, ("API", "{}"))
        for method, info in methods.items():
            m_upper = method.upper()
            summary = info.get("summary", "")
            resolved = path.replace("{farm_id}", "1").replace("{level}", "11")
            rows.append(
                f"<tr class='ep-row' data-cat='{html.escape(cat)}' data-search='{html.escape((m_upper + ' ' + path + ' ' + summary + ' ' + cat).lower())}'>"
                f"<td><span class='badge {method.lower()}'>{m_upper}</span></td>"
                f"<td><code>{html.escape(path)}</code></td>"
                f"<td><span class='cat-pill'>{html.escape(cat)}</span></td>"
                f"<td>{html.escape(summary)}</td>"
                f"<td style='text-align:right'><button class='btn small try-btn' "
                f"onclick='loadTry({json.dumps(m_upper)},{json.dumps(resolved)},{json.dumps(sample_body)})'>Try →</button></td>"
                f"</tr>"
            )
            endpoints_js.append({"method": m_upper, "path": resolved, "body": sample_body})

    escaped_url = html.escape(base_url)
    escaped_tok = html.escape(token)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>COCFARM Agent REST API v{html.escape(version)}</title>
<style>
:root{{
  --bg:#090d16;--panel:#111827;--panel2:#0d1320;--line:#1e293b;--line2:#2b3952;
  --text:#f1f5f9;--muted:#94a3b8;--accent:#3b82f6;--cyan:#38bdf8;--emerald:#10b981;
  --amber:#f59e0b;--get:#059669;--post:#2563eb;--patch:#d97706;--put:#7c3aed;
}}
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{margin:0;font:14px/1.6 'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;background:radial-gradient(circle at 20% 0%,#131f38 0%,var(--bg) 52%);color:var(--text)}}
.nav{{position:sticky;top:0;z-index:20;backdrop-filter:blur(14px);background:rgba(9,13,22,.82);border-bottom:1px solid var(--line)}}
.nav-in{{max-width:1180px;margin:0 auto;padding:12px 24px;display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}}
.brand{{display:flex;align-items:center;gap:10px;font-weight:700;font-size:15px;letter-spacing:-.01em;color:var(--text);text-decoration:none}}
.brand img{{width:30px;height:30px;border-radius:8px;box-shadow:0 0 18px rgba(59,130,246,.35)}}
.nav-links{{display:flex;align-items:center;gap:14px;flex-wrap:wrap}}
.nav-links a{{color:var(--muted);text-decoration:none;font-size:13px;font-weight:500}}
.nav-links a:hover{{color:var(--text)}}
.wrap{{max-width:1180px;margin:0 auto;padding:24px}}
.hero{{display:grid;grid-template-columns:1.1fr .9fr;gap:24px;align-items:center;background:linear-gradient(135deg,rgba(17,24,39,.92),rgba(13,19,32,.95));border:1px solid var(--line2);border-radius:18px;padding:26px;box-shadow:0 24px 60px rgba(0,0,0,.45)}}
@media(max-width:900px){{.hero,.arch-grid{{grid-template-columns:1fr!important}}}}
.pill-top{{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.32);color:#6ee7b7;font-size:12px;font-weight:600;margin-bottom:10px}}
.dot{{width:7px;height:7px;border-radius:50%;background:var(--emerald);box-shadow:0 0 10px var(--emerald)}}
h1{{font-size:28px;line-height:1.2;margin:0 0 10px;letter-spacing:-.02em}}
h2{{font-size:19px;margin:34px 0 12px;letter-spacing:-.01em}}
.muted{{color:var(--muted)}}
.hero-img,.arch-img{{width:100%;border-radius:14px;border:1px solid var(--line2);display:block;box-shadow:0 16px 40px rgba(0,0,0,.45);object-fit:cover}}
.cred-grid{{display:grid;gap:10px;margin-top:16px}}
.cred-box{{display:flex;align-items:center;justify-content:space-between;gap:10px;background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:9px 12px;flex-wrap:wrap}}
.cred-label{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);display:block}}
code,pre,textarea,input,select{{font-family:'Cascadia Code','JetBrains Mono',Consolas,monospace}}
code{{background:#070b12;border:1px solid var(--line);padding:2px 7px;border-radius:6px;font-size:12.5px;color:#cbd5e1}}
pre{{margin:0;padding:14px;background:#070b12;border:1px solid var(--line);border-radius:12px;overflow:auto;font-size:12.5px;line-height:1.55;color:#e2e8f0}}
.btn{{display:inline-flex;align-items:center;justify-content:center;gap:6px;padding:7px 13px;border-radius:9px;border:1px solid var(--line2);background:var(--panel2);color:var(--text);cursor:pointer;font-size:12.5px;font-weight:600;text-decoration:none;transition:border-color .15s,background .15s}}
.btn:hover{{border-color:var(--accent);background:#152033}}
.btn.primary{{background:linear-gradient(135deg,#2563eb,#1d4ed8);border-color:#3b82f6;color:#fff}}
.btn.primary:hover{{background:linear-gradient(135deg,#3b82f6,#2563eb)}}
.btn.small{{padding:4px 10px;font-size:12px}}
.btn-row{{display:flex;gap:8px;flex-wrap:wrap;align-items:center}}
.features{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:20px 0}}
.f-card{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px}}
.f-card h3{{margin:0 0 6px;font-size:14.5px;display:flex;align-items:center;gap:8px}}
.arch-grid{{display:grid;grid-template-columns:1.1fr .9fr;gap:20px;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px}}
.tabs{{display:flex;gap:6px;margin-bottom:10px;flex-wrap:wrap}}
.tab{{padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--panel2);color:var(--muted);cursor:pointer;font-size:12.5px;font-weight:600}}
.tab.active{{color:#fff;border-color:var(--accent);background:rgba(59,130,246,.18)}}
.play{{background:var(--panel);border:1px solid var(--line2);border-radius:16px;padding:20px}}
.play-bar{{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px}}
.field{{padding:8px 11px;border-radius:9px;border:1px solid var(--line2);background:#070b12;color:var(--text);font-size:13px}}
textarea.field{{width:100%;min-height:110px;resize:vertical}}
.play-out{{margin-top:12px}}
.status-pill{{display:inline-block;padding:2px 9px;border-radius:6px;font-size:12px;font-weight:700;background:rgba(16,185,129,.16);color:#6ee7b7;margin-bottom:6px}}
.filter-bar{{display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:space-between;margin-bottom:12px}}
.cat-pill{{font-size:11px;padding:2px 8px;border-radius:999px;background:rgba(56,189,248,.12);color:var(--cyan);border:1px solid rgba(56,189,248,.22)}}
.table-wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:14px;background:var(--panel)}}
table{{width:100%;border-collapse:collapse}}
th,td{{padding:11px 14px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}}
tr:last-child td{{border-bottom:none}}
tr:hover td{{background:rgba(255,255,255,.02)}}
th{{color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.05em;background:var(--panel2)}}
.badge{{display:inline-block;padding:3px 9px;border-radius:6px;font-size:11px;font-weight:800;color:#fff;min-width:56px;text-align:center}}
.get{{background:var(--get)}} .post{{background:var(--post)}} .patch{{background:var(--patch)}} .put{{background:var(--put)}}
.toast{{position:fixed;right:20px;bottom:20px;padding:10px 16px;border-radius:10px;background:#0f172a;border:1px solid var(--emerald);color:#6ee7b7;font-size:13px;font-weight:600;box-shadow:0 12px 30px rgba(0,0,0,.5);opacity:0;transform:translateY(8px);transition:.2s;pointer-events:none;z-index:50}}
.toast.show{{opacity:1;transform:translateY(0)}}
</style>
</head>
<body>

<nav class="nav">
  <div class="nav-in">
    <a class="brand" href="/docs?token={escaped_tok}">
      <img src="/assets/cocfarm.png?token={escaped_tok}" alt="COCFARM logo" />
      <span>COCFARM <span class="muted">Agent API v{html.escape(version)}</span></span>
    </a>
    <div class="nav-links">
      <a href="#overview">Overview</a>
      <a href="#architecture">Architecture</a>
      <a href="#quickstart">Quick Start</a>
      <a href="#playground">Playground</a>
      <a href="#endpoints">Endpoints</a>
      <a class="btn small" href="/?token={escaped_tok}">Web Control Center</a>
      <a class="btn small primary" href="/openapi.json?token={escaped_tok}">OpenAPI 3.1 JSON</a>
    </div>
  </div>
</nav>

<main class="wrap">
  <section id="overview" class="hero">
    <div>
      <div class="pill-top"><span class="dot"></span> 100% Local Loopback · Zero Cloud Telemetry</div>
      <h1>COCFARM Local Agent REST API</h1>
      <p class="muted" style="margin:0 0 14px">
        Inspect live TH11–TH18 village telemetry, tune loot ranges (e.g. <code>700k–800k</code>), apply 1-click strategies,
        read logs, and control running farms programmatically from any AI agent, CLI, or script.
      </p>
      <div class="cred-grid">
        <div class="cred-box">
          <div><span class="cred-label">API Base URL</span><code id="cred-url">{escaped_url}/api/v1</code></div>
          <button class="btn small" onclick="copyVal('{escaped_url}/api/v1','Base URL copied')">Copy URL</button>
        </div>
        <div class="cred-box">
          <div><span class="cred-label">Auth Header (X-API-Key / Bearer)</span><code id="cred-key">{escaped_tok}</code></div>
          <button class="btn small" onclick="copyVal('{escaped_tok}','API key copied')">Copy Key</button>
        </div>
      </div>
      <div class="btn-row" style="margin-top:14px">
        <a class="btn primary" href="#playground">Open Live API Playground ↓</a>
        <a class="btn" href="#endpoints">Browse {len(rows)} Endpoints</a>
      </div>
    </div>
    <div>
      <img class="hero-img" src="/assets/docs_hero.jpg?token={escaped_tok}" alt="COCFARM Agent API Hero Illustration" />
    </div>
  </section>

  <section class="features">
    <div class="f-card">
      <h3>&#9889; Real-Time Loot &amp; Range</h3>
      <p class="muted" style="margin:0">Configure strict minimums, combined totals, dead-base rules, or flexible target bands (<code>search.range_enabled</code>, <code>range_gold</code>, <code>range_elixir</code>) live via <code>PATCH /api/v1/config</code>.</p>
    </div>
    <div class="f-card">
      <h3>&#128737; Schema-Guided Updates</h3>
      <p class="muted" style="margin:0">Query <code>GET /api/v1/config/schema</code> for exact types, min/max bounds, and current values—every write validates before touching the running bot.</p>
    </div>
    <div class="f-card">
      <h3>&#127919; Village, Obstacles &amp; Walls</h3>
      <p class="muted" style="margin:0">Inspect Town Hall level, heroes, builders, spells, and upgrade advice via <code>GET /api/v1/village</code> and automate walls-only or obstacle runs.</p>
    </div>
    <div class="f-card">
      <h3>&#128274; Loopback Token Security</h3>
      <p class="muted" style="margin:0">Binds to <code>127.0.0.1</code> by default, verifies Host headers against DNS rebinding, redacts secrets, and validates tokens in constant time.</p>
    </div>
  </section>

  <h2 id="architecture">System Architecture</h2>
  <section class="arch-grid">
    <div>
      <img class="arch-img" src="/assets/docs_architecture.jpg?token={escaped_tok}" alt="COCFARM Architecture Diagram" />
    </div>
    <div>
      <h3 style="margin-top:0">How AI Agents Control COCFARM</h3>
      <p class="muted">1. <strong>AI Agent / Script</strong> authenticates with <code>X-API-Key</code> or <code>Authorization: Bearer</code> and discovers available fields via <code>/api/v1/config/schema</code>.</p>
      <p class="muted">2. <strong>Local REST API Hub</strong> validates partial patches on the UI thread, updates the live profile TOML + Qt controls immediately, and broadcasts changes to the bot loop.</p>
      <p class="muted" style="margin-bottom:0">3. <strong>Android Emulator Bot</strong> executes Search, Smart Spells, Hero Abilities, Star Chests, Obstacles, and Wall upgrades and streams status &amp; logs back over <code>/api/v1/status</code> and <code>/api/v1/logs</code>.</p>
    </div>
  </section>

  <h2 id="quickstart">Quick Start Snippets</h2>
  <section class="card" style="background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px">
    <div class="tabs">
      <button class="tab active" onclick="showTab('curl', this)">cURL</button>
      <button class="tab" onclick="showTab('py', this)">Python</button>
      <button class="tab" onclick="showTab('ps', this)">PowerShell</button>
      <button class="btn small" style="margin-left:auto" onclick="copySnippet()">Copy Snippet</button>
    </div>
    <pre id="snip-curl"># 1. Inspect live TH &amp; village status
curl -H "X-API-Key: {escaped_tok}" "{escaped_url}/api/v1/village?farm=1"

# 2. Configure 7L–8L loot range, walls only, obstacles first
curl -X PATCH -H "X-API-Key: {escaped_tok}" -H "Content-Type: application/json" \\
  -d '{{"farm": 1, "changes": {{
    "search.min_gold": 800000, "search.min_elixir": 800000,
    "search.range_enabled": true, "search.range_mode": "balanced",
    "search.range_gold": 700000, "search.range_elixir": 700000,
    "upgrade.enabled": false, "walls.enabled": true, "bot.remove_obstacles": true
  }}}}' "{escaped_url}/api/v1/config"

# 3. Start farming
curl -X POST -H "X-API-Key: {escaped_tok}" "{escaped_url}/api/v1/control/1/start"</pre>
    <pre id="snip-py" style="display:none">import json, urllib.request

BASE = "{escaped_url}"
HDR = {{"X-API-Key": "{escaped_tok}", "Content-Type": "application/json"}}

def api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, method=method, headers=HDR, data=data)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())

print(api("GET", "/api/v1/village?farm=1"))
api("PATCH", "/api/v1/config?farm=1", {{
    "search.min_gold": 800000, "search.min_elixir": 800000,
    "search.range_enabled": True, "search.range_gold": 700000, "search.range_elixir": 700000,
}})
print(api("POST", "/api/v1/control/1/start", {{}}))</pre>
    <pre id="snip-ps" style="display:none">$hdr = @{{ "X-API-Key" = "{escaped_tok}" }}
Invoke-RestMethod -Headers $hdr -Uri "{escaped_url}/api/v1/status" | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Headers $hdr -Uri "{escaped_url}/api/v1/control/1/start"</pre>
  </section>

  <h2 id="playground">Interactive Live Playground</h2>
  <section class="play">
    <div class="play-bar">
      <select id="pg-method" class="field">
        <option>GET</option><option>POST</option><option>PATCH</option><option>PUT</option>
      </select>
      <input id="pg-path" class="field" style="flex:1;min-width:240px" value="/api/v1/status" />
      <button class="btn primary" onclick="sendPlay()">Send Request &#9654;</button>
    </div>
    <div class="muted" style="font-size:12px;margin-bottom:6px">JSON Request Body (used for POST / PATCH / PUT):</div>
    <textarea id="pg-body" class="field">{{}}</textarea>
    <div class="play-out">
      <div id="pg-status" class="status-pill" style="display:none"></div>
      <pre id="pg-res">Click any "Try →" button below or click "Send Request" to inspect live output.</pre>
    </div>
  </section>

  <h2 id="endpoints">Endpoint Reference ({len(rows)})</h2>
  <div class="filter-bar">
    <input id="ep-filter" class="field" style="flex:1;min-width:240px" placeholder="Filter endpoints by path, method, category, or description..." oninput="filterEps()" />
    <div class="tabs" style="margin:0">
      <button class="tab active" onclick="setCat('ALL', this)">All</button>
      <button class="tab" onclick="setCat('Telemetry', this)">Telemetry</button>
      <button class="tab" onclick="setCat('Configuration', this)">Configuration</button>
      <button class="tab" onclick="setCat('Control', this)">Control</button>
      <button class="tab" onclick="setCat('Strategies', this)">Strategies</button>
    </div>
  </div>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Method</th><th>Path</th><th>Category</th><th>Description</th><th style="text-align:right">Test</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>
</main>

<div id="toast" class="toast"></div>
<script>
const TOK = {json.dumps(token)};
let activeTab = 'curl';
let activeCat = 'ALL';
function toast(msg){{
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(()=>t.classList.remove('show'), 2200);
}}
function copyVal(v, msg){{
  navigator.clipboard.writeText(v).then(()=>toast(msg));
}}
function showTab(name, btn){{
  activeTab = name;
  document.querySelectorAll('#quickstart .tab').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  ['curl','py','ps'].forEach(k=>document.getElementById('snip-'+k).style.display=(k===name?'block':'none'));
}}
function copySnippet(){{
  copyVal(document.getElementById('snip-'+activeTab).textContent, 'Code snippet copied');
}}
function setCat(cat, btn){{
  activeCat = cat;
  document.querySelectorAll('.filter-bar .tab').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  filterEps();
}}
function filterEps(){{
  const q = document.getElementById('ep-filter').value.trim().toLowerCase();
  document.querySelectorAll('.ep-row').forEach(tr=>{{
    const okCat = activeCat === 'ALL' || tr.dataset.cat === activeCat;
    const okQ = !q || tr.dataset.search.includes(q);
    tr.style.display = (okCat && okQ) ? '' : 'none';
  }});
}}
function loadTry(method, path, body){{
  document.getElementById('pg-method').value = method;
  document.getElementById('pg-path').value = path;
  document.getElementById('pg-body').value = body || '{{}}';
  document.getElementById('playground').scrollIntoView({{behavior:'smooth'}});
}}
async function sendPlay(){{
  const m = document.getElementById('pg-method').value;
  const p = document.getElementById('pg-path').value.trim();
  const st = document.getElementById('pg-status');
  const out = document.getElementById('pg-res');
  const opts = {{method: m, headers: {{'X-API-Key': TOK, 'Content-Type': 'application/json'}}}};
  if(m !== 'GET') opts.body = document.getElementById('pg-body').value || '{{}}';
  st.style.display = 'inline-block';
  st.textContent = 'Running...';
  try{{
    const r = await fetch(p, opts);
    const txt = await r.text();
    st.textContent = `HTTP ${{r.status}} ${{r.statusText}}`;
    try{{ out.textContent = JSON.stringify(JSON.parse(txt), null, 2); }}
    catch{{ out.textContent = txt; }}
  }}catch(err){{
    st.textContent = 'Request error';
    out.textContent = String(err);
  }}
}}
</script>
</body>
</html>"""
