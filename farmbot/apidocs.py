"""OpenAPI 3.1 schema and interactive HTML docs for COCFARM's local Agent REST API."""

from __future__ import annotations

import html
from typing import Any


def openapi_spec(base_url: str, version: str) -> dict[str, Any]:
    """OpenAPI 3.1 specification describing every local REST API endpoint."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "COCFARM Local Agent API",
            "version": version,
            "description": (
                "Full local HTTP REST API for AI agents and automation tools to inspect, configure, "
                "apply presets/strategies/TH plans, read village exports & logs, and control COCFARM instances."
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
            "/api/v1/logs": {"get": {"summary": "Redacted recent log lines (?lines=120)", "responses": {"200": {"description": "OK"}}}},
            "/api/v1/ai/command": {"post": {"summary": "Translate natural-language instruction to validated config changes", "responses": {"200": {"description": "OK"}}}},
            "/openapi.json": {"get": {"summary": "OpenAPI 3.1 JSON specification", "responses": {"200": {"description": "OK"}}}},
            "/docs": {"get": {"summary": "Interactive HTML API documentation", "responses": {"200": {"description": "OK"}}}},
        },
    }


def render_docs(base_url: str, token: str, version: str) -> str:
    """Render clean interactive HTML docs for humans and agents."""
    spec = openapi_spec(base_url, version)
    rows = []
    for path, methods in spec["paths"].items():
        for method, info in methods.items():
            rows.append(
                f"<tr><td><span class='badge {method.lower()}'>{method.upper()}</span></td>"
                f"<td><code>{html.escape(path)}</code></td>"
                f"<td>{html.escape(info.get('summary', ''))}</td></tr>"
            )
    escaped_url = html.escape(base_url)
    escaped_tok = html.escape(token)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>COCFARM Agent API Docs</title>
<style>
:root{{--bg:#0f1117;--card:#181b24;--line:#2a2f3d;--text:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--get:#238636;--post:#1f6feb;--patch:#9e6a03;--put:#8957e5}}
body{{margin:0;padding:24px;font:14px/1.55 system-ui,'Segoe UI',sans-serif;background:var(--bg);color:var(--text);max-width:1050px;margin-inline:auto}}
h1,h2{{margin:0 0 8px}} h2{{margin-top:26px;font-size:17px}}
.muted{{color:var(--muted)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:14px 0}}
code,pre{{font-family:'Cascadia Code',Consolas,monospace;background:#0b0d13;padding:2px 6px;border-radius:6px}}
pre{{padding:12px;overflow:auto;border:1px solid var(--line)}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}}
th,td{{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left}}
th{{color:var(--muted);font-size:12px;text-transform:uppercase}}
.badge{{display:inline-block;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:700;color:#fff}}
.get{{background:var(--get)}} .post{{background:var(--post)}} .patch{{background:var(--patch)}} .put{{background:var(--put)}}
a{{color:var(--accent);text-decoration:none}}
</style>
</head>
<body>
<h1>COCFARM Agent REST API <span class="muted">v{html.escape(version)}</span></h1>
<p class="muted">Full local control, configuration, village telemetry, and presets for AI agents. <a href="/?token={escaped_tok}">← Back to Web Control Center</a> · <a href="/openapi.json?token={escaped_tok}">OpenAPI 3.1 JSON</a></p>

<div class="card">
  <div><strong>Base URL:</strong> <code>{escaped_url}</code></div>
  <div style="margin-top:6px"><strong>Authentication:</strong> Pass <code>X-API-Key: {escaped_tok}</code>, <code>Authorization: Bearer {escaped_tok}</code>, or <code>?token={escaped_tok}</code></div>
</div>

<h2>Quick Start for AI Agents</h2>
<pre>curl -H "X-API-Key: {escaped_tok}" "{escaped_url}/api/v1/config/schema"
curl -X POST -H "X-API-Key: {escaped_tok}" -H "Content-Type: application/json" \\
  -d '{{"farm": 1, "preset": "max_farm"}}' "{escaped_url}/api/v1/config/preset"
curl -X PATCH -H "X-API-Key: {escaped_tok}" -H "Content-Type: application/json" \\
  -d '{{"farm": 1, "changes": {{"search.min_gold": 250000, "search.fast_search": true}}}}' "{escaped_url}/api/v1/config"
curl -X POST -H "X-API-Key: {escaped_tok}" "{escaped_url}/api/v1/control/1/start"</pre>

<h2>Endpoints</h2>
<table>
<thead><tr><th>Method</th><th>Path</th><th>Description</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
</body>
</html>"""
