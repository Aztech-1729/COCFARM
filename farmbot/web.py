"""Local dashboard, interactive Web Control Center, and Agent REST API server.

Off until turned on (Advanced → App → Dashboard in a browser). Answers on
127.0.0.1 only unless ``lan`` is enabled, requires ``web.token`` via
``?token=...``, ``X-API-Key: ...``, or ``Authorization: Bearer ...``, and
validates Host headers against DNS rebinding.
"""

from __future__ import annotations

import hmac
import html
import json
import logging
import re
import secrets
import socket
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from farmbot import __version__, apidocs, gamedata, presets

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_ASSETS: dict[str, tuple[str, str]] = {
    "cocfarm.png": ("image/png", "cocfarm.png"),
    "docs_hero.jpg": ("image/jpeg", "docs_hero.jpg"),
    "docs_architecture.jpg": ("image/jpeg", "docs_architecture.jpg"),
}

log = logging.getLogger(__name__)

REFRESH = 30  # seconds between automatic data refreshes
MAX_BODY = 1_000_000  # bytes: max JSON request body accepted by API endpoints


def new_token() -> str:
    """A new random access token (for ``web.token``)."""
    return secrets.token_urlsafe(16)


def lan_address() -> str:
    """This PC's address on the network (127.0.0.1 if it has none). The UDP
    "connect" sends nothing: it only picks the network card a packet would use."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def base_url(port: int, lan: bool) -> str:
    """The server's root URL without query parameters."""
    host = lan_address() if lan else "127.0.0.1"
    return f"http://{host}:{port}"


def address(port: int, lan: bool, token: str) -> str:
    """The page's address, as typed into a browser (always with its token)."""
    return f"{base_url(port, lan)}/?token={token}"


def api_address(port: int, lan: bool) -> str:
    """The local Agent REST API base URL."""
    return f"{base_url(port, lan)}/api/v1"


def docs_address(port: int, lan: bool, token: str) -> str:
    """The interactive API documentation URL."""
    return f"{base_url(port, lan)}/docs?token={token}"


def _cell(value) -> str:
    return "—" if value is None or value == "" else html.escape(str(value))


def _table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


_STATE_TONES: dict[str, str] = {
    "running": "running",
    "attacking": "attacking",
    "paused": "paused",
    "problem": "problem",
}

_DARK_VARS = (
    "color-scheme:dark;"
    "--bg:#070d19;--bg-glow:radial-gradient(ellipse at 14% 14%,rgba(14,116,144,0.40) 0%,transparent 52%),"
    "radial-gradient(ellipse at 86% 18%,rgba(79,70,229,0.30) 0%,transparent 50%),"
    "radial-gradient(ellipse at 50% 92%,rgba(15,118,110,0.28) 0%,transparent 54%);"
    "--card:rgba(18,30,50,0.68);--card-solid:#0f192b;--panel:rgba(11,20,36,0.72);"
    "--nav:rgba(14,24,42,0.76);--line:rgba(148,203,248,0.16);--line-strong:rgba(148,203,248,0.26);"
    "--text:#f1f5f9;--muted:#94a3b8;--accent:#38bdf8;--accent-soft:rgba(56,189,248,0.16);"
    "--danger:#fb7185;--shadow:0 18px 44px rgba(0,0,0,0.48);"
    "--gold:#fbbf24;--gold-bg:rgba(251,191,36,0.15);"
    "--elixir:#c084fc;--elixir-bg:rgba(192,132,252,0.15);"
    "--dark:#38bdf8;--dark-bg:rgba(56,189,248,0.15);"
    "--run-fg:#34d399;--run-bg:rgba(16,185,129,0.16);--run-bd:rgba(16,185,129,0.38);"
    "--atk-fg:#fb923c;--atk-bg:rgba(249,115,22,0.17);--atk-bd:rgba(249,115,22,0.38);"
    "--pau-fg:#fbbf24;--pau-bg:rgba(234,179,8,0.16);--pau-bd:rgba(234,179,8,0.38);"
    "--rdy-fg:#cbd5e1;--rdy-bg:rgba(148,163,184,0.14);--rdy-bd:rgba(148,163,184,0.28);"
    "--prb-fg:#fb7185;--prb-bg:rgba(244,63,94,0.17);--prb-bd:rgba(244,63,94,0.40)"
)

_LIGHT_VARS = (
    "color-scheme:light;"
    "--bg:#eaf1f8;--bg-glow:radial-gradient(ellipse at 14% 14%,rgba(56,189,248,0.20) 0%,transparent 52%),"
    "radial-gradient(ellipse at 86% 18%,rgba(168,85,247,0.12) 0%,transparent 50%);"
    "--card:rgba(255,255,255,0.82);--card-solid:#ffffff;--panel:rgba(241,245,249,0.86);"
    "--nav:rgba(255,255,255,0.86);--line:rgba(15,23,42,0.10);--line-strong:rgba(15,23,42,0.18);"
    "--text:#0f172a;--muted:#475569;--accent:#0284c7;--accent-soft:rgba(2,132,199,0.12);"
    "--danger:#e11d48;--shadow:0 12px 32px rgba(15,23,42,0.08);"
    "--gold:#b45309;--gold-bg:rgba(180,83,9,0.11);"
    "--elixir:#7e22ce;--elixir-bg:rgba(126,34,206,0.11);"
    "--dark:#0369a1;--dark-bg:rgba(3,105,161,0.11);"
    "--run-fg:#047857;--run-bg:rgba(16,185,129,0.12);--run-bd:rgba(16,185,129,0.32);"
    "--atk-fg:#c2410c;--atk-bg:rgba(249,115,22,0.12);--atk-bd:rgba(249,115,22,0.32);"
    "--pau-fg:#a16207;--pau-bg:rgba(234,179,8,0.13);--pau-bd:rgba(234,179,8,0.34);"
    "--rdy-fg:#475569;--rdy-bg:rgba(100,116,139,0.11);--rdy-bd:rgba(100,116,139,0.26);"
    "--prb-fg:#be123c;--prb-bg:rgba(244,63,94,0.12);--prb-bd:rgba(244,63,94,0.32)"
)

_DASHBOARD_CSS = (
    f":root{{{_LIGHT_VARS}}}"
    f"@media(prefers-color-scheme:dark){{:root:not([data-theme='light']){{{_DARK_VARS}}}}}"
    f":root[data-theme='dark']{{{_DARK_VARS}}}"
    "*,*::before,*::after{box-sizing:border-box}"
    "html{scroll-behavior:smooth}"
    "body{margin:0;min-height:100vh;font:14px/1.5 'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;"
    "background:var(--bg-glow);background-color:var(--bg);color:var(--text)}"
    ".topbar{position:sticky;top:12px;z-index:30;max-width:1244px;margin:12px auto 0;border-radius:20px;"
    "backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);"
    "background:var(--nav);border:1px solid var(--line);box-shadow:var(--shadow)}"
    ".topbar-in{padding:11px 18px;display:flex;align-items:center;"
    "justify-content:space-between;gap:12px;flex-wrap:wrap}"
    ".nav-pills{display:flex;align-items:center;gap:4px;flex-wrap:wrap}"
    ".nav-pill{padding:5px 12px;border-radius:999px;font-size:12.5px;font-weight:600;color:var(--muted);"
    "text-decoration:none;border:1px solid transparent;transition:all .15s}"
    ".nav-pill:hover{color:var(--text);background:var(--accent-soft);border-color:var(--line)}"
    ".nav-pill.on{color:var(--accent);background:var(--accent-soft);border-color:var(--accent)}"
    ".ring-row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:10px 0 4px}"
    ".ring-tile{display:flex;flex-direction:column;align-items:center;gap:4px;padding:10px 8px;"
    "border-radius:14px;background:var(--panel);border:1px solid var(--line)}"
    ".ring-tile svg{width:84px;height:84px}"
    ".brand{display:flex;align-items:center;gap:12px;min-width:0}"
    ".brand img{width:38px;height:38px;border-radius:10px;border:1px solid var(--line-strong);flex-shrink:0}"
    ".top-actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}"
    ".wrap{max-width:1280px;margin:0 auto;padding:16px 20px 36px}"
    "h1{font-size:19px;font-weight:700;letter-spacing:-.015em;margin:0 0 2px}"
    "h2{font-size:15px;font-weight:700;letter-spacing:-.01em;margin:0;display:flex;align-items:center;gap:8px}"
    ".section{margin-top:20px}"
    ".sec-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px;flex-wrap:wrap}"
    ".bento{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}"
    ".bento-2{grid-template-columns:repeat(2,minmax(0,1fr))}"
    ".kpi-grid{grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}"
    ".span-2{grid-column:span 2}"
    ".card{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:16px;"
    "box-shadow:var(--shadow);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px)}"
    ".kpi-card{display:flex;flex-direction:column;justify-content:space-between;gap:4px}"
    ".label,.muted{color:var(--muted);font-size:12.5px}"
    ".big{font-size:24px;font-weight:700;letter-spacing:-.02em;margin:2px 0;font-variant-numeric:tabular-nums}"
    ".num{font-variant-numeric:tabular-nums}"
    ".farm-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px}"
    ".farm-title{font-weight:700;font-size:14.5px}"
    ".farm-head{font-weight:600;margin-bottom:3px}"
    ".farm-meta{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}"
    ".pill{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;"
    "font-size:12px;font-weight:600;border:1px solid var(--rdy-bd);background:var(--rdy-bg);color:var(--rdy-fg);"
    "font-variant-numeric:tabular-nums;white-space:nowrap}"
    ".pill .dot{width:7px;height:7px;border-radius:50%;background:currentColor;flex-shrink:0}"
    ".pill-running{color:var(--run-fg);background:var(--run-bg);border-color:var(--run-bd)}"
    ".pill-attacking{color:var(--atk-fg);background:var(--atk-bg);border-color:var(--atk-bd)}"
    ".pill-paused{color:var(--pau-fg);background:var(--pau-bg);border-color:var(--pau-bd)}"
    ".pill-ready{color:var(--rdy-fg);background:var(--rdy-bg);border-color:var(--rdy-bd)}"
    ".pill-problem{color:var(--prb-fg);background:var(--prb-bg);border-color:var(--prb-bd)}"
    ".tag{display:inline-flex;align-items:center;gap:5px;padding:2px 8px;border-radius:7px;font-size:11.5px;"
    "font-weight:600;background:var(--panel);border:1px solid var(--line);color:var(--muted);font-variant-numeric:tabular-nums}"
    ".res-gold{color:var(--gold);font-weight:600}.res-elixir{color:var(--elixir);font-weight:600}"
    ".res-dark{color:var(--dark);font-weight:600}"
    ".pill-gold{color:var(--gold);background:var(--gold-bg);border-color:transparent}"
    ".pill-elixir{color:var(--elixir);background:var(--elixir-bg);border-color:transparent}"
    ".pill-dark{color:var(--dark);background:var(--dark-bg);border-color:transparent}"
    ".btn-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px;align-items:center}"
    ".row-between{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}"
    ".cmd-row{display:flex;gap:8px;margin-top:10px;align-items:center;flex-wrap:wrap}"
    ".btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;padding:7px 12px;"
    "border-radius:10px;border:1px solid var(--line-strong);background:var(--panel);color:var(--text);"
    "cursor:pointer;font-size:13px;font-weight:600;text-decoration:none;transition:border-color .15s,background .15s}"
    ".btn:hover{border-color:var(--accent);background:var(--accent-soft)}"
    ".btn.primary{background:var(--accent);color:#fff;border-color:var(--accent)}"
    ".btn.primary:hover{filter:brightness(1.08)}"
    ".btn.danger{color:var(--danger);border-color:rgba(244,63,94,0.38)}"
    ".btn.danger:hover{background:rgba(244,63,94,0.12);border-color:var(--danger)}"
    ".btn.small{padding:5px 10px;font-size:12px;border-radius:8px}"
    ".btn[aria-pressed='true']{border-color:var(--accent);background:var(--accent-soft)}"
    ".input{flex:1;min-width:220px;padding:8px 12px;border-radius:10px;border:1px solid var(--line-strong);"
    "background:var(--panel);color:var(--text);font-size:13px}"
    "select.btn{appearance:auto}"
    ":focus-visible{outline:2px solid var(--accent);outline-offset:2px}"
    ".api-msg{margin-top:8px;min-height:18px;font-size:12.5px}"
    ".api-msg.ok{color:var(--run-fg)}.api-msg.err{color:var(--prb-fg)}"
    ".logs{margin-top:10px;padding:12px;border-radius:10px;background:var(--panel);border:1px solid var(--line);"
    "max-height:240px;overflow:auto;font:12px/1.45 'Cascadia Code',Consolas,monospace;white-space:pre-wrap}"
    ".table-wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow)}"
    "table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}"
    "th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;font-size:13px}"
    "tr:last-child td{border-bottom:none}"
    "th{color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;background:var(--panel)}"
    "th:first-child,td:first-child{text-align:left}"
    ".prog{height:6px;border-radius:999px;background:var(--panel);border:1px solid var(--line);overflow:hidden;margin:8px 0 10px}"
    ".prog-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--accent),#10b981);transition:width .3s ease}"
    ".prog-gold{background:var(--gold)}.prog-elixir{background:var(--elixir)}.prog-dark{background:var(--dark)}"
    ".build-row{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:5px 0;"
    "border-bottom:1px solid var(--line);font-size:13px}"
    ".build-row:last-child{border-bottom:none;padding-bottom:0}"
    ".badge-time{padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;"
    "background:var(--panel);border:1px solid var(--line);color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}"
    ".chart-wrap{position:relative;margin-top:10px}"
    "#loot-svg{width:100%;height:auto;display:block;overflow:visible}"
    ".chart-tip{position:absolute;z-index:10;pointer-events:none;padding:8px 10px;border-radius:10px;"
    "background:var(--card-solid);border:1px solid var(--line-strong);box-shadow:var(--shadow);"
    "font-size:12px;line-height:1.45;min-width:165px;font-variant-numeric:tabular-nums}"
    ".gauge-list{display:grid;gap:10px;margin-top:10px}"
    ".gauge-head{display:flex;justify-content:space-between;align-items:center;font-size:12.5px;margin-bottom:4px}"
    ".advice-list{display:grid;gap:8px;margin-top:10px}"
    ".advice-item{padding:9px 11px;border-radius:10px;background:var(--panel);border:1px solid var(--line);font-size:12.5px}"
    ".helper-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-top:10px}"
    ".helper-box{padding:8px 10px;border-radius:10px;background:var(--panel);border:1px solid var(--line)}"
    ".strat-list{display:grid;gap:8px;margin-top:10px;max-height:240px;overflow:auto}"
    ".strat-row{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 10px;"
    "border-radius:10px;background:var(--panel);border:1px solid var(--line)}"
    "@media(max-width:920px){.bento-2{grid-template-columns:1fr}.span-2{grid-column:span 1}}"
    "@media(max-width:640px){"
    ".topbar-in,.wrap{padding-inline:14px}"
    ".bento,.kpi-grid,.bento-2,.helper-grid{grid-template-columns:1fr}"
    ".span-2{grid-column:span 1}"
    ".btn,.input,select.btn{min-height:42px}"
    ".cmd-row{flex-direction:column;align-items:stretch}"
    "#ai-cmd{width:100%;min-width:0}}"
)

_THEME_HEAD_JS = (
    "<script>(function(){try{var t=localStorage.getItem('cocfarm_theme');"
    "if(t==='dark'||t==='light')document.documentElement.setAttribute('data-theme',t);"
    "}catch(e){}})();</script>"
)

_THEME_CTRL_JS = (
    "<script>"
    "const THEME_MODES=['system','dark','light'];"
    "function curTheme(){try{const t=localStorage.getItem('cocfarm_theme');return THEME_MODES.includes(t)?t:'system';}catch(e){return 'system';}}"
    "function applyTheme(t){if(t==='dark'||t==='light')document.documentElement.setAttribute('data-theme',t);"
    "else document.documentElement.removeAttribute('data-theme');"
    "try{localStorage.setItem('cocfarm_theme',t);}catch(e){}"
    "const b=document.getElementById('theme-btn');if(b){const l=t[0].toUpperCase()+t.slice(1);b.textContent='Theme: '+l;}}"
    "function cycleTheme(){const i=THEME_MODES.indexOf(curTheme());applyTheme(THEME_MODES[(i+1)%THEME_MODES.length]);}"
    "applyTheme(curTheme());"
    "</script>"
)


def _state_tone(state: str) -> str:
    low = state.strip().lower()
    for key, tone in _STATE_TONES.items():
        if key in low:
            return tone
    return "ready"


def _format_note_html(note: str) -> str:
    safe = html.escape(note or "")
    return re.sub(
        r"\b(gold|elixir|dark)\s+([^·<]+)",
        lambda m: f"<span class='res-{m.group(1)}'>{m.group(0).strip()}</span>",
        safe,
    )


def _gamedata_names() -> dict[str, str]:
    merged = {
        **gamedata.BUILDINGS,
        **gamedata.TRAPS,
        **gamedata.HEROES,
        **gamedata.TROOPS,
        **gamedata.SPELLS,
    }
    return {str(k): v for k, v in merged.items()}


def _render_farm_card(f: dict, *, interactive: bool) -> str:
    fid = int(f.get("farm", 1))
    account = f.get("account") or ""
    title = f"Farm {fid}" + (f" · {html.escape(account)}" if account else "")
    state = str(f.get("state") or "")
    tone = _state_tone(state)
    controls = ""
    if interactive:
        controls = (
            f"<div class='btn-row'>"
            f"<button type='button' class='btn primary' onclick='ctl({fid},\"start\")'>Start</button>"
            f"<button type='button' class='btn' onclick='ctl({fid},\"pause\")'>Pause</button>"
            f"<button type='button' class='btn' onclick='ctl({fid},\"resume\")'>Resume</button>"
            f"<button type='button' class='btn danger' onclick='ctl({fid},\"stop\")'>Stop</button>"
            f"</div>"
            f"<div class='btn-row'>"
            f"<button type='button' class='btn small' onclick='setMode({fid},\"home\")'>Home</button>"
            f"<button type='button' class='btn small' onclick='setMode({fid},\"builder\")'>Builder</button>"
            f"<button type='button' class='btn small' onclick='setMode({fid},\"auto\")'>Auto</button>"
            f"</div>"
        )
    return (
        f"<article class='card' data-farm='{fid}'>"
        f"<div class='farm-top'><div class='farm-title'>{title}</div>"
        f"<span class='pill pill-{tone}'><span class='dot'></span>{_cell(state)}</span></div>"
        f"<div class='farm-head'>{_cell(f.get('headline'))}</div>"
        f"<div class='muted'>{html.escape(f.get('detail') or '')}</div>"
        f"<div class='farm-meta' id='farm-meta-{fid}'></div>"
        f"{controls}</article>"
    )


def _render_tile(label: str, value: Any, note: str) -> str:
    return (
        f"<div class='card kpi-card'><div class='label'>{html.escape(label)}</div>"
        f"<div class='big num'>{_cell(value)}</div>"
        f"<div class='muted'>{_format_note_html(note or '')}</div></div>"
    )


def _progress_bar(title: str) -> str:
    m = re.search(r"(\d+)\s*/\s*(\d+)\s+busy", title) or re.search(r"(\d+)\s+of\s+(\d+)\s+done", title)
    if not m:
        return ""
    done, total = int(m.group(1)), int(m.group(2))
    pct = min(100, round(100 * done / total)) if total > 0 else 0
    return f"<div class='prog' title='{pct}%'><div class='prog-fill' style='width:{pct}%'></div></div>"


def _render_builders(builders: list) -> str:
    if not builders:
        return ""
    cards = []
    for title, rows in builders:
        bar = _progress_bar(title)
        items = "".join(
            f"<div class='build-row'><span>{html.escape(name)}</span>"
            f"<span class='badge-time num'>{html.escape(left)}</span></div>"
            for name, left in rows
        )
        cards.append(f"<div class='card'><div class='farm-title'>{html.escape(title)}</div>{bar}{items}</div>")
    return f"<section class='section'><h2>Builders</h2><div class='bento'>{''.join(cards)}</div></section>"


def _render_accounts_section(accounts: list) -> str:
    if len(accounts) < 2:
        return ""
    tbl = _table(
        ["Account", "Attacks", "Won", "Stars", "Damage", "Searched", "Gold + elixir/h", "Dark/h"],
        [[a["account"], a["attacks"], a["won"], a["stars"], a["damage"], a["searches"], a["per_hour"],
          a["dark_per_hour"]] for a in accounts],
    )
    return f"<section class='section'><h2>Accounts side by side (last 7 days)</h2><div class='table-wrap'>{tbl}</div></section>"


def _render_recent_section(recent: list) -> str:
    if not recent:
        return ""
    tbl = _table(
        ["Time", "Account", "Gold", "Elixir", "Dark", "Stars"],
        [[r["time"], r["account"], r["gold"], r["elixir"], r["dark"], r["stars"]] for r in recent],
    )
    return f"<section class='section'><h2>Latest attacks</h2><div class='table-wrap'>{tbl}</div></section>"


def _render_interactive_bento(tok_q: str, farm_opts: str) -> str:
    preset_btns = "".join(
        f"<button type='button' class='btn small' onclick='applyPreset({json.dumps(p['id'])})' "
        f"title='{html.escape(p['summary'])}'>{html.escape(p['name'])}</button>"
        for p in presets.as_dicts()
    )
    return (
        "<section class='section' aria-label='Interactive controls and telemetry'>"
        "<div class='bento bento-2'>"
        "<div class='card span-2'>"
        "<div class='row-between'>"
        "<div><strong>1-Click Presets &amp; Agent Control</strong>"
        "<div class='muted'>Apply instantly to the target farm, or run natural-language commands.</div></div>"
        "<div class='btn-row' style='margin-top:0'>"
        "<label class='muted' for='farm-pick'>Target:</label>"
        f"<select id='farm-pick' class='btn small' onchange='onFarmChange()'>{farm_opts}</select>"
        f"<a class='btn small primary' href='/docs{tok_q}'>API Docs</a>"
        f"<a class='btn small' href='/openapi.json{tok_q}'>OpenAPI JSON</a>"
        "</div></div>"
        f"<div class='btn-row'>{preset_btns}</div>"
        "<div class='cmd-row'>"
        "<input id='ai-cmd' class='input' placeholder='e.g. min gold 800k, fast search on, bob rush' "
        "aria-label='Local configuration command' "
        "onkeydown='if(event.key===\"Enter\"){event.preventDefault();runCmd();}' />"
        "<button type='button' class='btn primary' onclick='runCmd()'>Apply</button>"
        "<button type='button' class='btn' onclick='loadLogs()'>Refresh Logs</button>"
        "</div>"
        "<div id='api-msg' class='api-msg muted' aria-live='polite'></div>"
        "<pre id='log-box' class='logs' style='display:none'></pre>"
        "</div>"
        "<div class='card span-2'>"
        "<div class='row-between'>"
        "<div><strong>Loot &amp; Efficiency (Last 40 Attacks)</strong>"
        "<div class='muted'>Hover or tap bars for Gold, Elixir, Dark &amp; Stars breakdown.</div></div>"
        "<div class='btn-row' style='margin-top:0' id='chart-summary'>"
        "<span class='pill pill-gold'>Gold —</span>"
        "<span class='pill pill-elixir'>Elixir —</span>"
        "<span class='pill pill-dark'>Dark —</span>"
        "</div></div>"
        "<div class='chart-wrap' id='loot-chart-wrap'>"
        "<div id='loot-rings' class='ring-row'></div>"
        "<svg id='loot-svg' viewBox='0 0 760 210' role='img' aria-label='Loot and efficiency bar chart'></svg>"
        "<div id='chart-tip' class='chart-tip' hidden></div>"
        "</div></div>"
        "<div class='card' id='storage-card'>"
        "<div class='row-between'><strong>Storage Capacities</strong><span class='tag'>Home &amp; Builder</span></div>"
        "<div id='storage-bars' class='gauge-list'><div class='muted'>Loading storage data…</div></div>"
        "</div>"
        "<div class='card' id='village-card'>"
        "<div class='row-between'><strong>Village Progress &amp; Helpers</strong>"
        "<span class='tag' id='th-pill'>TH —</span></div>"
        "<div id='village-body'><div class='muted' style='margin-top:10px'>Loading village telemetry…</div></div>"
        "</div>"
        "<div class='card' id='profiles-card'>"
        "<div class='row-between'><strong>Account Profiles</strong><span class='tag' id='active-prof'>—</span></div>"
        "<div id='profiles-body' style='margin-top:10px'><div class='muted'>Loading profiles…</div></div>"
        "</div>"
        "<div class='card' id='strategies-card'>"
        "<div class='row-between'><strong>Attack Strategies &amp; Setups</strong><span class='tag' id='strat-count'>—</span></div>"
        "<div id='strategies-body'><div class='muted' style='margin-top:10px'>Loading strategies…</div></div>"
        "</div>"
        "</div></section>"
    )


_INTERACTIVE_JS_BODY = """
async function api(path,method='GET',body=null){
  const opt={method,headers:{'X-API-Key':TOK,'Content-Type':'application/json'}};
  if(body!==null)opt.body=JSON.stringify(body);
  const r=await fetch(path,opt);
  const txt=await r.text();
  try{return JSON.parse(txt);}catch(e){return {ok:r.ok,error:txt||('HTTP '+r.status)};}
}
function esc(v){
  return String(v==null?'':v).replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}
function cell(v){return (v===null||v===undefined||v==='')?'—':esc(v);}
function note(m,isErr=false){
  const el=document.getElementById('api-msg');
  if(!el)return;
  el.textContent=m;
  el.className='api-msg '+(isErr?'err':'ok');
}
function pickedFarm(){
  const e=document.getElementById('farm-pick');
  return e?parseInt(e.value,10)||1:1;
}
function fmtShort(n){
  const v=Number(n)||0;
  if(v>=1e6)return (v/1e6).toFixed(v>=1e7?1:2).replace(/\\.0+$/,'')+'M';
  if(v>=1e3)return (v/1e3).toFixed(v>=1e4?0:1).replace(/\\.0+$/,'')+'k';
  return v.toLocaleString();
}
function stateTone(s){
  const l=String(s||'').toLowerCase();
  if(l.includes('running'))return 'running';
  if(l.includes('attacking'))return 'attacking';
  if(l.includes('paused'))return 'paused';
  if(l.includes('problem'))return 'problem';
  return 'ready';
}
function fmtNoteHtml(txt){
  return esc(txt||'').replace(/\\b(gold|elixir|dark)\\s+([^·<]+)/g,(_,k,rest)=>`<span class='res-${k}'>${k} ${rest.trim()}</span>`);
}
async function ctl(f,a){
  const d=await api(`/api/v1/control/${f}/${a}`,'POST',{});
  note(d.message||d.error||JSON.stringify(d),d.ok===false);
  setTimeout(()=>refreshAll(true),450);
}
async function setMode(f,m){
  const d=await api(`/api/v1/control/${f}/mode`,'POST',{mode:m});
  note(d.message||d.error||JSON.stringify(d),d.ok===false);
  setTimeout(()=>refreshAll(true),450);
}
async function applyPreset(id){
  const d=await api('/api/v1/config/preset','POST',{farm:pickedFarm(),preset:id});
  note(d.message||d.error||JSON.stringify(d),d.ok===false);
  setTimeout(()=>refreshAll(true),450);
}
async function runCmd(){
  const inp=document.getElementById('ai-cmd');
  const p=inp?inp.value.trim():'';
  if(!p)return;
  const d=await api('/api/v1/ai/command','POST',{farm:pickedFarm(),prompt:p,apply:true});
  note(d.note||d.error||JSON.stringify(d),d.ok===false);
  if(d.applied)setTimeout(()=>refreshAll(true),450);
}
async function loadLogs(){
  const box=document.getElementById('log-box');
  if(!box)return;
  box.style.display='block';
  const d=await api(`/api/v1/logs?farm=${pickedFarm()}&lines=80`);
  box.textContent=(d.lines||[]).join('\\n');
  box.scrollTop=box.scrollHeight;
}
async function selectProfile(name){
  const d=await api('/api/v1/profiles/select','POST',{farm:pickedFarm(),profile:name});
  note(d.ok?`Switched profile to ${d.active}`:(d.error||JSON.stringify(d)),d.ok===false);
  setTimeout(()=>refreshAll(true),450);
}
async function applyStrategy(name){
  const d=await api('/api/v1/strategies/apply','POST',{farm:pickedFarm(),name});
  note(d.message||d.error||JSON.stringify(d),d.ok===false);
  setTimeout(()=>refreshAll(true),450);
}
function renderFarms(farms,details){
  const grid=document.getElementById('farms-grid');
  if(!grid)return;
  if(!farms||!farms.length){grid.innerHTML="<div class='muted'>No farm open</div>";return;}
  grid.innerHTML=farms.map(f=>{
    const fid=parseInt(f.farm,10)||1;
    const det=(details&&details[String(fid)])||{};
    const title='Farm '+fid+(f.account?' · '+esc(f.account):'');
    const tone=stateTone(f.state);
    const th=det.town_hall?`<span class='tag'>TH ${esc(det.town_hall)}</span>`:'';
    const mode=det.mode?`<span class='tag'>Mode: ${esc(det.mode)}</span>`:'';
    return `<article class='card' data-farm='${fid}'>`+
      `<div class='farm-top'><div class='farm-title'>${title}</div>`+
      `<span class='pill pill-${tone}'><span class='dot'></span>${cell(f.state)}</span></div>`+
      `<div class='farm-head'>${cell(f.headline)}</div>`+
      `<div class='muted'>${esc(f.detail||'')}</div>`+
      `<div class='farm-meta'>${th}${mode}</div>`+
      `<div class='btn-row'>`+
      `<button type='button' class='btn primary' onclick='ctl(${fid},"start")'>Start</button>`+
      `<button type='button' class='btn' onclick='ctl(${fid},"pause")'>Pause</button>`+
      `<button type='button' class='btn' onclick='ctl(${fid},"resume")'>Resume</button>`+
      `<button type='button' class='btn danger' onclick='ctl(${fid},"stop")'>Stop</button></div>`+
      `<div class='btn-row'>`+
      `<button type='button' class='btn small' onclick='setMode(${fid},"home")'>Home</button>`+
      `<button type='button' class='btn small' onclick='setMode(${fid},"builder")'>Builder</button>`+
      `<button type='button' class='btn small' onclick='setMode(${fid},"auto")'>Auto</button></div></article>`;
  }).join('');
  const sel=document.getElementById('farm-pick');
  if(sel){
    const cur=sel.value;
    const ids=farms.map(f=>String(parseInt(f.farm,10)||1));
    if(ids.length&&ids.join(',')!==Array.from(sel.options).map(o=>o.value).join(',')){
      sel.innerHTML=ids.map(id=>`<option value='${id}'>Farm ${id}</option>`).join('');
      if(ids.includes(cur))sel.value=cur;
    }
  }
}
function renderTiles(tiles){
  const sec=document.getElementById('attacks-sec');
  const grid=document.getElementById('tiles-grid');
  if(!sec||!grid)return;
  if(!tiles||!tiles.length){sec.style.display='none';return;}
  sec.style.display='';
  grid.innerHTML=tiles.map(([lbl,val,nt])=>
    `<div class='card kpi-card'><div class='label'>${esc(lbl)}</div>`+
    `<div class='big num'>${cell(val)}</div>`+
    `<div class='muted'>${fmtNoteHtml(nt||'')}</div></div>`
  ).join('');
}
function renderProgressHtml(title){
  const m=String(title||'').match(/(\\d+)\\s*\\/\\s*(\\d+)\\s+busy/)||String(title||'').match(/(\\d+)\\s+of\\s+(\\d+)\\s+done/);
  if(!m)return '';
  const tot=parseInt(m[2],10)||0;
  const pct=tot>0?Math.min(100,Math.round(100*parseInt(m[1],10)/tot)):0;
  return `<div class='prog' title='${pct}%'><div class='prog-fill' style='width:${pct}%'></div></div>`;
}
function renderDynamicBuild(builders){
  const wrap=document.getElementById('build-wrap');
  if(!wrap)return;
  if(!builders||!builders.length){wrap.innerHTML='';return;}
  const cards=builders.map(([title,rows])=>{
    const items=(rows||[]).map(([n,l])=>`<div class='build-row'><span>${esc(n)}</span><span class='badge-time num'>${esc(l)}</span></div>`).join('');
    return `<div class='card'><div class='farm-title'>${esc(title)}</div>${renderProgressHtml(title)}${items}</div>`;
  }).join('');
  wrap.innerHTML=`<section class='section'><h2>${'Build'+'ers'}</h2><div class='bento'>${cards}</div></section>`;
}
function makeTableHtml(headers,rows){
  const th=headers.map(h=>`<th>${esc(h)}</th>`).join('');
  const tb=rows.map(r=>'<tr>'+r.map(v=>`<td>${cell(v)}</td>`).join('')+'</tr>').join('');
  return `<table><thead><tr>${th}</tr></thead><tbody>${tb}</tbody></table>`;
}
function renderTables(accounts,recent){
  const aw=document.getElementById('accounts-wrap');
  if(aw){
    if(accounts&&accounts.length>=2){
      const tbl=makeTableHtml(['Account','Attacks','Won','Stars','Damage','Searched','Gold + elixir/h','Dark/h'],
        accounts.map(a=>[a.account,a.attacks,a.won,a.stars,a.damage,a.searches,a.per_hour,a.dark_per_hour]));
      aw.innerHTML=`<section class='section'><h2>Accounts side by side (last 7 days)</h2><div class='table-wrap'>${tbl}</div></section>`;
    }else{aw.innerHTML='';}
  }
  const rw=document.getElementById('recent-wrap');
  if(rw){
    if(recent&&recent.length){
      const tbl=makeTableHtml(['Time','Account','Gold','Elixir','Dark','Stars'],
        recent.map(r=>[r.time,r.account,r.gold,r.elixir,r.dark,r.stars]));
      rw.innerHTML=`<section class='section'><h2>Latest attacks</h2><div class='table-wrap'>${tbl}</div></section>`;
    }else{rw.innerHTML='';}
  }
}
function renderStorage(home,builder){
  const el=document.getElementById('storage-bars');
  if(!el)return;
  const rows=[];
  const addGroup=(prefix,obj,caps)=>{
    if(!obj)return;
    for(const [k,cap] of [['gold',caps.gold],['elixir',caps.elixir],['dark',caps.dark]]){
      const raw=obj[k];
      if(raw===undefined||raw===null)continue;
      const num=typeof raw==='object'?(raw.current||0):Number(raw)||0;
      const max=typeof raw==='object'?(raw.max||cap):cap;
      const pct=max>0?Math.min(100,Math.max(8,Math.round(100*num/max))):0;
      const cls=k==='gold'?'prog-gold':(k==='elixir'?'prog-elixir':'prog-dark');
      const lbl=prefix+' '+k[0].toUpperCase()+k.slice(1);
      rows.push(`<div><div class='gauge-head'><span>${esc(lbl)}</span><span class='num res-${k}'>${fmtShort(num)} cap</span></div>`+
        `<div class='prog'><div class='prog-fill ${cls}' style='width:${pct}%'></div></div></div>`);
    }
  };
  addGroup('Home',home,{gold:24e6,elixir:24e6,dark:400e3});
  addGroup('Builder',builder,{gold:6e6,elixir:6e6,dark:0});
  el.innerHTML=rows.length?rows.join(''):"<div class='muted'>Storage capacities not calibrated yet.</div>";
}
let _chartPts=[];
function renderChart(atk){
  const svg=document.getElementById('loot-svg');
  const sum=document.getElementById('chart-summary');
  const tip=document.getElementById('chart-tip');
  if(!svg)return;
  const list=atk&&Array.isArray(atk.recent)?atk.recent.slice().reverse():[];
  _chartPts=list;
  if(tip)tip.hidden=true;
  if(!list.length){
    if(sum)sum.innerHTML="<span class='tag'>No attacks recorded</span>";
    svg.innerHTML="<text x='380' y='110' text-anchor='middle' fill='currentColor' opacity='0.55' font-size='13'>No attack history for this farm yet.</text>";
    return;
  }
  let tG=0,tE=0,tD=0,tS=0,sCnt=0;
  const vals=list.map(a=>{
    const src=a.gained||a.target||{};
    const g=Number(src.gold)||0,e=Number(src.elixir)||0,d=Number(src.dark)||0;
    tG+=g;tE+=e;tD+=d;
    if(a.stars!==null&&a.stars!==undefined){tS+=Number(a.stars)||0;sCnt++;}
    return {g,e,d,stars:a.stars,dmg:a.damage,acct:a.account||'',time:a.time||'',est:!a.gained};
  });
  _chartPts=vals;
  if(sum){
    const avgS=sCnt?(tS/sCnt).toFixed(1)+'★ avg':'—';
    sum.innerHTML=`<span class='pill pill-gold'>${fmtShort(tG)} G</span>`+
      `<span class='pill pill-elixir'>${fmtShort(tE)} E</span>`+
      `<span class='pill pill-dark'>${fmtShort(tD)} D</span>`+
      `<span class='tag'>${avgS}</span>`;
  }
  const ringsEl=document.getElementById('loot-rings');
  if(ringsEl){
    const mkRing=(lbl,val,maxV,col)=>{
      const pct=Math.max(0.08,Math.min(0.95,val/Math.max(1,maxV)));
      const r=32,c=2*Math.PI*r,arc=c*0.75,dash=(arc*pct).toFixed(1);
      return `<div class='ring-tile'><svg viewBox='0 0 84 84'>`+
        `<circle cx='42' cy='42' r='${r}' fill='none' stroke='currentColor' stroke-opacity='0.14' stroke-width='7' stroke-linecap='round' stroke-dasharray='${arc.toFixed(1)} ${c.toFixed(1)}' transform='rotate(135 42 42)'/>`+
        `<circle cx='42' cy='42' r='${r}' fill='none' stroke='${col}' stroke-width='7' stroke-linecap='round' stroke-dasharray='${dash} ${c.toFixed(1)}' transform='rotate(135 42 42)'/>`+
        `<text x='42' y='46' text-anchor='middle' fill='currentColor' font-size='13' font-weight='700'>${fmtShort(val)}</text>`+
        `</svg><span class='muted'>${lbl}</span></div>`;
    };
    ringsEl.innerHTML=mkRing('Gold',tG,30e6,'var(--gold)')+mkRing('Elixir',tE,30e6,'var(--elixir)')+mkRing('Dark',tD,300e3,'var(--dark)');
  }
  const W=760,H=210,padL=48,padR=12,padT=18,padB=24,cw=W-padL-padR,ch=H-padT-padB;
  const maxGE=Math.max(100000,...vals.map(v=>Math.max(v.g,v.e)));
  const maxD=Math.max(1000,...vals.map(v=>v.d));
  const slot=cw/vals.length;
  const bw=Math.max(2,Math.min(9,(slot-3)/3));
  let out='';
  for(let i=0;i<=4;i++){
    const y=padT+ch*(1-i/4);
    out+=`<line x1='${padL}' y1='${y.toFixed(1)}' x2='${W-padR}' y2='${y.toFixed(1)}' stroke='currentColor' stroke-opacity='0.10' stroke-dasharray='3,3'/>`;
    out+=`<text x='${padL-6}' y='${(y+4).toFixed(1)}' text-anchor='end' fill='currentColor' opacity='0.55' font-size='10'>${fmtShort(maxGE*i/4)}</text>`;
  }
  vals.forEach((v,i)=>{
    const cx=padL+i*slot+slot/2;
    const gW=bw*3+2;
    const x0=cx-gW/2;
    const hG=Math.max(1,(v.g/maxGE)*ch),hE=Math.max(1,(v.e/maxGE)*ch),hD=Math.max(1,(v.d/maxD)*(ch*0.85));
    out+=`<rect x='${x0.toFixed(1)}' y='${(padT+ch-hG).toFixed(1)}' width='${bw.toFixed(1)}' height='${hG.toFixed(1)}' rx='1.5' fill='var(--gold)'/>`;
    out+=`<rect x='${(x0+bw+1).toFixed(1)}' y='${(padT+ch-hE).toFixed(1)}' width='${bw.toFixed(1)}' height='${hE.toFixed(1)}' rx='1.5' fill='var(--elixir)'/>`;
    out+=`<rect x='${(x0+2*bw+2).toFixed(1)}' y='${(padT+ch-hD).toFixed(1)}' width='${bw.toFixed(1)}' height='${hD.toFixed(1)}' rx='1.5' fill='var(--dark)'/>`;
    if(v.stars!==null&&v.stars!==undefined&&v.stars>0){
      const sy=Math.min(padT+ch-hG,padT+ch-hE)-5;
      out+=`<circle cx='${cx.toFixed(1)}' cy='${Math.max(8,sy).toFixed(1)}' r='2.3' fill='${v.stars>=2?'#34d399':'#fb923c'}'/>`;
    }
    out+=`<rect class='bar-hit' data-idx='${i}' x='${(padL+i*slot).toFixed(1)}' y='${padT}' width='${slot.toFixed(1)}' height='${ch}' fill='transparent' style='cursor:crosshair'/>`;
  });
  out+=`<text x='${padL}' y='${H-6}' fill='currentColor' opacity='0.5' font-size='10'>Oldest</text>`;
  out+=`<text x='${W-padR}' y='${H-6}' text-anchor='end' fill='currentColor' opacity='0.5' font-size='10'>Latest (${vals.length})</text>`;
  svg.innerHTML=out;
  svg.querySelectorAll('.bar-hit').forEach(el=>{
    const show=(ev)=>{
      const idx=parseInt(el.dataset.idx,10);
      const pt=_chartPts[idx];
      if(!pt||!tip)return;
      const tShort=pt.time?pt.time.replace('T',' ').slice(5,16):'';
      tip.innerHTML=`<div><strong>${esc(pt.acct||'Attack')}</strong> <span class='muted'>${esc(tShort)}</span></div>`+
        `<div class='res-gold'>Gold: ${fmtShort(pt.g)}${pt.est?' (target)':''}</div>`+
        `<div class='res-elixir'>Elixir: ${fmtShort(pt.e)}</div>`+
        `<div class='res-dark'>Dark: ${fmtShort(pt.d)}</div>`+
        `<div class='muted'>${pt.stars!=null?pt.stars+'★':''}${pt.dmg!=null?' · '+pt.dmg+'%':''}</div>`;
      tip.hidden=false;
      const wrap=document.getElementById('loot-chart-wrap').getBoundingClientRect();
      const px=(ev.touches?ev.touches[0].clientX:ev.clientX)-wrap.left;
      const py=(ev.touches?ev.touches[0].clientY:ev.clientY)-wrap.top;
      tip.style.left=Math.max(6,Math.min(wrap.width-180,px+12))+'px';
      tip.style.top=Math.max(6,Math.min(wrap.height-95,py-20))+'px';
    };
    el.addEventListener('mousemove',show);
    el.addEventListener('touchstart',show,{passive:true});
  });
  svg.onmouseleave=()=>{if(tip)tip.hidden=true;};
}
function gdName(id){
  if(id===null||id===undefined)return 'Idle / none';
  return GD_NAMES[String(id)]||('ID #'+id);
}
function renderVillage(v){
  const th=document.getElementById('th-pill');
  const body=document.getElementById('village-body');
  if(!body)return;
  if(!v||v.village===null){
    if(th)th.textContent='TH —';
    body.innerHTML=`<div class='muted' style='margin-top:10px'>${esc((v&&v.message)||'No village export cached yet.')}</div>`;
    return;
  }
  if(th)th.textContent='TH '+(v.town_hall||'—');
  const app=gdName(v.recommended_apprentice_target);
  const lab=gdName(v.recommended_lab_assistant_target);
  const tips=(v.advice||[]).slice(0,4).map(t=>
    `<div class='advice-item'><div><strong>${esc(t.title)}</strong></div>`+
    `<div class='muted'>${esc(t.why||'')}</div></div>`
  ).join('');
  const noteLine=v.advice_note?`<div class='muted' style='margin-top:8px'>${esc(v.advice_note)}</div>`:'';
  body.innerHTML=`<div class='helper-grid'>`+
    `<div class='helper-box'><div class='label'>Apprentice Target</div><div style='font-weight:600'>${esc(app)}</div></div>`+
    `<div class='helper-box'><div class='label'>Lab Assistant Target</div><div style='font-weight:600'>${esc(lab)}</div></div>`+
    `</div><div class='advice-list'>${tips||"<div class='muted'>No priority upgrade tips right now.</div>"}</div>${noteLine}`;
}
function renderProfiles(p){
  const act=document.getElementById('active-prof');
  const body=document.getElementById('profiles-body');
  if(!body)return;
  if(act)act.textContent=(p&&p.active)||'Default';
  const list=(p&&p.profiles)||[];
  if(!list.length){body.innerHTML="<div class='muted'>No saved profiles found.</div>";return;}
  body.innerHTML=`<div class='btn-row' style='margin-top:0'>`+list.map(name=>{
    const isAct=p.active===name;
    return `<button type='button' class='btn small ${isAct?'primary':''}' aria-pressed='${isAct}' onclick='selectProfile(${JSON.stringify(name)})'>${esc(name)}</button>`;
  }).join('')+`</div>`;
}
function renderStrategies(s){
  const cnt=document.getElementById('strat-count');
  const body=document.getElementById('strategies-body');
  if(!body)return;
  const builtin=(s&&s.builtin)||[];
  const savedKeys=s&&s.saved?Object.keys(s.saved):[];
  if(cnt)cnt.textContent=`${builtin.length+savedKeys.length} available`;
  if(!builtin.length&&!savedKeys.length){body.innerHTML="<div class='muted' style='margin-top:10px'>No strategies found.</div>";return;}
  const rows=builtin.map(st=>
    `<div class='strat-row'><div><div style='font-weight:600'>${esc(st.name)} <span class='tag'>TH ${esc(st.levels[0])}–${esc(st.levels[1])}</span></div>`+
    `<div class='muted'>${esc(st.army||st.how||'')}</div></div>`+
    `<button type='button' class='btn small' onclick='applyStrategy(${JSON.stringify(st.name)})'>Apply</button></div>`
  ).concat(savedKeys.map(name=>
    `<div class='strat-row'><div><div style='font-weight:600'>${esc(name)} <span class='tag'>Saved</span></div></div>`+
    `<button type='button' class='btn small' onclick='applyStrategy(${JSON.stringify(name)})'>Apply</button></div>`
  ));
  body.innerHTML=`<div class='strat-list'>${rows.join('')}</div>`;
}
let liveOn=true,inFlight=false;
function toggleLive(){
  liveOn=!liveOn;
  const b=document.getElementById('live-toggle');
  if(b){
    b.setAttribute('aria-pressed',String(liveOn));
    b.innerHTML=liveOn?"<span class='dot'></span>Live · 8s":"<span class='dot'></span>Paused";
    b.className='pill '+(liveOn?'pill-running':'pill-ready');
  }
  if(liveOn)refreshAll(true);
}
function onFarmChange(){refreshAll(true);}
async function refreshAll(includeMeta=false){
  if(inFlight)return;
  inFlight=true;
  const fid=pickedFarm();
  try{
    const reqs=[
      api('/api/v1/status'),
      api(`/api/v1/attacks?farm=${fid}&limit=40`),
      api(`/api/v1/village?farm=${fid}`)
    ];
    if(includeMeta){
      reqs.push(api(`/api/v1/profiles?farm=${fid}`),api(`/api/v1/strategies?farm=${fid}`));
    }
    const res=await Promise.allSettled(reqs);
    const st=res[0].status==='fulfilled'?res[0].value:null;
    const atk=res[1].status==='fulfilled'?res[1].value:null;
    const vil=res[2].status==='fulfilled'?res[2].value:null;
    if(st&&st.farms){
      const upd=document.getElementById('live-updated');
      if(upd)upd.textContent=st.updated||new Date().toLocaleTimeString();
      renderFarms(st.farms,st.farm_details);
      renderTiles(st.tiles);
      renderDynamicBuild(st.builders);
      renderTables(st.accounts,st.recent);
      const det=(st.farm_details&&st.farm_details[String(fid)])||{};
      renderStorage(det.storage||(vil&&vil.storage),det.builder_storage||(vil&&vil.builder_storage));
    }else if(vil&&vil.ok){
      renderStorage(vil.storage,vil.builder_storage);
    }
    if(atk&&atk.ok)renderChart(atk);
    if(vil&&vil.ok)renderVillage(vil);
    if(includeMeta){
      if(res[3]&&res[3].status==='fulfilled'&&res[3].value.ok)renderProfiles(res[3].value);
      if(res[4]&&res[4].status==='fulfilled'&&res[4].value.ok)renderStrategies(res[4].value);
    }
    const box=document.getElementById('log-box');
    if(box&&box.style.display!=='none')loadLogs();
  }finally{inFlight=false;}
}
refreshAll(true);
setInterval(()=>{if(liveOn&&!document.hidden)refreshAll(false);},8000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&liveOn)refreshAll(false);});
"""


def render(snap: dict, *, interactive: bool = False, token: str = "") -> str:
    """Render the Web Control Center HTML page for ``snap``."""
    farms = "".join(_render_farm_card(f, interactive=interactive) for f in snap.get("farms", []))
    tiles = "".join(_render_tile(lbl, val, nt) for lbl, val, nt in snap.get("tiles", []))
    accounts = snap.get("accounts", [])
    recent = snap.get("recent", [])
    tok_q = f"?token={html.escape(token)}" if token else ""
    farm_ids = [int(f.get("farm", 1)) for f in snap.get("farms", [])] or [1]
    farm_opts = "".join(f"<option value='{fid}'>Farm {fid}</option>" for fid in farm_ids)

    if interactive:
        top_controls = (
            "<button type='button' id='live-toggle' class='pill pill-running' aria-pressed='true' "
            "onclick='toggleLive()'><span class='dot'></span>Live · 8s</button>"
            "<button type='button' id='refresh-now' class='btn small' onclick='refreshAll(true)'>Refresh Now</button>"
            f"<a class='btn small' href='/docs{tok_q}'>API Docs</a>"
            f"<a class='btn small' href='/openapi.json{tok_q}'>OpenAPI</a>"
        )
        mode_note = "interactive control + Agent API"
    else:
        top_controls = ""
        mode_note = f"reloads every {REFRESH} s · read only"

    hide_atk = "" if tiles else " style='display:none'"
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        (f"<meta http-equiv='refresh' content='{REFRESH}'>" if not interactive else ""),
        "<title>COCFARM Control Center</title>",
        _THEME_HEAD_JS,
        f"<style>{_DASHBOARD_CSS}</style></head><body>",
        "<header class='topbar'><div class='topbar-in'>",
        f"<div class='brand'><img src='/assets/cocfarm.png{tok_q}' alt='COCFARM' /><div>",
        f"<h1>COCFARM {html.escape(str(snap.get('version', '')))}</h1>",
        f"<div class='muted'>Updated <span id='live-updated' class='num'>{html.escape(str(snap.get('updated', '')))}</span>"
        f" · {mode_note}</div></div></div>",
        "<nav class='nav-pills' aria-label='Sections'>"
        "<a class='nav-pill on' href='#farms-grid'>Dashboard</a>"
        + ("<a class='nav-pill' href='#loot-chart-wrap'>Loot</a>" if interactive else "")
        + ("<a class='nav-pill' href='#storage-card'>Storages</a>" if interactive else "")
        + ("<a class='nav-pill' href='#build-wrap'>Builders</a>" if (interactive or snap.get("builders")) else "")
        + ("<a class='nav-pill' href='#recent-wrap'>History</a>" if (interactive or recent) else "")
        + "</nav>",
        f"<div class='top-actions'>{top_controls}"
        "<button type='button' id='theme-btn' class='btn small' onclick='cycleTheme()'>Theme: System</button>"
        "</div></div></header>",
        "<main class='wrap'>",
        "<section class='section'><h2>Farms</h2>",
        f"<div class='bento' id='farms-grid'>{farms or '<div class=muted>No farm open</div>'}</div></section>",
        (_render_interactive_bento(tok_q, farm_opts) if interactive else ""),
        (
            f"<section class='section' id='attacks-sec'{hide_atk}>"
            f"<h2>Attacks</h2><div class='bento kpi-grid' id='tiles-grid'>{tiles}</div></section>"
            if (tiles or interactive) else ""
        ),
        (f"<div id='build-wrap'>{_render_builders(snap.get('builders', []))}</div>"
         if interactive else _render_builders(snap.get("builders", []))),
        (f"<div id='accounts-wrap'>{_render_accounts_section(accounts)}</div>"
         if interactive else _render_accounts_section(accounts)),
        (f"<div id='recent-wrap'>{_render_recent_section(recent)}</div>"
         if interactive else _render_recent_section(recent)),
        "</main>",
        _THEME_CTRL_JS,
        (
            f"<script>const TOK={json.dumps(token)};const GD_NAMES={json.dumps(_gamedata_names())};"
            f"{_INTERACTIVE_JS_BODY}</script>"
            if interactive else ""
        ),
        "</body></html>",
    ]
    return "".join(parts)


def json_flag(data: dict, key: str, default: bool = False) -> bool:
    value = data.get(key, default)
    if type(value) is not bool:
        raise ApiError(400, f"{key} must be a JSON boolean")
    return value


class ApiError(Exception):
    """Structured API error mapped to an HTTP status code."""

    def __init__(self, status: int, message: str, details: Any = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.details = details


class Dashboard:
    """The web server: ``snapshot`` returns read-only telemetry; optional
    ``controller`` exposes full Agent REST API & interactive Web Control Center."""

    def __init__(self, snapshot: Callable[[], dict], port: int, lan: bool = False, token: str = "",
                 host: str | None = None, controller: Any = None, api_control: bool = False):
        if not token:
            raise ValueError("a token is needed for the dashboard page")
        self.snapshot = snapshot
        self.lan = lan
        self.token = token
        self.wanted_port = port
        self.controller = controller
        self.api_control = api_control
        # (DNS rebinding: a web page whose name resolves here must not be able
        # to read the page back: only this PC's own names are answered.)
        self.hosts = {"127.0.0.1", "localhost", "::1"} | ({lan_address()} if lan else set())
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code: int, body: bytes, kind: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, payload: Any) -> None:
                self._send(code, json.dumps(payload, indent=2, default=str).encode("utf-8"),
                           "application/json; charset=utf-8")

            def _check_auth(self, query: dict[str, list[str]]) -> bool:
                given_host = (self.headers.get("Host") or "").strip().lower()
                hostname = given_host[1:].partition("]")[0] if given_host.startswith("[") \
                    else given_host.split(":", 1)[0]
                if hostname not in dashboard.hosts:
                    self._send(403, b"COCFARM: unknown host", "text/plain; charset=utf-8")
                    return False
                given = (query.get("token") or [""])[0]
                if not given:
                    given = (self.headers.get("X-API-Key") or "").strip()
                if not given:
                    auth = (self.headers.get("Authorization") or "").strip()
                    if auth.lower().startswith("bearer "):
                        given = auth[7:].strip()
                if not hmac.compare_digest(given.encode(), dashboard.token.encode()):
                    self._send(403, b"COCFARM: this page needs its access token (see Advanced > App)",
                               "text/plain; charset=utf-8")
                    return False
                return True

            def _read_json(self) -> dict[str, Any]:
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError as exc:
                    raise ApiError(400, "Invalid Content-Length") from exc
                if length < 0:
                    raise ApiError(400, "Invalid Content-Length")
                if length > MAX_BODY:
                    raise ApiError(413, "Request body too large")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8") or "{}")
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ApiError(400, f"Invalid JSON: {exc}") from exc
                if not isinstance(data, dict):
                    raise ApiError(400, "JSON body must be an object")
                return data

            def _require_controller(self, mutating: bool = False):
                ctl = dashboard.controller
                if ctl is None:
                    raise ApiError(501, "Interactive API controller is not attached in read-only mode")
                if mutating and not dashboard.api_control:
                    raise ApiError(403, "API write/control actions are disabled (web.api_control = false)")
                return ctl

            def do_GET(self):
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if not self._check_auth(query):
                    return
                path = url.path
                try:
                    if path.startswith("/assets/"):
                        asset_name = path[len("/assets/"):]
                        spec = _ASSETS.get(asset_name)
                        if spec is not None:
                            mime, fname = spec
                            fpath = _ASSETS_DIR / fname
                            if fpath.is_file():
                                self._send(200, fpath.read_bytes(), mime)
                                return
                        self._send(404, b"Not found", "text/plain; charset=utf-8")
                        return
                    if path == "/":
                        snap = dashboard.snapshot()
                        self._send(200, render(snap, interactive=dashboard.controller is not None and dashboard.api_control,
                                               token=dashboard.token).encode("utf-8"),
                                   "text/html; charset=utf-8")
                        return
                    if path == "/api":
                        self._send(200, json.dumps(dashboard.snapshot()).encode("utf-8"),
                                   "application/json")
                        return
                    if path == "/openapi.json":
                        self._json(200, apidocs.openapi_spec(base_url(dashboard.port, dashboard.lan), __version__))
                        return
                    if path == "/docs":
                        doc_html = apidocs.render_docs(base_url(dashboard.port, dashboard.lan),
                                                       dashboard.token, __version__)
                        self._send(200, doc_html.encode("utf-8"), "text/html; charset=utf-8")
                        return
                    if path == "/api/v1/info":
                        ctl = dashboard.controller
                        self._json(200, {
                            "version": __version__,
                            "base_url": base_url(dashboard.port, dashboard.lan),
                            "api_url": api_address(dashboard.port, dashboard.lan),
                            "docs_url": base_url(dashboard.port, dashboard.lan) + "/docs",
                            "lan": dashboard.lan,
                            "api_control": bool(ctl is not None and dashboard.api_control),
                            "farms": ctl.farm_ids() if ctl is not None else [],
                            "presets": presets.as_dicts(),
                        })
                        return
                    if path == "/api/v1/status":
                        snap = dashboard.snapshot()
                        ctl = dashboard.controller
                        if ctl is not None:
                            snap = {**snap, **ctl.extra_status()}
                        self._json(200, snap)
                        return
                    farm = int((query.get("farm") or ["1"])[0])
                    if path == "/api/v1/config":
                        self._json(200, self._require_controller().get_config(farm))
                        return
                    if path == "/api/v1/config/schema":
                        self._json(200, self._require_controller().get_schema(farm))
                        return
                    if path == "/api/v1/profiles":
                        self._json(200, self._require_controller().get_profiles(farm))
                        return
                    if path == "/api/v1/village":
                        self._json(200, self._require_controller().get_village(farm))
                        return
                    if path == "/api/v1/strategies":
                        self._json(200, self._require_controller().get_strategies(farm))
                        return
                    if path == "/api/v1/thplans":
                        self._json(200, self._require_controller().get_thplans(farm))
                        return
                    if path == "/api/v1/attacks":
                        limit = max(1, min(500, int((query.get("limit") or ["50"])[0])))
                        self._json(200, self._require_controller().get_attacks(farm, limit))
                        return
                    if path == "/api/v1/logs":
                        lines = max(1, min(1000, int((query.get("lines") or ["120"])[0])))
                        self._json(200, self._require_controller().get_logs(farm, lines))
                        return
                    if path == "/api/v1/learn":
                        self._json(200, self._require_controller().get_learner(farm))
                        return
                    if path == "/api/v1/operations":
                        self._json(200, self._require_controller().operation((query.get("id") or [""])[0]))
                        return
                    if path == "/api/v1/autotrain":
                        self._json(200, self._require_controller().get_autotrain())
                        return
                    self._send(404, b"Not found", "text/plain; charset=utf-8")
                except ApiError as exc:
                    self._json(exc.status, {"ok": False, "error": exc.message, "details": exc.details})
                except ValueError as exc:
                    self._json(400, {"ok": False, "error": str(exc)})
                except Exception:
                    log.exception("Dashboard GET %s failed", path)
                    self._send(500, b"COCFARM couldn't make the page (see its log)", "text/plain; charset=utf-8")

            def _handle_write(self, method: str) -> None:
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if not self._check_auth(query):
                    return
                path = url.path
                try:
                    ctl = self._require_controller(mutating=True)
                    body = self._read_json()
                    farm = int(body.get("farm") or (query.get("farm") or ["1"])[0])
                    if path == "/api/v1/config" and method in ("POST", "PATCH"):
                        changes = body.get("changes") if isinstance(body.get("changes"), dict) else {
                            k: v for k, v in body.items() if k != "farm"
                        }
                        self._json(200, ctl.patch_config(farm, changes))
                        return
                    if path == "/api/v1/config/preset" and method == "POST":
                        preset_id = str(body.get("preset") or "").strip()
                        self._json(200, ctl.apply_preset(farm, preset_id))
                        return
                    if path.startswith("/api/v1/control/") and method == "POST":
                        parts = [p for p in path.split("/") if p]
                        # api / v1 / control / <farm_id> / <action>
                        if len(parts) == 5:
                            target_farm = int(parts[3])
                            action = parts[4]
                            self._json(200, ctl.control(target_farm, action, body))
                            return
                    if path == "/api/v1/profiles/select" and method == "POST":
                        self._json(200, ctl.select_profile(farm, str(body.get("profile") or "")))
                        return
                    if path == "/api/v1/strategies/apply" and method == "POST":
                        self._json(200, ctl.apply_strategy(farm, str(body.get("name") or "")))
                        return
                    if path.startswith("/api/v1/thplans/") and method in ("PUT", "POST"):
                        level = int(path.rsplit("/", 1)[-1])
                        if set(body) - {"farm", "only", "research_only"}:
                            raise ApiError(400, "Unknown Town Hall plan field")
                        self._json(200, ctl.set_thplan(farm, level, body.get("only"), body.get("research_only")))
                        return
                    if path == "/api/v1/ai/command" and method == "POST":
                        self._json(200, ctl.ai_command(farm, str(body.get("prompt") or ""),
                                                       json_flag(body, "apply")))
                        return
                    if path == "/api/v1/learn/reset" and method == "POST":
                        self._json(200, ctl.reset_learner(farm))
                        return
                    if path == "/api/v1/autotrain/run" and method == "POST":
                        self._json(200, ctl.run_autotrain(body))
                        return
                    if path == "/api/v1/autotrain/rollback" and method == "POST":
                        self._json(200, ctl.rollback_autotrain())
                        return
                    self._json(404, {"ok": False, "error": f"Unknown endpoint: {method} {path}"})
                except ApiError as exc:
                    self._json(exc.status, {"ok": False, "error": exc.message, "details": exc.details})
                except ValueError as exc:
                    self._json(400, {"ok": False, "error": str(exc)})
                except Exception:
                    log.exception("Dashboard %s %s failed", method, path)
                    self._json(500, {"ok": False, "error": "Request failed"})

            def do_POST(self):
                self._handle_write("POST")

            def do_PATCH(self):
                self._handle_write("PATCH")

            def do_PUT(self):
                self._handle_write("PUT")

        self.server = ThreadingHTTPServer((host or (lan_address() if lan else "127.0.0.1"), port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, name="dashboard", daemon=True)
        self.thread.start()
        log.info("Dashboard & Agent API: %s", address(self.port, lan, "…"))  # (the token kept out of the log)

    def close(self) -> None:
        """Stops the dashboard's server."""
        self.server.shutdown()
        self.server.server_close()
