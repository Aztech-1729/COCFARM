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
import secrets
import socket
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from farmbot import __version__, apidocs, presets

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


def render(snap: dict, *, interactive: bool = False, token: str = "") -> str:
    """Render the Web Control Center HTML page for ``snap``."""
    farms_html = []
    for f in snap.get("farms", []):
        fid = int(f.get("farm", 1))
        account = f.get("account") or ""
        title = f"Farm {fid}" + (f" · {html.escape(account)}" if account else "")
        state = str(f.get("state") or "")
        controls = ""
        if interactive:
            controls = (
                f"<div class='btn-row'>"
                f"<button class='btn primary' onclick='ctl({fid},\"start\")'>Start</button>"
                f"<button class='btn' onclick='ctl({fid},\"pause\")'>Pause</button>"
                f"<button class='btn' onclick='ctl({fid},\"resume\")'>Resume</button>"
                f"<button class='btn danger' onclick='ctl({fid},\"stop\")'>Stop</button>"
                f"</div>"
                f"<div class='btn-row'>"
                f"<button class='btn small' onclick='setMode({fid},\"home\")'>Home</button>"
                f"<button class='btn small' onclick='setMode({fid},\"builder\")'>Builder</button>"
                f"<button class='btn small' onclick='setMode({fid},\"auto\")'>Auto</button>"
                f"</div>"
            )
        farms_html.append(
            f"<div class='card'><div class='label'>{title}</div>"
            f"<div class='big'>{_cell(state)}</div>"
            f"<div>{_cell(f.get('headline'))}</div>"
            f"<div class='muted'>{html.escape(f.get('detail') or '')}</div>"
            f"{controls}</div>"
        )
    farms = "".join(farms_html)
    tiles = "".join(
        f"<div class='card'><div class='label'>{html.escape(label)}</div><div class='big'>{_cell(value)}</div>"
        f"<div class='muted'>{html.escape(note or '')}</div></div>"
        for label, value, note in snap.get("tiles", [])
    )
    accounts = snap.get("accounts", [])
    recent = snap.get("recent", [])
    presets_bar = ""
    tok_q = f"?token={html.escape(token)}" if token else ""
    farm_ids = [int(f.get("farm", 1)) for f in snap.get("farms", [])] or [1]
    farm_opts = "".join(f"<option value='{fid}'>Farm {fid}</option>" for fid in farm_ids)
    if interactive:
        preset_btns = "".join(
            f"<button class='btn' onclick='applyPreset({json.dumps(p['id'])})' title='{html.escape(p['summary'])}'>"
            f"{html.escape(p['name'])}</button>"
            for p in presets.as_dicts()
        )
        presets_bar = (
            f"<div class='card' style='margin-top:16px'>"
            f"<div class='row-between'><div><strong>1-Click Presets &amp; Agent API</strong>"
            f"<div class='muted'>Apply instantly to the selected farm, or connect AI agents via REST API.</div></div>"
            f"<div class='btn-row'>"
            f"<label class='muted' for='farm-pick'>Target:</label>"
            f"<select id='farm-pick' class='btn small'>{farm_opts}</select>"
            f"<a class='btn primary' href='/docs{tok_q}'>API Docs</a>"
            f"<a class='btn' href='/openapi.json{tok_q}'>OpenAPI JSON</a></div></div>"
            f"<div class='btn-row' style='margin-top:10px'>{preset_btns}</div>"
            f"<div id='api-msg' class='muted' style='margin-top:8px'></div>"
            f"</div>"
            f"<div class='card' style='margin-top:16px'>"
            f"<div class='row-between'><strong>Quick Config &amp; Local Command</strong>"
            f"<button class='btn small' onclick='loadLogs()'>Refresh Logs</button></div>"
            f"<div class='btn-row' style='margin-top:8px'>"
            f"<input id='ai-cmd' class='input' placeholder='e.g. min gold 800k, fast search on, bob rush' />"
            f"<button class='btn primary' onclick='runCmd()'>Apply</button>"
            f"</div>"
            f"<pre id='log-box' class='logs' style='display:none'></pre>"
            f"</div>"
        )

    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        (f"<meta http-equiv='refresh' content='{REFRESH}'>" if not interactive else ""),
        "<title>COCFARM Control Center</title><style>",
        ":root{color-scheme:light dark;--bg:#f4f4f5;--card:#fff;--line:#e4e4e7;--muted:#71717a;--text:#18181b;--accent:#2563eb;--danger:#dc2626}",
        "@media(prefers-color-scheme:dark){:root{--bg:#090d16;--card:#111827;--line:#1e293b;--muted:#94a3b8;--text:#f1f5f9;--accent:#3b82f6;--danger:#ef4444}}",
        "body{margin:0;padding:18px;font:14px/1.45 'Inter',system-ui,'Segoe UI',sans-serif;background:var(--bg);color:var(--text);max-width:1200px;margin-inline:auto}",
        ".topbar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:8px}",
        ".brand{display:flex;align-items:center;gap:12px}.brand img{width:38px;height:38px;border-radius:10px}",
        "h1{font-size:22px;margin:0 0 2px}h2{font-size:16px;margin:22px 0 8px}",
        ".grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(240px,1fr))}",
        ".card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}",
        ".label,.muted{color:var(--muted);font-size:13px}.big{font-size:22px;font-weight:700;margin:4px 0}",
        "table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}",
        "th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}",
        "th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}",
        ".btn-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;align-items:center}",
        ".row-between{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}",
        ".btn{padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--text);cursor:pointer;font-size:13px;text-decoration:none}",
        ".btn:hover{border-color:var(--accent)}.btn.primary{background:var(--accent);color:#fff;border-color:var(--accent)}",
        ".btn.danger{color:var(--danger);border-color:var(--danger)}.btn.small{padding:4px 9px;font-size:12px}",
        ".input{flex:1;min-width:220px;padding:7px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--text)}",
        ".logs{margin-top:10px;padding:10px;border-radius:8px;background:var(--bg);border:1px solid var(--line);max-height:240px;overflow:auto;font:12px/1.4 'Cascadia Code',Consolas,monospace;white-space:pre-wrap}",
        "</style></head><body>",
        f"<div class='topbar'><div class='brand'><img src='/assets/cocfarm.png{tok_q}' alt='COCFARM' /><div>"
        f"<h1>COCFARM {html.escape(str(snap.get('version', '')))}</h1>"
        f"<div class='muted'>Updated {html.escape(str(snap.get('updated', '')))} · reloads every {REFRESH} s · "
        + ("interactive control + Agent API" if interactive else "read only") + "</div></div></div></div>",
        f"<h2>Farms</h2><div class='grid'>{farms or '<div class=muted>No farm open</div>'}</div>",
        presets_bar,
        f"<h2>Attacks</h2><div class='grid'>{tiles}</div>" if tiles else "",
    ]
    builders = snap.get("builders", [])
    if builders:  # (tracker.panel: what's under way, and when it's done)
        parts.append("<h2>Builders</h2><div class='grid'>" + "".join(
            f"<div class='card'><div class='label'>{html.escape(title)}</div>"
            + "".join(f"<div>{html.escape(name)} <span class='muted'>· {html.escape(left)}</span></div>"
                      for name, left in rows) + "</div>"
            for title, rows in builders) + "</div>")
    if len(accounts) >= 2:
        parts.append("<h2>Accounts side by side (last 7 days)</h2><div class='scroll'>" + _table(
            ["Account", "Attacks", "Won", "Stars", "Damage", "Searched", "Gold + elixir/h", "Dark/h"],
            [[a["account"], a["attacks"], a["won"], a["stars"], a["damage"], a["searches"], a["per_hour"],
              a["dark_per_hour"]] for a in accounts]) + "</div>")
    if recent:
        parts.append("<h2>Latest attacks</h2><div class='scroll'>" + _table(
            ["Time", "Account", "Gold", "Elixir", "Dark", "Stars"],
            [[r["time"], r["account"], r["gold"], r["elixir"], r["dark"], r["stars"]] for r in recent]) + "</div>")
    if interactive:
        parts.append(
            "<script>"
            "const TOK=" + json.dumps(token) + ";"
            "async function api(path,method='GET',body=null){"
            "const opt={method,headers:{'X-API-Key':TOK,'Content-Type':'application/json'}};"
            "if(body!==null)opt.body=JSON.stringify(body);"
            "const r=await fetch(path,opt);return await r.json();}"
            "function note(m){document.getElementById('api-msg').textContent=m;}"
            "async function ctl(f,a){const d=await api(`/api/v1/control/${f}/${a}`,'POST',{});note(d.message||JSON.stringify(d));setTimeout(()=>location.reload(),700);}"
            "async function setMode(f,m){const d=await api(`/api/v1/control/${f}/mode`,'POST',{mode:m});note(d.message||JSON.stringify(d));setTimeout(()=>location.reload(),700);}"
            "function pickedFarm(){const e=document.getElementById('farm-pick');return e?parseInt(e.value,10)||1:1;}"
            "async function applyPreset(id){const d=await api('/api/v1/config/preset','POST',{farm:pickedFarm(),preset:id});note(d.message||JSON.stringify(d));}"
            "async function runCmd(){const p=document.getElementById('ai-cmd').value.trim();if(!p)return;"
            "const d=await api('/api/v1/ai/command','POST',{farm:pickedFarm(),prompt:p,apply:true});note(d.note||d.error||JSON.stringify(d));}"
            "async function loadLogs(){const box=document.getElementById('log-box');box.style.display='block';"
            "const d=await api(`/api/v1/logs?farm=${pickedFarm()}&lines=80`);box.textContent=(d.lines||[]).join('\\n');}"
            "setInterval(()=>{if(document.activeElement.tagName!=='INPUT')location.reload();},30000);"
            "</script>"
        )
    parts.append("</body></html>")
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
