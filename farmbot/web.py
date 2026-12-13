"""Optional: a read-only page in a browser with what the farms are doing.

Off until turned on (Advanced → App → Dashboard in a browser). It only
shows: each farm's status, today's attacks and loot, the accounts side by
side and the latest attacks. Nothing on it starts, stops or changes
anything, and it never shows the alert addresses, tokens or the log.

It answers on this PC only (127.0.0.1), unless "Open from other devices" is
on: then other devices on the network reach it too. Either way each request
must carry the access token (``?token=...``) set in ``web.token``, and only
this PC's own host names are answered (a web page whose name resolves here
gets nothing).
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
from urllib.parse import parse_qs, urlparse

log = logging.getLogger(__name__)

REFRESH = 30  # seconds between the page's own reloads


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


def address(port: int, lan: bool, token: str) -> str:
    """The page's address, as typed into a browser (always with its token)."""
    host = lan_address() if lan else "127.0.0.1"
    return f"http://{host}:{port}/?token={token}"


def _cell(value) -> str:
    return "—" if value is None or value == "" else html.escape(str(value))


def _table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render(snap: dict) -> str:
    """The page for ``snap`` (see :meth:`Dashboard.snapshot`'s keys)."""
    farms = "".join(
        f"<div class='card'><div class='label'>Farm {f['farm']}{' · ' + html.escape(f['account']) if f.get('account') else ''}"
        f"</div><div class='big'>{_cell(f.get('state'))}</div><div>{_cell(f.get('headline'))}</div>"
        f"<div class='muted'>{html.escape(f.get('detail') or '')}</div></div>"
        for f in snap.get("farms", []))
    tiles = "".join(
        f"<div class='card'><div class='label'>{html.escape(label)}</div><div class='big'>{_cell(value)}</div>"
        f"<div class='muted'>{html.escape(note or '')}</div></div>"
        for label, value, note in snap.get("tiles", []))
    accounts = snap.get("accounts", [])
    recent = snap.get("recent", [])
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<meta http-equiv='refresh' content='{REFRESH}'><title>COCFARM</title><style>",
        ":root{color-scheme:light dark;--bg:#f4f4f5;--card:#fff;--line:#e4e4e7;--muted:#71717a}",
        "@media(prefers-color-scheme:dark){:root{--bg:#18181b;--card:#232327;--line:#34343a;--muted:#a1a1aa}}",
        "body{margin:0;padding:16px;font:15px/1.4 system-ui,'Segoe UI',sans-serif;background:var(--bg)}",
        "h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:24px 0 8px}",
        ".grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(200px,1fr))}",
        ".card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}",
        ".label,.muted{color:var(--muted);font-size:13px}.big{font-size:22px;font-weight:600;margin:2px 0}",
        "table{width:100%;border-collapse:collapse;background:var(--card);border-radius:10px;overflow:hidden}",
        "th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}",
        "th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}",
        "</style></head><body>",
        f"<h1>COCFARM {html.escape(snap.get('version', ''))}</h1>",
        f"<div class='muted'>Updated {html.escape(snap.get('updated', ''))} · reloads every {REFRESH} s · "
        "read only</div>",
        f"<h2>Farms</h2><div class='grid'>{farms or '<div class=muted>No farm open</div>'}</div>",
        f"<h2>Attacks</h2><div class='grid'>{tiles}</div>" if tiles else "",
    ]
    if len(accounts) >= 2:
        parts.append("<h2>Accounts side by side (last 7 days)</h2><div class='scroll'>" + _table(
            ["Account", "Attacks", "Won", "Stars", "Damage", "Searched", "Gold + elixir/h", "Dark/h"],
            [[a["account"], a["attacks"], a["won"], a["stars"], a["damage"], a["searches"], a["per_hour"],
              a["dark_per_hour"]] for a in accounts]) + "</div>")
    if recent:
        parts.append("<h2>Latest attacks</h2><div class='scroll'>" + _table(
            ["Time", "Account", "Gold", "Elixir", "Dark", "Stars"],
            [[r["time"], r["account"], r["gold"], r["elixir"], r["dark"], r["stars"]] for r in recent]) + "</div>")
    parts.append("</body></html>")
    return "".join(parts)


class Dashboard:
    """The page's server: ``snapshot`` (called on the server's thread: no
    Qt in it) gives what's shown."""

    def __init__(self, snapshot: Callable[[], dict], port: int, lan: bool = False, token: str = "",
                 host: str | None = None):
        if not token:
            raise ValueError("a token is needed for the dashboard page")
        self.snapshot, self.lan, self.token, self.wanted_port = snapshot, lan, token, port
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

            def do_GET(self):
                given_host = (self.headers.get("Host") or "").strip().lower()
                hostname = given_host[1:given_host.index("]")] if given_host.startswith("[") \
                    else given_host.split(":", 1)[0]
                if hostname not in dashboard.hosts:
                    self._send(403, b"COCFARM: unknown host", "text/plain; charset=utf-8")
                    return
                url = urlparse(self.path)
                given = (parse_qs(url.query).get("token") or [""])[0]
                if not hmac.compare_digest(given.encode(), dashboard.token.encode()):
                    self._send(403, b"COCFARM: this page needs its access token (see Advanced > App)",
                               "text/plain; charset=utf-8")
                    return
                if url.path not in ("/", "/api"):
                    self._send(404, b"Not found", "text/plain; charset=utf-8")
                    return
                try:
                    snap = dashboard.snapshot()
                except Exception:
                    log.exception("Dashboard page not made")
                    self._send(500, b"COCFARM couldn't make the page (see its log)", "text/plain; charset=utf-8")
                    return
                if url.path == "/api":
                    self._send(200, json.dumps(snap).encode(), "application/json")
                else:
                    self._send(200, render(snap).encode(), "text/html; charset=utf-8")

        self.server = ThreadingHTTPServer((host or (lan_address() if lan else "127.0.0.1"), port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, name="dashboard", daemon=True)
        self.thread.start()
        log.info("Dashboard in a browser: %s", address(self.port, lan, "…"))  # (the token kept out of the log)

    def close(self) -> None:
        """Stops the dashboard's server."""
        self.server.shutdown()
        self.server.server_close()
