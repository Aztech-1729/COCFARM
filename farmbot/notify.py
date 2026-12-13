"""Messages to your phone through a Discord webhook or a Telegram bot, and
on this PC as Windows notifications.

Each message is a Discord embed: a coloured card with a title, a line on what
happened, the attacks, and the loot drawn as a small card with COCFARM's own
gold, elixir and dark elixir icons (farmbot/icons.py), signed with its logo.
Telegram gets the same as text (with the loot card as its photo), Windows a
short notification. Sent in the background so a slow or failed request never
holds up the bot; failures are only logged. Nothing is sent unless a channel
is set up (notify.discord_webhook, notify.telegram_token and
notify.telegram_chat_id, notify.desktop).
"""

from __future__ import annotations

import html
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from urllib.parse import quote
from datetime import datetime, UTC
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING
from collections.abc import Callable

from farmbot import __version__, imagefile
from farmbot.config import NotifyConfig

if TYPE_CHECKING:
    from farmbot.tasks.search import Loot

log = logging.getLogger(__name__)

TIMEOUT = 10  # seconds per request
ASSETS = Path(__file__).parent / "assets"
LOGO = ASSETS / "cocfarm.png"
LOGO_NAME = "cocfarm.png"  # the attachment the embed's author icon points at
LOGO_SIZE = 128  # px: the full logo is far bigger than Discord shows it
LOOT_NAME = "loot.png"  # the attachment the embed's image points at

# The card's side stripe, by what happened.
COLOURS = {
    "good": 0x2ECC71,  # storage full: the goal reached
    "info": 0x3498DB,  # switching villages, a test
    "warn": 0xF39C12,  # restarting the emulator
    "error": 0xE74C3C,  # stopped by an error
    "summary": 0xF1C40F,  # the daily summary, a normal stop
}
RESOURCES = (("gold", "🪙"), ("elixir", "💧"), ("dark", "⚫"))  # emoji: when the loot card can't be drawn

Post = Callable[[str, dict, dict], None]  # webhook url, Discord message (JSON payload), files by name

# Alerts' limit on repeats (Notifier.alert), kept here rather than on a
# Notifier: the window starts a stopped farm again with a new Bot (and
# Notifier), and a farm failing over and over must not alert each time.
# By (webhook, account, alert).
_LAST_ALERT: dict[tuple[str, str, str], float] = {}  # when it was last sent
_HELD: dict[tuple[str, str, str], int] = {}  # repeats not sent since
_ALERTS_LOCK = threading.Lock()


def compact(value: int) -> str:
    """1,950,000 -> "1.95M", 96,400 -> "96.4k", 2,100,000 -> "2.1M"."""
    sign, size = ("-" if value < 0 else ""), abs(value)
    if size < 1_000:
        return f"{sign}{size}"
    for scale, unit in ((1_000, "k"), (1_000_000, "M"), (1_000_000_000, "B")):
        text = f"{size / scale:.3g}"
        if float(text) < 1_000:
            return f"{sign}{text}{unit}"
    return f"{sign}{size / 1_000_000_000:.0f}B"


@lru_cache(maxsize=1)
def _logo() -> bytes | None:
    try:
        import cv2

        image = imagefile.read(str(LOGO), cv2.IMREAD_UNCHANGED)
        image = cv2.resize(image, (LOGO_SIZE, LOGO_SIZE), interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png", image)
        return png.tobytes() if ok else None
    except Exception as exc:  # no logo: the message goes without it
        log.debug("Notifications: no logo: %s", exc)
        return None


def loot_image(loot: Loot) -> bytes | None:
    """The loot as a small dark card: gold, elixir and dark elixir side by
    side, each icon over its amount. Needs the window's Qt (for its
    fonts); None without it."""
    try:
        from PySide6.QtCore import QBuffer, QRectF, Qt
        from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QImage, QPainter

        from farmbot import icons

        if QGuiApplication.instance() is None:
            return None
        icon, pad, gap, text_h = 40, 14, 6, 28
        font = QFont("Segoe UI")
        font.setPixelSize(22)
        font.setBold(True)
        texts = [compact(getattr(loot, key)) for key, _ in RESOURCES]
        column = max(icon, *(QFontMetrics(font).horizontalAdvance(t) for t in texts)) + 28
        width = pad * 2 + column * len(texts)
        height = pad * 2 + icon + gap + text_h
        image = QImage(width, height, QImage.Format_ARGB32)
        image.fill(Qt.transparent)
        p = QPainter(image)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#232428"))
        p.drawRoundedRect(QRectF(0, 0, width, height), 10, 10)
        p.setFont(font)
        p.setPen(QColor("#F2F3F5"))
        for i, ((key, _), text) in enumerate(zip(RESOURCES, texts)):
            x = pad + i * column
            icons.draw(p, QRectF(x + (column - icon) / 2, pad, icon, icon), key)
            p.drawText(QRectF(x, pad + icon + gap, column, text_h), Qt.AlignCenter, text)
        p.end()
        buffer = QBuffer()
        buffer.open(QBuffer.WriteOnly)
        image.save(buffer, "PNG")
        return bytes(buffer.data())
    except Exception as exc:  # the emoji lines stand in
        log.debug("Loot card not drawn: %s", exc)
        return None


def _multipart(fields: list[tuple[str, str, str | None]], files: list[tuple[str, str, bytes]]) -> tuple[bytes, str]:
    """A form's body and its Content-Type: ``fields`` (name, text, its own
    Content-Type or None), then ``files`` (name, file name, PNG bytes)."""
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n'.encode()
             + (f"Content-Type: {kind}\r\n" if kind else "").encode() + b"\r\n" + text.encode()
             for name, text, kind in fields]
    parts += [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
              f"Content-Type: image/png\r\n\r\n".encode() + data for name, filename, data in files]
    body = b"\r\n".join(parts) + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def _post(url: str, payload: dict, files: dict) -> None:
    """Send the message, with the logo and any images attached."""
    headers = {"User-Agent": f"COCFARM/{__version__}"}
    files = dict(files)
    logo = _logo()
    if logo is None:
        for embed in payload.get("embeds", []):
            embed.get("author", {}).pop("icon_url", None)
    else:
        files[LOGO_NAME] = logo
    body, headers["Content-Type"] = _multipart(
        [("payload_json", json.dumps(payload), "application/json")],
        [(f"files[{i}]", name, data) for i, (name, data) in enumerate(files.items())])
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # nosec B310
        response.read()


TELEGRAM_API = "https://api.telegram.org/bot{token}/{method}"
TELEGRAM_TEXT = 4096  # Telegram's limits: a message's text,
TELEGRAM_CAPTION = 1024  # and a photo's caption


def _telegram_call(token: str, method: str, fields: dict, photo: bytes | None = None) -> dict:
    # (quoted: a stray "/" or "?" in a pasted token must not rewrite the API path; ":" stays)
    url = TELEGRAM_API.format(token=quote(token.strip(), safe=":"), method=method)
    headers = {"User-Agent": f"COCFARM/{__version__}"}
    if photo is None:
        body = json.dumps(fields).encode()
        headers["Content-Type"] = "application/json"
    else:
        body, headers["Content-Type"] = _multipart([(k, str(v), None) for k, v in fields.items()],
                                                   [("photo", LOOT_NAME, photo)])
    request = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # nosec B310
        answer = json.loads(response.read() or b"{}")
    if not answer.get("ok"):
        raise OSError(f"Telegram said: {answer.get('description', 'no')}")
    return answer


def _telegram(token: str, chat_id: str, title: str, body: str, photo: bytes | None) -> None:
    """One message to a Telegram chat: the title in bold, then the lines;
    with the loot card as a photo when there is one."""
    text = _telegram_text(title, body)
    if photo is not None and len(text) <= TELEGRAM_CAPTION:
        _telegram_call(token, "sendPhoto", {"chat_id": chat_id.strip(), "caption": text, "parse_mode": "HTML"},
                       photo)
    else:
        _telegram_call(token, "sendMessage", {"chat_id": chat_id.strip(),
                                              "text": _telegram_text(title, body, TELEGRAM_TEXT),
                                              "parse_mode": "HTML", "disable_web_page_preview": True})


def _telegram_text(title: str, body: str, most: int | None = None) -> str:
    """The message as Telegram's HTML; with ``most``, no longer than that,
    cut in the words, never in the markup (a cut "&amp;" or a lost "</b>",
    and Telegram turns the whole message down)."""
    def made(title: str, body: str) -> str:
        return f"<b>{html.escape(title)}</b>" + (f"\n{html.escape(body)}" if body else "")

    text = made(title, body)
    if most is None or len(text) <= most:
        return text
    if len(made(title, "…")) > most:  # (the title alone is too long: it's cut, the body left out)
        n = _longest(lambda n: made(title[:n] + "…", ""), len(title), most)
        return made(title[:n] + "…", "")
    n = _longest(lambda n: made(title, body[:n].rstrip() + "…"), len(body), most)
    return made(title, body[:n].rstrip() + "…")


def _longest(make, length: int, most: int) -> int:
    """The longest n (0 to ``length``) whose ``make(n)`` is no longer than ``most``."""
    low, high = 0, length
    while low < high:
        mid = (low + high + 1) // 2
        if len(make(mid)) <= most:
            low = mid
        else:
            high = mid - 1
    return low


def telegram_chat(token: str) -> str | None:
    """The chat that last wrote to the bot (after you sent it a message):
    its id, for notify.telegram_chat_id. None if nobody has yet."""
    answer = _telegram_call(token, "getUpdates", {"limit": 20})
    for update in reversed(answer.get("result", [])):
        for key in ("message", "channel_post", "my_chat_member"):
            chat = (update.get(key) or {}).get("chat")
            if chat and "id" in chat:
                return str(chat["id"])
    return None


# A Windows notification, shown through Windows PowerShell (in every Windows
# 10 and 11): the title and text come in by environment variables, never as
# code, and are escaped for the notification's XML.
TOAST_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null
$title = [Security.SecurityElement]::Escape($env:COCFARM_TOAST_TITLE)
$text = [Security.SecurityElement]::Escape($env:COCFARM_TOAST_TEXT)
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml("<toast><visual><binding template='ToastGeneric'><text>$title</text><text>$text</text></binding></visual></toast>")
$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($xml))
"""
TOAST_TEXT = 250  # a notification shows a few lines: the rest is cut


def _desktop(title: str, body: str) -> None:
    if sys.platform != "win32":
        raise OSError("Windows notifications work on Windows only")
    text = body if len(body) <= TOAST_TEXT else body[:TOAST_TEXT - 1] + "…"
    env = dict(os.environ, COCFARM_TOAST_TITLE=f"COCFARM · {title}", COCFARM_TOAST_TEXT=text)
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                           "-Command", TOAST_SCRIPT], env=env, capture_output=True, text=True, timeout=30,
                          check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if done.returncode:
        raise OSError((done.stderr or done.stdout).strip().splitlines()[-1] if (done.stderr or done.stdout)
                      else f"PowerShell exit code {done.returncode}")


def plain(payload: dict, extra: list[str] = ()) -> tuple[str, str]:
    """A Discord message as a title and lines of text (for Telegram and
    Windows): who, what happened, then each field as "name: value"."""
    embed = payload["embeds"][0]
    lines = [embed.get("description") or ""]
    for field in embed.get("fields", []):
        value = field["value"].replace("\n", " · ")
        lines.append(f"{field['name']}: {value}")
    lines += list(extra)
    who = embed.get("author", {}).get("name", "")
    title = embed["title"] + (f" ({who.split(' · ', 1)[1]})" if " · " in who else "")
    return title, "\n".join(line for line in lines if line)


def message(title: str, text: str, kind: str = "info", fields: list[tuple[str, str]] = (),
            image: bool = False, now: datetime | None = None, who: str = "") -> dict:
    """The Discord message for one notification: a single embed. Each field
    gets its own line; ``image`` shows the attached loot card; ``who``
    (the account's profile) says which account, with several farming."""
    embed = {
        "author": {"name": f"COCFARM · {who}" if who else "COCFARM", "icon_url": f"attachment://{LOGO_NAME}"},
        "title": title,
        "description": text,
        "color": COLOURS.get(kind, COLOURS["info"]),
        "footer": {"text": f"COCFARM {__version__}"},
        "timestamp": (now or datetime.now(UTC)).isoformat(),
    }
    if fields:
        embed["fields"] = [{"name": name, "value": value, "inline": False} for name, value in fields]
    if image:
        embed["image"] = {"url": f"attachment://{LOOT_NAME}"}
    return {"username": "COCFARM", "embeds": [embed], "allowed_mentions": {"parse": []}}


def loot_parts(attacks: int | None, loot: Loot | None) -> tuple[list[tuple[str, str]], dict]:
    """The attacks as a field, and the loot as a card image (or, without
    one, as emoji lines in a field)."""
    fields = [] if attacks is None else [("⚔️ Attacks", f"{attacks:,}")]
    files = {}
    if loot is not None:
        card = loot_image(loot)
        if card:
            files[LOOT_NAME] = card
        else:
            fields.append(("Loot", "\n".join(f"{emoji} {compact(getattr(loot, key))}" for key, emoji in RESOURCES)))
    return fields, files


class Notifier:
    def __init__(self, cfg: NotifyConfig, post: Post = _post, background: bool = True,
                 clock: Callable[[], float] = time.monotonic, telegram=_telegram, desktop=_desktop):
        self.cfg = cfg
        self._post = post
        self._telegram = telegram  # (token, chat id, title, text, photo)
        self._desktop = desktop  # (title, text)
        self._background = background
        self._clock = clock
        self.who = ""  # the account being farmed (its profile), shown on each message

    @property
    def _uses_telegram(self) -> bool:
        return bool(self.cfg.telegram_token.strip() and self.cfg.telegram_chat_id.strip())

    def _channels(self) -> str:
        """What the alerts' limit on repeats goes by: the channels set up."""
        return "|".join((self.cfg.discord_webhook, self.cfg.telegram_token, self.cfg.telegram_chat_id,
                         "desktop" if self.cfg.desktop else ""))

    def alert(self, key: str, title: str, text: str = "", event: str = "", kind: str = "error",
              attacks: int | None = None, loot: Loot | None = None, fields: list[tuple[str, str]] = ()) -> bool:
        """An alert (a problem): like :meth:`send`, but the same ``key`` is
        sent at most once every ``alert_cooldown_minutes``; repeats in
        between are counted, and the next one sent says how many there
        were. True if it went out (to be posted)."""
        if not self.configured or (event and not getattr(self.cfg, event, True)):
            return False
        now, slot = self._clock(), (self._channels(), self.who, key)
        with _ALERTS_LOCK:
            last = _LAST_ALERT.get(slot)
            if last is not None and now - last < max(0, self.cfg.alert_cooldown_minutes) * 60:
                _HELD[slot] = _HELD.get(slot, 0) + 1
                log.info("Alert %r not sent again so soon (%d held back)", key, _HELD[slot])
                return False
            _LAST_ALERT[slot] = now
            held = _HELD.pop(slot, 0)
        fields = list(fields)
        if held:
            fields.append(("🔁 Repeats", f"{held:,} more like this since the last message"))
        self.send(title, text, kind=kind, attacks=attacks, loot=loot, fields=fields)
        return True

    @property
    def configured(self) -> bool:
        """Whether any way to send is set up (Discord, Telegram, the desktop)."""
        return bool(self.cfg.discord_webhook or self._uses_telegram or self.cfg.desktop)

    def send(self, title: str, text: str = "", event: str = "", kind: str = "info",
             attacks: int | None = None, loot: Loot | None = None, fields: list[tuple[str, str]] = ()) -> None:
        """Post a card to the webhook, if ``event`` (a NotifyConfig switch
        name, e.g. "on_storage_full") is turned on. ``fields``: more lines
        after the attacks (a run's summary)."""
        if not self.configured or (event and not getattr(self.cfg, event, True)):
            return
        lines, files = loot_parts(attacks, loot)
        fields = lines + list(fields)
        payload = message(title, text, kind, fields, image=bool(files), who=self.who)
        # (The loot card is a picture: the text-only channels get it as a line.)
        extra = [f"Loot: {' · '.join(f'{name} {compact(getattr(loot, name))}' for name, _ in RESOURCES)}"] \
            if files and loot is not None else []
        if self._background:
            threading.Thread(target=self._send, args=(payload, files, extra), daemon=True).start()
        else:
            self._send(payload, files, extra)

    def _send(self, payload: dict, files: dict | None = None, extra: list[str] = ()) -> dict[str, bool]:
        """To every channel set up; whether each took it, by name. Network
        trouble never stops the bot: it's only logged."""
        files, sent = files or {}, {}
        text = plain(payload, list(extra)) if self._uses_telegram or self.cfg.desktop else ("", "")
        channels = (
            ("Discord", "Discord message not sent", self.cfg.discord_webhook,
             lambda: self._post(self.cfg.discord_webhook, payload, files)),
            ("Telegram", "Telegram message not sent", self._uses_telegram,
             lambda: self._telegram(self.cfg.telegram_token, self.cfg.telegram_chat_id, *text, files.get(LOOT_NAME))),
            ("Windows", "Windows notification not shown", self.cfg.desktop, lambda: self._desktop(*text)),
        )
        for name, failed, on, send in channels:
            if not on:
                continue
            try:
                send()
                sent[name] = True
            except Exception as exc:
                log.warning("%s: %s", failed, self._hide_secrets(str(exc)))
                sent[name] = False
        return sent

    def _hide_secrets(self, text: str) -> str:
        """``text`` with the webhook, the bot token and the chat id taken out:
        an error can quote the address it failed on, and the log is shared."""
        for secret in (self.cfg.discord_webhook, self.cfg.telegram_token, self.cfg.telegram_chat_id):
            secret = str(secret or "").strip()
            if len(secret) >= 4:
                text = text.replace(secret, "<hidden>")
        return text

    def test(self) -> dict[str, bool]:
        """Send a test message now (not in the background) to every channel
        set up: whether each took it, by name (empty: none set up)."""
        if not self.configured:
            return {}
        return self._send(message(
            "Notifications work", "COCFARM can reach you here. You'll hear from it when storage is "
            "full, when it stops, when it restarts the emulator, and with a daily summary (and, if turned on, "
            "with progress updates and alerts when something goes wrong).", "info"))
