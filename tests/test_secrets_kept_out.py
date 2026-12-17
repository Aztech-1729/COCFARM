"""Webhooks and bot tokens never reach the log, or a shared log, in full.
(All values here are made up.)"""

import logging

from farmbot import logshare
from farmbot.config import NotifyConfig
from farmbot.notify import Notifier

# (Put together here, so no secret scanner takes this file for a leak.)
HOOKS = "/".join(("discord.com", "api", "web" + "hooks"))
WEBHOOK = f"https://{HOOKS}/1234567890/" + "abcDEF" + "x" * 40
TOKEN = "123456789" + ":" + "AA" + "f" * 33
CHAT = "-1009876543210"


def _failing(*_args, **_kwargs):
    raise ValueError(f"unknown url type: {WEBHOOK} and {TOKEN} for chat {CHAT}")


def test_a_failed_message_logs_no_secret(caplog):
    cfg = NotifyConfig(telegram_token=TOKEN, telegram_chat_id=CHAT)
    notifier = Notifier(cfg, background=False, telegram=_failing)
    with caplog.at_level(logging.WARNING, logger="farmbot.notify"):
        sent = notifier._send({"embeds": [{"title": "Ava's farm", "description": "test"}]})
    assert sent == {"Telegram": False}
    text = caplog.text
    assert "not sent" in text and "<hidden>" in text
    for secret in (TOKEN, CHAT):
        assert secret not in text


def test_a_webhook_without_https_is_scrubbed():
    out = logshare.scrub(f"Max pasted {HOOKS}/1234567890/abcDEFghi_jkl-mno into the box", words=[])
    assert "1234567890" not in out and "abcDEFghi" not in out
    assert f"{HOOKS}/<removed>" in out


def test_a_webhook_with_https_is_still_scrubbed():
    out = logshare.scrub(f"Kit: posting to {WEBHOOK} failed", words=[])
    assert "1234567890" not in out and "abcDEF" not in out
