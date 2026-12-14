"""Telegram and Windows notifications, beside Discord."""

from farmbot import notify
from farmbot.config import NotifyConfig
from farmbot.notify import Notifier
from farmbot.tasks.search import Loot


def _notifier(cfg: NotifyConfig, **kw):
    log = {"discord": [], "telegram": [], "desktop": []}
    n = Notifier(cfg, lambda url, payload, files: log["discord"].append(payload), background=False,
                 telegram=lambda *a: log["telegram"].append(a), desktop=lambda *a: log["desktop"].append(a), **kw)
    return n, log


def test_telegram_needs_both_its_token_and_its_chat():
    n, log = _notifier(NotifyConfig(telegram_token="123:abc"))
    assert not n.configured
    n.send("hello")
    assert log == {"discord": [], "telegram": [], "desktop": []}


def test_each_channel_gets_the_message():
    cfg = NotifyConfig(discord_webhook="https://x", telegram_token="123:abc", telegram_chat_id="42", desktop=True)
    n, log = _notifier(cfg)
    n.who = "Ava"
    n.send("Storage full", "Your gold storage is full.", attacks=12, loot=Loot(1_950_000, 2_100_000, 96_400))
    assert len(log["discord"]) == 1
    [(token, chat, title, body, photo)] = log["telegram"]
    assert (token, chat, title) == ("123:abc", "42", "Storage full (Ava)")
    assert body.startswith("Your gold storage is full.\n⚔️ Attacks: 12")
    assert "1.95M" in body and "96.4k" in body  # the loot, as text or beside its card
    [(d_title, d_body)] = log["desktop"]
    assert (d_title, d_body) == (title, body)


def test_desktop_alone_is_enough():
    n, log = _notifier(NotifyConfig(desktop=True))
    assert n.configured
    n.send("Bot stopped", "Finished after 3 attacks.")
    assert log["desktop"] == [("Bot stopped", "Finished after 3 attacks.")]
    assert log["discord"] == [] and log["telegram"] == []


def test_one_failing_channel_does_not_stop_the_others(caplog):
    def broken(*a):
        raise OSError("no network")

    cfg = NotifyConfig(discord_webhook="https://x", telegram_token="1:a", telegram_chat_id="2", desktop=True)
    shown = []
    n = Notifier(cfg, broken, background=False, telegram=broken, desktop=lambda *a: shown.append(a))
    assert n.test() == {"Discord": False, "Telegram": False, "Windows": True}
    assert len(shown) == 1 and "Telegram message not sent" in caplog.text


def test_the_test_says_nothing_is_set_up():
    n, _ = _notifier(NotifyConfig())
    assert n.test() == {}


def test_telegram_text_is_escaped_and_the_card_goes_as_a_photo(monkeypatch):
    calls = []
    monkeypatch.setattr(notify, "_telegram_call", lambda token, method, fields, photo=None:
                        calls.append((method, fields, photo)) or {"ok": True})
    notify._telegram("1:a", " 42 ", "<Storage> full", "a & b", b"PNG")
    [(method, fields, photo)] = calls
    assert method == "sendPhoto" and photo == b"PNG" and fields["chat_id"] == "42"
    assert fields["caption"] == "<b>&lt;Storage&gt; full</b>\na &amp; b" and fields["parse_mode"] == "HTML"
    calls.clear()
    notify._telegram("1:a", "42", "t", "x" * 2000, b"PNG")  # too long for a caption: text only
    assert calls[0][0] == "sendMessage" and calls[0][2] is None


def test_a_long_telegram_message_is_cut_in_the_words_not_the_markup(monkeypatch):
    import html
    import re

    calls = []
    monkeypatch.setattr(notify, "_telegram_call", lambda token, method, fields, photo=None:
                        calls.append(fields) or {"ok": True})
    for title, body in (("Round failed", "&" * 5000), ("Round failed", "x" * 4080 + "& <more>"),
                        ("T" * 5000, "")):
        calls.clear()
        notify._telegram("1:a", "42", title, body, None)
        text = calls[0]["text"]
        assert len(text) <= notify.TELEGRAM_TEXT
        assert text.startswith("<b>") and text.count("</b>") == 1  # the bold title closed
        plain = re.sub(r"</?b>", "", text)
        assert html.escape(html.unescape(plain)) == plain  # no entity cut in half (no "&am")
        assert plain.endswith("…")


def test_the_chat_is_the_last_one_that_wrote(monkeypatch):
    monkeypatch.setattr(notify, "_telegram_call", lambda *a, **k: {"ok": True, "result": [
        {"message": {"chat": {"id": 1}}}, {"message": {"chat": {"id": -100200}}}]})
    assert notify.telegram_chat("1:a") == "-100200"
    monkeypatch.setattr(notify, "_telegram_call", lambda *a, **k: {"ok": True, "result": []})
    assert notify.telegram_chat("1:a") is None


def test_alert_repeats_are_held_back_on_any_channel():
    notify._LAST_ALERT.clear()
    notify._HELD.clear()
    n, log = _notifier(NotifyConfig(desktop=True), clock=lambda: 0.0)
    assert n.alert("round_failed", "A round failed")
    assert not n.alert("round_failed", "A round failed")
    assert len(log["desktop"]) == 1
    notify._LAST_ALERT.clear()
    notify._HELD.clear()


def test_the_gui_names_what_went_where():
    from farmbot.gui import _notify_result

    assert _notify_result({"Discord": True, "Windows": True}) == "✓ Sent: check Discord, Windows"
    assert _notify_result({"Discord": True, "Telegram": False}).endswith("✗ Not sent to Telegram: check its settings")
    assert _notify_result({}) == "✗ Nothing is set up"



def test_a_pasted_token_with_a_slash_cant_change_the_telegram_address(monkeypatch):
    import io
    import urllib.request

    asked = []

    def opened(request, timeout):
        asked.append(request.full_url)
        return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr(urllib.request, "urlopen", opened)
    notify._telegram_call("123:abc/../x?y", "getMe", {})
    assert asked == ["https://api.telegram.org/bot123:abc%2F..%2Fx%3Fy/getMe"]
