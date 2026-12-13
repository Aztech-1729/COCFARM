"""Phone notifications and breaks."""

import json
from datetime import datetime

from farmbot.bot import Bot
from farmbot.config import Config, NotifyConfig
from farmbot.history import AttackRecord, append
from farmbot.notify import Notifier
from farmbot.tasks.search import Loot

from conftest import blank_screen


def _recorder():
    sent = []
    return sent, lambda url, payload, files: sent.append((url, payload, files))


def test_nothing_is_sent_without_a_webhook_or_token():
    sent, post = _recorder()
    Notifier(NotifyConfig(), post, background=False).send("hello")
    assert sent == []


def test_messages_go_to_the_discord_webhook():
    sent, post = _recorder()
    Notifier(NotifyConfig(discord_webhook="https://discord.example/hook"), post, background=False).send(
        "Storage full", "Your gold storage is full.", kind="good", attacks=42, loot=Loot(1_950_000, 2_100_000, 96_400))
    [(url, payload, files)] = sent
    [embed] = payload["embeds"]
    assert url == "https://discord.example/hook" and embed["title"] == "Storage full"
    assert embed["description"] == "Your gold storage is full." and embed["color"] == 0x2ECC71
    assert embed["fields"][0] == {"name": "⚔️ Attacks", "value": "42", "inline": False}
    if files:  # with the window's Qt: the loot drawn with COCFARM's icons
        assert embed["image"] == {"url": "attachment://loot.png"} and files["loot.png"][1:4] == b"PNG"
    else:  # without: one line per resource
        assert embed["fields"][1]["value"] == "🪙 1.95M\n💧 2.1M\n⚫ 96.4k"
    assert payload["allowed_mentions"] == {"parse": []}  # an error text can't ping anyone
    json.dumps(payload)  # it goes as JSON


def test_events_turned_off_are_not_sent():
    sent, post = _recorder()
    cfg = NotifyConfig(discord_webhook="https://discord.example/hook", on_storage_full=False)
    notifier = Notifier(cfg, post, background=False)
    notifier.send("full", event="on_storage_full")
    notifier.send("stopped", event="on_stopped")
    assert [p["embeds"][0]["title"] for _, p, _ in sent] == ["stopped"]


def test_a_failed_request_does_not_raise(caplog):
    def broken(url, body, files):
        raise OSError("no network")

    notifier = Notifier(NotifyConfig(discord_webhook="https://x"), broken, background=False)
    notifier.send("hi")
    assert "Discord message not sent" in caplog.text


def test_daily_summary_is_sent_after_midnight(make_game, tmp_path):
    sent, post = _recorder()
    cfg = Config()
    cfg.bot.history = str(tmp_path / "attacks.csv")
    cfg.notify.discord_webhook = "https://x"
    append(cfg.bot.history, AttackRecord(datetime(2026, 1, 1, 22), Loot(1, 1, 1), Loot(0, 0, 0), Loot(500, 600, 7)))
    clock = {"now": datetime(2026, 1, 1, 23, 59)}
    game, _ = make_game(lambda d: blank_screen())
    bot = Bot(game, cfg, now=lambda: clock["now"], notifier=Notifier(cfg.notify, post, background=False))
    bot.pause_reason()
    assert sent == []
    clock["now"] = datetime(2026, 1, 2, 0, 1)
    bot.pause_reason()
    embed = sent[0][1]["embeds"][0]
    assert embed["title"] == "Daily summary · Thu 01 Jan" and embed["fields"][0]["value"] == "1"
    assert "loot.png" in sent[0][2] or embed["fields"][1]["value"] == "🪙 500\n💧 600\n⚫ 7"


def test_amounts_are_shortened():
    from farmbot.notify import compact

    assert [compact(v) for v in (7, 96_400, 182_300, 999_999, 1_950_000, 2_100_000, 18_450_000, -2_500)] == [
        "7", "96.4k", "182k", "1M", "1.95M", "2.1M", "18.4M", "-2.5k"]


def test_the_loot_card_is_drawn_with_the_window():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from farmbot.notify import loot_image

    app = QApplication.instance() or QApplication([])  # noqa: F841 (fonts need it)

    import cv2
    import numpy as np

    card = cv2.imdecode(np.frombuffer(loot_image(Loot(1_950_000, 2_100_000, 96_400)), np.uint8), cv2.IMREAD_COLOR)
    assert card.shape[1] > card.shape[0] * 2  # three columns side by side


def test_breaks_come_after_a_random_number_of_attacks(make_game):
    cfg = Config()
    cfg.schedule.breaks = True
    cfg.schedule.break_every_min = cfg.schedule.break_every_max = 3
    cfg.schedule.break_minutes_min = cfg.schedule.break_minutes_max = 10
    game, _ = make_game(lambda d: blank_screen())
    bot = Bot(game, cfg)
    for _ in range(2):
        bot._since_break += 1
        start = game.clock()
        bot.take_break()
        assert game.clock() == start  # not yet
    bot._since_break += 1
    start = game.clock()
    bot.take_break()
    assert game.clock() - start >= 600 and bot._since_break == 0
