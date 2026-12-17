"""Phone notifications and breaks."""

from datetime import datetime

from farmbot.bot import Bot
from farmbot.config import Config, NotifyConfig
from farmbot.notify import Notifier
from farmbot.tasks.search import Loot
from farmbot.history import AttackRecord, append

from conftest import blank_screen


def _recorder():
    sent = []
    return sent, lambda token, chat_id, title, body, photo: sent.append((token, chat_id, title, body, photo))


def test_nothing_is_sent_without_a_channel():
    sent, telegram = _recorder()
    Notifier(NotifyConfig(), background=False, telegram=telegram).send("hello")
    assert sent == []


def test_messages_go_to_telegram():
    sent, telegram = _recorder()
    Notifier(NotifyConfig(telegram_token="1:a", telegram_chat_id="42"), background=False, telegram=telegram).send(
        "Storage full", "Your gold storage is full.", kind="good", attacks=42, loot=Loot(1_950_000, 2_100_000, 96_400))
    [(token, chat_id, title, body, photo)] = sent
    assert (token, chat_id, title) == ("1:a", "42", "Storage full")
    assert "Your gold storage is full." in body and "⚔️ Attacks: 42" in body
    assert "1.95M" in body and "96.4k" in body
    if photo:
        assert photo[1:4] == b"PNG"


def test_events_turned_off_are_not_sent():
    sent, telegram = _recorder()
    cfg = NotifyConfig(telegram_token="1:a", telegram_chat_id="42", on_storage_full=False)
    notifier = Notifier(cfg, background=False, telegram=telegram)
    notifier.send("full", event="on_storage_full")
    notifier.send("stopped", event="on_stopped")
    assert [title for _, _, title, _, _ in sent] == ["stopped"]


def test_a_failed_request_does_not_raise(caplog):
    def broken(*_a):
        raise OSError("no network")

    notifier = Notifier(NotifyConfig(telegram_token="1:a", telegram_chat_id="42"), background=False, telegram=broken)
    notifier.send("hi")
    assert "Telegram message not sent" in caplog.text


def test_daily_summary_is_sent_after_midnight(make_game, tmp_path):
    sent, telegram = _recorder()
    cfg = Config()
    cfg.bot.history = str(tmp_path / "attacks.csv")
    cfg.notify.telegram_token = "1:a"
    cfg.notify.telegram_chat_id = "42"
    append(cfg.bot.history, AttackRecord(datetime(2026, 1, 1, 22), Loot(1, 1, 1), Loot(0, 0, 0), Loot(500, 600, 7)))
    clock = {"now": datetime(2026, 1, 1, 23, 59)}
    game, _ = make_game(lambda d: blank_screen())
    bot = Bot(game, cfg, now=lambda: clock["now"],
              notifier=Notifier(cfg.notify, background=False, telegram=telegram))
    bot.pause_reason()
    assert sent == []
    clock["now"] = datetime(2026, 1, 2, 0, 1)
    bot.pause_reason()
    _, _, title, body, photo = sent[0]
    assert title == "Daily summary · Thu 01 Jan" and "⚔️ Attacks: 1" in body
    assert photo is not None or "🪙 500" in body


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
