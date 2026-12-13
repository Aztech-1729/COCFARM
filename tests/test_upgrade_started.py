"""notify.on_upgrade_started: after the bot starts upgrades, the next reading says what they are."""

from datetime import datetime

from farmbot.bot import Bot
from farmbot.config import Config
from farmbot.notify import Notifier
from farmbot.townhall import Village

from conftest import blank_screen

T0 = datetime(2026, 12, 12, 12, 0)
AT = int(T0.timestamp())


def _bot(make_game, on=True):
    cfg = Config()
    cfg.notify.desktop, cfg.notify.on_upgrade_started = True, on
    shown = []
    game, _ = make_game(lambda d: blank_screen())
    bot = Bot(game, cfg, now=lambda: T0,
              notifier=Notifier(cfg.notify, background=False, desktop=lambda *a: shown.append(a)))
    return bot, shown


def _v(*rising, stamp=AT):
    return Village(town_hall=14, timestamp=stamp, rising={i: ((lvl, end),) for i, lvl, end in rising},
                   finishing={i: (end,) for i, _, end in rising})


BEFORE = _v((1000009, 18, AT + 600))
AFTER = _v((1000009, 18, AT + 600), (1000027, 9, AT + 2 * 3600 + 20 * 60), stamp=AT + 30)


def test_a_started_upgrade_is_announced(make_game):
    bot, shown = _bot(make_game)
    bot._count_started(1)
    assert bot.village is None or bot.village.read_on == ""  # (read again next time at home)
    bot._upgrade_started(BEFORE, AFTER)
    assert shown == [("Upgrade started", "Inferno Tower → 10, done Sat 14:20.")]
    bot._upgrade_started(BEFORE, AFTER)
    assert len(shown) == 1  # (once per start)


def test_nothing_without_a_start_by_the_bot(make_game):
    bot, shown = _bot(make_game)
    bot._upgrade_started(BEFORE, AFTER)  # (the day's first reading, or upgrades started by hand)
    bot._count_started(1)
    bot._upgrade_started(None, AFTER)  # (no earlier reading)
    assert shown == []


def test_turned_off_says_nothing(make_game):
    bot, shown = _bot(make_game, on=False)
    bot._count_started(2)
    bot._upgrade_started(BEFORE, AFTER)
    assert shown == []


def test_only_as_many_as_the_bot_started(make_game):
    # One started by the bot, one started by hand since the last reading: only the bot's is posted.
    bot, shown = _bot(make_game)
    bot._count_started(1)
    by_hand = _v((1000009, 18, AT + 600), (1000027, 9, AT + 2 * 3600 + 20 * 60), (1000012, 3, AT + 900),
                 stamp=AT + 30)
    bot._upgrade_started(BEFORE, by_hand)
    assert shown == [("Upgrade started", "Inferno Tower → 10, done Sat 14:20.")]


def test_a_start_waits_for_its_own_account(make_game):
    from datetime import timedelta

    bot, shown = _bot(make_game)
    bot._account = "Ava"
    bot._count_started(1)
    bot._account, bot.village = "Max", None  # (switched before the reading)
    bot._upgrade_started(BEFORE, AFTER)
    assert shown == []  # (Max's upgrades aren't the bot's)
    bot._account = "Ava"
    bot.village = AFTER
    AFTER.read_on = T0.date().isoformat()  # (as loaded back from the disk: read today)
    assert bot._village_stale("Ava", T0 + timedelta(minutes=5))  # (still to be read again)
    bot._upgrade_started(BEFORE, AFTER)
    assert len(shown) == 1
