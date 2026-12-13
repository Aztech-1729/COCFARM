"""Progress updates every N attacks, and alerts when something goes wrong
(a failed round, an army that won't deploy), held back when repeated."""

import pytest

from farmbot import notify
from farmbot.bot import Bot
from farmbot.config import Config, NotifyConfig
from farmbot.geometry import Rect
from farmbot.notify import Notifier
from farmbot.tasks import attack
from farmbot.tasks.search import Loot

from conftest import SimulatedBattle, blank_screen, draw_button


@pytest.fixture(autouse=True)
def _no_alerts_yet():
    """The limit on repeats outlives a Notifier (and a Bot): each test starts without any."""
    notify._LAST_ALERT.clear()
    notify._HELD.clear()
    yield
    notify._LAST_ALERT.clear()
    notify._HELD.clear()


def _titles(sent):
    return [p["embeds"][0]["title"] for p in sent]


def _fields(payload):
    return {f["name"]: f["value"] for f in payload["embeds"][0].get("fields", [])}


def _bot(make_game, monkeypatch, rounds, **notify):
    """A bot whose rounds are ``rounds`` (called with the bot, each returns
    whether it attacked, or raises), stopping after them; the messages it
    posts go to the list returned."""
    sent = []
    cfg = Config()
    cfg.notify.discord_webhook = "https://x"
    for key, value in notify.items():
        setattr(cfg.notify, key, value)
    cfg.bot.error_screens = ""
    cfg.bot.max_attacks = 0
    game, _ = make_game(lambda d: blank_screen())
    bot = Bot(game, cfg, notifier=Notifier(cfg.notify, lambda u, p, f: sent.append(p), background=False,
                                           clock=game.clock))
    plan = iter(rounds)

    def cycle():
        try:
            step = next(plan)
        except StopIteration:
            game.stop_event.set()  # done: Stopped at the next checkpoint
            return False
        return step(bot)

    monkeypatch.setattr(bot, "cycle", cycle)
    monkeypatch.setattr(bot, "recover", lambda: None)
    return bot, game, sent


def attacked(bot):
    bot.attacks += 1
    bot.gained = Loot(bot.gained.gold + 100_000, bot.gained.elixir + 50_000, 0)
    return True


def refused(bot):
    bot.game.deploy_failed = "No troop or hero went down: 1 troop card(s) and 0 hero/siege card(s) were refused"
    return attacked(bot)


def failing(bot):
    raise RuntimeError("the result screen never showed")


# ---------------------------------------------------------------- progress
def test_a_progress_update_every_n_attacks(make_game, monkeypatch):
    bot, _, sent = _bot(make_game, monkeypatch, [attacked] * 7, progress_every=3)
    bot.run()
    progress = [p for p in sent if p["embeds"][0]["title"].startswith("Progress")]
    assert _titles(progress) == ["Progress · 3 attacks", "Progress · 6 attacks"]
    fields = _fields(progress[1])
    assert fields["⚔️ Attacks"] == "6" and "⏱️ Ran for" in fields  # the stop message's summary
    assert "loot.png" in str(progress[1]) or fields["Loot"].startswith("🪙 600k")


def test_progress_counts_on_through_rounds_without_an_attack(make_game, monkeypatch):
    idle = lambda bot: False
    bot, _, sent = _bot(make_game, monkeypatch, [attacked, idle, attacked, idle, idle, attacked], progress_every=2)
    bot.run()
    assert [t for t in _titles(sent) if t.startswith("Progress")] == ["Progress · 2 attacks"]


# ---------------------------------------------------------------- critical errors
def test_a_failed_round_sends_an_alert(make_game, monkeypatch):
    bot, _, sent = _bot(make_game, monkeypatch, [failing, attacked], on_critical_error=True)
    bot.run()
    [alert] = [p for p in sent if p["embeds"][0]["title"] == "A round failed: restarting the game"]
    text = alert["embeds"][0]["description"]
    assert "RuntimeError" in text and "result screen never showed" in text and "Failure 1 of 3" in text
    assert alert["embeds"][0]["color"] == 0xE74C3C


def test_an_error_that_stops_the_bot_sends_one_message(make_game, monkeypatch):
    from farmbot.bot import RoundsFailed

    bot, _, sent = _bot(make_game, monkeypatch, [failing] * 3, on_critical_error=True, on_stopped=False)
    with pytest.raises(RoundsFailed):
        bot.run()
    # Two restarts are one alert (the second held back), then the stop.
    assert _titles(sent) == ["A round failed: restarting the game", "Stopped by a problem"]

    bot, _, sent = _bot(make_game, monkeypatch, [failing] * 3, on_critical_error=True, on_stopped=True)
    with pytest.raises(RoundsFailed):
        bot.run()
    assert _titles(sent).count("Stopped by a problem") == 1  # both switches on: not twice


# ---------------------------------------------------------------- deploy failures
def _battle_screens(battle):
    def screens(device):
        screen = blank_screen()
        battle.draw(screen)
        draw_button(screen, "buttons/return_home", 900, 300)
        return screen
    return screens


def test_an_army_the_game_refuses_is_reported_by_the_attack(make_game):
    battle = SimulatedBattle([("troop", 5), ("single", 1)], field=Rect(0, 0, 1, 1))  # every point refused
    game, _ = make_game(_battle_screens(battle), on_tap=battle.tap)
    attack.attack(game, Config())
    assert battle.cards[0]["count"] == 5 and battle.cards[1]["count"] == 1
    assert game.deploy_failed and "1 troop card(s) and 1 hero/siege/Clan Castle card(s)" in game.deploy_failed


def test_an_army_that_goes_down_is_not_reported(make_game):
    battle = SimulatedBattle([("troop", 5), ("single", 1)])
    game, _ = make_game(_battle_screens(battle), on_tap=battle.tap)
    attack.attack(game, Config())
    assert battle.cards[0]["count"] == 0 and game.deploy_failed is None


def test_a_later_battle_in_the_round_keeps_an_earlier_refusal(make_game):
    # A refused home attack, then a ranked battle that goes fine: the bot still hears of the first.
    battle = SimulatedBattle([("troop", 5)])
    game, _ = make_game(_battle_screens(battle), on_tap=battle.tap)
    game.deploy_failed = "No troop or hero went down"
    attack.attack(game, Config())
    assert game.deploy_failed == "No troop or hero went down"


def test_troops_that_will_not_deploy_send_an_alert(make_game, monkeypatch):
    bot, game, sent = _bot(make_game, monkeypatch, [refused, attacked], on_deploy_failed=True)
    bot.run()
    [alert] = [p for p in sent if p["embeds"][0]["title"] == "Troops won't deploy"]
    assert "were refused" in alert["embeds"][0]["description"] and game.deploy_failed is None


def test_a_refused_army_in_a_round_that_then_fails_is_still_reported(make_game, monkeypatch):
    def refused_then_failed(bot):
        refused(bot)
        raise RuntimeError("the result screen never showed")

    bot, _, sent = _bot(make_game, monkeypatch, [refused_then_failed], on_deploy_failed=True)
    bot.run()
    assert "Troops won't deploy" in _titles(sent)


# ---------------------------------------------------------------- the limit on repeats
def test_the_same_alert_is_held_back_and_counted_in_the_next():
    sent, clock = [], {"now": 0.0}
    notifier = Notifier(NotifyConfig(discord_webhook="https://x", alert_cooldown_minutes=30),
                        lambda u, p, f: sent.append(p), background=False, clock=lambda: clock["now"])
    assert notifier.alert("deploy_failed", "Troops won't deploy")
    for minutes in (5, 10, 29):
        clock["now"] = minutes * 60
        assert not notifier.alert("deploy_failed", "Troops won't deploy")
    assert notifier.alert("round_failed", "A round failed")  # another alert has its own limit
    clock["now"] = 31 * 60
    assert notifier.alert("deploy_failed", "Troops won't deploy")
    assert _titles(sent) == ["Troops won't deploy", "A round failed", "Troops won't deploy"]
    assert "🔁 Repeats" not in _fields(sent[0])
    assert _fields(sent[2])["🔁 Repeats"] == "3 more like this since the last message"
    clock["now"] = 62 * 60
    notifier.alert("deploy_failed", "Troops won't deploy")
    assert "🔁 Repeats" not in _fields(sent[3])  # the count starts over


def test_repeated_alerts_in_a_run_are_limited(make_game, monkeypatch):
    bot, _, sent = _bot(make_game, monkeypatch, [refused] * 5, on_deploy_failed=True)
    bot.run()
    assert _titles(sent).count("Troops won't deploy") == 1


def test_a_farm_started_again_and_again_does_not_alert_each_time(make_game, monkeypatch):
    # The window starts a stopped farm again with a new Bot: the limit holds across them.
    from farmbot.bot import RoundsFailed

    titles = []
    for _ in range(3):
        bot, _, sent = _bot(make_game, monkeypatch, [failing] * 3, on_critical_error=True, on_stopped=False)
        with pytest.raises(RoundsFailed):
            bot.run()
        titles += _titles(sent)
    assert titles == ["A round failed: restarting the game", "Stopped by a problem"]


def test_alerts_turned_off_are_neither_sent_nor_held_back():
    sent = []
    notifier = Notifier(NotifyConfig(discord_webhook="https://x"), lambda u, p, f: sent.append(p),
                        background=False)
    assert not notifier.alert("deploy_failed", "Troops won't deploy", event="on_deploy_failed")
    assert sent == [] and notify._HELD == {} and notify._LAST_ALERT == {}


def test_a_failed_alert_does_not_raise(caplog):
    def broken(url, body, files):
        raise OSError("no network")

    notifier = Notifier(NotifyConfig(discord_webhook="https://x"), broken, background=False)
    notifier.alert("round_failed", "A round failed")
    assert "Discord message not sent" in caplog.text


# ---------------------------------------------------------------- defaults
def test_the_defaults_send_what_they_did_before(make_game, monkeypatch):
    cfg = NotifyConfig()
    assert (cfg.progress_every, cfg.on_critical_error, cfg.on_deploy_failed) == (0, False, False)
    bot, _, sent = _bot(make_game, monkeypatch, [attacked, failing, refused, attacked, attacked])
    bot.run()
    assert _titles(sent) == ["Bot stopped"]


def test_the_new_settings_load_from_the_config_file(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farmbot.toml"
    path.write_text("[notify]\nprogress_every = 25\non_critical_error = true\non_deploy_failed = true\n"
                    "alert_cooldown_minutes = 10\n", encoding="utf-8")
    cfg = load_config(path).notify
    assert (cfg.progress_every, cfg.on_critical_error, cfg.on_deploy_failed, cfg.alert_cooldown_minutes) == (
        25, True, True, 10)


def test_raids_send_each_districts_gain(make_game, monkeypatch):
    from farmbot.tasks import capital

    def raid(game, cfg):
        capital.results[:] = [("Wizard Valley", 27, 81), ("Capital Peak", 52, None)]
        return 2
    monkeypatch.setattr(capital, "raid_weekend", lambda now: True)
    monkeypatch.setattr(capital, "raid_capital", raid)
    bot, game, sent = _bot(make_game, monkeypatch, [])
    monkeypatch.setattr(game, "zoom_out", lambda *a, **k: None)
    bot.raid_capital()
    (card,) = [p["embeds"][0] for p in sent if "Clan Capital" in p["embeds"][0]["title"]]
    assert "2 raids" in card["title"]
    assert "Wizard Valley: 27% → 81% (+54)" in card["description"]
    assert "Capital Peak: 52% → ?" in card["description"]


def test_raid_messages_can_be_turned_off(make_game, monkeypatch):
    from farmbot.tasks import capital

    monkeypatch.setattr(capital, "raid_weekend", lambda now: True)
    monkeypatch.setattr(capital, "raid_capital", lambda game, cfg: 1)
    bot, game, sent = _bot(make_game, monkeypatch, [], on_raids=False)
    monkeypatch.setattr(game, "zoom_out", lambda *a, **k: None)
    bot.raid_capital()
    assert not [p for p in sent if "Clan Capital" in p["embeds"][0]["title"]]
