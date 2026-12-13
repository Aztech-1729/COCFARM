"""The "Like a person" habits: each one a switch, and what each costs."""

from __future__ import annotations

import random
import struct
from datetime import datetime

import numpy as np
import pytest

from farmbot import human
from farmbot.bot import Bot
from farmbot.config import Config, SearchConfig
from farmbot.human import HABIT_KEYS, HABITS
from farmbot.tasks import search
from farmbot.tasks.search import Loot
from farmbot.timings import DEFAULTS, PHASES, Ledger, Timings, cost, duration


def test_every_habit_is_a_setting_and_the_master_switch_turns_them_all_off():
    cfg = Config()
    assert set(HABIT_KEYS) == {h.key for h in HABITS} and len(HABITS) == 20
    for key in HABIT_KEYS:
        assert isinstance(getattr(cfg.human, key), bool)
    assert cfg.human.active() and not cfg.human.curved_swipes and not cfg.human.scout_look
    # The ones that change what the farm does (not just its rhythm) start off.
    assert not cfg.human.active() & {"fatigue", "offline_breaks", "uneven_days", "distracted", "browse",
                                     "near_misses", "few_sides", "hold_deploy"}
    cfg.human.enabled = False
    assert cfg.human.active() == set() and not cfg.human.uses("waits")


def test_habit_settings_round_trip(tmp_path):
    from farmbot.config import load_config, save_config

    cfg = Config()
    cfg.human.scout_look, cfg.human.waits = True, False
    path = tmp_path / "farmbot.toml"
    save_config(cfg, path)
    back = load_config(path)
    assert back.human.scout_look and not back.human.waits and back.human.enabled


def test_the_ledger_splits_a_round_into_its_parts():
    now = [0.0]
    ledger = Ledger(lambda: now[0])
    ledger.note("waits", 1.0)  # no part running: not counted
    ledger.begin("home", "village")
    now[0] = 10
    ledger.note("waits", 0.5, 0.4)
    ledger.note("tap_hold", 0.2)  # off: costs nothing yet, but what it would is kept
    ledger.begin("home", "battle")
    now[0] = 70
    parts = ledger.take()
    assert parts[("home", "village")]["seconds"] == 10 and parts[("home", "village")]["added"] == 0.4
    assert parts[("home", "village")]["expected"] == {"waits": 0.5, "tap_hold": 0.2}
    assert parts[("home", "battle")]["seconds"] == 60
    assert ledger.take() == {}


def test_timings_show_the_typical_numbers_without_added_and_with(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t = Timings()
    rows = t.summary("home", {"waits"})
    assert len(rows) == len(PHASES["home"]) + 1
    by = {name: (plain, added, total) for name, plain, added, total in rows}
    village = DEFAULTS["home"]["village"]
    plain = village["seconds"] - village["added"]  # what the habits added is taken off "without"
    assert by["Village care"] == (plain, village["expected"]["waits"], plain + village["expected"]["waits"])
    assert by["A whole round"][1] == pytest.approx(sum(p["expected"].get("waits", 0.0)
                                                       for p in DEFAULTS["home"].values()))
    assert t.habit_cost("home", "tap_hold") == sum(p["expected"].get("tap_hold", 0.0)
                                                    for p in DEFAULTS["home"].values())
    assert not list(tmp_path.iterdir())  # nothing written


def test_typical_numbers_cover_every_part():
    for village, phases in PHASES.items():
        assert set(DEFAULTS[village]) == set(phases)
        rows = Timings().summary(village, set(HABIT_KEYS))
        assert rows[-1][3] > rows[-1][1] > 0


def test_times_read_well():
    assert cost(0) == "no time" and cost(0.08) == "+80 ms" and cost(1.24) == "+1.2 s"
    assert duration(95) == "1 min 35 s" and duration(4.25) == "4.2 s"


def test_cost_helpers_are_positive_and_sensible():
    assert 0.05 < human.pause_extra(1.0) < 0.2
    assert 0.05 < human.hold_extra() < 0.12
    assert 1.5 < human.result_extra() < 3
    assert 1.5 < human.scout_extra() < 4
    assert human.look_extra(human.look_centre(0.2, False)) < human.look_extra(human.look_centre(0.9, False))


def test_holds_and_curves():
    rng = random.Random(1)
    holds = [human.hold_ms(rng) for _ in range(500)]
    assert min(holds) >= 40 and max(holds) <= 140
    points = human.curve(rng, 100, 500, 100, 200, 10)
    assert points[0] == (100, 500) and points[-1] == (100, 200) and len(points) == 11
    assert any(x != 100 for x, _ in points[1:-1])  # it bows


def test_odd_hours_start_late_and_stop_early(make_game):
    cfg = Config()
    cfg.schedule.enabled = True
    cfg.schedule.active_hours = [20, 21, 22]

    def bot_at(hour, minute, on=True):
        cfg.human.odd_hours = on
        game, _ = make_game(lambda d: None)
        bot = Bot(game, cfg, now=lambda: datetime(2026, 1, 1, hour, minute))
        return bot

    bot = bot_at(20, 0)
    reason = bot.pause_reason()
    late, early = bot._edges[1:]
    assert 5 <= late <= 25 and 5 <= early <= 25
    assert reason == f"playing hours start at 20:{late:02d} today"
    assert bot_at(21, 0).pause_reason() is None  # the middle hour: plays
    bot = bot_at(22, 59)
    assert bot.pause_reason().startswith("playing hours ended at 22:")
    assert bot_at(20, 0, on=False).pause_reason() is None
    assert bot_at(22, 59, on=False).pause_reason() is None


def test_chores_go_in_a_new_order_only_when_on():
    jobs = list(range(5))
    rng = random.Random(3)
    assert human.order(rng, jobs, False) == jobs
    orders = {tuple(human.order(rng, jobs, True)) for _ in range(30)}
    assert len(orders) > 1 and all(sorted(o) == jobs for o in orders)


def test_village_chores_each_run_once_in_any_order(make_game, monkeypatch):
    from farmbot.tasks import village

    done = []
    monkeypatch.setattr(village, "collect_resources", lambda game, kinds: done.append("collect"))
    monkeypatch.setattr(village, "collect_loot_cart", lambda game: done.append("cart"))
    monkeypatch.setattr(village, "clear_gravestones", lambda game: done.append("graves"))
    cfg = Config()
    game, _ = make_game(lambda d: None)
    bot = Bot(game, cfg)
    seen = set()
    for seed in range(8):
        game.rng = random.Random(seed)
        done.clear()
        bot._since_home_collect = None  # (collectors are due every few rounds; due now)
        for job in human.order(game.rng, [bot._collect, bot._loot_cart, bot._gravestones], True):
            job()
        assert sorted(done) == ["cart", "collect", "graves"]
        seen.add(tuple(done))
    assert len(seen) > 1


def test_a_look_at_each_base_is_longer_the_closer_it_comes(make_game):
    criteria = SearchConfig()
    criteria.min_gold, criteria.min_elixir, criteria.min_dark = 400_000, 400_000, 0
    poor, close = Loot(40_000, 40_000, 0), Loot(380_000, 390_000, 0)
    assert search.closeness(poor, criteria) < 0.2 and search.closeness(close, criteria) > 0.9

    def looks(loot, on):
        game, _ = make_game(lambda d: None)
        waits = []
        game._sleep = waits.append
        game.ledger.begin("home", "search")
        search.look_at_base(game, loot, criteria, False, on)
        return sum(waits), game.ledger.take()[("home", "search")]

    off, part = looks(close, False)
    assert off == 0 and part["expected"]["look_at_bases"] > 0  # off: no wait, but what it'd cost is known
    quick = sum(looks(poor, True)[0] for _ in range(20))
    long = sum(looks(close, True)[0] for _ in range(20))
    assert long > quick > 0


def test_a_held_tap_is_a_still_swipe():
    from test_device import FakeRunner

    from farmbot.device import AdbDevice

    runner = FakeRunner()
    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device.press(10, 20, 80)
    assert "input swipe 10 20 10 20 80" in " ".join(map(str, runner.calls[-1]))


def test_a_drag_is_one_finger_through_every_point():
    from farmbot.device import TouchScreen, drag_events

    touch = TouchScreen("/dev/input/event4", 32767, 32767)
    points = [(100, 500), (110, 400), (100, 300)]
    frames, release = drag_events(points, (1000, 1000), touch)
    assert len(frames) % len(points) == 0  # fixed-size blocks, one per point
    events = [struct.unpack("<qqHHi", frames[i:i + 24]) for i in range(0, len(frames), 24)]
    ys = [e[4] for e in events if e[3] == 0x36]
    assert len(ys) == 3 and ys[0] > ys[1] > ys[2]
    assert len(release) >= 2 * 24


def test_taps_are_held_when_the_device_can(make_game):
    game, device = make_game(lambda d: None)
    held = []
    device.press = lambda x, y, ms: held.append(ms)
    game.habits = {"tap_hold"}
    game.tap(400, 300)
    assert len(held) == 1 and 40 <= held[0] <= 140 and device.taps == []
    game.habits = set()
    game.tap(400, 300)
    assert len(held) == 1 and device.taps == [(400, 300)]


def test_curved_swipes_drag_when_the_device_can(make_game):
    game, device = make_game(lambda d: None)
    drags, swipes = [], []
    device.drag = lambda points, ms: drags.append((points, ms)) or True
    device.swipe = lambda *a: swipes.append(a)
    game.habits = {"curved_swipes"}
    game.swipe(500, 600, 500, 300, 400)
    (points, ms), = drags
    assert points[0] == (500, 600) and points[-1] == (500, 300) and ms >= 400 and not swipes
    game.habits = set()
    game.swipe(500, 600, 500, 300, 400)
    assert swipes == [(500, 600, 500, 300, 400)] and len(drags) == 1


def _map_screen(dx=0, dy=0):
    rng = np.random.default_rng(5)
    big = rng.integers(0, 255, (900, 1100, 3), dtype=np.uint8)
    big = np.repeat(np.repeat(big[::10, ::10], 10, axis=0), 10, axis=1)
    return np.ascontiguousarray(big[100 - dy:100 - dy + 600, 100 - dx:100 - dx + 860])


def test_look_around_drags_away_and_back(make_game):
    view = {"x": 0, "y": 0}
    game, device = make_game(lambda d: _map_screen(view["x"], view["y"]))
    moves = []

    def swipe(x1, y1, x2, y2, ms):
        moves.append((x2 - x1, y2 - y1))
        view["x"] += x2 - x1
        view["y"] += y2 - y1

    device.swipe = swipe
    game.habits = {"scout_look"}
    game.ledger.begin("home", "battle")
    game.look_around()
    assert len(moves) >= 2 and all(abs(mx) + abs(my) >= 40 for mx, my in moves)  # never a tap
    assert abs(view["x"]) <= 6 and abs(view["y"]) <= 6  # back where it was
    assert device.taps == []
    part = game.ledger.take()[("home", "battle")]
    assert part["added"] > 0 and part["expected"]["scout_look"] > 0


def test_look_around_off_does_nothing(make_game):
    game, device = make_game(lambda d: _map_screen())
    swipes = []
    device.swipe = lambda *a: swipes.append(a)
    game.look_around()
    assert swipes == []


def test_a_round_writes_no_timings_file(make_game, tmp_path):
    game, _ = make_game(lambda d: None)
    cfg = Config()
    cfg.home = tmp_path
    bot = Bot(game, cfg)
    game.ledger.begin("home", "battle")
    bot._round_over(attacked=True)
    assert game.ledger.take() == {}  # dropped
    assert not [p.name for p in tmp_path.iterdir() if p.suffix == ".json"]  # and nothing kept


def test_the_old_single_switch_still_loads(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farmbot.toml"
    path.write_text("[bot]\nhuman_like = false\n", encoding="utf-8")
    assert not load_config(path).human.enabled
    path.write_text("[bot]\nhuman_like = true\n", encoding="utf-8")
    assert load_config(path).human.enabled


# -- days, sessions and slips ---------------------------------------------------

def test_a_days_factor_and_day_off_are_the_same_whenever_asked():
    from datetime import date, timedelta

    days = [date(2026, 11, 1) + timedelta(days=i) for i in range(400)]
    factors = [human.day_factor("Kit", d) for d in days]
    assert factors == [human.day_factor("Kit", d) for d in days]
    assert all(0.6 <= f <= 1.2 for f in factors) and max(factors) - min(factors) > 0.4
    assert factors != [human.day_factor("Ava", d) for d in days]  # each account its own days
    off = [human.day_off("Kit", d, 7) for d in days]
    assert off == [human.day_off("Kit", d, 7) for d in days] and 30 <= sum(off) <= 90  # about one in 7
    assert not any(human.day_off("Kit", d, 0) for d in days)


def test_a_day_off_pauses_the_whole_day_whatever_the_playing_hours(make_game):
    from datetime import date, timedelta

    cfg = Config()
    cfg.schedule.day_off_every = 5
    game, _ = make_game(lambda d: None)
    seed = Bot(game, cfg)._seed()
    day = next(d for d in (date(2026, 11, 1) + timedelta(days=i) for i in range(60)) if human.day_off(seed, d, 5))
    bot = Bot(game, cfg, now=lambda: datetime(day.year, day.month, day.day, 14))
    bot._account = "Kit"  # the account showing up doesn't change the farm's days
    assert bot.pause_reason().startswith("a day off today")
    cfg.schedule.day_off_every = 0
    assert bot.pause_reason() is None


def test_uneven_days_scale_the_days_attacks_and_break_spacing(make_game):
    cfg = Config()
    cfg.schedule.enabled, cfg.schedule.breaks = True, True
    cfg.schedule.daily_attacks_min = cfg.schedule.daily_attacks_max = 100
    cfg.schedule.break_every_min = cfg.schedule.break_every_max = 20
    game, _ = make_game(lambda d: None)
    bot = Bot(game, cfg, now=lambda: datetime(2026, 11, 9, 14))
    assert bot.daily_limit() == 100  # the habit off: as set
    game.habits = {"uneven_days"}
    bot._daily_limit = None
    factor = human.day_factor(bot._seed(), datetime(2026, 11, 9).date())
    assert bot.daily_limit() == round(100 * factor) != 100
    bot.take_break()
    assert bot._break_due == round(20 * factor)


def test_the_game_is_closed_once_for_a_break_and_once_for_a_pause(make_game):
    cfg = Config()
    cfg.schedule.breaks = True
    cfg.schedule.break_every_min = cfg.schedule.break_every_max = 1
    cfg.schedule.break_minutes_min = cfg.schedule.break_minutes_max = 5
    game, device = make_game(lambda d: None)
    bot = Bot(game, cfg)
    bot._since_break = 1
    bot.take_break()
    assert not device.stopped  # the habit off: the game stays open through a break
    game.habits = {"offline_breaks"}
    bot._since_break = 1
    began = game.clock()
    bot.take_break()
    assert len(device.stopped) == 1 and game.clock() - began >= 300
    assert bot._fresh_at == game.clock()  # rested
    bot._go_offline("outside active hours")
    bot._go_offline("outside active hours")  # asked every minute of the night: closed once
    assert len(device.stopped) == 2


def test_waits_grow_with_the_time_played_and_never_shrink(make_game):
    assert human.tiredness(0) == 1.0 and human.tiredness(30) == 1.125 and human.tiredness(600) == 1.25
    assert human.tired(1.0, 1.25) == 0.25 and human.tired(60.0, 1.25) == 0.5  # a long wait: about as long
    game, _ = make_game(lambda d: None)
    bot = Bot(game, Config())
    game.habits = set()
    start = game.clock()
    game.wait(1.0)
    fresh = game.clock() - start
    game.habits = {"fatigue"}
    bot._tire()  # the session begins
    game.wait(3600, exact=True)
    bot._tire()
    assert game.tiredness == 1.25
    start = game.clock()
    game.wait(1.0)
    assert abs(game.clock() - start - (fresh + 0.25)) < 1e-6
    game.habits = set()
    bot._tire()
    assert game.tiredness == 1.0


def test_a_distraction_is_rare_and_ten_to_sixty_seconds():
    rng = random.Random(3)
    away = [human.distraction(rng) for _ in range(5000)]
    some = [a for a in away if a]
    assert 120 <= len(some) <= 280 and all(10 <= a <= 60 for a in some)


def test_near_misses_stay_within_five_percent():
    criteria = SearchConfig(min_gold=400_000, min_elixir=400_000, min_dark=0)
    rng = random.Random(1)

    def slips(loot, accepted, n=3000):
        got = [search.near_miss(rng, loot, criteria, accepted) for _ in range(n)]
        return sum(g is not None for g in got) / n, {g for g in got if g is not None}

    share, kinds = slips(Loot(385_000, 500_000, 0), False)  # 4% under on gold
    assert 0.25 < share < 0.42 and kinds == {True}
    assert slips(Loot(370_000, 500_000, 0), False)[0] == 0  # 7.5% under: never
    share, kinds = slips(Loot(410_000, 405_000, 0), True)  # only just over
    assert 0.02 < share < 0.09 and kinds == {False}
    assert slips(Loot(900_000, 900_000, 0), True)[0] == 0  # a rich base is never passed over
    assert search.near_miss(rng, Loot(1, 1, 0), SearchConfig(min_gold=0, min_elixir=0, min_dark=0), True) is None


def test_fewer_sides_are_one_side_or_two_neighbours():
    rng = random.Random(5)
    sides = ["nw", "ne", "sw", "se"]
    picks = [human.fewer_sides(rng, sides) for _ in range(3000)]
    fewer = [p for p in picks if len(p) < 4]
    assert 0.25 < len(fewer) / len(picks) < 0.42
    assert {len(p) for p in fewer} == {1, 2}
    ring = human.RING
    for a, b in (p for p in fewer if len(p) == 2):
        assert (ring.index(b) - ring.index(a)) % 4 == 1  # neighbours, never opposite sides
    assert human.fewer_sides(rng, ["nw", "ne"]) == ["nw", "ne"]  # two sides set: left as they are


def test_collectors_come_round_on_a_range():
    rng = random.Random(2)
    gaps = {human.collect_gap(rng, 7) for _ in range(200)}
    assert gaps == {5, 6, 7, 8, 9}
    assert {human.collect_gap(rng, 2) for _ in range(200)} == {1, 2, 3, 4} and human.collect_gap(rng, 7, on=False) == 7


def test_a_hold_is_short_rather_than_long_and_leaves_the_last_units_to_taps():
    rng = random.Random(4)
    for left in range(80):
        units = human.hold_units(rng, left)
        assert units == 0 or (2 <= units <= 12 and left - units >= human.HOLD_KEEP)
    assert human.hold_units(rng, 5) == 0
    # The first unit at once, the stream 0.3 s in: 10 units at 9 a second take 1.3 s, held 0.8 of it.
    assert human.hold_length(10, 9.0) == 1040 and human.hold_length(10, None) == human.hold_length(10, 8.0)
    assert human.hold_length(2, 1000.0) == 250 and human.hold_length(12, 1.0) == 2500
    # As measured live: 0.4 s dropped 1 (nothing learnt), 1.6 s dropped 9.
    assert human.hold_rate(1, 400, None) is None and human.hold_rate(1, 400, 6.0) == 6.0
    assert round(human.hold_rate(9, 1600, None), 1) == 6.2
    assert human.hold_rate(9, 1600, 4.0) > 6 and human.hold_rate(5, 1300, 6.0) == 5.25  # up at once, down half way (4 read, taken as 4.5)
    # A hold that dropped only a few says little (mostly the stream's start), and no stream is believed
    # slower than 4.5 a second or quicker than 12: a slide cut short read as 1.9, a misread count as 90.
    assert human.hold_rate(2, 840, None) is None and human.hold_rate(3, 1300, 6.0) == 6.0
    assert human.hold_rate(4, 2300, None) == 4.5 and human.hold_rate(40, 700, None) == 12.0
    # With the live stream (one at once, then one every 0.15 s from 0.4 s), no hold runs into the units kept for the taps.
    for rate in (None, 4.0, 6.2, 8.0):
        for units in range(2, 13):
            ms = human.hold_length(units, rate if rate is None else min(rate, 6.7))
            assert 1 + max(ms - 400, 0) // 150 <= units + human.HOLD_KEEP - 2  # well inside the units kept back


def test_looking_around_never_taps_inside_what_it_opens(make_game, monkeypatch):
    from farmbot.tasks import browse

    game, device = make_game(lambda d: None)
    done = []
    monkeypatch.setattr(browse, "KINDS", (("the clan chat", lambda g: done.append("chat") or False),
                                          ("the village", lambda g: done.append("village") or True)))
    bot = Bot(game, Config())
    for _ in range(30):
        bot._browse()
    assert not done  # the habit off
    game.habits = {"browse"}
    rounds = 0
    while "village" not in done:
        bot._browse()
        rounds += 1
    assert 8 <= rounds <= 20 and bot._since_browse == 0
    assert not device.taps  # (these stand-ins tap nothing; the real ones only their own buttons)
