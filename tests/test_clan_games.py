"""Clan Games (farmbot/tasks/clan_games.py), on screens recorded on 2026-11-22."""

import random
from datetime import datetime, UTC
from types import SimpleNamespace

import numpy as np
import pytest

from farmbot.game import Game, T
from farmbot.geometry import Rect
from farmbot.tasks import clan_games

from conftest import REPO_TEMPLATES, FakeClock, FakeDevice, fixture


@pytest.fixture(scope="module")
def repo_vision():
    from farmbot.vision import TemplateLibrary, Vision

    return Vision(TemplateLibrary(REPO_TEMPLATES), default_threshold=0.85)


def shot(name: str):
    return fixture(f"clan_games/{name}.webp")


def real_game(vision, screens, on_tap=None) -> tuple[Game, FakeDevice]:
    device = FakeDevice(screens, on_tap)
    clock = FakeClock()
    game = Game(device, vision, sleep=clock.sleep, clock=clock)
    game.rng = random.Random(0)
    return game, device


def showing(vision, name: str) -> Game:
    screen = shot(name)
    return real_game(vision, lambda d: screen)[0]


# -- when ------------------------------------------------------------------
@pytest.mark.parametrize("when, stage, ends", [
    (datetime(2026, 11, 22, 7, 59, tzinfo=UTC), None, None),  # October's reward week ended Nov 4
    (datetime(2026, 11, 22, 8, 0, tzinfo=UTC), "games", datetime(2026, 11, 28, 8, tzinfo=UTC)),
    (datetime(2026, 11, 27, 23, 0, tzinfo=UTC), "games", datetime(2026, 11, 28, 8, tzinfo=UTC)),
    (datetime(2026, 11, 28, 8, 0, tzinfo=UTC), "rewards", datetime(2026, 12, 5, 8, tzinfo=UTC)),
    (datetime(2026, 12, 5, 8, 0, tzinfo=UTC), None, None),
    (datetime(2027, 1, 3, 0, 0, tzinfo=UTC), "rewards", datetime(2027, 1, 4, 8, tzinfo=UTC)),
    (datetime(2026, 11, 10), None, None),  # no zone: taken as UTC
])
def test_phase_follows_the_monthly_calendar(when, stage, ends):
    assert clan_games.phase(when) == (stage, ends)


# -- telling challenges ----------------------------------------------------
@pytest.mark.parametrize("name, text, unit, kind", [
    ("StaR Collect0R", "Win 3 stars from Multiplayer Battles", None, "stars"),  # as the OCR read them
    ("BuildiN9 BOOM BOOM", "Win Builder Battles", None, "builder"),
    ("DestR0Y Tesla ToweRs", "Destroy 6 Hidden Teslas in Multiplayer Battles", None, "destroy"),
    ("RockiNg A10Ng", "Deploy 3 Golems", "golem", "unit"),
    ("Gold Grab", "Loot gold", None, "loot"),
    ("HealiNg Hut Havoc", "thstroy lx Hea[ng Hub in Buikier Ba.les.", None, "builder"),  # read live
    ("ICY ONsIaugHt", "Eun a Sbar in a Mdb+layer Battle using ab hast me Golan.", "ice_golem", "unit"),
    ("Gold Qab", "800000 God prom Mdtlayer", None, "loot"),
    ("Stan Collect0R", "Collect a totd 09 IOX Stars from Wltiplay", None, "stars"),
    ("DaRk ElixiR CHaIIeNge", "Loot at least SOOO Dark Elixir From a single Wlbiplayer Battie.", None, "loot"),
    ("Something New", "Donate 40 housing space of troops", "golem", None),  # donations: never
    ("Lava is love", "Donate Lava Hounds", "lava_hound", None),
    ("Something New", "Win 2 Clan War battles", None, None),
    ("Mystery", "Do the thing", None, None),
    ("Mystery", "Use 3 Golems", "golem", "unit"),
    ("ReigNiNg CHaMPi0N", "Earn a star in 3x rndtVlayor using Ch�npion.", None, "unit"),  # read live: a hero's
    ("Queen's Gambit", "Earn 3 stars using the Archer Queen", None, "unit"),  # "using" one: only with it
    ("Battle BliMp Boogie", "Eu�n a Sbar in a Mdb+layer� Battle using ab hast me Batth Rimp.", None, "unit"),
    ("Dank Spell Fact0RY Sabotage", "ax D�k Spdl Factory in Wlbiplayor", None, "destroy"),  # read live
    ("Something New", "4x Mortar in Mdtiplayor", None, "destroy"),  # ("Destroy" didn't read: the building did)
    ("WiNNiNg Stneak", "Wtn S x MdbWayer� Battles in a row.", None, None),
])
def test_classify_from_noisy_reads(name, text, unit, kind):
    assert clan_games.classify(name, text, unit) == kind


# -- the board -------------------------------------------------------------
def test_reads_the_tiles_and_their_points(repo_vision):
    game = showing(repo_vision, "board_free")
    tiles = clan_games.read_tiles(game)
    assert [t.points for t in tiles] == [200, 150, 150, 200, 300, 150, 150, 100]
    units = clan_games._unit_pictures(game)
    found = {clan_games.unit_on(t.art, units) for t in tiles} - {None}
    assert found == {"lava_hound", "rage_spell", "golem", "jump_spell"}
    assert not clan_games.going(game)


def test_a_going_challenge_is_seen_and_the_rest_are_grey(repo_vision):
    game = showing(repo_vision, "board_active")
    assert clan_games.going(game)
    assert clan_games.read_tiles(game) == []  # greyed tiles can't be started


def test_a_greyed_start_is_not_pressed(repo_vision):
    busy = showing(repo_vision, "board_busy")
    match = busy.find(T.CG_START)
    assert match is not None and not clan_games._green(busy.screen, match)
    popup = showing(repo_vision, "popup_star_collector")
    match = popup.find(T.CG_START)
    assert match is not None and clan_games._green(popup.screen, match)


def test_the_army_window_shows_which_units_are_there(repo_vision):
    game = real_game(repo_vision, lambda d: fixture("army_window_2026.webp"))[0]
    game.refresh()
    band = game.find(T.CASTLE_ROW)
    if band is None:
        pytest.skip("the Clan Castle row isn't found on this screen")
    left = band.x - clan_games.ARMY_LEFT
    area = Rect(left, 0, game.size[0] - left, band.y)
    pictures = clan_games._unit_pictures(game)
    there = {n for n, p in pictures.items() if clan_games.in_army(game.screen, area, p)}
    assert {"bat_spell", "bowler", "electro_dragon", "thrower"} <= there
    assert not {"golem", "lava_hound", "jump_spell"} & there


def test_rewards_pick_items_first(repo_vision):
    game = showing(repo_vision, "rewards_tab")
    infos = game.find_all(T.CG_INFO, threshold=clan_games.REWARD_SURE)
    assert any(abs(i.x - 461) < 15 and abs(i.y - 404) < 15 for i in infos)  # tier I's item


# -- a whole look ------------------------------------------------------------
def test_play_starts_the_best_challenge_it_can_do(repo_vision, monkeypatch):
    """Every challenge reads as Star Collector here: the 300-point one is started."""
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: ["Star Collector", "Win 3 stars"])
    screens = {n: shot(n) for n in ("village_choose", "board_free", "popup_star_collector", "popup_trash")}
    state = {"now": "village_choose"}
    picked = []

    def hit(name, x, y):
        m = repo_vision.find(screens[state["now"]], name)
        return m is not None and abs(m.x - x) <= m.w // 2 + 4 and abs(m.y - y) <= m.h // 2 + 4

    def on_tap(x, y):
        now = state["now"]
        if now == "village_choose":
            state["now"] = "board_free"
        elif now == "board_free":
            if hit(T.CG_CLOSE, x, y):
                state["now"] = "village_choose"
            else:
                picked.append((x, y))
                state["now"] = "popup_star_collector"
        elif now == "popup_star_collector":
            state["now"] = "popup_trash" if hit(T.CG_START, x, y) else "board_free"
        elif now == "popup_trash":
            state["now"] = "village_choose" if hit(T.CG_CLOSE, x, y) else "board_free"

    game, device = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    visit = clan_games.play(game, SimpleNamespace(trade_in=True), builder=False, memory=clan_games.Memory())
    assert visit.started == "Star Collector"
    assert state["now"] == "village_choose"  # the board was closed again
    tiles = clan_games.read_tiles(real_game(repo_vision, lambda d: screens["board_free"])[0])
    best = max(tiles, key=lambda t: t.points)
    assert picked[-1] == best.point or abs(picked[-1][0] - best.point[0]) < 10


def test_play_leaves_a_going_challenge_alone(repo_vision, monkeypatch):
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: ["Your Score: 120/10000"])
    screens = {n: shot(n) for n in ("village_active", "board_active")}
    state = {"now": "board_active"}
    game, device = real_game(repo_vision, lambda d: screens[state["now"]],
                             lambda x, y: state.update(now="village_active"))
    visit = clan_games.play(game, SimpleNamespace(trade_in=True), builder=False)
    assert visit.going and not visit.started and visit.wait == clan_games.LOOK_EVERY
    assert state["now"] == "village_active"


def test_play_stops_at_the_score_cap(repo_vision, monkeypatch):
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: ["10000/10000"])
    game = showing(repo_vision, "board_free")
    visit = clan_games.play(game, SimpleNamespace(trade_in=True), builder=False)
    assert visit.capped


def test_play_stops_at_the_goal(repo_vision, monkeypatch):
    """4,000 is the bonus tier some stop at: past it with "Play up to 4,000", no challenge is taken."""
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: ["4100/10000"])
    visit = clan_games.play(showing(repo_vision, "board_free"), SimpleNamespace(trade_in=True, goal="4000"),
                            builder=False)
    assert visit.capped
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: ["3900/10000"])
    visit = clan_games.play(showing(repo_vision, "board_free"), SimpleNamespace(trade_in=False, goal="4000"),
                            builder=False)
    assert not visit.capped
    assert clan_games.goal_of(SimpleNamespace()) == 10000 and clan_games.goal_of(SimpleNamespace(goal="x")) == 10000


def test_the_score_is_counted_when_it_doesnt_read(repo_vision, monkeypatch):
    """The score didn't read: the last one read plus the challenges done since counts toward the goal."""
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: [])
    memory = clan_games.Memory(score=3800)
    visit = clan_games.play(showing(repo_vision, "board_free"), SimpleNamespace(trade_in=False, goal="4000"),
                            builder=False, memory=memory)
    assert not visit.capped
    memory.score += 300  # (a 300-point challenge done)
    visit = clan_games.play(showing(repo_vision, "board_free"), SimpleNamespace(trade_in=False, goal="4000"),
                            builder=False, memory=memory)
    assert visit.capped


def test_settings_round_trip():
    from farmbot import config, form

    cfg = config.Config()
    assert not cfg.clan_games.enabled and cfg.clan_games.trade_in and cfg.clan_games.rewards
    names = {f.path for f in form.FIELDS}
    assert {"clan_games.enabled", "clan_games.trade_in", "clan_games.rewards"} <= names


def test_play_trades_in_a_challenge_it_cant_do(repo_vision, monkeypatch):
    """Every challenge reads as a donation here: the lowest is started and trashed."""
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: ["Helping Hand", "Donate 40 housing space"])
    names = ("village_choose", "board_free", "popup_star_collector", "popup_trash", "trash_confirm", "board_busy")
    screens = {n: shot(n) for n in names}
    state = {"now": "village_choose"}
    picked = []

    def hit(name, x, y):
        m = repo_vision.find(screens[state["now"]], name)
        return m is not None and abs(m.x - x) <= m.w // 2 + 4 and abs(m.y - y) <= m.h // 2 + 4

    def on_tap(x, y):
        now = state["now"]
        if now == "village_choose":
            state["now"] = "board_free"
        elif now in ("board_free", "board_busy"):
            if hit(T.CG_CLOSE, x, y):
                state["now"] = "village_choose"
            elif now == "board_free":
                picked.append((x, y))
                state["now"] = "popup_star_collector"
        elif now == "popup_star_collector":
            state["now"] = "popup_trash" if hit(T.CG_START, x, y) else "board_free"
        elif now == "popup_trash":
            state["now"] = "trash_confirm" if hit(T.CG_TRASH, x, y) else "board_free"
        elif now == "trash_confirm":
            state["now"] = "board_busy" if hit(T.OKAY, x, y) else now

    game, _ = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    visit = clan_games.play(game, SimpleNamespace(trade_in=True), builder=False)
    assert visit.traded and visit.wait == clan_games.TRASH_WAIT
    assert state["now"] == "village_choose"
    lowest = min(clan_games.read_tiles(real_game(repo_vision, lambda d: screens["board_free"])[0]),
                 key=lambda t: t.points)
    assert abs(picked[-1][0] - lowest.point[0]) < 10 and abs(picked[-1][1] - lowest.point[1]) < 10

    state["now"] = "village_choose"
    game, device = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    visit = clan_games.play(game, SimpleNamespace(trade_in=False), builder=False)
    assert not visit.traded and not visit.started  # trading in is off: nothing is trashed


def test_ocr_reading_nothing_trades_nothing_in(repo_vision, monkeypatch):
    """No challenge read (OCR down): none is thrown away, it may be doable."""
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: [])
    screens = {n: shot(n) for n in ("board_free", "popup_star_collector", "village_choose")}
    state = {"now": "board_free"}
    trashed = []

    def on_tap(x, y):
        now = state["now"]
        m = repo_vision.find(screens[now], T.CG_CLOSE)
        if m is not None and abs(m.x - x) < m.w and abs(m.y - y) < m.h:
            state["now"] = "village_choose"
        elif now == "board_free":
            state["now"] = "popup_star_collector"
        elif now == "popup_star_collector":
            start = repo_vision.find(screens[now], T.CG_START)
            if start is not None and abs(start.x - x) < start.w and abs(start.y - y) < start.h:
                trashed.append((x, y))
            state["now"] = "board_free"

    game, _ = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    visit = clan_games.play(game, SimpleNamespace(trade_in=True), builder=False)
    assert not visit.traded and not trashed and visit.wait == clan_games.LOOK_AGAIN


# -- in the bot's round ------------------------------------------------------
def _games_bot(make_game, when, enabled=True):
    from farmbot.bot import Bot
    from farmbot.config import Config

    from conftest import blank_screen

    cfg = Config()
    cfg.clan_games.enabled = enabled
    clock = {"now": when}
    game, device = make_game(lambda d: blank_screen())
    return Bot(game, cfg, now=lambda: clock["now"]), device, clock


def test_the_round_plays_the_games_only_while_they_run(make_game, monkeypatch):
    calls = []
    monkeypatch.setattr(clan_games, "play", lambda game, cfg, builder, memory, full=(), per_battle=None: calls.append(1) or clan_games.Visit(
        going=True, wait=clan_games.LOOK_EVERY))
    monkeypatch.setattr(clan_games, "collect_rewards", lambda game: calls.append("rewards") or None)

    bot, device, _ = _games_bot(make_game, datetime(2026, 11, 23, 12, 0), enabled=False)
    bot._clan_games()
    assert calls == [] and device.taps == []  # off

    bot, _, _ = _games_bot(make_game, datetime(2026, 11, 12, 12, 0))
    bot._clan_games()
    assert calls == []  # no games

    bot, _, clock = _games_bot(make_game, datetime(2026, 11, 23, 12, 0))  # naive local time, as the bot has it
    bot._clan_games()
    assert calls == [1] and bot._games_after == datetime(2026, 11, 23, 13, 0)
    clock["now"] = datetime(2026, 11, 23, 12, 30)
    bot._clan_games()
    assert calls == [1]  # an hour between looks (the caravan's "Choose" isn't showing)
    clock["now"] = datetime(2026, 11, 23, 13, 1)
    bot._clan_games()
    assert calls == [1, 1]


def test_the_round_doesnt_follow_choose_after_a_trade_in(make_game, monkeypatch):
    calls = []
    monkeypatch.setattr(clan_games, "play", lambda game, cfg, builder, memory, full=(), per_battle=None: calls.append(1) or clan_games.Visit(
        traded=True, wait=clan_games.TRASH_WAIT))
    bot, _, clock = _games_bot(make_game, datetime(2026, 11, 23, 12, 0))
    monkeypatch.setattr(bot.game, "has", lambda name: True)
    monkeypatch.setattr(bot.game, "find", lambda name, *a, **k: object() if name == T.CG_CHOOSE else None)
    bot._clan_games()
    clock["now"] = datetime(2026, 11, 23, 12, 5)
    bot._clan_games()
    assert calls == [1]  # "Choose" shows, but the 10 minutes after a trash aren't over
    bot._games_choose = True  # a challenge was going: "Choose" means it's done
    bot._clan_games()
    assert calls == [1, 1]


def test_the_board_is_scrolled_to_its_end_for_the_rest(repo_vision, monkeypatch):
    """13 challenges don't fit: the last five are further down. (Recorded with
    one going, so all grey: the medal is looked for in grey too here.)"""
    views = {0: shot("board_top_busy"), 1: shot("board_bottom_busy")}
    state = {"page": 0, "swipes": []}

    def swipe(x1, y1, x2, y2, *rest):
        inside = 190 < y1 < 660  # it starts on the tiles, below the tabs (a swipe from above scrolls nothing)
        state["swipes"].append((y1, y2))
        if inside:
            state["page"] = 1 if y2 < y1 else 0

    game, device = real_game(repo_vision, lambda d: views[state["page"]])
    device.swipe = swipe
    plain = game.find_all
    monkeypatch.setattr(game, "find_all", lambda name, threshold=None, region=None: plain(
        name, 0.7 if name == T.CG_MEDAL else threshold, region))
    clan_games._scroll.update(page=0, swipe=None)
    tiles = clan_games.read_board(game)
    assert [(t.page, t.points) for t in tiles] == [
        (0, 200), (0, 150), (0, 150), (0, 150), (0, 150), (0, 100), (0, 150),  # (the first is the one going)
        (1, 150), (1, 150), (1, 300), (1, 800), (1, 300)]
    assert state["page"] == 1  # left at its end: the challenges there are opened first
    swipes = len(state["swipes"])
    eight_hundred = next(t for t in tiles if t.points == 800)
    clan_games._open_tile(game, eight_hundred)
    assert len(state["swipes"]) == swipes and device.taps[-1] == eight_hundred.point  # no scrolling to tap it
    clan_games._open_tile(game, tiles[1])
    assert state["page"] == 0 and device.taps[-1] == tiles[1].point  # scrolled back up for one at the top


def test_reads_how_far_the_going_challenge_is(repo_vision):
    from farmbot import redact

    if not redact.read_text(shot("board_active")[:60, :200], 1.0) and redact.read_text(shot("board_active"), 1.0) is None:
        pytest.skip("Windows OCR isn't available")
    assert clan_games.read_progress(showing(repo_vision, "board_active")) == (0, 3)  # Star Collector
    assert clan_games.read_progress(showing(repo_vision, "board_top_busy")) == (0, 6)  # Destroy Tesla Towers
    assert clan_games.read_progress(showing(repo_vision, "board_progress")) == (8, 10)  # the bar's yellow behind
    assert clan_games.read_score(showing(repo_vision, "board_after_done")) == (1100, 10000)  # (its bar filling)
    assert clan_games.read_progress(showing(repo_vision, "board_free")) is None  # none going


def test_the_going_challenge_is_told_from_its_window(repo_vision, monkeypatch):
    """After a restart the bot doesn't know what's going: it opens it (its Trash shows) to see."""
    read = []
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: read.append(image.shape) or ["Star Collector", "3 stars"])
    screens = {n: shot(n) for n in ("board_active", "popup_trash", "village_active")}
    state = {"now": "board_active"}

    def hit(name, x, y):
        m = repo_vision.find(screens[state["now"]], name)
        return m is not None and abs(m.x - x) <= m.w // 2 + 4 and abs(m.y - y) <= m.h // 2 + 4

    def on_tap(x, y):
        if hit(T.CG_CLOSE, x, y):
            state["now"] = "village_active"
        elif state["now"] == "board_active":
            state["now"] = "popup_trash"
        elif state["now"] == "popup_trash":
            state["now"] = "board_active"  # (the Challenges tab: the window closes)

    game, _ = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    memory = clan_games.Memory()
    visit = clan_games.play(game, SimpleNamespace(trade_in=True), builder=False, memory=memory)
    assert visit.going and visit.kind == "stars" and memory.going == ("Star Collector", "stars")
    assert state["now"] == "village_active"
    state["now"] = "board_active"
    looks = len(read)
    clan_games.play(game, SimpleNamespace(trade_in=True), builder=False, memory=memory)
    assert len(read) - looks <= 4  # remembered: only the score and progress (two tries each) are read again


def test_the_name_over_a_trash_is_read(repo_vision):
    from farmbot import redact

    screen = shot("popup_trash")
    if redact.read_text(screen, 1.0) is None:
        pytest.skip("Windows OCR isn't available")
    game = showing(repo_vision, "popup_trash")
    button = game.find(T.CG_TRASH)
    name, _ = clan_games.read_popup(game.screen, button.point, trash=True)
    assert clan_games.known_name(name) == "star collector"


def test_battles_fight_on_only_for_challenges_they_help(make_game):
    bot, _, clock = _games_bot(make_game, datetime(2026, 11, 23, 12, 0))
    assert not bot._fight_for_games()  # nothing going
    bot._games_going = ("Star Collector", "stars")
    assert bot._fight_for_games()
    bot._games_going = ("Gold Grab", "loot")
    assert not bot._fight_for_games()  # loot: leaving early once it's in is right
    bot._games_going = ("Destroy Tesla Towers", "destroy")
    bot.config.clan_games.fight_on = False
    assert not bot._fight_for_games()  # switched off
    bot.config.clan_games.fight_on = True
    clock["now"] = datetime(2026, 11, 29, 12, 0)
    assert not bot._fight_for_games()  # the games are over


def test_the_round_remembers_what_is_going(make_game, monkeypatch):
    monkeypatch.setattr(clan_games, "play", lambda game, cfg, builder, memory, full=(), per_battle=None: clan_games.Visit(
        started="Star Collector", kind="stars", name="Star Collector", wait=clan_games.LOOK_EVERY))
    bot, _, _ = _games_bot(make_game, datetime(2026, 11, 23, 12, 0))
    bot._clan_games()
    assert bot._games_going == ("Star Collector", "stars") and bot._fight_for_games()


def test_a_done_challenges_medals_are_let_land_before_the_board_is_read(repo_vision, monkeypatch):
    """Star Collector done (recorded 2026-11-22): opening the board sends its medals
    flying to the score, over the next tiles; once they're in, all 8 read."""
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: [])
    flying, landed = shot("board_done"), shot("board_after_done")
    game, _ = real_game(repo_vision, lambda d: flying if game.clock() < 2.0 else landed)
    seen = []
    monkeypatch.setattr(clan_games, "_choose", lambda game, tiles, *a: seen.extend(tiles))
    memory = clan_games.Memory(going=("Star Collector", "stars"))
    clan_games.play(game, SimpleNamespace(trade_in=False), builder=False, memory=memory)
    assert [t.points for t in seen] == [200, 150, 150, 150, 150, 100, 150, 150]
    assert memory.going is None


def test_the_board_waits_for_the_note_while_fighting_on(make_game, monkeypatch):
    """Fighting on, the board is looked at once the note says "Completed!", or after a few battles with no note."""
    calls, notes = [], []
    monkeypatch.setattr(clan_games, "play", lambda game, cfg, builder, memory, full=(), per_battle=None: calls.append(1) or clan_games.Visit(
        going=True, kind="stars", name="Star Collector", wait=clan_games.LOOK_EVERY))
    monkeypatch.setattr(clan_games, "note_says", lambda part: notes.pop(0))
    bot, _, clock = _games_bot(make_game, datetime(2026, 11, 23, 12, 0))
    bot.config.clan_games.stuck_after = "0"  # (a stuck challenge: its own test)
    real_note = bot._games_note

    def games_note():  # what attack.finish_battle caught after Return Home: a note's bar, or None
        bot.game.games_note = None if notes[0] is None else np.zeros((4, 4, 3), np.uint8)
        if notes[0] is None:
            notes.pop(0)
        real_note()

    bot._games_note = games_note
    bot._clan_games()
    assert calls == [1]
    notes[:] = [(3, 10)]
    bot._games_note()
    clock["now"] = datetime(2026, 11, 23, 12, 5)
    bot._clan_games()
    assert calls == [1]  # progress noted: not done yet
    notes[:] = ["done"]
    bot._games_note()
    bot._clan_games()
    assert calls == [1, 1]  # completed: looked at for its points
    notes[:] = [None] * GAMES_QUIET()
    for _ in range(GAMES_QUIET() - 1):
        bot._games_note()
        bot._clan_games()
    assert calls == [1, 1]
    bot._games_note()
    bot._clan_games()
    assert calls == [1, 1, 1]  # no note for a few battles: looked at anyway
    bot.config.clan_games.fight_on = False
    bot._games_quiet = 99
    bot._clan_games()
    assert calls == [1, 1, 1]  # not fighting on: hourly (or when a note says it's done)


def GAMES_QUIET():
    from farmbot import bot

    return bot.GAMES_QUIET


def test_the_note_after_a_battle_is_read(repo_vision, monkeypatch):
    from farmbot import redact

    if redact.read_text(shot("village_note_done"), 1.0) is None:
        pytest.skip("Windows OCR isn't available")
    assert clan_games.read_note(showing(repo_vision, "village_note_done")) == "done"
    assert clan_games.read_note(showing(repo_vision, "village_after_battle"), wait=1) is None


@pytest.mark.parametrize("read, done", [(["C0Mp1ete�!"], True), (["Completed!"], True), (["3/10"], False),
                                        ([], False)])
def test_completed_as_read(read, done):
    assert clan_games._completed(read) is done


# -- full storages -------------------------------------------------------------
@pytest.mark.parametrize("name, text, needs", [
    ("Gold GRab", "", ("gold",)),
    ("Dank ElixiR CHaIIeNge", "", ("dark",)),
    ("Heavy Lifting", "", ("dark",)),
    ("Elixir Embezzlement", "", ("elixir",)),
    ("Loot Grab", "Loot 500,000 Gold from Multiplayer Battles", ("gold",)),
    ("Loot Grab", "Loot 2,000 Dark Elixir", ("dark",)),
    ("Plunder", "Loot resources", ("gold", "elixir", "dark")),
])
def test_loot_challenges_know_their_storage(name, text, needs):
    assert clan_games.loot_for(name, text) == needs


def test_close_to_full_counts_as_full():
    loot = SimpleNamespace(gold=19_000_000, elixir=17_000_000, dark=400_000)
    maxes = {"gold": 21_000_000, "elixir": 21_000_000, "dark": 400_000}
    assert clan_games.nearly_full(loot, maxes) == {"gold", "dark"}  # 90%+: gold at 90.5%, elixir at 81%
    assert clan_games.nearly_full(loot, {}) == set()


def _starting_game(repo_vision, monkeypatch, read):
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: read)
    screens = {n: shot(n) for n in ("village_choose", "board_free", "popup_star_collector", "popup_trash")}
    state = {"now": "village_choose"}

    def hit(name, x, y):
        m = repo_vision.find(screens[state["now"]], name)
        return m is not None and abs(m.x - x) <= m.w // 2 + 4 and abs(m.y - y) <= m.h // 2 + 4

    def on_tap(x, y):
        now = state["now"]
        if now == "village_choose":
            state["now"] = "board_free"
        elif now == "board_free":
            state["now"] = "village_choose" if hit(T.CG_CLOSE, x, y) else "popup_star_collector"
        elif now == "popup_star_collector":
            state["now"] = "popup_trash" if hit(T.CG_START, x, y) else "board_free"
        elif now == "popup_trash":
            state["now"] = "village_choose" if hit(T.CG_CLOSE, x, y) else "board_free"

    return real_game(repo_vision, lambda d: screens[state["now"]], on_tap)[0]


def test_loot_challenges_for_full_storages_are_skipped(repo_vision, monkeypatch):
    """Every challenge reads as Gold Grab: with gold (nearly) full, none is started."""
    read = ["Gold Grab", "Loot 500,000 Gold"]
    game = _starting_game(repo_vision, monkeypatch, read)
    visit = clan_games.play(game, SimpleNamespace(trade_in=False), builder=False, full={"gold"})
    assert not visit.started
    game = _starting_game(repo_vision, monkeypatch, read)
    visit = clan_games.play(game, SimpleNamespace(trade_in=False), builder=False, full={"elixir"})
    assert visit.started == "Gold Grab"  # another storage full: it's still worth it


def test_a_going_loot_challenge_is_traded_in_when_its_storage_fills(repo_vision, monkeypatch):
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: ["Gold Grab", "Loot 500,000 Gold"])
    screens = {n: shot(n) for n in ("board_active", "popup_trash", "trash_confirm", "board_busy", "village_active")}
    state = {"now": "board_active"}
    trashed = []

    def hit(name, x, y):
        m = repo_vision.find(screens[state["now"]], name)
        return m is not None and abs(m.x - x) <= m.w // 2 + 4 and abs(m.y - y) <= m.h // 2 + 4

    def on_tap(x, y):
        now = state["now"]
        if hit(T.CG_CLOSE, x, y):
            state["now"] = "village_active"
        elif now == "board_active":
            state["now"] = "popup_trash"
        elif now == "popup_trash":
            state["now"] = "trash_confirm" if hit(T.CG_TRASH, x, y) else "board_active"
        elif now == "trash_confirm" and hit(T.OKAY, x, y):
            trashed.append(1)
            state["now"] = "board_busy"

    game, _ = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    memory = clan_games.Memory(going=("Gold Grab", "loot"))
    visit = clan_games.play(game, SimpleNamespace(trade_in=False), builder=False, memory=memory, full={"gold"})
    assert visit.going and not trashed  # trading in is off: it's left going
    state["now"] = "board_active"
    visit = clan_games.play(game, SimpleNamespace(trade_in=True), builder=False, memory=memory, full={"gold"})
    assert visit.traded and trashed == [1] and memory.going is None
    assert state["now"] == "village_active"


def test_the_stopwatch_is_seen_behind_a_sack_of_gold(repo_vision):
    """Its hand turns, and Gold Grab's sack reaches over it (0.72 against a picture taken on another tile)."""
    assert clan_games.going(showing(repo_vision, "board_gold_grab"))
    for name in ("board_free", "board_after_done", "village_choose", "village_active", "strip_folded"):
        assert not clan_games.going(showing(repo_vision, name)), name


def test_what_is_known_is_kept_for_these_games(tmp_path):
    tile = clan_games.Tile((0, 0), 300, (np.arange(144 * 144 * 3) % 251).astype(np.uint8).reshape(144, 144, 3),
                           name="Gold Grab", text="Loot gold", kind="loot")
    memory = clan_games.Memory(going=("Star Collector", "stars"), going_points=800, score=2700)
    memory.keep(tile)
    path = clan_games.memory_path(tmp_path / "Ava.village.json")
    assert path.name == "Ava.clan_games.json"
    ends = datetime(2026, 11, 28, 8, tzinfo=UTC)
    memory.save(path, ends)
    again = clan_games.Memory.load(path, ends)
    same = clan_games.Tile((5, 5), 300, tile.art.copy())
    assert again.recall(same) and same.name == "Gold Grab" and same.kind == "loot"
    assert again.going == ("Star Collector", "stars") and again.going_points == 800 and again.score == 2700
    later = clan_games.Memory.load(path, datetime(2026, 12, 28, 8, tzinfo=UTC))
    assert not later.known and later.going is None  # next month's games: other challenges
    assert not clan_games.Memory.load(tmp_path / "none.json", ends).known


def test_a_going_challenge_kept_from_before_is_looked_at_once(repo_vision, monkeypatch):
    """The file said Star Collector, but Dark Elixir Heist was started after: its window tells."""
    reads = []
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: reads.append(1) or ["Dark Elixir Heist", "Loot 4000"])
    screens = {n: shot(n) for n in ("board_active", "popup_trash", "village_active")}
    state = {"now": "board_active"}

    def hit(name, x, y):
        m = repo_vision.find(screens[state["now"]], name)
        return m is not None and abs(m.x - x) <= m.w // 2 + 4 and abs(m.y - y) <= m.h // 2 + 4

    def on_tap(x, y):
        if hit(T.CG_CLOSE, x, y):
            state["now"] = "village_active"
        elif state["now"] == "board_active":
            state["now"] = "popup_trash"
        elif state["now"] == "popup_trash":
            state["now"] = "board_active"

    game, _ = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    memory = clan_games.Memory(going=("Star Collector", "stars"), going_points=800)  # (as loaded: not sure)
    visit = clan_games.play(game, SimpleNamespace(trade_in=True), builder=False, memory=memory)
    assert visit.name == "Dark Elixir Heist" and visit.kind == "loot" and memory.sure
    assert memory.going_points is None  # not Star Collector's 800


def test_what_the_farm_cant_do():
    art = np.zeros((4, 4, 3), np.uint8)
    memory = clan_games.Memory(army={"golem": True})
    cant = lambda kind, unit=None, builder=False: clan_games.cant_do(
        clan_games.Tile((0, 0), 100, art, unit=unit, name="x", kind=kind), builder, memory)
    assert cant(None) and cant("builder") and not cant("builder", builder=True)
    assert cant("unit", "lava_hound") and cant("unit") and not cant("unit", "golem")
    assert not cant("stars") and not cant("loot") and not cant("destroy")


def test_one_it_cant_do_is_cleared_out_after_a_challenge_is_done(repo_vision, monkeypatch):
    """Star Collector just done: Winning Streak (can't be done) is traded in before the next is started."""
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: [])
    names = ("village_choose", "board_free", "popup_star_collector", "popup_trash", "trash_confirm", "board_busy")
    screens = {n: shot(n) for n in names}
    state = {"now": "board_free"}
    trashed, started = [], []

    def hit(name, x, y):
        m = repo_vision.find(screens[state["now"]], name)
        return m is not None and abs(m.x - x) <= m.w // 2 + 4 and abs(m.y - y) <= m.h // 2 + 4

    def on_tap(x, y):
        now = state["now"]
        if now in ("board_free", "board_busy"):
            if hit(T.CG_CLOSE, x, y):
                state["now"] = "village_choose"
            elif now == "board_free":
                started.append((x, y))
                state["now"] = "popup_star_collector"
        elif now == "village_choose":
            state["now"] = "board_free"
        elif now == "popup_star_collector":
            state["now"] = "popup_trash" if hit(T.CG_START, x, y) else "board_free"
        elif now == "popup_trash":
            state["now"] = "trash_confirm" if hit(T.CG_TRASH, x, y) else "board_free"
        elif now == "trash_confirm" and hit(T.OKAY, x, y):
            trashed.append(1)
            state["now"] = "board_busy"

    def choose(game, tiles, builder, memory, pictures, full=(), per_battle=None):
        for i, t in enumerate(tiles):
            t.name, t.kind = ("Star Collector", "stars") if i == 0 else ("Winning Streak", None)
        tiles[1].points = 800
        return tiles[0]

    monkeypatch.setattr(clan_games, "_choose", choose)
    game, _ = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    memory = clan_games.Memory(going=("Star Collector", "stars"), sure=True)  # (going at the last look: done now)
    tiles = clan_games.read_tiles(real_game(repo_vision, lambda d: screens["board_free"])[0])
    visit = clan_games.play(game, SimpleNamespace(trade_in=True, clear_out=True), builder=False, memory=memory)
    assert visit.traded and trashed == [1] and visit.wait == clan_games.TRASH_WAIT
    assert abs(started[-1][0] - tiles[1].point[0]) < 10 and abs(started[-1][1] - tiles[1].point[1]) < 10

    state["now"], trashed[:] = "board_free", []
    memory = clan_games.Memory(going=("Star Collector", "stars"), sure=True)
    visit = clan_games.play(game, SimpleNamespace(trade_in=True, clear_out=False), builder=False, memory=memory)
    assert visit.started == "Star Collector" and not trashed  # clearing out is off: the next one starts

    def plenty(game, tiles, builder, memory, pictures, full=(), per_battle=None):
        for i, t in enumerate(tiles):
            t.name, t.kind = ("Star Collector", "stars") if i < 4 else ("Winning Streak", None)
        return tiles[0]

    monkeypatch.setattr(clan_games, "_choose", plenty)
    state["now"], trashed[:] = "board_free", []
    memory = clan_games.Memory(going=("Star Collector", "stars"), sure=True)
    visit = clan_games.play(game, SimpleNamespace(trade_in=True, clear_out=True), builder=False, memory=memory)
    assert visit.started and not trashed  # three others it can do: no 10 minutes lost to a clear-out


def test_a_remembered_challenge_is_told_by_the_rules_as_they_are():
    """Kept as "stars" by an older bot: Reigning Champion is one using the Royal Champion now."""
    art = (np.arange(144 * 144 * 3) % 251).astype(np.uint8).reshape(144, 144, 3)
    memory = clan_games.Memory(known=[(clan_games._signature(art), 500, "ReigNiNg CHaMPi0N",
                                       "Earn a star in 3x rndtVlayor using Ch�npion.", "stars")])
    tile = clan_games.Tile((0, 0), 500, art.copy())
    assert memory.recall(tile) and tile.kind == "unit"


# -- Builder Base challenges ---------------------------------------------------
@pytest.mark.parametrize("board, cards", [("board_free", "BhhhhhhB"), ("board_after_done", "BhhhhBBB"),
                                          ("board_done", "BhhhhBB")])
def test_builder_base_cards_are_told_by_their_dark_frame(repo_vision, board, cards):
    """A Builder Base challenge's card is dark teal (with stars), a home one's light blue."""
    tiles = clan_games.read_tiles(showing(repo_vision, board))
    assert "".join("B" if t.builder else "h" for t in tiles) == cards


def test_a_builder_base_card_is_a_builder_challenge_whatever_it_says():
    assert clan_games.classify("Building Boom Boom", "Destroy 5 buildings", builder_card=True) == "builder"
    assert clan_games.classify("Star Collector", "Earn 10 stars in battles", builder_card=True) == "builder"
    assert clan_games.classify("Gem Gobbler", "Spend gems", builder_card=True) is None  # (never)
    assert clan_games.classify("Star Collector", "Earn 10 stars in battles") == "stars"


def test_a_builder_challenge_going_sends_the_bot_to_builder_battles(make_game, monkeypatch):
    """Mode "home" too: its battles are Builder Base ones, until the note says it's done."""
    seen, notes = [], []
    monkeypatch.setattr(clan_games, "play", lambda game, cfg, builder, memory, full=(), per_battle=None: seen.append(builder) or
                        clan_games.Visit(started="Builder Hall Blow Up", kind="builder", name="Builder Hall Blow Up",
                                         wait=clan_games.LOOK_EVERY))
    monkeypatch.setattr(clan_games, "note_says", lambda part: notes.pop(0))
    bot, _, clock = _games_bot(make_game, datetime(2026, 11, 23, 12, 0))
    bot.config.bot.mode = "home"
    assert bot.playing() == "home"
    bot._clan_games()
    assert seen == [True] and bot.playing() == "builder"
    notes[:] = [(1, 3)]
    bot.game.games_note = np.zeros((4, 4, 3), np.uint8)
    bot._games_note()
    assert bot.playing() == "builder"
    notes[:] = ["done"]
    bot.game.games_note = np.zeros((4, 4, 3), np.uint8)
    bot._games_note()
    assert bot.playing() == "home"  # home for the board's look (its points)
    bot._games_after = datetime(2026, 11, 23, 13, 0)
    bot._no_boat = True
    assert bot.playing() == "home"  # no boat: it can't be played


# -- a stuck challenge -----------------------------------------------------------
def test_a_challenge_stuck_for_a_few_battles_is_traded_in(repo_vision, monkeypatch):
    """No progress in 3 of its battles: trashed for a new one (unless it went on, its note missed)."""
    monkeypatch.setattr(clan_games, "_ocr", lambda image, zoom: ["Star Collector", "Earn 10 stars"])
    monkeypatch.setattr(clan_games, "read_progress", lambda game: progress[0])
    progress = [(4, 10)]
    screens = {n: shot(n) for n in ("board_active", "popup_trash", "trash_confirm", "board_busy", "village_active")}
    state = {"now": "board_active"}
    trashed = []

    def hit(name, x, y):
        m = repo_vision.find(screens[state["now"]], name)
        return m is not None and abs(m.x - x) <= m.w // 2 + 4 and abs(m.y - y) <= m.h // 2 + 4

    def on_tap(x, y):
        now = state["now"]
        if hit(T.CG_CLOSE, x, y):
            state["now"] = "village_active"
        elif now == "board_active":
            state["now"] = "popup_trash"
        elif now == "popup_trash":
            state["now"] = "trash_confirm" if hit(T.CG_TRASH, x, y) else "board_active"
        elif now == "trash_confirm" and hit(T.OKAY, x, y):
            trashed.append(1)
            state["now"] = "board_busy"

    game, _ = real_game(repo_vision, lambda d: screens[state["now"]], on_tap)
    cfg = SimpleNamespace(trade_in=True, stuck_after="3")
    memory = clan_games.Memory(going=("Star Collector", "stars"), sure=True, progress=3, idle=3)
    visit = clan_games.play(game, cfg, builder=False, memory=memory)
    assert visit.going and not trashed and memory.idle == 0 and memory.progress == 4  # it went on after all
    memory.idle = 2
    state["now"] = "board_active"
    assert clan_games.play(game, cfg, builder=False, memory=memory).going and not trashed  # not yet
    memory.idle = 3
    state["now"] = "board_active"
    assert clan_games.play(game, SimpleNamespace(trade_in=True, stuck_after="0"), builder=False,
                           memory=memory).going and not trashed  # "Never"
    state["now"] = "board_active"
    visit = clan_games.play(game, cfg, builder=False, memory=memory)
    assert visit.traded and trashed == [1] and memory.going is None and memory.idle == 0


def test_its_battles_with_no_progress_are_counted(make_game, monkeypatch):
    """No note, or one no further: counted (its own village's battles only); then the board is looked at."""
    notes, calls = [], []
    monkeypatch.setattr(clan_games, "note_says", lambda part: notes.pop(0))
    monkeypatch.setattr(clan_games, "play", lambda game, cfg, builder, memory, full=(), per_battle=None: calls.append(1) or
                        clan_games.Visit(going=True, kind="destroy", name="Destroy X-Bows", wait=clan_games.LOOK_EVERY))
    bot, _, clock = _games_bot(make_game, datetime(2026, 11, 23, 12, 0))
    bot._clan_games()
    memory = bot._games_memory

    def battle(note, village="home"):
        bot.game.games_note = None if note is None else np.zeros((4, 4, 3), np.uint8)
        if note is not None:
            notes.append(note)
        bot._games_note(village)

    battle((2, 12))
    assert memory.idle == 0 and memory.progress == 2
    battle(None)
    battle((2, 12))  # (a note, no further)
    battle(None, "builder")  # (not its battle)
    assert memory.idle == 2 and not bot._games_stuck()
    battle((3, 12))
    assert memory.idle == 0
    for _ in range(3):
        battle(None)
    assert bot._games_stuck()
    clock["now"] = datetime(2026, 11, 23, 12, 5)
    bot._clan_games()
    assert calls == [1, 1]  # looked at now, not in an hour
    bot.config.clan_games.stuck_after = "0"
    assert not bot._games_stuck()


# -- picking the quickest points ---------------------------------------------------
def test_the_points_for_the_battles_a_challenge_takes_pick_it():
    art = np.zeros((4, 4, 3), np.uint8)
    tile = lambda points, kind, name, text: clan_games.Tile((0, 0), points, art, name=name, text=text, kind=kind)
    assert clan_games.need_of("Loot 500,000 Gold from multiplayer battles") == 500000
    assert clan_games.need_of("Earn a star") is None
    grab = tile(150, "loot", "Gold Grab", "Loot 500,000 Gold")
    stars = tile(200, "stars", "Star Collector", "Earn 10 stars")
    assert clan_games.battles_for(grab) == 1.0 and clan_games.battles_for(stars) == pytest.approx(10 / 1.5)
    assert clan_games.battles_for(grab, {"gold": 100_000}) == 5.0  # (as this session's battles brought)
    assert clan_games.battles_for(tile(100, "stars", "?", "")) == clan_games.GUESS_BATTLES


def test_loot_per_battle_comes_from_this_sessions_home_battles(make_game):
    from farmbot.tasks.search import Loot

    bot, _, _ = _games_bot(make_game, datetime(2026, 11, 23, 12, 0))
    bot.attacks, bot._builder_attacks, bot.gained = 4, 2, Loot(1_000_000, 0, 6_000)
    assert bot._loot_per_battle() == {}  # (too few home battles yet)
    bot.attacks = 6
    assert bot._loot_per_battle() == {"gold": 250_000, "dark": 1_500}


def test_a_count_misread_before_its_x_still_reads():
    assert clan_games.need_of("Cdlecb a tobd IOX Sbars From Wlbiplayor") == 10  # read live
    assert clan_games.need_of("thstroy GOX B\ufffdldtngs in mailder Battles.") == 60
    assert clan_games.need_of("Destroy lx Buil&'t\ufffd Hatl in Babbles.") == 1
    assert clan_games.need_of("Destroy X\ufffdBow in Mdbiplayer\ufffd") is None
