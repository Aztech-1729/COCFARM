"""League bonus farming, the Barch squad's card, 4x from the start, and a
pinch the emulator turned into a drag."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from farmbot import armybar, result, text
from farmbot.config import PROFILE, Config, load_config
from farmbot.game import T, pinch_slid
from farmbot.tasks import attack

from conftest import FIXTURES, fixture

CAPITAL_FONT = FIXTURES.parent.parent / "templates" / "fonts" / "capital"


def _font() -> text.Font:
    if not CAPITAL_FONT.is_dir():
        pytest.skip("no capital font")
    return text.Font.load(CAPITAL_FONT)


def test_barch_card_is_a_troop():
    """Max, 19 Nov: the Barch squad's card has a green frame. It was found
    only when a blue card stood next to it, and then too wide."""
    screen = fixture("bar_barch_bob.webp")
    cards = armybar.find_cards(screen, load_config(PROFILE).bar)
    first = cards[0]
    assert first.kind == "troop"
    assert 85 <= first.right - first.left <= 95
    assert [c.kind for c in cards] == ["troop", "troop", "troop", "siege", "single", "single", "single", "single",
                                       "spell"]


def test_barch_card_alone():
    """With nothing blue beside it (an army of Barch, heroes and spells)."""
    screen = fixture("bar_barch_bob.webp")
    h = screen.shape[0]
    screen[h - 140:, 128:445] = screen[h - 140:, 1100:1101]  # the Hog Rider, Minion and siege cards painted over
    cards = armybar.find_cards(screen, load_config(PROFILE).bar)
    assert cards[0].kind == "troop" and cards[0].left < 60
    assert len(cards) == 6


def test_grass_is_no_squad_card():
    """The empty slots at the bar's end show grass: no card there."""
    screen = fixture("bar_barch_bob.webp")
    cards = armybar.find_cards(screen, load_config(PROFILE).bar)
    assert max(c.right for c in cards) < 960


@pytest.mark.parametrize("name, damage", [
    ("battle_live.webp", 71),  # 1177 wide
    ("battle_dragons_out.jpg", 0),  # 860 wide, over a forest
    ("bar_scroll_0.webp", 0),
])
def test_overall_damage(name, damage):
    assert result.overall_damage(fixture(name), _font()) == damage


@pytest.mark.parametrize("name", ["th2_battle.webp", "bar_queen_bob.webp"])
def test_no_overall_damage_while_scouting(name):
    """The scouting screen's Next button has its cost there ("50" read as 5%)."""
    assert result.overall_damage(fixture(name), _font()) is None


def test_league_settings():
    cfg = Config()
    cfg.attack.waves = 3
    cfg.attack.hero_walk = "queen"
    cfg.attack.funnel = "troops"
    cfg.attack.quake_aim = "path"
    cfg.attack.hero_ability_delay = 12.0
    cfg.attack.ability_health = 0.5
    cfg.attack.placement = "loot"
    cfg.attack.troop_speed = 3
    fast = attack.league_settings(cfg).attack
    assert (fast.waves, fast.hero_walk, fast.funnel, fast.quake_aim, fast.placement) == (1, "off", "off", "spots",
                                                                                         "spread")
    assert fast.hero_ability_delay == 0 and fast.ability_health == 0 and fast.troop_speed == 9
    assert fast.taps_per_batch >= attack.LEAGUE_TAPS
    assert fast.spell_placement == "spread"  # the Totems round the base, not on one spot
    assert cfg.attack.waves == 3  # the settings themselves are left alone


def _village() -> np.ndarray:
    screen = fixture("bar_barch_bob.webp")
    return np.ascontiguousarray(screen[:700])


def test_a_pinch_that_dragged_is_told():
    screen = _village()
    h, w = screen.shape[:2]
    moved = cv2.warpAffine(screen, np.float32([[1, 0, 180], [0, 1, 0]]), (w, h))
    dx, dy = pinch_slid(screen, moved)
    assert abs(dx - 180) <= 4 and abs(dy) <= 4


@pytest.mark.parametrize("scale", [0.85, 0.95])
def test_a_zoom_is_no_drag(scale):
    screen = _village()
    h, w = screen.shape[:2]
    small = cv2.resize(screen, None, fx=scale, fy=scale)
    zoomed = np.zeros_like(screen)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    zoomed[y:y + small.shape[0], x:x + small.shape[1]] = small
    assert pinch_slid(screen, zoomed) is None
    assert pinch_slid(screen, screen) is None


def test_league_troops_go_round_every_side():
    """Max, 19 Nov: the Barch squad all went in on one side. League bonus
    farming takes each batch round every side, a tap each."""
    edges = {s: [(i * 10 + n, n) for i in range(6)] for n, s in enumerate(["nw", "ne", "sw", "se"])}
    points = attack.cycle_points(edges, ["nw", "ne", "sw", "se"])
    points.all_round = True
    batch = points.round(12)
    assert {y for _, y in batch} == {0, 1, 2, 3}


def test_village_slid_off_centre_is_told():
    """Max, 19 Nov: back from a battle, the game had panned to a Hero
    Journey challenge; zoomed out again, the village was still ~190 px left."""
    from farmbot.game import off_centre

    centred, slid = fixture("home_centred_bob.webp"), fixture("home_slid_bob.webp")
    dx, dy = off_centre(centred, slid)
    assert -200 <= dx <= -180 and abs(dy) <= 15
    assert off_centre(centred, centred) is None


def test_league_spells_go_evenly_round_the_rim():
    """Totems: evenly round the base, partway in (not on its middle, not out where the troops go)."""
    import math
    import random

    # A diamond: corners left (100, 400) and right (700, 400), so its middle is (400, 400).
    edges = {"nw": [(100 + i * 30, 400 - i * 22) for i in range(10)], "ne": [(400 + i * 30, 180 + i * 22) for i in range(11)],
             "sw": [(100 + i * 30, 400 + i * 22) for i in range(10)], "se": [(700 - i * 30, 400 + i * 22) for i in range(10)]}
    spots = attack.rim_points(edges, (420, 330), 7, random.Random(3))  # (a centre given off to the top: not used)
    assert len(spots) == 7
    rx, ry = 300, 300 * attack.RIM_ISO
    angles = sorted(math.atan2((y - 400) / ry, (x - 400) / rx) for x, y in spots)
    gaps = [b - a for a, b in zip(angles, angles[1:])] + [angles[0] + math.tau - angles[-1]]
    assert max(gaps) < 2 * math.tau / 7  # evenly round: no side left bare
    reach = [abs(x - 400) / rx + abs(y - 400) / ry for x, y in spots]  # 1: on the deploy diamond
    assert all(0.3 < r < 0.6 for r in reach)


def test_totems_spread_as_wide_when_the_line_shows_on_one_half_only():
    """2 Dec: the red line showed on ne and se only, its middle that half's,
    and the Totems went down bunched at half the size. The base sits in the
    screen's middle: the spots spread as wide as with all four sides."""
    import random

    # The same diamond as above, centred on an 800-wide screen: corners (100, 400) and (700, 400).
    edges = {"nw": [(100 + i * 30, 400 - i * 22) for i in range(10)], "ne": [(400 + i * 30, 180 + i * 22) for i in range(11)],
             "sw": [(100 + i * 30, 400 + i * 22) for i in range(10)], "se": [(700 - i * 30, 400 + i * 22) for i in range(10)]}
    right = {s: edges[s] for s in ("ne", "se")}
    red_middle = (550, 400)  # (the middle of the red that showed: that half's)

    def spread(spots):
        xs, ys = [x for x, _ in spots], [y for _, y in spots]
        return max(xs) - min(xs), max(ys) - min(ys), (sum(xs) / len(xs), sum(ys) / len(ys))

    full_w, full_h, _ = spread(attack.rim_points(edges, None, 8, random.Random(1)))
    w, h, (mx, my) = spread(attack.rim_points(right, red_middle, 8, random.Random(1), width=800))
    assert w > 0.85 * full_w and h > 0.85 * full_h
    assert abs(mx - 400) < 40 and abs(my - 400) < 40  # round the base's middle, not that half's
    # Without the screen's width: as before (the red line's middle).
    w, _, _ = spread(attack.rim_points(right, red_middle, 8, random.Random(1)))
    assert w < 0.6 * full_w
    # A half on the far side of the screen's middle isn't believed: as before.
    assert attack.rim_points(right, red_middle, 8, random.Random(1), width=1600) == \
        attack.rim_points(right, red_middle, 8, random.Random(1))


def test_league_battle_kept_while_the_damage_rises(make_game, monkeypatch):
    """Max, 19 Nov: a league battle was left at 55% for "no loot gained",
    its troops still taking down defences (damage, no loot). And one at 60%
    for 92% of the loot taken. Neither ends a league battle: only the damage
    standing still too, or the 70%."""
    from conftest import draw_button
    from test_flow import near, scout_screen
    from farmbot.tasks import search

    state = {"looks": 0}

    def screen_of(device):
        state["looks"] += 1
        screen = scout_screen((20_000, 20_000))  # no loot left to take
        draw_button(screen, "buttons/end_battle", 100, 700)
        return screen

    def on_tap(x, y):
        if near((x, y), 130, 720) and "ended_at" not in state:
            state["ended_at"] = state["looks"]

    game, _ = make_game(screen_of, on_tap=on_tap)
    monkeypatch.setattr(attack, "damage_font", lambda g: object())
    monkeypatch.setattr(attack.result, "overall_damage", lambda screen, font: min(40 + state["looks"] // 2, 66))
    plain = Config()
    plain.attack.no_loot_seconds, plain.attack.end_at_loot_share = 5, 0.5
    cfg = attack.league_settings(plain)
    assert cfg.attack.end_at_loot_share == 0  # (most of the loot in: not left for that)
    try:
        attack.finish_battle(game, cfg, target=search.Loot(500_000, 500_000, 0), league=True)
    except attack.ResultNotFound:
        pass  # (no result screen drawn: only when it was left matters)
    assert "ended_at" in state
    assert state["ended_at"] > 2 * (66 - 40)  # not before the damage stopped rising


def test_a_league_battle_without_the_damage_font_ends_by_the_loot_rules(make_game, monkeypatch):
    """No font for the Overall Damage (a damaged install, say): the damage
    is never read, and the battle ends once no loot comes in, as any other."""
    from conftest import draw_button
    from test_flow import near, scout_screen
    from farmbot.tasks import search

    state = {"looks": 0}

    def screen_of(device):
        state["looks"] += 1
        screen = scout_screen((20_000, 20_000))  # no loot left to take
        draw_button(screen, "buttons/end_battle", 100, 700)
        return screen

    def on_tap(x, y):
        if near((x, y), 130, 720) and "ended_at" not in state:
            state["ended_at"] = state["looks"]

    def no_reading(screen, font):
        raise AssertionError("the damage was read without its font")

    game, _ = make_game(screen_of, on_tap=on_tap)
    monkeypatch.setattr(attack, "damage_font", lambda g: None)
    monkeypatch.setattr(attack.result, "overall_damage", no_reading)
    plain = Config()
    plain.attack.no_loot_seconds = 5
    try:
        attack.finish_battle(game, attack.league_settings(plain), target=search.Loot(500_000, 500_000, 0),
                             league=True)
    except attack.ResultNotFound:
        pass  # (no result screen drawn: only when it was left matters)
    assert "ended_at" in state


@pytest.mark.parametrize("still_slides", [False, True])
def test_a_slid_pinch_is_mended_by_the_background_first(make_game, monkeypatch, still_slides):
    """Max, 19 Nov: after some battles the game takes only one finger, and
    each pinch drags the map. Sent to the background and back (~5 s) it
    zooms again; reopened (~30 s) only if it still doesn't."""
    from farmbot import screens
    from farmbot.bot import Bot

    game, device = make_game(lambda d: None)
    calls = []
    device.refocus_app = lambda package: calls.append("refocus") or True
    device.stop_app = lambda package: calls.append("stop")
    bot = Bot(game, Config())
    monkeypatch.setattr(screens, "settle", lambda g, *a, **k: screens.Screen.HOME)
    monkeypatch.setattr(bot, "ensure_game_running", lambda *a, **k: calls.append("start"))

    def zoom_out(force=False):
        calls.append("zoom")
        game.pinch_pans = still_slides

    monkeypatch.setattr(game, "zoom_out", zoom_out)
    game.pinch_pans = True
    bot._mend_pinch()
    assert calls[:2] == ["refocus", "zoom"]
    assert ("stop" in calls) is still_slides  # reopened only when the quick mend didn't do
    assert not game.pinch_pans


@pytest.mark.parametrize("still_slides", [False, True])
def test_a_pinch_slid_while_scouting_is_mended_before_deploying(still_slides):
    from types import SimpleNamespace

    from farmbot.tasks import attack as at

    calls = []
    game = SimpleNamespace(pinch_pans=True, package="com.supercell.clashofclans", wait=lambda s: calls.append("wait"))
    game.device = SimpleNamespace(refocus_app=lambda pkg: calls.append(("refocus", pkg)))

    def zoom_out(force=False):
        calls.append(("zoom", force))
        game.pinch_pans = still_slides
        return True

    game.zoom_out = zoom_out
    assert at.mend_slid_pinch(game) is (not still_slides)
    assert calls == [("refocus", "com.supercell.clashofclans"), "wait", ("zoom", True)]
    assert game.pinch_pans is still_slides  # still broken: the bot reopens the game after the battle
    calls.clear()
    game.pinch_pans = False
    assert at.mend_slid_pinch(game) is False and calls == []  # a pinch that works is left alone


def test_the_village_is_zoomed_out_only_before_a_job_that_taps_the_map(make_game, monkeypatch):
    """Back from a battle the village isn't zoomed out by itself: only the
    first job that taps the map (collecting, the boat...) zooms it out,
    once; a round with none leaves it (the battle zooms out anyway)."""
    from farmbot.bot import Bot

    import numpy as np

    screen = np.zeros((900, 1200, 3), np.uint8)
    game, device = make_game([screen])
    bot = Bot(game, Config())
    zooms = []
    monkeypatch.setattr(game, "refresh", lambda: screen)
    monkeypatch.setattr(game, "zoom_out", lambda force=False: zooms.append(force))
    monkeypatch.setattr(game, "recentre", lambda view: None)
    bot._zoom_due = bot._centre_due = True  # (as maintain_village leaves them)
    bot._home_view = screen.copy()
    bot._centred()
    bot._centred()  # a second job: not zoomed again
    assert zooms == [False]
    bot._centred(zoom=True)  # the boat: zoomed again
    assert len(zooms) == 2


def test_gravestones_and_the_loot_cart_zoom_out_only_when_they_show(make_game, monkeypatch):
    import numpy as np

    from farmbot.bot import Bot
    from farmbot.tasks import village

    screen = np.zeros((900, 1200, 3), np.uint8)
    game, device = make_game([screen])
    bot = Bot(game, Config())
    bot.config.bot.clear_gravestones = bot.config.bot.collect_loot_cart = True
    centred, done = [], []
    monkeypatch.setattr(bot, "_centred", lambda zoom=False: centred.append(1))
    monkeypatch.setattr(bot, "_all_full", lambda: False)
    monkeypatch.setattr(village, "clear_gravestones", lambda g: done.append("stones"))
    monkeypatch.setattr(village, "collect_loot_cart", lambda g: done.append("cart"))
    monkeypatch.setattr(game, "refresh", lambda: screen)
    monkeypatch.setattr(game, "has", lambda name: True)
    seen = set()
    monkeypatch.setattr(game, "find", lambda name, threshold=None, region=None: object() if name in seen else None)
    bot._zoom_due = True
    bot._gravestones()
    bot._loot_cart()
    assert centred == [] and done == []  # nothing there: the view is left be
    seen.add(T.GRAVESTONE)
    bot._gravestones()
    bot._loot_cart()
    assert centred == [1] and done == ["stones"]
    bot._zoom_due = False  # zoomed out already this round: the cart's job looks for itself
    bot._loot_cart()
    assert done == ["stones", "cart"]


def test_a_league_batch_round_every_side_counts_as_landed(make_game):
    """A batch round every side that went out marks those sides as landed,
    as a batch along one side does."""
    from conftest import SimulatedBattle
    from farmbot.geometry import Rect
    from test_flow import scout_screen

    battle = SimulatedBattle([("troop", 12)], field=Rect(0, 60, 2000, 40))
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    cfg = Config()
    cfg.human.enabled = False
    edges = {s: [(300 + i * 100, 80) for i in range(6)] for s in ("nw", "ne", "sw", "se")}
    points = attack.cycle_points(edges, ["nw", "ne", "sw", "se"])
    points.all_round = True
    card = armybar.find_cards(game.refresh(), cfg.bar)[0]
    assert attack.deploy_card(game, card, points, cfg)
    assert points.seen_land == {"nw", "ne", "sw", "se"}


def test_a_league_battle_isnt_zoomed_out_again_once_troops_went_round(make_game, monkeypatch, caplog):
    """Kit's league battle: the first card went round every side; the next
    card's first batch seemed to go nowhere, and the bot took the view for
    zoomed in: it pinched mid-battle and found the deploy points again among
    the troops (lopsided, refused; the heroes then not placed). Troops went
    out already: the view was zoomed out."""
    from conftest import SimulatedBattle
    from farmbot.geometry import Rect
    from test_flow import scout_screen

    battle = SimulatedBattle([("troop", 12), ("troop", 8)], field=Rect(0, 60, 2000, 40))
    refused = {"taps": 0}

    def tap(x, y):
        if battle.selected == 1 and refused["taps"] < 12 and 60 <= y <= 100:
            refused["taps"] += 1  # the second card's first batch: the game took none of it
            return
        battle.tap(x, y)

    pinches = []

    def screen(d):
        shot = scout_screen((1, 1), battle)
        # The battle goes on: once troops are out, a pinch shows the field moved (troops walking,
        # buildings falling), though the view was zoomed out all along.
        shot[200:600, 300:900] = (30, 60, 30) if len(pinches) % 2 else (200, 220, 200)
        return shot

    game, device = make_game(screen, on_tap=tap)
    device.zoom_out = lambda times=2: pinches.append(times) or True
    game.deselect = lambda always=False: False
    outside = {s: [(300 + i * 100, 80) for i in range(6)] for s in ("nw", "ne", "sw", "se")}
    looked = []
    monkeypatch.setattr(attack, "deploy_edges", lambda g, c, w=False: looked.append(1) or (outside, (700, 400)))
    cfg = Config()
    cfg.human.enabled = False
    cfg.attack.league_bonus = True
    cfg.attack.battle_timeout = 1
    with caplog.at_level("INFO"), pytest.raises(RuntimeError, match="return-home"):
        attack.attack(game, cfg)
    assert "the view was still zoomed in" not in caplog.text
    assert looked == [1]  # (the deploy points found once, before the battle)
    assert [c["count"] for c in battle.cards] == [0, 0]
