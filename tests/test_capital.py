"""Clan Capital raids: the weekend window, reading the raid map, where to
drop the troops and when to heal."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path

import numpy as np
import pytest

from farmbot.tasks import capital
from farmbot.tasks.capital import Army

from conftest import fixture

@pytest.mark.parametrize("when, raiding", [
    (datetime(2026, 10, 30, 6, 59, tzinfo=UTC), False),  # Friday, a minute early
    (datetime(2026, 10, 30, 7, 0, tzinfo=UTC), True),
    (datetime(2026, 11, 1, 12, 0, tzinfo=UTC), True),  # Sunday
    (datetime(2026, 11, 2, 6, 59, tzinfo=UTC), True),  # Monday, a minute left
    (datetime(2026, 11, 2, 7, 0, tzinfo=UTC), False),
    (datetime(2026, 11, 4, 12, 0, tzinfo=UTC), False),  # Wednesday
])
def test_raid_weekend(when, raiding):
    assert capital.raid_weekend(when) is raiding


def test_weekend_end_in_another_timezone():
    eastern = timezone(timedelta(hours=-5))
    now = datetime(2026, 10, 31, 20, 0, tzinfo=eastern)  # Saturday evening there
    assert capital.weekend_end(now) == datetime(2026, 11, 2, 7, 0, tzinfo=UTC)


def test_army_slots():
    army = Army([("super_miner", 10)], [("heal", 2), ("lightning", 1)])
    assert army.main == "super_miner"
    assert army.slot("heal") == 1 and army.slot("lightning") == 2
    assert army.slot("skeleton") is None
    assert army.count("heal") == 2 and army.count("skeleton") == 0
    assert Army().main == ""


def cards():
    import glob
    import os

    import cv2

    folder = os.path.join(os.path.dirname(capital.__file__), "..", "..", "templates", "capital", "cards")
    return {os.path.basename(p)[:-4]: cv2.imread(p) for p in glob.glob(os.path.join(folder, "*.png"))}


def test_reads_the_players_army_from_the_troop_bar():
    army = capital.read_army(fixture("capital_battle_start.png"), cards())
    assert [n for n, _ in army.troops] == ["super_miner"]
    assert [n for n, _ in army.spells] == ["heal", "lightning"]
    assert army.main == "super_miner" and army.slot("lightning") == 2


def test_a_card_without_a_picture_is_still_used():
    known = cards()
    del known["lightning"]
    army = capital.read_army(fixture("capital_battle_start.png"), known)
    assert [n for n, _ in army.spells] == ["heal", "unit2"]  # cast like lightning, on the packed buildings


def test_heals_are_timed_for_the_main_troop():
    assert Army([("super_barbarian", 5), ("flying_fortress", 2)]).main == "flying_fortress"


def test_stars_on_the_raid_map():
    screen = fixture("capital_map_early.png")
    got = {name: capital.stars(screen, star) for name, (star, _) in capital.DISTRICTS.items()}
    assert got["Golem Quarry"] == 3 and got["Skeleton Park"] == 3
    assert got["Balloon Lagoon"] == 1
    assert got["Wizard Valley"] == 0
    assert got["Capital Peak"] is None  # locked until the others fall


def test_picks_the_open_district_nearest_to_falling():
    assert capital.pick_district(fixture("capital_map_early.png"))[0] == "Balloon Lagoon"
    assert capital.pick_district(fixture("capital_map_late.png"))[0] == "Wizard Valley"


def test_no_district_on_a_blank_screen():
    assert capital.pick_district(np.zeros((920, 1177, 3), np.uint8)) is None


def test_drop_point_is_on_the_deploy_ground():
    screen = fixture("capital_battle_start.png")
    zone, middle = capital.deploy_area(screen)
    x, y = capital.drop_point(screen)
    assert zone[y, x]
    assert zone[y - 10:y + 11, x - 10:x + 11].all()  # taps a little off still land
    assert middle is not None and abs(x - middle[0]) + abs(y - middle[1]) < 300


def test_no_drop_point_without_ground():
    assert capital.drop_point(np.zeros((920, 1177, 3), np.uint8)) is None


def test_lightning_hits_the_packed_buildings():
    screen = fixture("capital_battle_start.png")
    spots = capital.lightning_spots(screen, 2)
    assert len(spots) == 2
    for x, y in spots:
        assert 250 < x < 520 and 120 < y < 420  # the built-up compound on the left, not the grass or the HUD
    (x1, y1), (x2, y2) = spots
    assert abs(x1 - x2) + abs(y1 - y2) > capital.LIGHTNING_REACH  # not twice in the same place


def test_no_lightning_spot_on_a_blank_screen():
    assert capital.lightning_spots(np.zeros((920, 1177, 3), np.uint8), 1) == []


def test_full_health_bar():
    # Saved as a full bar, but its fill stops ~7 px short of the frame's end
    # (a full bar's dark end is ~2-3 px, as in capital_bars_hurt): about 80%.
    # It read 1.0 only because a blurred pixel at the fill's end cut the
    # measuring short.
    bars = capital.health_bars(fixture("capital_bars_full.png"))
    assert len(bars) == 1
    assert 0.7 < bars[0][2] < 0.9


def test_hurt_health_bar():
    bars = capital.health_bars(fixture("capital_bars_hurt.png"))
    assert len(bars) == 2
    assert min(b[2] for b in bars) < 0.95


def draw_bar(screen, x, y, health, full=20):
    screen[y - 2:y + 3, x - 2:x + full + 2] = (5, 5, 5)  # dark frame
    screen[y - 1:y + 2, x:x + full] = (20, 50, 25)  # the lost part
    screen[y - 1:y + 2, x:x + round(full * health)] = (28, 220, 116)


def test_health_bar_widths():
    screen = np.full((920, 1177, 3), (80, 150, 80), np.uint8)  # grass
    draw_bar(screen, 300, 300, 1.0)
    draw_bar(screen, 500, 400, 0.5)
    bars = sorted(capital.health_bars(screen))
    assert [round(b[2], 1) for b in bars] == [1.0, 0.5]


def test_miners_heal_when_the_clump_falls_behind():
    healthy = [(100, 100, 0.9), (110, 105, 0.8), (105, 110, 0.75)]
    assert capital.heal_spot(healthy, 0.7) is None
    one_hurt = [(100, 100, 0.95), (110, 105, 0.9), (105, 110, 0.4)]
    assert capital.heal_spot(one_hurt, 0.7) is None  # the clump's still fine
    hurt = [(100, 100, 0.5), (120, 100, 0.6), (300, 300, 0.9)]
    assert capital.heal_spot(hurt, 0.7) == (110, 120)  # the hurt ones, under their bars


def test_fortresses_heal_the_worst_and_those_near_it():
    bars = [(100, 100, 0.3), (160, 130, 0.45), (600, 400, 0.4), (120, 110, 0.9)]
    assert capital.heal_spot(bars, 0.5, groups=2) == (130, 135)
    assert capital.heal_spot([(100, 100, 0.8)], 0.5, groups=2) is None


def test_red_is_coloured_across_the_hue_wrap():
    from farmbot.vision import Match
    screen = np.zeros((100, 100, 3), np.uint8)
    screen[:, :50] = (40, 30, 220)  # the bin's red: hue near 178
    screen[:, 50:] = (60, 200, 80)  # green
    red, green = Match("x", 25, 50, 1.0, 40, 80), Match("x", 75, 50, 1.0, 40, 80)
    assert capital._coloured(screen, red, hue=(170, 10))
    assert not capital._coloured(screen, green, hue=(170, 10))
    assert capital._coloured(screen, green, hue=(35, 85))


# --- recorded screens -------------------------------------------------------

REPO = Path(capital.__file__).resolve().parents[2]


@pytest.fixture
def repo_vision():
    """The repo's own pictures (tests/../templates has no capital ones)."""
    from farmbot.vision import TemplateLibrary, Vision

    return Vision(TemplateLibrary(REPO / "templates"), default_threshold=0.85)


@pytest.fixture(autouse=True)
def no_counts_remembered():
    capital._counts.clear()  # what one test's drop learned isn't another's


def real_game(vision, screens):
    """A game on the repo's own pictures, showing ``screens(device)``."""
    import random

    from farmbot.game import Game

    from conftest import FakeClock, FakeDevice

    device = FakeDevice(screens)
    clock = FakeClock()
    game = Game(device, vision, sleep=clock.sleep, clock=clock)
    game.rng = random.Random(0)
    return game, device


def test_starts_the_clans_raid_when_it_hasnt_begun(repo_vision):
    # Recorded 2026-11-07: Raid Weekend on, but no badge over the airship, and
    # the capital showing Start Raid. The bot used to say "no raid attacks left".
    home, capital_screen = fixture("capital_home_no_badge.webp"), fixture("capital_start_raid.webp")
    shown = {"screen": home}

    def on_tap(x, y):
        if shown["screen"] is home and 330 < x < 400 and 740 < y < 790:  # the airship
            shown["screen"] = capital_screen

    game, device = real_game(repo_vision, lambda d: shown["screen"])
    device.on_tap = on_tap
    assert capital._find_badge(game) is None
    assert capital._start_raid(game)
    x, y = device.taps[-1]
    assert x > 1030 and y > 780  # Start Raid, bottom right


def test_no_start_raid_once_the_raid_is_going(repo_vision):
    home = fixture("capital_home_no_badge.webp")
    game, device = real_game(repo_vision, lambda d: home)  # the airship opens nothing here
    assert not capital._start_raid(game)


# Recorded 2026-11-07, Barbarian Camp: the deploy ground is a narrow strip,
# flecked with flowers, under the base. None was found, and the 60 taps on
# the fallback spot (inside the base) dropped nothing: a 0% raid.

def in_strip(x, y):
    """Inside the lit strip under the base (hand-marked on the recording)."""
    return 430 < x < 730 and 455 < y < 700 and 0.55 * x + y > 790 and 0.55 * x + y < 1060


def test_finds_the_narrow_deploy_strip():
    screen = fixture("capital_drop_strip.webp")
    points = capital.drop_points(screen)
    assert points, "no ground found"
    for x, y in points:
        assert in_strip(x, y), (x, y)
    zone, _ = capital.deploy_area(screen)
    x, y = points[0]
    assert zone[y - 6:y + 7, x - 6:x + 7].all()  # a tap a little off still lands


def test_the_strips_spots_are_apart():
    points = capital.drop_points(fixture("capital_drop_strip.webp"))
    assert len(points) >= 2
    for i, (x1, y1) in enumerate(points):
        for x2, y2 in points[i + 1:]:
            assert abs(x1 - x2) + abs(y1 - y2) >= capital.DROP_APART


class Bar:
    """A recorded troop bar whose cards empty only on taps inside ``ground``."""

    def __init__(self, screen, ground, counts):
        self.base = screen
        self.ground = ground
        self.counts = list(counts)
        self.selected = None
        self.taps = []
        self.xs = capital.card_xs(screen)  # where the cards really are

    def tap(self, x, y):
        self.taps.append((x, y))
        if y > 780:
            near = [i for i, card in enumerate(self.xs) if abs(card - x) <= 40]  # inside the card
            self.selected = near[0] if near else None
        elif self.selected is not None and self.ground(x, y) and self.counts[self.selected] > 0:
            self.counts[self.selected] -= 1

    def screen(self, device=None):
        screen = self.base.copy()
        for slot, count in enumerate(self.counts):
            x = self.xs[slot]
            screen[capital.BAR_Y - 65:capital.BAR_Y - 50, x + 20:x + 45] = 150 + 40 * min(count, 2)  # the count shown
            if count == 0:
                card = screen[capital.BAR_Y - 40:capital.BAR_Y + 40, x - 35:x + 35]
                card[:] = cv2.cvtColor(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return screen


import cv2  # noqa: E402


def test_a_tap_off_the_ground_is_not_repeated(repo_vision):
    bar = Bar(fixture("capital_drop_strip.webp"), in_strip, [2, 2, 1, 1])
    game, device = real_game(repo_vision, bar.screen)
    device.on_tap = bar.tap
    got = capital._drop_somewhere(game, bar.xs[0], [(200, 330), (560, 610)], capital.ALL, "super_barbarian")
    assert got == 2 and bar.counts[0] == 0
    field = [t for t in bar.taps if t[1] < 780]
    assert sum(1 for x, y in field if not in_strip(x, y)) == 1  # one look, then elsewhere
    assert len(field) == 3


def test_battle_drops_on_the_strip(repo_vision):
    from farmbot.config import CapitalConfig

    bar = Bar(fixture("capital_drop_strip.webp"), in_strip, [2, 2, 1, 1])
    game, device = real_game(repo_vision, bar.screen)
    device.on_tap = bar.tap
    capital.battle(game, CapitalConfig())
    assert bar.counts[:2] == [0, 0]  # both troop cards emptied


def test_a_selected_card_reads_unchanged_while_taps_drop_nothing():
    # Recorded: 24 s apart, taps in between only showed building names.
    a, b = fixture("capital_selected_a.webp"), fixture("capital_selected_b.webp")
    x = capital.card_xs(a)[0]
    change = float(np.abs(capital._corner(a, x) - capital._corner(b, x)).mean())
    assert change < capital.DEPLOYED / 2


# Recorded 2026-11-07 (frames of a fortress raid on Barbarian Camp). Every
# heal went out on the 40 s fallback ("health ?"): the fortress's bar, washed
# pale under its smoke, was never found; and once one heal went to a fortress
# at full health.

def near(bars, x, y, reach=12):
    return [b for b in bars if abs(b[0] - x) <= reach and abs(b[1] - y) <= reach]


def test_finds_a_bar_under_the_fortress_smoke():
    assert near(capital.health_bars(fixture("capital_smoke_bar.webp")), 679, 200)


def test_reads_a_hurt_fortress_bar():
    (bar,) = near(capital.health_bars(fixture("capital_hurt_bar.webp")), 598, 83)
    assert 0.5 < bar[2] < 0.8  # about 11 px of 18 left


def test_range_rings_are_not_bars():
    assert capital.health_bars(fixture("capital_rings.webp")) == []  # the glowing rings' lower edges


def fortress_army():
    return Army([("super_barbarian", 1), ("flying_fortress", 1)], [("heal", 1), ("skeleton", 1)])


def miner_army():
    return Army([("super_barbarian", 1), ("super_miner", 1)], [("heal", 1), ("skeleton", 1)])


def heals_made(repo_vision, monkeypatch, seen, army=None, **kw):
    """The heal taps over 50 s with ``seen(t)`` as the bars read at time t."""
    monkeypatch.setattr(capital, "BATTLE_LENGTH", 50.0)
    game, device = real_game(repo_vision, lambda d: fixture("capital_fortress_fine.webp"))
    monkeypatch.setattr(capital, "health_bars", lambda screen: seen(game.clock()))
    capital._heal(game, army or fortress_army(), 0.5, 0.0, **kw)
    return [t for t in device.taps if t[1] < 780]


def test_no_fallback_heal_on_a_fortress_seen_healthy(repo_vision, monkeypatch):
    assert heals_made(repo_vision, monkeypatch, lambda t: [(421, 311, 1.0)]) == []


def test_no_fallback_heal_on_a_fortress_lost_from_sight(repo_vision, monkeypatch):
    # Live 2026-11-07: out of sight, the fortress was unhurt (its bar shows
    # mostly while it's hit); the guessed heal went behind a healthy one.
    assert heals_made(repo_vision, monkeypatch, lambda t: [(421, 311, 1.0)] if t < 5 else []) == []


def test_no_heal_on_a_stale_sighting_of_the_miners(repo_vision, monkeypatch):
    # Raid 4 (2026-11-08): a heal guessed where the miners were last seen,
    # long before, landed on nothing. Heals now need a sighting from the last
    # few seconds.
    seen = lambda t: [(421, 311, 1.0)] if t < 5 else []
    monkeypatch.setattr(capital, "enemy_bars", lambda screen: [])  # no building being hit either
    assert heals_made(repo_vision, monkeypatch, seen, miner_army()) == []


def test_unseen_miners_are_healed_by_the_buildings_being_hit(repo_vision, monkeypatch):
    # Recordings of 2026-11-08: the miners' bars showed a quarter of the time,
    # the bars of the buildings they were digging under most of it.
    seen = lambda t: [(421, 311, 1.0)] if t < 5 else []
    monkeypatch.setattr(capital, "enemy_bars", lambda screen: [(500, 300), (530, 330), (1100, 700)])
    taps, _ = timed_heals(repo_vision, monkeypatch, seen)
    assert taps and capital.FIRST_HEAL_BY <= taps[0][0] < capital.FIRST_HEAL_BY + 2
    assert abs(taps[0][1] - 515) < 80 and abs(taps[0][2] - 340) < 80  # by the two near them, not the one far off


def test_the_fight_is_the_biggest_group_of_bars_near_the_miners():
    assert capital.fight([], (400, 400)) is None
    assert capital.fight([(900, 700)], (400, 400)) is None  # another fight (or the lightning's marks)
    x, y = capital.fight([(420, 380), (460, 400), (600, 420)], (400, 400))
    assert 420 <= x <= 460 and 400 <= y <= 430
    x, _ = capital.fight([(200, 300), (900, 300), (930, 320)], None)  # miners never seen: the bigger group
    assert x > 850


def test_enemy_bars_are_found_on_a_recorded_raid():
    bars = capital.enemy_bars(fixture("capital_fortress_fine.webp"))
    assert (354, 293) in bars and len(bars) == 2


def timed_heals(repo_vision, monkeypatch, seen, length=50.0):
    """(time, x, y) of the heal taps on the field, and the view's drags."""
    monkeypatch.setattr(capital, "BATTLE_LENGTH", length)
    game, device = real_game(repo_vision, lambda d: fixture("capital_fortress_fine.webp"))
    monkeypatch.setattr(capital, "health_bars", lambda screen: seen(game.clock()))
    taps, drags = [], []

    def drop(game_, card, point, n):  # the still screen never shows a heal leaving its card
        taps.append((game.clock(), *point))
        return 1
    monkeypatch.setattr(capital, "_drop", drop)
    device.swipe = lambda *a: drags.append((game.clock(), *a[:4]))
    capital._heal(game, miner_army(), 0.5, 0.0)
    return taps, drags


def test_a_heal_that_drops_nothing_is_tried_again(repo_vision, monkeypatch):
    # Live 2026-11-14 (Capital Peak): one tap that dropped nothing gave up both heals for the last 2m50s.
    monkeypatch.setattr(capital, "BATTLE_LENGTH", 50.0)
    game, device = real_game(repo_vision, lambda d: fixture("capital_fortress_fine.webp"))
    monkeypatch.setattr(capital, "health_bars", lambda screen: [(600, 400, 0.4)])
    tries = []

    def drop(game_, card, point, n):
        tries.append(game.clock())
        return 0 if len(tries) == 1 else 1
    monkeypatch.setattr(capital, "_drop", drop)
    capital._heal(game, miner_army(), 0.5, 0.0)
    assert len(tries) >= 2 and tries[1] - tries[0] < 5


def test_miners_are_healed_on_a_schedule(repo_vision, monkeypatch):
    # Seldom seen hurt (they're underground): heals by the clock, 17 s apart.
    taps, _ = timed_heals(repo_vision, monkeypatch, lambda t: [(600, 400, 0.8)])
    times = [t for t, _, _ in taps]
    assert len(times) == 2
    assert capital.FIRST_HEAL_BY <= times[0] < capital.FIRST_HEAL_BY + 2
    assert times[1] - times[0] >= capital.HEAL_EVERY


def test_a_hurt_miner_is_healed_sooner(repo_vision, monkeypatch):
    taps, _ = timed_heals(repo_vision, monkeypatch, lambda t: [(600, 400, 0.8 if t < 10 else 0.3)])
    assert 10 <= taps[0][0] < 12


def test_an_on_time_heal_waits_while_the_miners_read_healthy(repo_vision, monkeypatch):
    # Raid 6: heal 2 went in on time while every reading was 100%.
    taps, _ = timed_heals(repo_vision, monkeypatch, lambda t: [(600, 400, 1.0 if t < 30 else 0.8)])
    assert 30 <= taps[0][0] < 32
    taps, _ = timed_heals(repo_vision, monkeypatch, lambda t: [(600, 400, 1.0)])
    assert capital.FIRST_HEAL_BY + capital.FINE_WAIT <= taps[0][0] < capital.FIRST_HEAL_BY + capital.FINE_WAIT + 2


def test_the_view_follows_miners_near_the_edge(repo_vision, monkeypatch):
    _, drags = timed_heals(repo_vision, monkeypatch, lambda t: [(60, 400, 0.8)])
    assert len(drags) == capital.MAX_PANS
    assert all(x2 > x1 for _, x1, _, x2, _ in drags)  # pulling the left edge in: dragged right
    assert all(b[0] - a[0] >= capital.PAN_GAP for a, b in zip(drags, drags[1:]))


def test_the_view_stays_while_the_miners_are_in_the_middle(repo_vision, monkeypatch):
    _, drags = timed_heals(repo_vision, monkeypatch, lambda t: [(600, 400, 0.8)] if t < 3 else [])
    assert drags == []


def base(blobs, shape=(920, 1177)):
    """The enemy base's grass with square orange roofs ``(x, y, size)``."""
    hsv = np.zeros((*shape, 3), np.uint8)
    hsv[100:750, 50:1130] = (50, 200, 140)  # the base's darker grass
    for x, y, size in blobs:
        hsv[y - size // 2:y + size // 2, x - size // 2:x + size // 2] = (12, 230, 230)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_heal_goes_ahead_of_the_miners_over_the_buildings():
    screen = base([(660, 400, 30), (540, 400, 30)])  # one ahead, one behind
    x, y = capital.heal_ahead(screen, (600, 400), heading=(20, 0))
    assert x > 600 and abs(y - 400) < 20
    assert np.hypot(x - 600, y - 400) <= capital.HEAL_REACH * 0.8 + 1  # the miners still in its circle
    x, _ = capital.heal_ahead(screen, (600, 400), heading=(-20, 0))
    assert x < 600


def test_heal_on_the_miners_with_no_buildings_near():
    assert capital.heal_ahead(base([]), (600, 400)) == (600, 400)


def test_lightning_goes_at_the_start_with_miners_too(repo_vision, monkeypatch):
    # Raids of 2026-11-08: held back until the miners were seen, it struck
    # bare grass and rubble by them in three raids of six.
    screen = fixture("capital_drop_strip.webp")
    game, _ = real_game(repo_vision, lambda d: screen)
    monkeypatch.setattr(capital, "read_army", lambda s, cards: Army([("super_miner", 10)], [("lightning", 1)],
                                                                    [88, 200]))
    monkeypatch.setattr(capital, "slot_ready", lambda s, x: True)
    cast = []
    monkeypatch.setattr(capital, "_drop", lambda g, card, point, n: cast.append((card, point)) or 1)
    monkeypatch.setattr(capital, "_drop_somewhere", lambda *a: 10)
    monkeypatch.setattr(capital, "_heal", lambda *a, **k: None)
    monkeypatch.setattr(capital, "MAX_STRIKES", 1)
    from farmbot.config import CapitalConfig

    capital.battle(game, CapitalConfig())
    assert [card for card, _ in cast] == [200]
    x, y = cast[0][1]
    assert capital.buildings(screen)[y - 45:y + 45, x - 45:x + 45].sum() > 500  # among the buildings


def test_lightning_prefers_the_packed_buildings_nearer_the_troops():
    screen = base([(300, 400, 40), (340, 440, 40), (280, 450, 40), (950, 300, 40), (990, 340, 40), (930, 350, 40)])
    (left,) = capital.lightning_spots(screen, 1, by=(200, 700))
    assert left[0] < 400
    (right,) = capital.lightning_spots(screen, 1, by=(1000, 700))
    assert right[0] > 850
    # ...but a far bigger pile wins wherever the troops are.
    screen = base([(300, 400, 20), (950, 300, 40), (990, 340, 40), (930, 350, 40)])
    (big,) = capital.lightning_spots(screen, 1, by=(200, 700))
    assert big[0] > 850


def test_the_skeletons_go_on_what_the_troops_reach_first():
    # Live 2026-11-14: picked over the whole screen, the skeleton spell went
    # on a base's core the troops never got to.
    screen = base([(300, 400, 20), (950, 300, 40), (990, 340, 40), (930, 350, 40)])
    (near,) = capital.lightning_spots(screen, 1, by=(250, 550), within=capital.SKELETON_NEAR)
    assert near[0] < 400
    assert capital.lightning_spots(screen, 1, by=(600, 800), within=capital.SKELETON_NEAR) == []  # nothing near


def test_buildings_inside_the_walls_count():
    # Until 1.5.4 only the roofs on the base's grass counted: the walled,
    # paved middle (no grass there) and every defence in it were left out.
    hsv = np.zeros((920, 1177, 3), np.uint8)
    hsv[100:750, 50:1130] = (50, 200, 140)  # the base's grass
    hsv[300:500, 400:700] = (20, 80, 200)  # the paved middle, pale stone
    hsv[380:420, 520:560] = (110, 60, 60)  # a dark cannon in it
    hsv[330:360, 600:640] = (25, 220, 230)  # a gold tower
    hsv[600:640, 200:260] = (0, 0, 150)  # a grey rock on the grass
    hsv[640:700, 800:900] = (105, 200, 220)  # water
    found = capital.buildings(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    assert found[400, 540] and found[345, 620]
    assert not found[450, 450] and not found[620, 230] and not found[670, 850] and not found[200, 200]


def test_recorded_lightning_lands_inside_the_walls():
    # The frame before a drop on Wizard Valley: the old look struck two houses on the outskirts.
    screen = fixture("capital_drop_strip.webp")
    (x, y), = capital.lightning_spots(screen, 1)
    hit = cv2.filter2D(capital.buildings(screen), -1, capital._disk(capital.LIGHTNING_REACH))
    assert hit[y, x] >= 0.25 * capital._disk(capital.LIGHTNING_REACH).sum()  # a quarter of the splash on buildings


class Counted:
    """A troop bar with one card whose count shows as a different corner at each count."""

    def __init__(self, screen, count, registers=lambda i: True):
        self.base, self.count, self.registers = screen, count, registers
        self.x = capital.card_xs(screen)[0]
        self.field = []

    def tap(self, x, y):
        if y < 780:
            self.field.append((x, y))
            if self.count and self.registers(len(self.field)):
                self.count -= 1

    def screen(self, device=None):
        screen = self.base.copy()
        screen[capital.BAR_Y - 65:capital.BAR_Y - 50, self.x + 20:self.x + 45] = 40 + 18 * self.count
        if self.count == 0:
            card = screen[capital.BAR_Y - 40:capital.BAR_Y + 40, self.x - 35:self.x + 35]
            card[:] = cv2.cvtColor(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return screen


def counted_drop(repo_vision, bar):
    game, device = real_game(repo_vision, bar.screen)
    device.on_tap = bar.tap
    start = game.clock()
    got = capital._drop(game, bar.x, (560, 610), capital.ALL)
    return got, game.clock() - start


def test_a_known_count_is_dropped_in_quick_taps(repo_vision):
    capital._counts.clear()
    first = Counted(fixture("capital_drop_strip.webp"), 10)
    got, slow = counted_drop(repo_vision, first)
    assert got == 10 and first.count == 0 and len(first.field) == 10
    again = Counted(fixture("capital_drop_strip.webp"), 10)
    got, quick = counted_drop(repo_vision, again)
    assert got == 10 and again.count == 0 and len(again.field) == 10  # never a tap more: that drops the next card
    assert quick < slow / 2


def test_fewer_units_than_last_time_are_dropped_one_at_a_time(repo_vision):
    capital._counts.clear()
    counted_drop(repo_vision, Counted(fixture("capital_drop_strip.webp"), 10))
    fewer = Counted(fixture("capital_drop_strip.webp"), 8)  # the army was changed: the corner reads 8
    got, _ = counted_drop(repo_vision, fewer)
    assert got == 8 and len(fewer.field) == 8


def test_quick_taps_that_dont_all_land_are_made_up_one_at_a_time(repo_vision):
    capital._counts.clear()
    counted_drop(repo_vision, Counted(fixture("capital_drop_strip.webp"), 10))
    lossy = Counted(fixture("capital_drop_strip.webp"), 10, registers=lambda i: i > 3)  # the first 3 taps are lost
    got, _ = counted_drop(repo_vision, lossy)
    assert lossy.count == 0 and len(lossy.field) == 13
    assert lossy.x not in capital._counts  # the next raid goes one at a time again


def test_heals_a_hurt_fortress_where_it_is(repo_vision, monkeypatch):
    taps = heals_made(repo_vision, monkeypatch, lambda t: [(600, 200, 0.9 if t < 20 else 0.4)])
    assert len(taps) == 1 and abs(taps[0][0] - 600) <= 6 and abs(taps[0][1] - 220) <= 6


def late_heals(repo_vision, monkeypatch, health, **kw):
    """The fortress heal taps over a 90 s battle with the bar reading ``health`` throughout."""
    monkeypatch.setattr(capital, "BATTLE_LENGTH", 90.0)
    game, device = real_game(repo_vision, lambda d: fixture("capital_fortress_fine.webp"))
    monkeypatch.setattr(capital, "health_bars", lambda screen: [(600, 200, health)])
    taps = []

    def drop(game_, card, point, n):
        taps.append((game.clock(), *point))
        return 1
    monkeypatch.setattr(capital, "_drop", drop)
    capital._heal(game, fortress_army(), 0.5, 0.0, **kw)
    return taps


def test_a_scratched_fortress_is_healed_late_rather_than_never(repo_vision, monkeypatch):
    # Raids of 2026-11-07: three times in four the fortresses never read under
    # 0.5, and the heal went unused.
    taps = late_heals(repo_vision, monkeypatch, 0.7)
    assert len(taps) == 1 and taps[0][0] >= capital.LATE_HEAL_AFTER
    assert abs(taps[0][1] - 600) <= 6


def test_no_late_heal_on_a_healthy_fortress(repo_vision, monkeypatch):
    assert late_heals(repo_vision, monkeypatch, 0.95) == []


def test_the_late_heal_can_be_turned_off(repo_vision, monkeypatch):
    assert late_heals(repo_vision, monkeypatch, 0.7, late=False) == []


def moving_fortress(t):
    """A hurt fortress flying right at 60 px a second."""
    return [(100 + int(60 * t), 200, 0.4 if t > 10 else 0.9)]


def test_the_fortress_heal_leads_by_the_set_time(repo_vision, monkeypatch):
    led = heals_made(repo_vision, monkeypatch, moving_fortress)
    on = heals_made(repo_vision, monkeypatch, moving_fortress, lead=0.0)
    assert len(led) == 1 and len(on) == 1
    where = moving_fortress(10.5)[0][0]  # about when the heal went
    assert abs(on[0][0] - where) <= 40  # on the fortress
    assert led[0][0] - on[0][0] >= 35  # ~60 px (1 s) further along its way


def spell_reach(repo_vision, monkeypatch, spells, **settings):
    """Each spell cast in a battle with these capital settings, with how far
    out (``within``) its spot was looked for, in the order looked."""
    from farmbot.config import CapitalConfig

    game, _ = real_game(repo_vision, lambda d: fixture("capital_drop_strip.webp"))
    monkeypatch.setattr(capital, "read_army", lambda s, cards: Army([("super_miner", 10)], spells, [88, 200, 300]))
    monkeypatch.setattr(capital, "slot_ready", lambda s, x: True)
    monkeypatch.setattr(capital, "_drop", lambda *a: 1)
    monkeypatch.setattr(capital, "_drop_somewhere", lambda *a: 10)
    monkeypatch.setattr(capital, "_heal", lambda *a, **k: None)
    monkeypatch.setattr(capital, "deploy_area", lambda s: (None, (600, 400)))
    monkeypatch.setattr(capital, "drop_points", lambda s: [(500, 600)])
    looked = []

    def spots(screen, n, by=None, within=None):
        looked.append(within)
        return [(600, 400)] if within is None else []  # nothing near: falls back to anywhere
    monkeypatch.setattr(capital, "lightning_spots", spots)
    capital.battle(game, CapitalConfig(**settings))
    return looked


def test_spell_placement_settings(repo_vision, monkeypatch):
    skeleton, lightning = [("skeleton", 1)], [("lightning", 1)]
    near = capital.SKELETON_NEAR
    assert spell_reach(repo_vision, monkeypatch, skeleton) == [near, None]
    assert spell_reach(repo_vision, monkeypatch, skeleton, spells_near_drop=False) == [None]
    assert spell_reach(repo_vision, monkeypatch, lightning) == [None]
    assert spell_reach(repo_vision, monkeypatch, lightning, lightning_near_drop=True) == [near, None]


def test_district_order_by_stars_ignores_the_percent(repo_vision, monkeypatch):
    game, _ = real_game(repo_vision, lambda d: fixture("capital_map_late.png"))
    fonts = []
    monkeypatch.setattr(capital, "pick_district", lambda screen, font=None: fonts.append(font))
    from farmbot.config import CapitalConfig

    capital._raid_once(game, CapitalConfig())
    capital._raid_once(game, CapitalConfig(district_order="stars"))
    assert fonts[0] is not None and fonts[1] is None


def test_a_bad_district_order_is_refused():
    from farmbot.config import Config

    cfg = Config()
    cfg.capital.district_order = "nearest"
    with pytest.raises(ValueError, match="district_order"):
        cfg.validate()


@pytest.fixture
def percent_font(repo_vision):
    return repo_vision.font(capital.PERCENT_FONT)


def test_reads_each_districts_destruction(percent_font):
    early, late = fixture("capital_map_early.png"), fixture("capital_map_late.png")
    read = lambda screen, name: capital.percent(screen, capital.DISTRICTS[name][0], percent_font)
    assert read(early, "Balloon Lagoon") == 63 and read(early, "Wizard Valley") == 0
    assert read(early, "Golem Quarry") == 100
    assert [read(late, n) for n in ("Wizard Valley", "Balloon Lagoon", "Builder's Workshop", "Dragon Cliffs")] \
        == [81, 88, 97, 75]


def test_no_percent_on_a_blank_screen(percent_font):
    assert capital.percent(np.zeros((920, 1177, 3), np.uint8), (500, 500), percent_font) is None


def test_the_most_destroyed_district_goes_first(percent_font):
    # Four on two stars: the one at 97% falls soonest (and earns the bonus attack).
    assert capital.pick_district(fixture("capital_map_late.png"), percent_font)[0] == "Builder's Workshop"
    assert capital.pick_district(fixture("capital_map_early.png"), percent_font)[0] == "Balloon Lagoon"


def test_an_unread_district_falls_back_to_the_stars(percent_font, monkeypatch):
    # A misread costs an attack: one open district unread, and the map is judged by stars alone.
    real = capital.percent
    monkeypatch.setattr(capital, "percent", lambda s, m, f: None if m == capital.DISTRICTS["Wizard Valley"][0]
                        else real(s, m, f))
    assert capital.pick_district(fixture("capital_map_late.png"), percent_font)[0] == "Wizard Valley"  # first on 2


def test_a_reading_the_stars_rule_out_is_not_trusted():
    assert capital._agrees(30, 0) and capital._agrees(63, 1) and capital._agrees(20, 1)  # (the hall's star)
    assert not capital._agrees(60, 0) and not capital._agrees(30, 2) and not capital._agrees(100, 2)


def test_troops_go_down_by_the_most_standing_buildings():
    screen = fixture("capital_battle_start.png")
    zone, middle = capital.deploy_area(screen)
    for margin in capital.DROP_MARGINS:  # the ground taps are made on, as drop_points has it
        ys, xs = np.nonzero(capital.cv2.erode(zone, np.ones((margin, margin), np.uint8)))
        if len(xs):
            break
    # Where they went before: the ground nearest the middle.
    nearest = min(zip(xs, ys), key=lambda p: (p[0] - middle[0]) ** 2 + (p[1] - middle[1]) ** 2)
    standing = capital.cv2.filter2D(capital.buildings(screen), -1, capital._disk(capital.DROP_REACH))
    x, y = capital.drop_points(screen)[0]
    assert zone[y, x]
    assert standing[y, x] >= standing[nearest[1], nearest[0]]


def test_raid_going_without_a_badge_is_still_attacked(repo_vision):
    # Recorded 2026-11-07: no badge over the airship, yet the capital showed
    # Raid Map with an attack left ("1"). The bot said "no raid attacks left".
    from farmbot.game import T

    home, going = fixture("capital_home_raid_going.webp"), fixture("capital_raid_going.webp")
    shown = {"screen": home}

    def on_tap(x, y):
        if shown["screen"] is home and 300 < x < 400 and 730 < y < 810:  # the airship
            shown["screen"] = going

    game, device = real_game(repo_vision, lambda d: shown["screen"])
    device.on_tap = on_tap
    assert capital._start_raid(game)
    assert shown["screen"] is going  # left in the capital, for the raid map
    assert game.find(T.CAPITAL_START_RAID) is None
    assert game.find(T.CAPITAL_RAID_MAP) is not None


def test_cards_are_found_where_they_are():
    # Recorded 2026-11-07: ~99 px apart, ~11 more between troops and spells.
    # Taken as evenly 100 apart, the heal card's tap was 9 px off, and more
    # with each card after.
    xs = capital.card_xs(fixture("capital_drop_strip.webp"))
    assert [round(x / 5) * 5 for x in xs] == [90, 185, 295, 395]
    army = capital.read_army(fixture("capital_drop_strip.webp"), cards())
    assert army.x("heal") == xs[2] and army.x("super_barbarian") == xs[0]


def test_one_troop_card_then_the_spells():
    xs = capital.card_xs(fixture("capital_battle_start.png"))
    assert [round(x / 5) * 5 for x in xs] == [90, 200, 295]


def test_a_greyed_card_is_not_lit():
    assert len(capital.card_xs(fixture("capital_fortress_fine.webp"))) < 4  # troops used up


def test_every_raid_leaves_a_result_line(repo_vision, percent_font, caplog):
    # The % after a raid was logged only when everything went right: a raid
    # whose map didn't come back left no line at all.
    import logging

    middle = capital.DISTRICTS["Wizard Valley"][0]
    caplog.set_level(logging.INFO, logger="farmbot.tasks.capital")
    game, _ = real_game(repo_vision, lambda d: fixture("capital_fortress_fine.webp"))  # not the raid map
    assert capital._log_result(game, "Wizard Valley", middle, percent_font, 27) is None
    assert "Wizard Valley: the raid map didn't come back" in caplog.text
    caplog.clear()
    game, _ = real_game(repo_vision, lambda d: fixture("capital_map_late.png"))
    game.has = lambda *a, **k: True  # (the leave-raid button: not on this test map)
    game.wait_for = lambda *a, **k: object()
    assert capital._log_result(game, "Wizard Valley", middle, percent_font, 27) == 81
    assert "Wizard Valley now 81% destroyed (+54)" in caplog.text
