"""Star battles: the army goes in from one side, and the spells follow it."""

import math
import random

import cv2
import numpy as np

import pytest

from farmbot import plan, redline
from farmbot.config import Config, load_config
from farmbot.geometry import Rect
from farmbot.tasks import attack

from conftest import CARD_BOTTOM, CARD_TOP, CARD_W, SimulatedBattle, fixture
from test_redline import CX, CY, base_screen, battle_on, diamond_distance

ALL = ["nw", "ne", "sw", "se"]
RED = {s: "red line" for s in ALL}


def side_of(point, center=(CX, CY)) -> str:
    """The side of the base a point is on (the red line's quarters)."""
    angle = math.degrees(math.atan2(point[1] - center[1], point[0] - center[0]))
    return next(s for s, (lo, hi) in redline.SIDE_ANGLES.items() if lo <= angle < hi or (s == "nw" and angle == 180))


def near(point, line_points, reach: int = 8) -> bool:
    return any(math.hypot(point[0] - x, point[1] - y) <= reach for x, y in line_points)


def sides_of(drops, line) -> set[str]:
    """The sides of the line (as the bot finds it) the drops went on."""
    return {s for s, pts in line.sides.items() if any(near(p, pts) for p in drops)}


def one_side(drops, line) -> str | None:
    """The one side of the line every drop is on, if there is one."""
    common = [s for s, pts in line.sides.items() if all(near(p, pts) for p in drops)]
    return common[0] if len(common) == 1 else None


def facing(spot, line) -> str:
    """The side whose middle is nearest ``spot``."""
    def middle(pts):
        return sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)
    return min(line.sides, key=lambda s: math.dist(spot, middle(line.sides[s])))


def points(n: int, y: int = 0) -> list[tuple[int, int]]:
    return [(i * 10, y) for i in range(n)]


# -- choosing the side ---------------------------------------------------------
def test_the_side_with_the_widest_front_is_picked():
    edges = {"nw": points(20), "ne": points(8), "sw": points(9), "se": points(10)}
    assert plan.focus_sides(edges, RED, ALL, "side") == ["nw"]


def test_a_fixed_line_side_is_never_pushed_in_from():
    edges = {"nw": points(40), "ne": points(8), "sw": points(9), "se": points(10)}
    origins = dict(RED, nw="fixed line")
    assert plan.focus_sides(edges, origins, ALL, "side") == ["se"]
    assert plan.focus_sides(edges, {s: "fixed line" for s in ALL}, ALL, "side") is None


def test_spread_keeps_the_army_round_the_base():
    edges = {s: points(10) for s in ALL}
    assert plan.focus_sides(edges, RED, ALL, "spread") is None


def test_near_ties_are_picked_between_at_random():
    edges = {"nw": points(20), "ne": points(19), "sw": points(5), "se": points(5)}
    picks = {tuple(plan.focus_sides(edges, RED, ALL, "side", random.Random(seed))) for seed in range(30)}
    assert picks == {("nw",), ("ne",)}


def test_a_corner_is_two_neighbouring_sides():
    # nw and se have the most points, but they are opposite: no corner.
    edges = {"nw": points(20), "se": points(20), "ne": points(15), "sw": points(2)}
    pick = plan.focus_sides(edges, RED, ALL, "corner")
    assert sorted(pick) in (["ne", "nw"], ["ne", "se"])
    assert plan.focus_sides({"nw": points(9), "se": points(9)}, RED, ALL, "corner") is None


@pytest.mark.parametrize("name", ["war_base.png", "scout_860x672.webp", "th3_scout_rims.webp", "th2_battle.webp"])
def test_a_side_found_on_real_bases(name):
    line = redline.detect(fixture(name), Config().redline)
    pick = plan.focus_sides(line.sides, RED, ALL, "side")
    assert pick and len(line.sides[pick[0]]) >= Config().redline.min_side_points
    if name == "th3_scout_rims.webp":
        assert pick != ["sw"]  # no line found there


def test_the_push_spot_is_part_way_in_from_the_side():
    line = redline.detect(fixture("war_base.png"), Config().redline)
    spot = plan.push_spot(line.sides, line.center, ["ne"], 0.4)
    front = line.sides["ne"]
    fx, fy = sum(x for x, _ in front) / len(front), sum(y for _, y in front) / len(front)
    cx, cy = line.center
    assert side_of(spot, line.center) == "ne"
    assert math.hypot(spot[0] - fx, spot[1] - fy) == pytest.approx(0.4 * math.hypot(cx - fx, cy - fy), abs=2)


# -- in a battle ---------------------------------------------------------------
@pytest.fixture(autouse=True)
def _results_elsewhere(monkeypatch, tmp_path):
    """The simulated result screen never goes away: it is kept in a temporary folder, not screens/."""
    monkeypatch.setattr(attack, "RESULT_SCREENS", tmp_path / "results")


class CountingBattle(SimulatedBattle):
    """A bar whose cards show each unit that goes out plainly (a band per
    unit), as the game's own count does: the bot sees every batch land."""

    def draw(self, screen):
        super().draw(screen)
        for card in self.cards:
            if card["count"] > 0:
                top, bottom = CARD_TOP + 25, CARD_BOTTOM - 35  # the picture: not the count, badge or frame
                height = (bottom - top) * min(card["count"], 12) // 12
                cv2.rectangle(screen, (card["left"] + 10, bottom - height),
                              (card["left"] + CARD_W - 10, bottom), (110, 60, 10), -1)


def run(make_game, cards, for_stars, focus="side", spells="bat", delay=None, field=None, taps=None, war_map=False,
        quake_aim="path", funnel="off", push=True):
    battle = CountingBattle(cards) if field is None else CountingBattle(cards, field)
    line = redline.detect(battle_on(base_screen(), CountingBattle(cards)), Config().redline)
    times = []
    holder = {}

    def tap(x, y):
        before = len(battle.deployed)
        battle.tap(x, y)
        if taps is not None:
            taps.append((x, y, holder["game"].clock()))
        if len(battle.deployed) > before:
            times.append((battle.deployed[-1][0], holder["game"].clock()))

    def screen(device):
        # In timing scenarios the battle continues for 15 simulated seconds
        # after the hero lands. A visible Return Home ends ability watching.
        if taps is not None:
            deployed = next((t for kind, t in times if kind == "single"), None)
            if deployed is None or holder["game"].clock() < deployed + 15:
                frame = base_screen()
                battle.draw(frame)
                return frame
        return battle_on(base_screen(), battle)

    game, _ = make_game(screen, on_tap=tap)
    holder["game"] = game
    cfg = Config()
    cfg.attack.star_focus = focus
    cfg.attack.spells = spells
    cfg.attack.quake_aim = quake_aim
    cfg.attack.funnel = funnel
    if delay is not None:
        cfg.attack.star_spell_delay = delay
        cfg.human.enabled = False  # waits to the moment: the delay shows as it is
    attack.attack(game, cfg, for_stars=for_stars, war_map=war_map, push=push)
    return battle, times, line


def test_a_star_battle_goes_in_from_one_side(make_game):
    battle, _, line = run(make_game, [("troop", 8), ("troop", 12)], for_stars=True)
    drops = [p for _, p in battle.deployed]
    assert len(drops) == 20
    assert one_side(drops, line)
    assert all(0.97 < diamond_distance(p) < 1.15 for p in drops)  # still on the line


def test_farming_still_spreads_round_the_base(make_game):
    battle, _, line = run(make_game, [("troop", 8), ("troop", 12)], for_stars=False)
    assert sides_of([p for _, p in battle.deployed], line) == set(ALL)


def test_a_star_bonus_battle_keeps_the_farming_sides(make_game):
    """Fought to its end for the Star Bonus (or the Clan Games), but the side is
    the army's: no one-side push of its own."""
    battle, _, line = run(make_game, [("troop", 8), ("troop", 12)], for_stars=True, push=False)
    assert sides_of([p for _, p in battle.deployed], line) == set(ALL)


def test_spread_star_battles_play_as_before(make_game):
    battle, _, line = run(make_game, [("troop", 8), ("troop", 12)], for_stars=True, focus="spread")
    assert sides_of([p for _, p in battle.deployed], line) == set(ALL)


def test_spells_follow_the_push(make_game):
    battle, _, line = run(make_game, [("troop", 10), ("spell", 3)], for_stars=True, spells="all")
    troops = [p for k, p in battle.deployed if k == "troop"]
    spells = [p for k, p in battle.deployed if k == "spell"]
    assert spells, "no spell went out"
    side = one_side(troops, line)
    assert side and all(facing(p, line) == side for p in spells)  # over the push, not the middle
    assert all(diamond_distance(p) < 0.85 for p in spells)  # inside the base


def gap(times) -> float:
    """From the last troop out to the first spell out."""
    return min(t for k, t in times if k == "spell") - max(t for k, t in times if k == "troop")


def test_the_spells_wait_for_the_push(make_game):
    cards = [("troop", 10), ("spell", 3)]
    _, at_once, _ = run(make_game, cards, for_stars=True, spells="all", delay=0)
    _, held, _ = run(make_game, cards, for_stars=True, spells="all", delay=6)
    _, farming, _ = run(make_game, cards, for_stars=False, spells="all", delay=6)
    assert gap(held) - gap(at_once) == pytest.approx(6, abs=0.01)
    assert gap(farming) == pytest.approx(gap(at_once), abs=0.01)  # farming doesn't wait


def _quakes_are_the_spells(monkeypatch):
    """The simulated bar's spell cards are Earthquakes (it draws no pictures to tell them by)."""
    monkeypatch.setattr(attack, "quake_cards", lambda game, spells: list(spells))
    monkeypatch.setattr(attack, "_cards_like", lambda game, spells, name: [])  # (no Bat Spells)


@pytest.mark.parametrize("for_stars", [False, True])
def test_earthquakes_go_first_on_the_walls_where_the_army_goes_in(make_game, monkeypatch, for_stars):
    _quakes_are_the_spells(monkeypatch)
    battle, _, line = run(make_game, [("troop", 10), ("troop", 6), ("spell", 8)], for_stars=for_stars,
                          spells="earthquake")
    kinds = [k for k, _ in battle.deployed]
    quakes = [p for k, p in battle.deployed if k == "spell"]
    troops = [p for k, p in battle.deployed if k == "troop"]
    assert len(quakes) == 8 and len(troops) == 16
    assert kinds.index("troop") > max(i for i, k in enumerate(kinds) if k == "spell")  # every quake first
    side = one_side(troops, line)
    assert side, "the army didn't go in from one side"
    assert all(facing(p, line) == side for p in quakes)  # on the army's way in
    assert all(diamond_distance(p) < 0.85 for p in quakes)  # inside the base, on its walls
    by_depth = sorted(quakes, key=diamond_distance)
    assert diamond_distance(by_depth[-1]) - diamond_distance(by_depth[0]) > 0.15  # the outer walls, then deeper


def test_earthquakes_round_the_middle_still_go_after_the_troops(make_game, monkeypatch):
    _quakes_are_the_spells(monkeypatch)
    battle, _, line = run(make_game, [("troop", 8), ("troop", 12), ("spell", 8)], for_stars=False,
                          spells="earthquake", quake_aim="spots")
    kinds = [k for k, _ in battle.deployed]
    assert kinds.index("spell") > max(i for i, k in enumerate(kinds) if k == "troop")
    assert sides_of([p for k, p in battle.deployed if k == "troop"], line) == set(ALL)  # spread round, as before


class ScrollingBattle(CountingBattle):
    """A bar too long for the screen: a swipe moves it along (or back) as
    far as it goes, and only the cards wholly on show are drawn and tapped."""

    def __init__(self, cards, width: int):
        super().__init__(cards)
        for i, card in enumerate(self.cards):
            card["at"] = 20 + i * 104
        self.width, self.offset, self.swipes = width, 0, 0
        self.most = max(0, self.cards[-1]["at"] + CARD_W - (width - 10))
        self._place()

    def _place(self):
        for card in self.cards:
            left = card["at"] - self.offset
            card["left"] = left if left >= 0 and left + CARD_W <= self.width else -10_000  # (off the screen)

    def swipe(self, x1, y1, x2, y2, *rest):
        self.swipes += 1
        self.offset = min(self.most, self.offset + (x1 - x2)) if x1 > x2 else max(0, self.offset - (x2 - x1))
        self._place()

    def draw(self, screen):
        on_show = [c for c in self.cards if c["left"] >= 0]
        off = [c for c in self.cards if c["left"] < 0]
        self.cards = on_show
        try:
            super().draw(screen)
        finally:
            self.cards = sorted(on_show + off, key=lambda c: c["at"])


def test_earthquakes_on_the_last_screen_of_a_bar_that_scrolls_still_go_first(make_game, monkeypatch):
    # A big army: the Earthquakes are past the screen's edge at the start.
    _quakes_are_the_spells(monkeypatch)
    cards = [("troop", 2)] * 19 + [("spell", 8)]
    battle = ScrollingBattle(cards, 2000)
    line = redline.detect(battle_on(base_screen(), CountingBattle(cards[:2])), Config().redline)
    game, device = make_game(lambda d: battle_on(base_screen(), battle), on_tap=battle.tap)
    device.swipe = battle.swipe
    cfg = Config()
    cfg.attack.star_focus = "side"
    cfg.attack.spells = "earthquake"
    cfg.attack.quake_aim = "path"
    attack.attack(game, cfg, for_stars=True)
    kinds = [k for k, _ in battle.deployed]
    quakes = [p for k, p in battle.deployed if k == "spell"]
    troops = [p for k, p in battle.deployed if k == "troop"]
    assert len(quakes) == 8 and len(troops) == 38  # every card used, the Earthquakes too
    assert kinds.index("troop") > max(i for i, k in enumerate(kinds) if k == "spell")  # every quake first
    side = one_side(troops, line)
    assert side, "the army didn't go in from one side"
    assert all(facing(p, line) == side for p in quakes)  # on the army's way in, not random spots


def test_the_bar_goes_back_to_its_start_without_a_swipe_that_goes_nowhere(make_game, monkeypatch):
    # Each swipe back is counted: as many as went on, never one more to see that it stopped.
    _quakes_are_the_spells(monkeypatch)
    cards = [("troop", 2)] * 19 + [("spell", 8)]
    battle = ScrollingBattle(cards, 2000)
    moves = []
    real = attack.scroll_bar

    def scroll(game, cfg, forward=True):
        moved = real(game, cfg, forward)
        moves.append((forward, moved))
        return moved

    monkeypatch.setattr(attack, "scroll_bar", scroll)
    game, device = make_game(lambda d: battle_on(base_screen(), battle), on_tap=battle.tap)
    device.swipe = battle.swipe
    cfg = Config()
    cfg.attack.star_focus = "side"
    cfg.attack.spells = "earthquake"
    cfg.attack.quake_aim = "path"
    attack.attack(game, cfg, for_stars=True)
    back = [moved for forward, moved in moves if not forward]
    assert back and all(back), f"a swipe back went nowhere: {moves}"
    assert len([k for k, _ in battle.deployed if k == "spell"]) == 8


def test_too_few_earthquakes_leave_the_army_as_it_was(make_game, monkeypatch):
    _quakes_are_the_spells(monkeypatch)
    monkeypatch.setattr(attack, "read_count", lambda game, card, cfg: 2 if card.kind == "spell" else None)
    battle, _, line = run(make_game, [("troop", 8), ("troop", 12), ("spell", 2)], for_stars=False,
                          spells="earthquake")
    assert sides_of([p for k, p in battle.deployed if k == "troop"], line) == set(ALL)


def test_troops_open_a_funnel_at_each_end_of_the_way_in_first(make_game, monkeypatch):
    _quakes_are_the_spells(monkeypatch)
    battle, times, line = run(make_game, [("troop", 16), ("spell", 8)], for_stars=False, spells="earthquake",
                              delay=0, funnel="troops")
    troops = [p for k, p in battle.deployed if k == "troop"]
    kinds = [k for k, _ in battle.deployed]
    assert len(troops) == 16
    assert kinds.index("troop") > max(i for i, k in enumerate(kinds) if k == "spell")  # the quakes still first
    funnel, army = troops[:2 * attack.FUNNEL_TROOPS], troops[2 * attack.FUNNEL_TROOPS:]
    assert len({p for p in funnel}) >= 2 and max(math.dist(a, b) for a in funnel for b in funnel) > 100  # two ends
    side = one_side(troops, line)
    assert side, "the funnel and the army went in from different sides"
    mid = (sum(x for x, _ in army) / len(army), sum(y for _, y in army) / len(army))
    assert all(math.dist(p, mid) > 60 for p in funnel)  # the ends, either side of the army
    at = [t for k, t in times if k == "troop"]
    assert at[2 * attack.FUNNEL_TROOPS] - at[2 * attack.FUNNEL_TROOPS - 1] >= attack.FUNNEL_WAIT - 0.01  # they get at it


def test_heroes_open_the_funnel_and_the_troops_follow(make_game, monkeypatch):
    _quakes_are_the_spells(monkeypatch)
    battle, times, line = run(make_game, [("troop", 16), ("single", 1), ("single", 1), ("spell", 8)],
                              for_stars=False, spells="earthquake", delay=0, funnel="heroes")
    kinds = [k for k, _ in battle.deployed]
    heroes = [p for k, p in battle.deployed if k == "single"]
    assert len(heroes) == 2 and math.dist(*heroes) > 100  # one at each end
    assert max(i for i, k in enumerate(kinds) if k == "single") < kinds.index("troop")  # before the army
    assert one_side([p for k, p in battle.deployed if k != "spell"], line)


def test_the_funnel_ends_are_either_side_of_the_way_in():
    edges = {"ne": [(x, 100 + x // 2) for x in range(0, 860, 10)]}
    at = (430, 315)
    a, b = attack.funnel_ends(edges, ["ne"], at, 860)
    reach = attack.lootspots.FRONT_REACH * attack.FUNNEL_REACH
    assert abs(math.dist(a, at) - reach) < 15 and abs(math.dist(b, at) - reach) < 15
    assert (a[0] - at[0]) * (b[0] - at[0]) < 0  # one each way
    assert attack.funnel_ends({"ne": [(430, 315), (440, 320)]}, ["ne"], at, 860) is None  # a side too short


def test_war_and_ranked_battles_play_alike(make_game):
    # The same base, the same draws: a war battle (war_map) and a ranked one
    # tap the same spots, in the same order, at the same moments. The one
    # difference, the red line's ground check, changes nothing on a base
    # with open ground all round its line.
    cards = [("troop", 10), ("single", 1), ("single", 1), ("spell", 3)]
    war, ranked = [], []
    run(make_game, cards, for_stars=True, spells="all", taps=war, war_map=True)
    run(make_game, cards, for_stars=True, spells="all", taps=ranked, war_map=False)
    assert war and war == ranked


def test_star_focus_must_be_known(tmp_path):
    path = tmp_path / "farmbot.toml"
    path.write_text('[attack]\nstar_focus = "everywhere"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="star_focus"):
        load_config(path)


def test_the_heroes_go_in_with_the_army(make_game):
    battle, _, line = run(make_game, [("troop", 10), ("single", 1)], for_stars=True)
    troops = [p for k, p in battle.deployed if k == "troop"]
    [hero] = [p for k, p in battle.deployed if k == "single"]
    side = one_side(troops, line)
    assert side and one_side([*troops, hero], line) == side


def test_the_other_sides_come_in_only_once_the_side_is_refused(make_game, monkeypatch, caplog):
    # The game takes troops only on the upper half of the map: the sw side picked is refused.
    monkeypatch.setattr(attack.plan, "focus_sides", lambda *a, **k: ["sw"])
    with caplog.at_level("INFO"):
        battle, _, line = run(make_game, [("troop", 10)], for_stars=True, field=Rect(0, 60, 2000, 300))
    assert "bringing in" in caplog.text
    assert len(battle.deployed) == 10 and all(y < 360 for _, (x, y) in battle.deployed)


def test_the_spells_wait_doesnt_hold_the_abilities_back(make_game):
    cards = [("troop", 10), ("single", 1), ("spell", 3)]
    after = []
    for delay in (0, 6):
        taps = []
        battle, times, _ = run(make_game, cards, for_stars=True, spells="all", delay=delay, taps=taps)
        out = next(t for k, t in times if k == "single")
        left = next(c["left"] for c in battle.cards if c["kind"] == "single")
        after.append(next(t for x, y, t in taps
                          if left <= x <= left + CARD_W and CARD_TOP <= y <= CARD_BOTTOM and t > out) - out)
    assert after[1] == pytest.approx(after[0], abs=0.01)
    assert after[0] >= Config().attack.hero_ability_delay - 2  # (fired on its timer, not at once)


# -- what the bot knows of the army and the base ------------------------------
def test_the_push_faces_the_most_of_what_it_is_aimed_at():
    edges = {"nw": [(100, 100)], "ne": [(300, 100)], "sw": [(100, 300)], "se": [(300, 300)]}
    edges = {s: [(x + i, y) for i in range(10) for x, y in pts] for s, pts in edges.items()}
    ads = [(290, 290), (280, 310), (110, 110)]
    assert plan.focus_sides(edges, RED, ALL, "side", toward=ads) == ["se"]
    assert sorted(plan.focus_sides(edges, RED, ALL, "corner", toward=ads)) in (["ne", "se"], ["se", "sw"])
    assert plan.focus_sides(edges, dict(RED, se="fixed line"), ALL, "side", toward=ads) != ["se"]  # never a fixed line


def test_the_army_kind_goes_by_most_cards():
    def same(screen, card, picture):
        return card == picture
    assert plan.army_kind(None, ["edrag", "loon", "barb"], ["edrag", "loon"], ["barb"], same) == "air"
    assert plan.army_kind(None, ["edrag", "barb", "giant"], ["edrag"], ["barb", "giant"], same) == "ground"
    assert plan.army_kind(None, ["edrag", "barb"], ["edrag"], ["barb"], same) is None  # even: not known
    assert plan.army_kind(None, ["edrag"], [], [], same) is None  # no pictures
    # One Minion among walkers (no ground pictures) is no air army; most cards flying is
    assert plan.army_kind(None, ["minion", "barb", "giant"], ["minion"], [], same) is None
    assert plan.army_kind(None, ["edrag", "loon", "barb"], ["edrag", "loon"], [], same) == "air"


def _bar_860():
    """The troop bar as an 860x672 player's profile sets it."""
    import dataclasses
    return dataclasses.replace(Config().bar, band=[0, -130, 0, 110], card_width=90, edge_contrast=15)


AIR_TROOPS = ["dragon", "baby_dragon", "electro_dragon", "balloon", "minion", "lava_hound", "dragon_rider"]


def test_each_air_troop_card_is_known_by_its_own_picture_only():
    """An army of one of each air troop: each card matches its own picture
    and no other troop's."""
    from farmbot.armybar import card_is, find_cards
    screen = fixture("air_army_bar.png")
    pictures = {name: cv2.imread(f"templates/cards/air/{name}.png") for name in AIR_TROOPS}
    troops = [c for c in find_cards(screen, _bar_860()) if c.kind == "troop"]
    assert [[n for n, p in pictures.items() if card_is(screen, c, p)] for c in troops] == [[n] for n in AIR_TROOPS]


GROUND_TROOPS = {"ground_army_bar_1.png": ["barbarian", "giant", "wall_breaker", "wizard", "archer", "goblin",
                                           "pekka", "miner", "yeti", "electro_titan", "valkyrie"],
                 "ground_army_bar_2.png": ["witch", "bowler", "headhunter", "apprentice_warden", "hog_rider",
                                           "golem", "ice_golem", "druid"]}


def test_each_ground_troop_card_is_known_by_its_own_picture_only():
    """One of each ground troop (the bar in two screenfuls): each card matches
    its own picture and no other troop's, air or ground."""
    import glob
    import os
    from farmbot.armybar import card_is, find_cards
    pictures = {os.path.basename(p)[:-4]: cv2.imread(p)
                for p in glob.glob("templates/cards/ground/*.png") + glob.glob("templates/cards/air/*.png")}
    for name, names in GROUND_TROOPS.items():
        screen = fixture(name)
        troops = [c for c in find_cards(screen, _bar_860()) if c.kind == "troop"]
        assert [[n for n, p in pictures.items() if card_is(screen, c, p)] for c in troops] == [[n] for n in names]


def test_with_both_kinds_of_pictures_each_army_is_told_apart():
    import glob
    from farmbot.armybar import card_is, find_cards
    air = [cv2.imread(p) for p in glob.glob("templates/cards/air/*.png")]
    ground = [cv2.imread(p) for p in glob.glob("templates/cards/ground/*.png")]
    for name, kind in (("air_army_bar.png", "air"), ("ground_army_bar_1.png", "ground"),
                       ("ground_army_bar_2.png", "ground"), ("bar_scroll_0.webp", "ground"),
                       ("mumu_bar_counts.png", "ground")):
        screen = fixture(name)
        troops = [c for c in find_cards(screen, _bar_860()) if c.kind == "troop"]
        assert plan.army_kind(screen, troops, air, ground, card_is) == kind, name


def test_an_air_army_is_air_and_a_farming_army_with_a_few_fliers_is_not():
    import glob
    from farmbot.armybar import card_is, find_cards
    air = [cv2.imread(p) for p in glob.glob("templates/cards/air/*.png")]
    for name, kind in (("air_army_bar.png", "air"), ("bar_scroll_0.webp", None), ("mumu_bar_counts.png", None),
                       ("bar_barch_bob.webp", None)):
        screen = fixture(name)
        troops = [c for c in find_cards(screen, _bar_860()) if c.kind == "troop"]
        assert plan.army_kind(screen, troops, air, [], card_is) == kind, name


def test_the_electro_dragon_card_is_known_on_another_base():
    from farmbot.armybar import card_is, find_cards
    picture = cv2.imread("templates/cards/air/electro_dragon.png")
    for name in ("war_base.png", "scout_860x672.webp"):
        screen = fixture(name)
        cards = find_cards(screen, Config().bar)
        assert [card_is(screen, c, picture) for c in cards] == [True] + [False] * (len(cards) - 1)


def test_the_shipped_air_cards_know_the_electro_dragon_whatever_its_count():
    """The pictures stop below the "xN" count, so x1, x10 or x11 all match."""
    import glob
    from farmbot.armybar import card_is, find_cards
    pictures = [cv2.imread(p) for p in glob.glob("templates/cards/air/*.png")]
    assert pictures and all(p.shape[0] <= 30 for p in pictures)  # just the art below the count
    for name, left in (("scout.webp", 415), ("bar_scroll_1.webp", 225), ("war_base.png", 31)):
        screen = fixture(name)
        for card in find_cards(screen, Config().bar):
            assert any(card_is(screen, card, p) for p in pictures) == (card.left == left), (name, card.left)


def test_buildings_are_found_once_each_and_only_with_a_picture(tmp_path):
    from farmbot import buildings
    from farmbot.vision import TemplateLibrary, Vision
    screen = fixture("war_base.png")
    piece = screen[300:340, 420:460].copy()
    screen = screen.copy()
    screen[500:540, 700:740] = piece  # a second one, elsewhere
    folder = tmp_path / "buildings" / "air_defense"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "15.png"), piece)
    found = buildings.find(Vision(TemplateLibrary(str(tmp_path))), screen, "buildings/air_defense")
    assert sorted(found) == [(440, 320), (720, 520)]
    assert buildings.find(Vision(TemplateLibrary(str(tmp_path))), screen, "buildings/clan_castle") == []


def test_turned_air_defenses_are_found_at_their_own_likeness():
    # Their launchers turn: none of the four passes the usual 0.8, all four
    # pass 0.65 (with the pictures in templates/), and nothing else does.
    from farmbot import buildings
    from farmbot.vision import TemplateLibrary, Vision
    vision = Vision(TemplateLibrary("templates"))
    screen = fixture("air_defenses_4.webp")
    assert buildings.find(vision, screen, "buildings/air_defense") == []
    found = buildings.find(vision, screen, "buildings/air_defense", buildings.AIR_DEFENSE_LIKENESS)
    assert sorted(found) == [(355, 382), (478, 255), (568, 559), (770, 424)]


def side_middle(line, side):
    pts = line.sides[side]
    return round(sum(x for x, _ in pts) / len(pts)), round(sum(y for _, y in pts) / len(pts))


def test_an_air_army_goes_in_facing_the_air_defenses(make_game, monkeypatch):
    line = redline.detect(battle_on(base_screen(), CountingBattle([("troop", 1)])), Config().redline)
    for side in ("ne", "sw"):
        x, y = side_middle(line, side)
        ads = [((x + CX) // 2, (y + CY) // 2)]
        monkeypatch.setattr(attack, "read_army_and_base", lambda g, c, ads=ads: attack.BaseRead("air", air_defenses=ads))
        battle, _, line = run(make_game, [("troop", 8), ("troop", 12)], for_stars=True)
        assert one_side([p for _, p in battle.deployed], line) == side


def test_a_ground_army_sends_its_heroes_first(make_game, monkeypatch):
    monkeypatch.setattr(attack, "read_army_and_base", lambda g, c: attack.BaseRead("ground"))
    battle, times, line = run(make_game, [("troop", 10), ("single", 1)], for_stars=True, delay=0)
    kinds = [k for k, _ in battle.deployed]
    assert kinds[0] == "single" and kinds.count("troop") == 10
    first_troop = next(t for k, t in times if k == "troop")
    hero = next(t for k, t in times if k == "single")
    assert first_troop - hero >= Config().attack.star_ground_lead
    assert one_side([p for _, p in battle.deployed], line)  # all together still


def test_without_a_known_army_the_heroes_follow_the_troops(make_game):
    battle, _, _ = run(make_game, [("troop", 10), ("single", 1)], for_stars=True)
    assert [k for k, _ in battle.deployed][-1] == "single"


def test_a_lure_troop_pulls_the_clan_castle_first(make_game, monkeypatch):
    line = redline.detect(battle_on(base_screen(), CountingBattle([("troop", 1)])), Config().redline)
    x, y = side_middle(line, "sw")
    castle = ((x + CX) // 2, (y + CY) // 2)
    monkeypatch.setattr(attack, "read_army_and_base", lambda g, c: attack.BaseRead(
        lure=attack._bar_cards(g, c)[0], castle=castle))
    battle, times, line = run(make_game, [("troop", 6), ("troop", 10)], for_stars=True, delay=0)
    (_, first), (_, second) = battle.deployed[:2]
    assert near(first, line.sides["sw"])  # the lure: on the side nearest the castle...
    assert math.dist(first, castle) <= min(math.dist(p, castle) for p in line.sides["sw"]) + 10  # ...by it
    assert times[1][1] - times[0][1] >= Config().attack.star_lure_wait  # then a wait for its troops
    assert one_side([p for _, p in battle.deployed], line) == "sw"  # and the push comes in there
    assert len(battle.deployed) == 16


def test_no_lure_without_the_clan_castle(make_game, monkeypatch, caplog):
    from farmbot import buildings
    monkeypatch.setattr(attack.armybar, "card_is", lambda *a, **k: True)  # every card looks like the lure...
    monkeypatch.setattr(buildings, "find", lambda *a, **k: [])  # ...but no castle is found
    read = {}

    def spy(g, c, real=attack.read_army_and_base):
        has, get = g.vision.library.has, g.vision.library.get  # every card picture taught:
        monkeypatch.setattr(g.vision.library, "has", lambda name: name.startswith("cards/") or has(name))
        monkeypatch.setattr(g.vision.library, "get", lambda name: [("any", np.zeros((9, 9, 3), np.uint8))]
                            if name.startswith("cards/") else get(name))
        read["it"] = real(g, c)
        return read["it"]
    monkeypatch.setattr(attack, "read_army_and_base", spy)
    with caplog.at_level("INFO"):
        battle, times, _ = run(make_game, [("troop", 6)], for_stars=True, delay=0)
    assert read["it"].lure is None and read["it"].toward == []
    assert times[-1][1] - times[0][1] < Config().attack.star_lure_wait
    assert "the Clan Castle wasn't found" in caplog.text


def test_heroes_that_lead_fire_on_their_own_clock(make_game, monkeypatch):
    cards = [("troop", 10), ("single", 1)]
    after = []
    for kind in (None, "ground"):
        monkeypatch.setattr(attack, "read_army_and_base", lambda g, c, kind=kind: attack.BaseRead(kind))
        taps = []
        battle, times, _ = run(make_game, cards, for_stars=True, delay=0, taps=taps)
        out = next(t for k, t in times if k == "single")
        left = next(c["left"] for c in battle.cards if c["kind"] == "single")
        after.append(next(t for x, y, t in taps
                          if left <= x <= left + CARD_W and CARD_TOP <= y <= CARD_BOTTOM and t > out) - out)
    assert after[1] == pytest.approx(after[0], abs=0.5)  # not a whole troop deploy late
