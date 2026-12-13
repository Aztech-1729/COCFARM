"""Checks against real game screenshots in tests/fixtures (920 px tall)."""

import numpy as np

from farmbot import armybar, deployzone, redline
from farmbot.config import Config
from farmbot.geometry import Rect
from farmbot.text import SNOW

from conftest import fixture


def test_reads_available_loot(real_vision):
    screen, regions = fixture("scout.webp"), Config().regions
    read = {name: real_vision.read_number(screen, regions.rect(f"loot_{name}"), "fonts/loot") for name in ("gold", "elixir", "dark")}
    assert read == {"gold": 1_582_869, "elixir": 1_650_378, "dark": 9_409}


def test_reads_home_resources_at_another_size(real_vision):
    screen = fixture("home.webp")
    assert real_vision.read_number(screen, Rect(1680, 25, 130, 32), "fonts/loot") == 9_022_560
    assert real_vision.read_number(screen, Rect(1680, 78, 130, 32), "fonts/loot") == 22_598_371
    assert real_vision.read_number(screen, Rect(1715, 130, 95, 32), "fonts/loot") == 30_470


def test_troop_bar_cards():
    cards = armybar.find_cards(fixture("scout.webp"), Config().bar)
    assert [c.kind for c in cards] == ["troop"] * 3 + ["siege"] + ["single"] * 4 + ["spell"]
    widths = {c.right - c.left for c in cards}
    assert min(widths) >= 85 and max(widths) <= 105
    assert all(not armybar.is_spent(fixture("scout.webp"), c, Config().bar) for c in cards)


def test_buttons_are_found_on_their_screens(real_vision):
    expected = {
        "buttons/battle": "home.webp",
        "buttons/attack": "army.webp",
        "buttons/next": "scout.webp",
        "buttons/end_battle": "scout.webp",
    }
    for name, screen_file in expected.items():
        assert real_vision.find(fixture(screen_file), name), name
        for other in {"home.webp", "army.webp", "scout.webp", "battle_menu.webp"} - {screen_file}:
            assert real_vision.find(fixture(other), name) is None, (name, other)


def test_find_match_regular_button_is_leftmost(real_vision):
    matches = real_vision.find_all(fixture("battle_menu.webp"), "buttons/find_match")
    assert len(matches) == 2
    assert min(matches, key=lambda m: m.x).x < 500 < max(matches, key=lambda m: m.x).x


def test_faint_boundary_is_found_and_red_buildings_ignored():
    # Zoomed in, only the ends of the faint orange boundary are in view, at
    # the screen's left and right; the many red buildings in the middle
    # must not add points.
    line = redline.detect(fixture("scout.webp"), Config().redline)
    assert line is not None
    points = [p for pts in line.sides.values() for p in pts]
    assert len(points) >= 15
    assert all(x < 500 or x > 1500 for x, _ in points)


def test_deploy_ring_stays_off_ui_and_outside_buildings():
    cfg = Config().zone
    screen = fixture("scout.webp")
    zone = deployzone.detect(screen, cfg)
    assert zone is not None
    points = [p for pts in zone.sides.values() for p in pts]
    assert len(points) >= 30
    assert sum(1 for s in zone.sides.values() if s) >= 3
    h, w = screen.shape[:2]
    for values in cfg.exclude:
        r = Rect.from_list(values).resolve(w, h)
        assert not any(r.contains(p) for p in points), values
    hull = deployzone.building_area(screen, cfg)
    import cv2
    assert all(cv2.pointPolygonTest(hull, (float(x), float(y)), False) < 0 for x, y in points)
    assert np.isfinite(zone.center).all()


def test_reads_troop_counts_on_cards(real_vision):
    from farmbot.game import Game
    from farmbot.tasks.attack import read_count
    from farmbot.cli import StillDevice

    screen = fixture("scout.webp")
    game = Game(StillDevice(screen), real_vision)
    troops = [c for c in armybar.find_cards(screen, Config().bar) if c.kind == "troop"]
    assert [read_count(game, c, Config()) for c in troops] == [11, 1, 1]


def test_own_resources_with_the_default_regions(real_vision):
    from farmbot.game import Game
    from farmbot.tasks.search import Loot, own_resources

    class Still:
        def screenshot(self):
            return fixture("home.webp")

    assert own_resources(Game(Still(), real_vision), Config().regions) == Loot(9_022_560, 22_598_371, 30_470)


def test_reads_thin_ones_without_dropping_them(real_vision):
    # Loot panels of three bases (860x672 BlueStacks), stacked 140 px apart
    # and cropped from y=80: thin "1"s used to be dropped (241 953 → 24 953).
    screen = fixture("loot_ones.webp")
    expected = [(241_953, 256_833, 1_213), (204_607, 220_041, 3_213), (217_481, 218_219, 2_609)]
    for i, values in enumerate(expected):
        rows = [Rect(63, 12 + 140 * i + dy, 150, 34) for dy in (0, 42, 83)]
        assert tuple(real_vision.read_number(screen, r, "fonts/loot") for r in rows) == values


def test_faint_boundary_rings_a_whole_base():
    # 860x672 BlueStacks, the whole map in view: the faint orange line is
    # found on every side, and every point sits outside the base's buildings.
    # (Saved slightly lossy, which costs a few points on the thin line.)
    screen = fixture("scout_860x672.webp")
    line = redline.detect(screen, Config().redline)
    assert line is not None
    assert all(len(pts) >= 6 for pts in line.sides.values())
    cx, cy = line.center
    for x, y in (p for pts in line.sides.values() for p in pts):
        assert abs(x - cx) / 560 + abs(y - cy) / 330 > 0.65, (x, y)  # 1 = the map edge


def test_new_users_get_settings_that_work_on_the_standard_display(tmp_path):
    # A first run writes the starting profile; on a real 860 x 672 screen it
    # reads the loot and finds the troop bar with nothing else configured.
    from farmbot.config import ensure_config, load_config

    path = tmp_path / "farmbot.toml"
    assert ensure_config(path) and not ensure_config(path)
    cfg = load_config(path)
    from farmbot import standard
    assert (standard.WIDTH, standard.HEIGHT, standard.DPI) == (860, 672, 240)
    screen = fixture("scout_860x672.webp")
    from farmbot.text import Font
    from conftest import REPO_TEMPLATES

    font = Font.load(REPO_TEMPLATES / "fonts/loot")
    h, w = screen.shape[:2]
    loot = [font.read_number(screen, cfg.regions.rect(f"loot_{k}").resolve(w, h)) for k in ("gold", "elixir", "dark")]
    assert loot == [206_748, 153_157, 7_530]
    cards = armybar.find_cards(screen, cfg.bar)
    assert [c.kind for c in cards][:2] == ["troop", "siege"] and len(cards) >= 6


def test_the_rightmost_reward_is_picked(real_vision):
    from farmbot.tasks import village

    screen = fixture("pick_reward.webp")  # three cards: barrels, ghosts, sour elixir
    banner = real_vision.find(screen, "buttons/pick_reward")
    assert banner is not None
    cards = village.reward_cards(screen, banner.x, banner.y)
    assert len(cards) == 3
    x, y = cards[-1]
    assert 860 < x < 960 and 400 < y < 560  # the Sour Elixir card


def test_empty_slots_in_the_bar_are_not_cards():
    from farmbot.geometry import Rect

    screen = fixture("scout_bar.webp")  # 7 cards, then 4 dashed empty slots
    for left in (760, 858, 958, 1055):
        assert armybar.is_empty_slot(screen, Rect(left, 790, 90, 110))
    for left in (30, 119, 148, 252, 350, 448, 546, 657):  # troops, siege, heroes, spell (and a card seen off-centre)
        assert not armybar.is_empty_slot(screen, Rect(left, 790, 90, 110))


def test_every_card_is_found_without_boxes_straddling_a_gap():
    # The gap after the troop card is wider than between the others: a box
    # from the troop card's right edge into the siege card must lose to the
    # siege card itself, and the heroes with faint edges are still found.
    from farmbot.config import PROFILE, load_config

    cards = armybar.find_cards(fixture("scout_bar.webp"), load_config(PROFILE).bar)
    assert [c.kind for c in cards] == ["troop", "siege"] + ["single"] * 4 + ["spell"]  # heroes aren't siege
    for card, left in zip(cards, (30, 148, 252, 350, 448, 546, 657)):
        assert abs(card.left - left) <= 3 and 86 <= card.right - card.left <= 94


def test_a_gold_framed_reward_card_is_still_a_card(real_vision):
    from farmbot.tasks import village

    screen = fixture("pick_reward_gold.webp")  # the left card has a gold frame
    banner = real_vision.find(screen, "buttons/pick_reward")
    cards = village.reward_cards(screen, banner.x, banner.y)
    assert [round(x, -1) for x, _ in cards] == [270, 590, 910]


def test_the_100_percent_reward_under_the_victory_ribbon_is_found_and_read(real_vision):
    # The 100% popup: a smaller banner under the Victory ribbon, the cards just below it
    # (live, 12 Dec 2026: no card was taken). Left "Full!", the right one gold and recommended.
    from farmbot.tasks import village

    screen = fixture("pick_reward_victory.webp")
    banner = real_vision.find(screen, "buttons/pick_reward")
    assert banner is not None
    cards = village.reward_cards(screen, banner.x, banner.y)
    assert [round(x, -1) for x, _ in cards] == [590, 910]
    assert all(320 < y < 700 for _, y in cards)
    assert village.recommended_card(screen, cards, banner.y) == 1


def test_a_full_scrolling_bar_is_read_screen_by_screen():
    # A big army: 20 troops, a grey event troop, a red super troop, a siege
    # machine, 4 heroes and 2 spells, over three screenfuls of the bar.
    from farmbot.config import PROFILE, load_config

    bar = load_config(PROFILE).bar
    kinds = [[c.kind for c in armybar.find_cards(fixture(f"bar_scroll_{i}.webp"), bar)] for i in range(3)]
    assert kinds[0] == ["troop"] * 11  # the grey event troop first
    assert kinds[1] == ["troop"] * 10 + ["siege"]  # the red super troop and the golem, whose edges are faint
    assert kinds[2] == ["troop"] * 4 + ["siege"] + ["single"] * 4 + ["spell"] * 2  # troops, siege, heroes, spells


def test_the_bar_scrolling_is_told_from_cards_changing():
    import cv2

    from farmbot.config import PROFILE, load_config
    from farmbot.tasks.attack import bar_scrolled

    band = Rect.from_list(load_config(PROFILE).bar.band).resolve(1177, 920)

    def strip(screen):
        return cv2.cvtColor(screen[band.y + band.h // 2:band.y + band.h], cv2.COLOR_BGR2GRAY)

    screens = [fixture(f"bar_scroll_{i}.webp") for i in range(3)]
    assert bar_scrolled(strip(screens[0]), strip(screens[1])) and bar_scrolled(strip(screens[1]), strip(screens[2]))
    end = strip(screens[2])
    assert not bar_scrolled(end, end)  # the end of the bar: nothing more
    used = screens[2].copy()
    used[band.y:band.y + band.h, 540:930] = (used[band.y:band.y + band.h, 540:930] * 0.4).astype(np.uint8)
    assert not bar_scrolled(end, strip(used))  # heroes placed, cards greyed: still the same place


def test_reads_the_builder_bases_see_through_bars(real_vision):
    # The builder base's bars show the map through them, and the edge of
    # their fill is a thin bright line: neither is a digit.
    for name, elixir in (("bb_bars_fill_edge.png", 1_440_499), ("bb_bars_map_behind.png", 1_200_499)):
        bars = fixture(name)  # the top right corner of a 1177 x 920 screen, from x 880
        assert real_vision.read_number(bars, Rect(962 - 880, 78, 150, 32), "fonts/loot") == elixir


def test_counts_the_builder_heros_full_ability_bars():
    import numpy as np
    from farmbot.config import BuilderConfig
    from farmbot.tasks.builder import hero_charges
    cfg = BuilderConfig(hero_x=68, card_y=830)  # MuMu, 1177 x 920
    for full in range(4):
        screen = np.zeros((920, 1177, 3), np.uint8)
        screen[640:920, 0:420] = fixture(f"bb_hero_charge_{full}.png")  # the bottom left corner
        assert hero_charges(screen, cfg) == full


def test_gravestones_are_found_and_none_once_cleared(real_vision):
    from farmbot.game import Game, T
    from farmbot.tasks.village import COLLECTOR_THRESHOLD

    from conftest import FakeClock, FakeDevice, fixture

    for name, count in (("home_gravestones.png", 10), ("home_no_gravestones.png", 0)):
        screen = fixture(name)
        game = Game(FakeDevice(lambda d: screen), real_vision, sleep=FakeClock().sleep, clock=FakeClock())
        game.refresh()
        assert len(game.find_all(T.GRAVESTONE, threshold=COLLECTOR_THRESHOLD)) == count, name


def test_reads_every_digit_on_the_troop_cards(real_vision):
    # MuMu at 1177 wide, the bar only: x68 used to read as 50, x7 as 2.
    from farmbot.game import Game
    from farmbot.tasks.attack import read_count
    from farmbot.cli import StillDevice

    cfg = Config()
    cfg.bar.band, cfg.bar.card_width, cfg.bar.edge_contrast = [0, -130, 0, 110], 90, 15  # as set for this MuMu
    for name, counts in (("mumu_bar_counts.png", [28, 8, 9, 7, 2, 4, 5, 14, 2, 1, 1]),
                         ("mumu_bar_counts2.png", [28, 8, 10, 10, 2, 2, 3, 10, 2, 1, 1])):
        screen = fixture(name)
        game = Game(StillDevice(screen), real_vision)
        troops = [c for c in armybar.find_cards(screen, cfg.bar) if c.kind == "troop"]
        assert [read_count(game, c, cfg) for c in troops] == counts, name


def test_a_six_on_a_spell_card_reads_six_not_eight(real_vision):
    # The spell cards' "6" is smaller than the troops' (the one 6 the font had): it read as the
    # 8 of its size (7 Dec: Earthquake x6 logged as x8; BOB's Invisibility x6 too).
    from farmbot.game import Game
    from farmbot.tasks.attack import read_count
    from farmbot.cli import StillDevice

    cfg = Config()
    cfg.bar.band, cfg.bar.card_width, cfg.bar.edge_contrast = [0, -130, 0, 110], 90, 15  # as set for this MuMu
    for name, counts in (("lightning_other_frame_bar.png", [6, 1, 1, 1, 1]),
                         ("walk_champion_lime_bob.webp", [5, 6])):
        screen = fixture(name)
        game = Game(StillDevice(screen), real_vision)
        spells = [c for c in armybar.find_cards(screen, cfg.bar) if c.kind == "spell"]
        assert [read_count(game, c, cfg) for c in spells][-len(counts):] == counts, name


def test_a_hero_placed_on_an_earlier_screen_is_not_tapped_again():
    # MuMu, a bar three screens long: on the second the siege card (with its
    # own bit of green) and two heroes wait; on the third, the Minion Prince
    # placed before still shows at the left edge, with its health bar.
    from farmbot.tasks.attack import _out_already

    cfg = Config()
    cfg.bar.band, cfg.bar.card_width, cfg.bar.edge_contrast = [0, -130, 0, 110], 90, 15
    # LDPlayer: the trees of the village behind the bar are green over the
    # Royal Champion's card, which isn't a health bar: she still goes out.
    for name, out in (("mumu_heroes_waiting.png", [False, False, False]), ("mumu_hero_out_at_edge.png", [True]),
                      ("ld_heroes_over_trees.png", [False] * 5)):
        screen = fixture(name)
        singles = [c for c in armybar.find_cards(screen, cfg.bar) if c.kind in ("single", "siege")]
        assert [_out_already(screen, c) for c in singles] == out, name


def test_loot_digits_touching_over_trees_are_read(real_vision):
    # LDPlayer: over the trees behind it, the 8 and 2 of 820 369 run into
    # one piece, and the base was skipped as unreadable.
    screen = fixture("ld_loot_digits_touching.png")
    rows = [Rect(63, y, 150, 34) for y in (92, 134, 175)]  # where the numbers are on 860 x 672
    assert [real_vision.read_number(screen, r, "fonts/loot") for r in rows] == [820_369, 737_211, 8_218]


def test_loot_over_snow_is_read(real_vision):
    # LDPlayer: a snowy base's bluish-white snow passes for the digits'
    # white and joins them; read again without its blue, they come apart.
    screen = fixture("ld_loot_over_snow.png")
    rows = [Rect(63, y, 150, 34) for y in (92, 134, 175)]
    # (the dark elixir reads even so: the snow beside it, as tall as the
    # region, no longer sets the digits' height)
    assert [real_vision.read_number(screen, r, "fonts/loot") for r in rows] == [None, 824_716, 10_342]
    assert [real_vision.read_number(screen, r, "fonts/loot", SNOW) for r in rows] == [1_179_798, 824_716, 10_342]


def test_a_bright_line_behind_the_loot_does_not_set_the_digits_height(real_vision):
    # LDPlayer: a wall's thin bright edge behind the gold ran taller than
    # the digits, so they were all dropped as too short and the line alone
    # read as a 1.
    screen = fixture("ld_loot_line_56.png")
    rows = [Rect(63, y, 150, 34) for y in (92, 134, 175)]
    assert [real_vision.read_number(screen, r, "fonts/loot") for r in rows] == [1_808_067, 1_808_067, 22_310]
    # And one beside the 5 of 557 005 had the base skipped as unreadable.
    assert real_vision.read_number(fixture("ld_loot_line_50.png"), rows[0], "fonts/loot") == 557_005



def test_reads_the_storage_box_of_november_2026(real_vision):
    # Light, wider and with more rows than before: "Max:" is looked for, and its row read.
    from farmbot.config import NEW_OWN_REGIONS
    from farmbot.game import Game, T
    from farmbot.tasks import search

    regions = Config().regions
    for key, value in NEW_OWN_REGIONS.items():  # the starting profile's, for this 1177 px wide screen
        setattr(regions, key, value)
    for name, kind, held in (("storage_box_gold.webp", "gold", 21_000_000),
                             ("storage_box_elixir.webp", "elixir", 21_000_000)):
        class Still:
            def screenshot(self, screen=fixture(name)):
                return screen

        game = Game(Still(), real_vision, reference_height=920)
        game.refresh()
        where = search._max_region(game, regions, kind)
        label = min(game.find_all(T.STORAGE_MAX, region=where), key=lambda m: m.y)
        number = search._max_number_region(label, where)
        assert real_vision.read_number(game._current(), number, T.LOOT_FONT, search.MAX_STYLE) == held, name


def test_the_light_storage_box_is_closed_by_a_tap_on_it(real_vision):
    # November 2026's light box stays open on a second tap on its bar (seen
    # as a double tap on each bar): it's told from the dark, see-through one
    # (closed from the bar; a tap on it reaches what's under it) by its light.
    from farmbot.config import NEW_OWN_REGIONS
    from farmbot.game import Game, T
    from farmbot.tasks import search

    regions = Config().regions
    for key, value in NEW_OWN_REGIONS.items():
        setattr(regions, key, value)
    for name, kind in (("storage_box_gold.webp", "gold"), ("storage_box_elixir.webp", "elixir")):
        screen = fixture(name)

        class Still:
            def screenshot(self, screen=screen):
                return screen

        game = Game(Still(), real_vision, reference_height=920)
        game.refresh()
        label = min(game.find_all(T.STORAGE_MAX, region=search._max_region(game, regions, kind)), key=lambda m: m.y)
        assert search._light_box(game, label), name
        dark = (game.screen.astype("float32") * 0.35).astype("uint8")  # the see-through box over the village
        game.screen[:] = dark
        assert not search._light_box(game, label), name
