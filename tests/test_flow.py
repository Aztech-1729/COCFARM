import copy
import math
import random
import itertools
import pytest

from farmbot import screens as screen_check
from farmbot.bot import STARTUP_TIMEOUT, Bot
from farmbot.config import PROFILE, Config, dump_config, load_config
from farmbot.device import AdbDevice, DeviceError
from farmbot.form import apply_form, form_values, parse_amount, validate
from farmbot.geometry import Rect
from farmbot.tasks import attack, search

from conftest import MAX_LABEL, SimulatedBattle, blank_screen, draw_button, draw_loot, draw_number, paste

NEXT_AT = (1700, 620)  # top-left of the next button on fake scouting screens


def scout_screen(loot, battle: SimulatedBattle | None = None):
    screen = blank_screen()
    draw_button(screen, "buttons/next", *NEXT_AT)
    draw_loot(screen, *loot)
    if battle:
        battle.draw(screen)
    return screen


def near(tap, x, y, tolerance=15):
    return abs(tap[0] - x) < tolerance and abs(tap[1] - y) < tolerance


def next_presses(device):
    return sum(1 for t in device.taps if near(t, NEXT_AT[0] + 30, NEXT_AT[1] + 20))


# ---------------------------------------------------------------- search
def test_search_skips_poor_bases(make_game):
    bases = [(120_000, 90_000, 0), (200_000, 250_000, 500), (450_000, 380_000, 2_000)]
    game, device = make_game(lambda d: scout_screen(bases[min(next_presses(d), len(bases) - 1)]))
    seen = []
    loot = search.search(game, Config().search, Config().regions, lambda loot, ok: seen.append((loot, ok)))
    assert loot == search.Loot(450_000, 380_000, 2_000)
    assert next_presses(device) == 2
    assert [ok for _, ok in seen] == [False, False, True]


def test_search_detects_stuck_screen(make_game):
    game, _ = make_game(lambda d: scout_screen((1_000, 1_000, 0)))
    with pytest.raises(search.SearchError, match="stuck"):
        search.search(game, Config().search, Config().regions)


def test_match_any():
    criteria = Config().search
    loot = search.Loot(500_000, 0, 0)
    assert not search.is_worth_attacking(loot, criteria)
    criteria.match_any = True
    assert search.is_worth_attacking(loot, criteria)


# ---------------------------------------------------------------- attack
def test_attack_deploys_every_card_until_empty(make_game):
    battle = SimulatedBattle([("troop", 11), ("troop", 1), ("single", 1), ("single", 1), ("spell", 3)])

    def screens(device):
        screen = scout_screen((1, 1), battle)
        draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    game, device = make_game(screens, on_tap=battle.tap)
    cfg = Config()
    cfg.attack.spells = "all"  # these drawn spell cards aren't Bat Spells
    attack.attack(game, cfg)
    assert [c["count"] for c in battle.cards] == [0, 0, 0, 0, 0]
    kinds = [k for k, _ in battle.deployed]
    assert kinds.count("troop") == 12 and kinds.count("single") == 2 and kinds.count("spell") == 3
    # Army first, then heroes/siege, then spells.
    assert kinds == ["troop"] * 12 + ["single"] * 2 + ["spell"] * 3


class RefusingBattle(SimulatedBattle):
    """Heroes the game refuses: ``refusals[i]`` field taps for card i are ignored."""

    def __init__(self, cards, refusals):
        super().__init__(cards)
        self.refusals = dict(refusals)

    def tap(self, x, y):
        on_card = any(c["left"] <= x <= c["left"] + 94 and 765 <= y <= 870 for c in self.cards)
        if not on_card and self.refusals.get(self.selected, 0) > 0 and self.field.contains((x, y)):
            self.refusals[self.selected] -= 1
            return
        super().tap(x, y)


def test_heroes_are_checked_and_retried_until_placed(make_game, caplog):
    # Hero 1 is refused twice before it goes down; hero 2 never does.
    battle = RefusingBattle([("troop", 3), ("single", 1), ("single", 1)], {1: 2, 2: 99})

    def screens(device):
        screen = scout_screen((1, 1), battle)
        # The battle ends after the placed hero's ability, not while its
        # deployment is still being retried.
        if activated:
            draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    activated = []

    def tap(x, y):
        hero = battle.cards[1]
        if not hero["count"] and hero["left"] <= x <= hero["left"] + 94 and 765 <= y <= 870:
            activated.append((x, y))
        battle.tap(x, y)

    game, device = make_game(screens, on_tap=tap)
    with caplog.at_level("INFO"):
        attack.attack(game, Config())
    assert [c["count"] for c in battle.cards] == [0, 0, 1]
    assert "Placed 1 of 2 hero/siege/Clan Castle card(s)" in caplog.text
    assert len(activated) == 1
    assert "Activated 1 hero ability(s)" in caplog.text


def test_refused_points_switch_to_the_fixed_lines(make_game):
    # The game only accepts drops in the top strip, where the fixed lines run.
    battle = SimulatedBattle([("troop", 6)], field=Rect(0, 60, 2000, 40))
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    cfg = Config()
    cfg.attack.deploy_lines = {side: [300, 80, 1700, 80] for side in cfg.attack.deploy_lines}
    detected = iter([(1000, 500)] * 1000)  # always refused
    fixed = attack.cycle_points(attack.fixed_lines(game.size[0], cfg), cfg.attack.sides)
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], detected, cfg, fixed)
    assert battle.cards[0]["count"] == 0


def test_spells_land_over_the_base_and_troops_on_the_edge(make_game):
    battle = SimulatedBattle([("troop", 8), ("spell", 4)])
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    cfg = Config()
    cfg.attack.spells = "all"
    cfg.attack.battle_timeout = 1
    with pytest.raises(RuntimeError, match="return-home"):
        attack.attack(game, cfg)  # no return-home button on this fake screen
    lines = cfg.attack.deploy_lines
    edge_ys = [y for line in lines.values() for y in (line[1], line[3])]
    troop_pts = [p for k, p in battle.deployed if k == "troop"]
    spell_pts = [p for k, p in battle.deployed if k == "spell"]
    centre_x = sum(x for line in lines.values() for x in (line[0], line[2])) / 8
    centre_y = sum(edge_ys) / 8
    def dist(p):
        return abs(p[0] - centre_x) + abs(p[1] - centre_y)
    assert max(map(dist, spell_pts)) < min(map(dist, troop_pts))


def test_spells_go_on_one_spot_at_once_or_spread(make_game):
    def spell_spots(placement):
        battle = SimulatedBattle([("troop", 4), ("spell", 5)])

        def screens(device):
            screen = scout_screen((1, 1), battle)
            draw_button(screen, "buttons/return_home", 900, 300)
            return screen

        game, _ = make_game(screens, on_tap=battle.tap)
        cfg = Config()
        cfg.attack.spell_placement = placement
        cfg.attack.spells = "all"
        attack.attack(game, cfg)
        assert battle.cards[1]["count"] == 0
        return [p for k, p in battle.deployed if k == "spell"]

    together = spell_spots("together")
    xs, ys = [x for x, _ in together], [y for _, y in together]
    assert max(xs) - min(xs) <= 8 and max(ys) - min(ys) <= 8  # one spot (taps jitter a little)
    spread = spell_spots("spread")
    assert max(x for x, _ in spread) - min(x for x, _ in spread) > 50


def test_heroes_go_down_in_one_quick_pass(make_game):
    battle = SimulatedBattle([("troop", 2), ("single", 1), ("single", 1), ("single", 1)])
    shots = {"n": 0}

    def screens(device):
        shots["n"] += 1
        screen = scout_screen((1, 1), battle)
        draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    game, _ = make_game(screens, on_tap=battle.tap)
    cards = attack.armybar.find_cards(game.refresh(), Config().bar)
    singles = [c for c in cards if c.kind == "single"]
    start, shots["n"] = game.clock(), 0
    cfg = Config()
    cfg.human.enabled = False
    placed = attack.place_singles(game, singles, iter([(1000, 300)] * 50), cfg)
    assert len(placed) == 3 and [c["count"] for c in battle.cards[1:]] == [0, 0, 0]
    assert shots["n"] <= 2 and game.clock() - start < 1.5  # one check for all three, not one each


class RedArea:
    """The field, less a red area round the base: taps within ``reach`` of its centre are refused."""

    def __init__(self, center, reach):
        self.center, self.reach = center, reach

    def contains(self, point):
        return math.hypot(point[0] - self.center[0], point[1] - self.center[1]) > self.reach


def test_a_refused_hero_steps_out_from_the_base(make_game):
    # 30 Nov: hero points on the guessed building ring fell inside the red line
    # ("You cannot deploy troops on the red area!"); the next point round the
    # sides was refused too, and a hero went in up to 8 s late.
    def run(step):
        battle = SimulatedBattle([("troop", 2), ("single", 1)])
        battle.field = RedArea((600, 400), 150)
        game, _ = make_game(lambda device: scout_screen((1, 1), battle), on_tap=battle.tap)
        cards = attack.armybar.find_cards(game.refresh(), Config().bar)
        singles = [c for c in cards if c.kind == "single"]
        cfg = Config()
        cfg.human.enabled = False
        cfg.attack.hero_step_out = step
        points = attack.cycle_points({"nw": [(500, 300)], "se": [(700, 500)]}, ["nw", "se"])
        return attack.place_singles(game, singles, points, cfg), battle

    placed, battle = run(40)
    assert len(placed) == 1
    (x, y), = [p for k, p in battle.deployed if k == "single"]
    assert x < 500 and y < 300  # out along the nw point's own line, not off round the sides
    placed, battle = run(0)  # (the old way: round the sides, all inside the red area)
    assert placed == [] and not battle.deployed


def test_heroes_go_down_one_by_one_when_human_like(make_game):
    # Human-like: a beat before the first and a gap between each, still a
    # single check for the lot, and every hero down.
    battle = SimulatedBattle([("troop", 2), ("single", 1), ("single", 1), ("single", 1)])
    shots = {"n": 0}

    def screens(device):
        shots["n"] += 1
        screen = scout_screen((1, 1), battle)
        draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    game, _ = make_game(screens, on_tap=battle.tap)
    game.rng = random.Random(3)
    cards = attack.armybar.find_cards(game.refresh(), Config().bar)
    singles = [c for c in cards if c.kind == "single"]
    start, shots["n"] = game.clock(), 0
    tapped = {}
    placed = attack.place_singles(game, singles, iter([(1000, 300)] * 50), Config(), tapped=tapped)
    assert len(placed) == 3 and [c["count"] for c in battle.cards[1:]] == [0, 0, 0]
    assert shots["n"] <= 2 and 1.0 < game.clock() - start < 6
    # When each went down, for the walk's Spirit Fox clock: after the beat, one after another.
    times = sorted(tapped[id(c)] for c in singles)
    assert start + 0.3 < times[0] < times[1] < times[2] <= game.clock()


def test_attack_gives_up_on_a_card_that_will_not_deploy(make_game):
    battle = SimulatedBattle([("troop", 5)], field=Rect(0, 0, 1, 1))  # every point rejected

    def screens(device):
        screen = scout_screen((1, 1), battle)
        draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    game, device = make_game(screens, on_tap=battle.tap)
    attack.attack(game, Config())
    assert battle.cards[0]["count"] == 5
    # Each side's points tried once (refused sides are dropped), then two
    # stalled batches on the last, for the detected and the fixed points.
    assert len(device.taps) < 100


def test_screens_are_scaled_and_taps_mapped_back(make_game):
    import cv2

    battle = SimulatedBattle([("troop", 3)])
    taps = []

    def big_screen(device):
        screen = scout_screen((1, 1), battle)
        draw_button(screen, "buttons/return_home", 900, 300)
        return cv2.resize(screen, (3000, 1380))  # a 1.5x device

    def on_tap(x, y):
        taps.append((x, y))
        battle.tap(round(x / 1.5), round(y / 1.5))

    game, _ = make_game(big_screen, on_tap=on_tap, ui_scale=0)  # the UI scale worked out, as the bot does
    attack.attack(game, Config())
    assert battle.cards[0]["count"] == 0
    assert max(y for _, y in taps) > 920  # device coordinates, not reference ones


# ---------------------------------------------------------------- full cycle
def test_bot_runs_one_full_cycle(make_game, tmp_path):
    battle = SimulatedBattle([("troop", 4), ("single", 1)])
    state = {"screen": "home"}

    def on_tap(x, y):
        s = state["screen"]
        if s == "home" and near((x, y), 230, 420):
            state["screen"] = "menu"
        elif s == "menu" and near((x, y), 230, 520):
            state["screen"] = "army"
        elif s == "menu" and near((x, y), 730, 520):
            state["screen"] = "ranked"  # the wrong find-a-match button
        elif s == "army" and near((x, y), 1630, 820):
            state["screen"] = "scout"
        elif s == "scout":
            battle.tap(x, y)

    def screens(device):
        s = state["screen"]
        screen = blank_screen()
        if s == "home":
            draw_button(screen, "buttons/battle", 200, 400)
        elif s == "menu":
            draw_button(screen, "buttons/find_match", 200, 500)
            draw_button(screen, "buttons/find_match", 700, 500)
        elif s == "army":
            draw_button(screen, "buttons/attack", 1600, 800)
        elif s == "scout":
            screen = scout_screen((600_000, 600_000), battle)
            draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    game, device = make_game(screens, on_tap=on_tap)
    cfg = Config()
    cfg.bot.max_attacks = 1
    cfg.bot.history = str(tmp_path / "attacks.csv")
    statuses, bases = [], []
    bot = Bot(game, cfg, on_status=statuses.append, on_base=lambda loot, ok: bases.append(ok))
    bot.run()
    assert bot.attacks == 1
    assert state["screen"] == "scout"
    assert [c["count"] for c in battle.cards] == [0, 0]
    assert bases == [True]
    assert "Attack 1 done" in statuses
    rows = (tmp_path / "attacks.csv").read_text().splitlines()
    assert rows[0].startswith("time,target_gold") and ",600000,600000," in rows[1]


def test_gains_are_measured_from_the_resource_bar(make_game, tmp_path):
    from datetime import datetime

    from farmbot.history import AttackRecord
    from farmbot.tasks.search import Loot

    resources = {"gold": 10_000, "elixir": 20_000, "dark": 500}  # fits the synthetic font

    def home(device):
        screen = blank_screen()
        draw_number(screen, resources["gold"], 1685, 26)
        draw_number(screen, resources["elixir"], 1685, 79)
        draw_number(screen, resources["dark"], 1720, 131)
        return screen

    cfg = Config()
    cfg.bot.history = str(tmp_path / "attacks.csv")
    game, _ = make_game(home)
    seen, records = [], []
    bot = Bot(game, cfg, on_resources=seen.append, on_attack=records.append)
    before = bot.read_resources()
    assert before == Loot(10_000, 20_000, 500)

    bot._pending = AttackRecord(datetime(2026, 1, 1, 12), Loot(40_000, 50_000, 0), before)
    resources.update(gold=45_000, elixir=62_000, dark=500)
    bot.maintain_village()
    assert bot.gained == Loot(35_000, 42_000, 0)
    assert records[0].gained == Loot(35_000, 42_000, 0) and bot._pending is None
    assert seen[-1] == Loot(45_000, 62_000, 500)
    row = (tmp_path / "attacks.csv").read_text().splitlines()[1]
    assert row == "2026-01-01T12:00:00,40000,50000,0,10000,20000,500,35000,42000,0,,,,"  # (searches, stars, damage, account)


def test_an_attack_left_unread_is_not_measured_on_the_next_account(make_game, tmp_path):
    # Its gain wasn't read before the game switched to another account: that
    # one's storages less this one's "before" would be millions "gained", less
    # than nothing, in the window and the history.
    from datetime import datetime

    from farmbot.history import AttackRecord
    from farmbot.tasks.search import Loot

    def home(device):
        screen = blank_screen()
        draw_number(screen, 2_000, 1685, 26)  # (the next account's storages)
        draw_number(screen, 3_000, 1685, 79)
        draw_number(screen, 100, 1720, 131)
        return screen

    cfg = Config()
    cfg.bot.history = str(tmp_path / "attacks.csv")
    cfg.profiles.active = "Max"  # (now)
    game, _ = make_game(home)
    records = []
    bot = Bot(game, cfg, on_attack=records.append)
    bot._pending = AttackRecord(datetime(2026, 1, 1, 12), Loot(40_000, 50_000, 0), Loot(60_000, 70_000, 900),
                                account="Ava")
    bot.maintain_village()
    assert bot._pending is None and records[0].gained is None and bot.gained == Loot(0, 0, 0)
    assert records[0].account == "Ava"  # (still logged: the attack happened)

    bot._pending = AttackRecord(datetime(2026, 1, 1, 13), Loot(40_000, 50_000, 0), Loot(1_000, 1_000, 100),
                                account="Max")  # the same account: measured as ever
    bot.maintain_village()
    assert records[1].gained == Loot(1_000, 2_000, 0)


# ---------------------------------------------------------------- config & GUI form
def test_config_file_overrides(tmp_path):
    path = tmp_path / "farmbot.toml"
    path.write_text('[search]\nmin_gold = 5\n[attack]\nsides = ["ne"]\n')
    cfg = load_config(path)
    assert cfg.search.min_gold == 5 and cfg.attack.sides == ["ne"]
    assert cfg.search.min_elixir == Config().search.min_elixir


def test_config_rejects_typos(tmp_path):
    path = tmp_path / "farmbot.toml"
    path.write_text("[search]\nmin_glod = 5\n")
    with pytest.raises(ValueError, match="search.min_glod"):
        load_config(path)


def test_config_round_trips(tmp_path):
    cfg = Config()
    cfg.search.min_dark = 1234
    cfg.attack.sides = ["sw"]
    path = tmp_path / "farmbot.toml"
    path.write_text(dump_config(cfg))
    assert load_config(path) == cfg


def test_parse_amount():
    assert parse_amount("1,500,000") == 1_500_000
    assert parse_amount("1 500 000") == 1_500_000
    assert parse_amount("300k") == 300_000
    assert parse_amount("1.5m") == 1_500_000
    assert parse_amount("") == 0
    with pytest.raises(ValueError):
        parse_amount("lots")


def test_gui_form_updates_config_in_place():
    cfg = Config()
    form = form_values(cfg)
    form.update({"search.min_gold": "800k", "search.min_elixir": "1,000,000", "search.match_any": True,
                 "attack.sides": ["se", "sw"], "attack.waves": "2", "attack.troop_speed": "9",
                 "schedule.enabled": True, "schedule.active_hours": [8, 9, 10]})
    search_obj = cfg.search
    apply_form(cfg, form)
    assert cfg.search is search_obj  # a running bot holds this object
    assert (cfg.search.min_gold, cfg.search.min_elixir, cfg.search.match_any) == (800_000, 1_000_000, True)
    assert cfg.attack.sides == ["sw", "se"] and cfg.attack.waves == 2 and cfg.attack.troop_speed == 9
    assert cfg.schedule.active_hours == [8, 9, 10]


def test_loot_share_is_shown_as_a_percentage():
    cfg = Config()
    form = form_values(cfg)
    assert form["attack.end_at_loot_share"] == "90"
    form["attack.end_at_loot_share"] = "75%"
    apply_form(cfg, form)
    assert cfg.attack.end_at_loot_share == 0.75
    form["attack.end_at_loot_share"] = "120"
    assert "attack.end_at_loot_share" in validate(form)[1]


def test_gui_form_reports_errors_per_field():
    form = form_values(Config())
    form.update({"attack.sides": [], "attack.waves": "5", "search.min_gold": "lots", "attack.no_loot_seconds": "x"})
    _, errors = validate(form)
    assert set(errors) == {"attack.sides", "attack.waves", "search.min_gold", "attack.no_loot_seconds"}
    with pytest.raises(ValueError):
        apply_form(Config(), form)


def test_every_setting_shown_in_the_gui_round_trips():
    cfg = Config()
    values, errors = validate(form_values(cfg))
    assert not errors
    apply_form(cfg, form_values(cfg))
    # (What to give, never picked, is saved as it's shown: by Clan Castle level, the default.)
    assert cfg.clan.donate_by == "level"
    cfg.clan.donate_by = ""
    assert cfg == Config()
    cfg.clan.donate_by = "level"
    saved = copy.deepcopy(cfg)
    apply_form(cfg, form_values(cfg))
    assert cfg == saved


def test_adb_commands():
    calls = []
    device = AdbDevice("127.0.0.1:5555", runner=lambda cmd: calls.append(cmd) or b"")
    device.tap(10, 20)
    device.swipe(1, 2, 3, 4, 500)
    device.stop_app("pkg")
    assert calls == [
        ["adb", "-s", "127.0.0.1:5555", "shell", "input", "tap", "10", "20"],
        ["adb", "-s", "127.0.0.1:5555", "shell", "input", "swipe", "1", "2", "3", "4", "500"],
        ["adb", "-s", "127.0.0.1:5555", "shell", "am", "force-stop", "pkg"],
    ]


# ---------------------------------------------------------------- new options
def test_waves_split_troops_by_card_count(make_game, monkeypatch):
    battle = SimulatedBattle([("troop", 9)])

    def screens(device):
        screen = scout_screen((1, 1), battle)
        draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    game, _ = make_game(screens, on_tap=battle.tap)
    monkeypatch.setattr(attack, "read_count", lambda game, card, cfg: battle.cards[0]["count"])
    cfg = Config()
    cfg.attack.waves = 3
    cfg.human.enabled = False  # an even split, on the exact wave delay
    deployed_per_wave = []
    real_wait = game.wait

    def wait(seconds, **kw):
        if seconds == cfg.attack.wave_delay:
            deployed_per_wave.append(len(battle.deployed))
        real_wait(seconds, **kw)

    game.wait = wait
    attack.attack(game, cfg)
    assert deployed_per_wave == [3, 6]  # 9 troops over 3 waves
    assert battle.cards[0]["count"] == 0


def test_battle_ends_early_when_loot_stops_dropping(make_game):
    state = {"ended": False}

    def screens(device):
        screen = scout_screen((50_000, 40_000))
        draw_button(screen, "buttons/end_battle", 100, 700)
        if state["ended"] and not state.get("home"):
            draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    def on_tap(x, y):
        if near((x, y), 130, 720):
            state["ended"] = True
        if state["ended"] and near((x, y), 930, 320):
            state["home"] = True  # Return Home takes the game home

    game, _ = make_game(screens, on_tap=on_tap)
    cfg = Config()
    cfg.attack.no_loot_seconds = 10
    start = game.clock()
    attack.finish_battle(game, cfg)
    assert state["ended"]
    assert 10 <= game.clock() - start < 30


def test_battle_ends_once_most_of_the_reported_loot_is_taken(make_game):
    state = {"ended": False, "screens": 0}

    def screens(device):
        # The loot left drops by 100k a screen from 500k/500k; a misread
        # (more loot than before) on the way must be ignored.
        state["screens"] += 1
        left = max(500_000 - 100_000 * state["screens"], 20_000)
        screen = scout_screen((900_000, 900_000) if state["screens"] == 2 else (left, left))
        draw_button(screen, "buttons/end_battle", 100, 700)
        if state["ended"] and not state.get("home"):
            draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    def on_tap(x, y):
        if near((x, y), 130, 720):
            state["ended"] = True
        if state["ended"] and near((x, y), 930, 320):
            state["home"] = True  # Return Home takes the game home

    game, _ = make_game(screens, on_tap=on_tap)
    cfg = Config()
    cfg.attack.no_loot_seconds = 60
    start = game.clock()
    attack.finish_battle(game, cfg, target=search.Loot(500_000, 500_000, 0))
    assert state["ended"]
    assert game.clock() - start < 30  # well before the loot stalls


def test_a_battle_for_stars_is_not_ended_by_the_loot_rules(make_game):
    # A war, Star Bonus or Clan Games battle: the loot stalls at once and the
    # storages would be full, yet only the longer star time limit ends it.
    state = {"ended": False}

    def screens(device):
        screen = scout_screen((50_000, 40_000))
        draw_button(screen, "buttons/end_battle", 100, 700)
        if state["ended"] and not state.get("home"):
            draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    def on_tap(x, y):
        if near((x, y), 130, 720):
            state["ended"] = True
        if state["ended"] and near((x, y), 930, 320):
            state["home"] = True

    game, _ = make_game(screens, on_tap=on_tap)
    cfg = Config()
    cfg.attack.no_loot_seconds, cfg.attack.battle_timeout = 10, 30
    start = game.clock()
    attack.finish_battle(game, cfg, target=search.Loot(60_000, 60_000, 0), room={"gold": 1, "elixir": 1},
                         for_stars=True)
    assert state["ended"]
    assert game.clock() - start >= attack.STAR_BATTLE


def test_a_battle_for_stars_that_ends_by_itself_is_left_to(make_game):
    # Its result shows on its own (all destroyed, troops gone): End Battle is never tapped.
    taps = []

    def screens(device):
        screen = scout_screen((50_000, 40_000))
        if game.clock() - start >= 100:
            draw_button(screen, "buttons/return_home", 900, 300)
        else:
            draw_button(screen, "buttons/end_battle", 100, 700)
        return screen

    game, _ = make_game(screens, on_tap=lambda x, y: taps.append((x, y)))
    cfg = Config()
    cfg.attack.no_loot_seconds = 10
    start = game.clock()
    attack.finish_battle(game, cfg, target=search.Loot(60_000, 60_000, 0), for_stars=True)
    assert not any(near(t, 130, 720) for t in taps)
    assert 100 <= game.clock() - start < attack.STAR_BATTLE


def test_unreadable_base_is_skipped(make_game):
    def screens(device):
        if next_presses(device) == 0:  # loot hidden: can't be read
            screen = blank_screen()
            draw_button(screen, "buttons/next", *NEXT_AT)
            return screen
        return scout_screen((450_000, 380_000, 2_000))

    game, device = make_game(screens)
    assert search.search(game, Config().search, Config().regions) == search.Loot(450_000, 380_000, 2_000)
    assert next_presses(device) == 1


def test_speed_settings_map_to_delays():
    cfg = Config().attack
    cfg.troop_speed, cfg.wave_speed = 9, 1
    fast_taps, slow_waves = cfg.tap_delay, cfg.wave_delay
    cfg.troop_speed, cfg.wave_speed = 1, 9
    assert fast_taps < cfg.tap_delay and slow_waves > cfg.wave_delay


def _bot(make_game, screens, cfg, when):
    from datetime import datetime

    game, device = make_game(screens)
    return Bot(game, cfg, now=lambda: datetime(2026, 1, 1, *when)), device


def test_schedule_pauses_outside_active_hours(make_game):
    cfg = Config()
    cfg.schedule.enabled = True
    cfg.schedule.active_hours = [20, 21, 22]
    bot, _ = _bot(make_game, lambda d: blank_screen(), cfg, (9, 30))
    assert bot.pause_reason() == "outside active hours (resumes 20:00)"
    bot, _ = _bot(make_game, lambda d: blank_screen(), cfg, (21, 0))
    assert bot.pause_reason() is None
    cfg.schedule.daily_attacks_min, cfg.schedule.daily_attacks_max = 2, 4
    bot.attacks_today = 1
    assert bot.pause_reason() is None
    limit = bot.daily_limit()
    assert 2 <= limit <= 4 and bot.daily_limit() == limit  # picked once a day
    bot.attacks_today = limit
    assert "daily limit" in bot.pause_reason()


def test_older_settings_files_keep_their_daily_limit(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farmbot.toml"
    path.write_text("[schedule]\ndaily_attack_limit = 40\n", encoding="utf-8")
    sched = load_config(path).schedule
    assert (sched.daily_attacks_min, sched.daily_attacks_max) == (40, 40)


def test_maintain_only_never_searches(make_game):
    cfg = Config()
    cfg.search.maintain_only = True
    def home(device):
        screen = blank_screen()
        draw_button(screen, "buttons/battle", 200, 400)
        return screen

    bot, device = _bot(make_game, home, cfg, (12, 0))
    assert bot.cycle() is False
    assert device.taps == []


def test_low_gold_skips_searching(make_game):
    def home(device):
        screen = blank_screen()
        draw_number(screen, 12_000, 1685, 26)  # own gold, top right
        draw_button(screen, "buttons/battle", 200, 400)
        return screen

    cfg = Config()
    cfg.storage.gold, cfg.storage.read = 5_000_000, False  # set by hand: nothing to read
    cfg.search.min_own_gold_share = 0.01  # 50 000
    statuses = []
    bot, device = _bot(make_game, home, cfg, (12, 0))
    bot._on_status = statuses.append
    assert bot.cycle() is False
    assert any("12,000 gold is below 50,000" in s for s in statuses)
    assert device.taps == []


def _storage_screens(readable=True, sizes=(300_000, 400_000), box="see-through"):
    """A home village whose gold (299 000 of 300 000) and elixir (5 000 of
    400 000) bars open their "Max:" box when tapped. ``box``: "see-through"
    (the old dark box, still the builder base's: its bar again closes it, and
    a tap on it reaches what's under it, counted in ``opened["under"]``) or
    "light" (the home village's since November 2026: its bar again leaves it
    open, a tap on it closes it)."""
    opened = {"box": None, "under": 0}

    def on_tap(x, y):
        for kind, bar in (("gold", (1745, 41)), ("elixir", (1745, 94))):
            if near((x, y), *bar):
                if opened["box"] == kind and box == "light":
                    return
                opened["box"] = None if opened["box"] == kind else kind
                return
        if opened["box"] is not None and 1600 <= x <= 2000 and 60 <= y <= 180:  # on the open box
            if box == "light":
                opened["box"] = None
            else:
                opened["under"] += 1  # (the builder base's boat: the bot sailed home)

    def home(device):
        screen = blank_screen()
        draw_button(screen, "buttons/battle", 40, 820)  # the home village (sizes are read only there)
        draw_number(screen, 299_000, 1685, 26)  # own gold, top right
        if opened["box"] != "gold":  # the gold box covers the elixir bar
            draw_number(screen, 5_000, 1685, 79)  # own elixir
        for kind, top, most in (("gold", 74, sizes[0]), ("elixir", 127, sizes[1])):
            if opened["box"] == kind and readable:
                paste(screen, MAX_LABEL, 1650, top + 6)  # "Max: 300 000" under the bar
                draw_number(screen, most, 1700, top)
        return screen

    return home, on_tap, opened


def test_what_the_storages_hold_is_read_once_a_day_and_says_when_full(make_game):
    from datetime import datetime

    home, on_tap, opened = _storage_screens()
    game, device = make_game(home, on_tap)
    day = {"now": datetime(2026, 1, 1, 9)}
    bot = Bot(game, Config(), now=lambda: day["now"])
    bot.read_storage_max()
    assert bot.config.storage.of("home") == {"gold": 300_000, "elixir": 400_000}
    assert opened["box"] is None  # closed again
    assert bot.full_storages() == {"gold"}
    taps = len(device.taps)
    bot.read_storage_max()
    assert len(device.taps) == taps  # once a day
    day["now"] = datetime(2026, 1, 2, 9)
    bot.read_storage_max()
    assert len(device.taps) > taps


@pytest.mark.parametrize("box", ["see-through", "light"])
def test_the_storage_box_is_closed_without_tapping_through_it(make_game, box):
    home, on_tap, opened = _storage_screens(box=box)
    game, _ = make_game(home, on_tap)
    bot = Bot(game, Config())
    bot.read_storage_max()
    assert bot.config.storage.of("home") == {"gold": 300_000, "elixir": 400_000}
    assert opened["box"] is None  # closed again
    assert opened["under"] == 0  # nothing under a see-through box was tapped


def test_storage_sizes_read_today_are_not_read_again_by_a_new_start_unless_cleared(make_game):
    from datetime import datetime

    home, on_tap, _ = _storage_screens()
    game, device = make_game(home, on_tap)
    config = Config()
    now = lambda: datetime(2026, 1, 1, 9)
    Bot(game, config, now=now).read_storage_max()
    assert config.storage.read_on == "2026-01-01"
    taps = len(device.taps)
    Bot(game, config, now=now).read_storage_max()  # Stop, then Start again: same settings, new bot
    assert len(device.taps) == taps
    config.storage.gold = config.storage.elixir = config.storage.dark = 0  # Clear (switching accounts)
    Bot(game, config, now=now).read_storage_max()
    assert len(device.taps) > taps
    assert config.storage.of("home") == {"gold": 300_000, "elixir": 400_000}


def test_a_storage_size_smaller_than_what_it_holds_is_not_believed(make_game):
    # Misread (numbers read at the wrong place, say): gold would always be
    # full, and a share of it to keep would be nothing.
    home, on_tap, _ = _storage_screens(sizes=(1_000, 400_000))  # 299 000 gold in a "1 000" storage
    game, device = make_game(home, on_tap)
    config = Config()
    Bot(game, config).read_storage_max()
    assert config.storage.of("home") == {"elixir": 400_000}
    # A storage can hold more than its size, though (rewards go in over it):
    # a round size not far under what's in it is believed.
    home, on_tap, _ = _storage_screens(sizes=(250_000, 400_000))  # 299 000 gold in a 250 000 storage
    game, device = make_game(home, on_tap)
    config = Config()
    Bot(game, config).read_storage_max()
    assert config.storage.of("home") == {"gold": 250_000, "elixir": 400_000}


def test_home_storage_sizes_are_not_read_outside_the_home_village(make_game):
    # Away from it (the builder base, whose third bar is gems: tapping it
    # opens the Shop), nothing is tapped.
    game, device = make_game(lambda d: blank_screen())
    Bot(game, Config()).read_storage_max()
    assert device.taps == []


def test_an_unread_storage_size_is_tried_again_a_few_times_a_day(make_game):
    from datetime import datetime

    home, on_tap, _ = _storage_screens(readable=False)
    game, device = make_game(home, on_tap)
    bot = Bot(game, Config(), now=lambda: datetime(2026, 1, 1, 9))
    counts = []
    for _ in range(5):
        bot.read_storage_max()
        counts.append(len(device.taps))
    assert counts[0] < counts[1] < counts[2] == counts[3] == counts[4]  # three tries, then not today
    assert bot.config.storage.of("home") == {}
    assert bot.full_storages() == set()  # nothing is full while the sizes aren't known


def test_bot_leaves_a_battle_left_open_by_an_error(make_game):
    state = {"screen": "scout"}

    def on_tap(x, y):
        if state["screen"] == "scout" and near((x, y), 130, 820):
            state["screen"] = "confirm"
        elif state["screen"] == "confirm" and near((x, y), 1030, 520):
            state["screen"] = "result"
        elif state["screen"] == "result" and near((x, y), 930, 720):
            state["screen"] = "home"

    def screens(device):
        screen = blank_screen()
        if state["screen"] == "scout":
            draw_button(screen, "buttons/end_battle", 100, 800)
        elif state["screen"] == "confirm":
            draw_button(screen, "buttons/okay", 1000, 500)
        elif state["screen"] == "result":
            draw_button(screen, "buttons/return_home", 900, 700)
        else:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    cfg = Config()
    cfg.search.maintain_only = True
    game, _ = make_game(screens, on_tap=on_tap)
    Bot(game, cfg).cycle()
    assert state["screen"] == "home"


def test_history_totals_for_a_day(tmp_path):
    from datetime import date, datetime

    from farmbot import history
    from farmbot.history import AttackRecord
    from farmbot.tasks.search import Loot

    path = tmp_path / "attacks.csv"
    assert history.totals_for(path, date(2026, 1, 1)) == (0, Loot(0, 0, 0))
    history.append(path, AttackRecord(datetime(2026, 1, 1, 9), Loot(1, 1, 1), Loot(0, 0, 0), Loot(100, 200, 3)))
    history.append(path, AttackRecord(datetime(2026, 1, 1, 10), Loot(1, 1, 1), None))  # gain unknown
    history.append(path, AttackRecord(datetime(2026, 1, 2, 9), Loot(1, 1, 1), Loot(0, 0, 0), Loot(-5, 5, 0)))
    assert history.totals_for(path, date(2026, 1, 1)) == (2, Loot(100, 200, 3))
    assert history.totals_for(path, date(2026, 1, 2)) == (1, Loot(-5, 5, 0))


def test_battle_is_left_by_closing_the_game_without_the_pictures(make_game, template_root):
    (template_root / "buttons/return_home.png").unlink()
    game, device = make_game(lambda d: scout_screen((50_000, 40_000)))
    cfg = Config()
    cfg.attack.no_loot_seconds = 10
    attack.finish_battle(game, cfg)
    assert device.stopped == [cfg.device.package] and device.taps == []


def test_starting_the_game_waits_for_the_home_village(make_game):
    state = {"loaded_at": None}

    def screens(device):
        screen = blank_screen()
        if device.started and game.clock() - state["loaded_at"] >= 30:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    game, device = make_game(screens)
    device.package = "com.android.launcher"
    state["loaded_at"] = game.clock()
    bot = Bot(game, Config())
    start = game.clock()
    bot.ensure_game_running()
    assert device.started == [Config().device.package]
    assert 30 <= game.clock() - start < 40  # not a fixed 20 s, not the full 90 s


def test_starting_in_the_builder_base_sails_home(make_game):
    """The game opens where it was left; a home-village run sails back first."""
    state = {"home": False}

    def screens(device):
        screen = blank_screen()
        if not device.started:
            return screen
        if state["home"]:
            draw_button(screen, "buttons/battle", 200, 400)
        else:
            draw_button(screen, "builder/battle", 40, 820)
            draw_button(screen, "builder/builder_boat", 900, 300)
        return screen

    def on_tap(x, y):
        if near((x, y), 930, 320):
            state["home"] = True

    game, device = make_game(screens, on_tap=on_tap)
    device.package = "com.android.launcher"
    cfg = Config()
    cfg.search.maintain_only = True
    cfg.bot.collect_resources = cfg.bot.collect_loot_cart = False
    cfg.clan.request_troops = cfg.clan.donate = False
    bot = Bot(game, cfg)
    start = game.clock()
    bot.cycle()
    assert game.clock() - start < STARTUP_WAIT  # didn't wait out the home-village timeout
    assert state["home"]


STARTUP_WAIT = 60


def test_failed_round_saves_the_screen(make_game, tmp_path):
    from datetime import datetime

    cfg = Config()
    cfg.bot.max_attacks = 1
    cfg.bot.error_screens = str(tmp_path / "errors")
    game, _ = make_game(lambda d: blank_screen())  # nothing known on screen: the round fails
    bot = Bot(game, cfg, now=lambda: datetime(2026, 1, 1, 12, 0, 0))
    bot.errors = 0
    calls = {"n": 0}
    original = game.wait

    def wait(seconds, **kw):  # stop after the first failed round
        calls["n"] += 1
        if calls["n"] > 3 + screen_check.SETTLE_STEPS:
            game.stop_event.set()
        original(seconds, **kw)

    game.wait = wait
    bot.run()
    assert (tmp_path / "errors/20260101-120000.png").exists()


def test_only_the_newest_error_screens_are_kept(make_game, tmp_path, monkeypatch):
    from datetime import datetime

    import farmbot.bot as bot_module

    monkeypatch.setattr(bot_module, "ERROR_SCREENS_KEPT", 3)
    folder = tmp_path / "errors"
    folder.mkdir()
    for name in ("20260101-000001.png", "20260101-000002.png", "20260101-000003.png", "mine.png"):
        (folder / name).write_bytes(b"x")
    cfg = Config()
    cfg.bot.error_screens = str(folder)
    game, _ = make_game(lambda d: blank_screen())
    game.refresh()
    bot = Bot(game, cfg, now=lambda: datetime(2026, 1, 2, 12, 0, 0))
    bot._save_error_screen()
    assert sorted(p.name for p in folder.iterdir()) == [
        "20260101-000002.png", "20260101-000003.png", "20260102-120000.png", "mine.png"]  # not the bot's: kept


def test_saving_keeps_comments_and_only_changes_what_changed(tmp_path):
    from farmbot.config import save_config

    path = tmp_path / "farmbot.toml"
    original = ("[device]\nui_scale = 1.0\n\n[bar]\n# My capture is soft.\nedge_contrast = 15\n\n"
                "[attack.deploy_lines]\nnw = [102, 397, 574, 77]\nne = [598, 77, 1077, 409]\n"
                "sw = [98, 421, 258, 646]\nse = [786, 675, 1091, 457]\n")
    path.write_text(original, encoding="utf-8", newline="\n")
    cfg = load_config(path)
    save_config(cfg, path)
    assert path.read_bytes() == original.encode()  # nothing changed, nothing rewritten
    cfg.bar.edge_contrast = 20
    cfg.search.min_gold = 450_000
    cfg.attack.deploy_lines["nw"] = [1, 2, 3, 4]
    save_config(cfg, path)
    text = path.read_text(encoding="utf-8")
    assert "# My capture is soft.\nedge_contrast = 20" in text
    assert "nw = [1, 2, 3, 4]" in text and "[search]\nmin_gold = 450000" in text
    assert load_config(path) == cfg


def test_collecting_taps_one_bubble_of_each_kind(template_root, make_game):
    # One tap on a full-collector bubble empties every collector of its kind.
    import cv2

    from conftest import patch
    from farmbot.tasks import village

    for kind, seed in (("gold", 21), ("elixir", 22), ("dark", 23)):
        (template_root / "collectors").mkdir(exist_ok=True)
        cv2.imwrite(str(template_root / "collectors" / f"{kind}.png"), patch(seed))

    def screen(device):
        s = blank_screen()
        s[300:340, 100:160] = patch(21)  # two full gold mines
        s[300:340, 600:660] = patch(21)
        s[500:540, 900:960] = patch(23)  # one dark drill; no elixir bubble
        return s

    game, device = make_game(screen)
    assert village.collect_resources(game) == ["gold", "dark"]
    assert len(device.taps) == 2
    assert village.collect_resources(game, ("elixir",)) == []


def test_loot_cart_is_tapped_then_collected(template_root, make_game):
    import cv2

    from conftest import patch
    from farmbot.tasks import village

    cv2.imwrite(str(template_root / "buttons" / "loot_cart.png"), patch(31, 44, 15))
    cv2.imwrite(str(template_root / "buttons" / "loot_cart_collect.png"), patch(32, 72, 21))
    state = {"selected": False}

    def screen(device):
        s = blank_screen()
        s[300:315, 100:144] = patch(31, 44, 15)  # "Collect" label over the cart
        if state["selected"]:
            s[770:791, 560:632] = patch(32, 72, 21)  # the Collect button
        return s

    def on_tap(x, y):
        if near((x, y), 122, 307 + 28):  # the cart, under its label
            state["selected"] = True

    game, device = make_game(screen, on_tap=on_tap)
    assert village.collect_loot_cart(game)
    assert near(device.taps[-1], 596, 780)


def test_the_walls_upgrade_question_is_accepted_whichever_window_shows(make_game):
    # After Upgrade More (even when the Add Wall buttons weren't seen) the
    # game asks "Upgrade Walls?" with Okay, not the one-wall Confirm window.
    from farmbot.tasks.village import _confirm_walls

    def screen(device):
        s = blank_screen()
        if not device.taps:
            draw_button(s, "buttons/okay", 1000, 500)
        return s

    game, device = make_game(screen)
    assert _confirm_walls(game)
    assert near(device.taps[0], 1030, 520)
    game, device = make_game(lambda d: blank_screen())
    assert not _confirm_walls(game)  # nothing to accept: not pressed blind


def test_walls_spend_only_what_is_spare_and_prefer_the_bigger_surplus():
    import numpy as np

    from farmbot.tasks.village import cost_kind, wall_budget

    keep = {"gold": 5_000_000, "elixir": 5_000_000}
    assert wall_budget("both", search.Loot(6_000_000, 9_000_000, 0), keep) == ["elixir", "gold"]
    assert wall_budget("both", search.Loot(4_000_000, 4_000_000, 0), keep) == []
    assert wall_budget("gold", search.Loot(6_000_000, 9_000_000, 0), keep) == ["gold"]
    # Elixir's storage size isn't known, so how much to keep isn't either: none goes.
    assert wall_budget("both", search.Loot(6_000_000, 9_000_000, 0), {"gold": 5_000_000}) == ["gold"]

    screen = np.zeros((200, 300, 3), np.uint8)
    screen[90:110, 120:140] = (40, 200, 240)  # BGR gold coin, 30 right / 50 up of the button text
    screen[90:110, 220:240] = (220, 60, 220)  # pink elixir drop
    assert cost_kind(screen, 100, 150) == "gold"
    assert cost_kind(screen, 200, 150) == "elixir"


def _bars_screen(full: set[str]):
    """A home screen whose gold and elixir are full for the kinds in
    ``full``, with storages of :func:`_sized` (default [regions] positions
    on a 2000-wide screen)."""
    s = blank_screen()
    draw_button(s, "buttons/battle", 200, 400)
    draw_number(s, 300_000 if "gold" in full else 100_000, 1685, 26)
    draw_number(s, 400_000 if "elixir" in full else 5_000, 1685, 79)
    return s


def _sized(cfg: Config) -> Config:
    """``cfg`` with its storage sizes set by hand (not read in the game)."""
    cfg.storage.gold, cfg.storage.elixir, cfg.storage.read = 300_000, 400_000, False
    return cfg


def test_full_storages_go_by_what_they_hold(make_game):
    game, _ = make_game(lambda d: _bars_screen({"gold"}))
    assert Bot(game, _sized(Config())).full_storages() == {"gold"}
    assert Bot(game, Config()).full_storages() == set()  # sizes not known: never full


def test_bot_stops_once_every_chosen_storage_is_full(make_game):
    game, device = make_game(lambda d: _bars_screen({"gold"}))
    cfg = _sized(Config())
    cfg.bot.stop_when_full = ["gold", "elixir"]  # elixir isn't full: keeps going
    bot = Bot(game, cfg)
    bot.config.search.maintain_only = True
    bot.cycle()
    assert not bot.storage_full
    cfg.bot.stop_when_full = ["gold"]
    cfg.search.maintain_only = False  # (attacking: with it off, full storages don't stop the bot)
    statuses = []
    bot = Bot(game, cfg, on_status=statuses.append)
    bot.run()  # returns instead of farming forever
    assert bot.storage_full and bot.attacks == 0
    assert "Stopped: storage full (gold)" in statuses


@pytest.mark.parametrize("mode", ["home", "auto"])
def test_with_attacking_off_full_storages_and_targets_dont_stop_it(make_game, mode):
    game, _ = make_game(lambda d: _bars_screen({"gold"}))
    cfg = _sized(Config())
    cfg.search.maintain_only = True  # donating only
    cfg.bot.mode, cfg.bot.stop_when_full, cfg.bot.stop_at_gold = mode, ["gold"], 1
    bot = Bot(game, cfg)
    assert bot.cycle() is False
    assert not bot.storage_full and bot.playing() == "home"  # no stop, and no switch to the builder base


def test_auto_switch_moves_to_the_builder_base_once_storage_is_full(make_game, monkeypatch):
    game, _ = make_game(lambda d: _bars_screen({"gold"}))
    cfg = _sized(Config())
    cfg.bot.mode = "auto"
    cfg.bot.stop_when_full = ["gold"]
    statuses, sent = [], []
    bot = Bot(game, cfg, on_status=statuses.append)
    monkeypatch.setattr(bot.notifier, "send", lambda title, text="", *a, **k: sent.append(text))
    assert bot.playing() == "home"
    assert bot.cycle() is False  # home village: storage full, so no attack...
    assert not bot.storage_full and bot.playing() == "builder"  # ...and no stop
    assert "Storage full: switching to the builder base" in statuses and "builder base" in sent[0]
    builder_rounds = []
    monkeypatch.setattr(bot, "builder_cycle", lambda: builder_rounds.append(1) or True)
    assert bot.cycle() and builder_rounds  # the next round is a builder battle


def test_auto_switch_can_start_in_the_builder_base_and_stops_when_both_are_full(make_game, monkeypatch):
    game, _ = make_game(lambda d: _bars_screen({"gold"}))
    cfg = Config()
    cfg.storage.builder_gold, cfg.storage.builder_elixir, cfg.storage.builder_read = 300_000, 400_000, False
    cfg.bot.mode, cfg.bot.auto_first = "auto", "builder"
    cfg.bot.stop_when_full = ["gold", "dark"]  # the builder base has no dark elixir: gold alone counts there
    statuses = []
    bot = Bot(game, cfg, on_status=statuses.append)
    monkeypatch.setattr(screen_check, "settle", lambda g, steps=None: screen_check.Screen.BUILDER)
    assert bot.playing() == "builder"
    assert bot.builder_cycle() is False  # builder gold full: off to the home village
    assert bot.playing() == "home" and "Storage full: switching to the home village" in statuses
    bot.full_villages.add("home")  # the home storages fill up too
    bot._village_full("home")
    assert bot.storage_full and statuses[-1] == "Stopped: storage full in both villages"


def test_keep_on_when_full_stops_attacking_only_and_attacks_again_with_room(make_game, monkeypatch):
    """Discord, 4 Dec: with "stop when storages are full" the bot stopped
    altogether, donations too. Kept on: no attacks while full (said once),
    donating and the rest go on, and attacks start again once there's room."""
    full = {"gold"}
    game, _ = make_game(lambda d: _bars_screen(full))
    cfg = _sized(Config())
    cfg.bot.stop_when_full, cfg.bot.keep_on_when_full = ["gold"], True
    statuses, sent, kept = [], [], []
    bot = Bot(game, cfg, on_status=statuses.append)
    monkeypatch.setattr(bot.notifier, "send", lambda title, text="", *a, **k: sent.append(title))
    monkeypatch.setattr(bot, "maintain_village", lambda: kept.append(1))
    assert bot.cycle() is False and bot.cycle() is False  # full: no attack...
    assert not bot.storage_full and bot.resting_full  # ...and no stop
    assert len(kept) == 2  # donating, collecting and upgrades each round
    assert sent == ["Storage full"]  # said once
    full.clear()  # gold spent on an upgrade
    with pytest.raises(search.SearchError):  # room again: off to search (no battle menu drawn here)
        bot.cycle()
    assert not bot.resting_full


def test_keep_on_when_full_in_auto_rests_at_home_once_both_villages_are_full(make_game, monkeypatch):
    game, _ = make_game(lambda d: _bars_screen({"gold"}))
    cfg = _sized(Config())
    cfg.bot.mode, cfg.bot.stop_when_full, cfg.bot.keep_on_when_full = "auto", ["gold"], True
    bot = Bot(game, cfg)
    monkeypatch.setattr(bot.notifier, "send", lambda *a, **k: None)
    bot.full_villages.add("builder")
    bot._village_full("home")
    assert not bot.storage_full and bot.resting_full and bot.playing() == "home"
    assert bot.cycle() is False  # at home, full: no attack, no switch, no stop
    assert not bot.storage_full and bot.playing() == "home"


def test_auto_switch_needs_storages_to_watch():
    cfg = Config()
    form = form_values(cfg)
    form["bot.mode"] = "auto"
    form["bot.stop_when_full"] = []
    _, errors = validate(form)
    assert "bot.stop_when_full" in errors
    form["bot.stop_when_full"] = ["gold", "elixir"]
    apply_form(cfg, form)
    assert cfg.bot.mode == "auto"


def test_stop_when_full_accepts_no_choice():
    cfg = Config()
    form = form_values(cfg)
    assert form["bot.stop_when_full"] == []
    form["bot.stop_when_full"] = ["dark", "gold"]
    apply_form(cfg, form)
    assert cfg.bot.stop_when_full == ["gold", "dark"]


def test_pause_waits_at_a_safe_point_until_resumed(make_game):
    import threading

    game, _ = make_game(lambda d: blank_screen())
    pause = threading.Event()
    statuses = []
    bot = Bot(game, Config(), on_status=statuses.append, pause_event=pause)
    bot.checkpoint()  # not paused: returns at once
    assert statuses == []

    pause.set()
    waits = []
    real_wait = game.wait

    def wait(seconds, **kw):  # resume after a few seconds paused
        waits.append(seconds)
        if len(waits) == 4:
            pause.clear()
        real_wait(seconds, **kw)

    game.wait = wait
    bot.checkpoint()
    assert statuses[0].startswith("Paused by you") and statuses[-1] == "Resuming" and len(waits) == 4


def test_stop_now_ends_a_pause(make_game):
    import threading

    from farmbot.game import Stopped

    game, _ = make_game(lambda d: blank_screen())
    pause = threading.Event()
    pause.set()
    game.stop_event.set()
    with pytest.raises(Stopped):
        Bot(game, Config(), pause_event=pause).checkpoint()


def test_pause_cuts_the_wait_between_rounds_short(make_game):
    import threading

    game, _ = make_game(lambda d: blank_screen())
    pause = threading.Event()
    bot = Bot(game, Config(), pause_event=pause)
    start = game.clock()
    pause.set()
    bot._rest(60)
    assert game.clock() == start


def _failing_bot(make_game, monkeypatch, reopen=None):
    """A bot whose every round fails (nothing known on screen)."""
    import farmbot.bot

    monkeypatch.setattr(farmbot.bot, "STARTUP_TIMEOUT", 4)
    monkeypatch.setattr(screen_check, "SETTLE_STEPS", 2)
    cfg = Config()
    cfg.bot.error_screens = ""
    game, device = make_game(lambda d: blank_screen())
    return Bot(game, cfg, reopen_device=reopen), game, device


def test_a_failed_round_restarts_the_game_and_three_in_a_row_stop_the_bot(make_game, caplog, monkeypatch):
    from farmbot.bot import RoundsFailed

    bot, game, device = _failing_bot(make_game, monkeypatch)
    with caplog.at_level("INFO"), pytest.raises(RoundsFailed, match="3 rounds in a row failed"):
        bot.run()
    assert caplog.text.count("Restarting the game after a failed round") == 2  # after the 1st and 2nd


def test_the_emulator_is_restarted_when_the_game_cannot_be(make_game, caplog, monkeypatch):
    from farmbot.device import DeviceError

    reopened = []

    def reopen():
        reopened.append(1)
        game.stop_event.set()  # enough: stop at the next wait
        return device

    bot, game, device = _failing_bot(make_game, monkeypatch, reopen)

    def gone(package):
        raise DeviceError("adb failed (1): device '127.0.0.1:5555' not found")

    monkeypatch.setattr(device, "stop_app", gone)
    with caplog.at_level("INFO"):
        bot.run()
    assert "Couldn't restart the game" in caplog.text
    assert "Restarting the emulator" in caplog.text
    assert reopened == [1]


def test_the_bot_stops_when_the_emulator_never_answers_after_restarts(make_game, monkeypatch):
    from farmbot.device import DeviceError, GaveUp

    def reopen():
        raise GaveUp("LDPlayer 9 did not answer over ADB within 120s (started 3 times)")

    bot, game, device = _failing_bot(make_game, monkeypatch, reopen)

    def gone(package):
        raise DeviceError("adb failed (1): device '127.0.0.1:5555' not found")

    monkeypatch.setattr(device, "stop_app", gone)
    with pytest.raises(GaveUp):
        bot.run()


def _hero_bar(screen, card, share):
    import cv2

    left, right = card.left + 8, card.right - 8
    cv2.rectangle(screen, (left, card.top - 12), (left + int((right - left) * share) - 1, card.top - 6), (40, 200, 40), -1)


def test_hero_health_is_read_from_its_bar(make_game):
    battle = SimulatedBattle([("troop", 1), ("single", 1)])
    game, _ = make_game(lambda d: scout_screen((1, 1), battle))
    card = next(c for c in attack.armybar.find_cards(game.refresh(), Config().bar) if c.kind == "single")
    for share in (1.0, 0.5, 0.2):
        screen = scout_screen((1, 1), battle)
        _hero_bar(screen, card, share)
        assert abs(attack.armybar.hero_health(screen, card) - share) < 0.06
    assert attack.armybar.hero_health(scout_screen((1, 1), battle), card) is None


def test_abilities_fire_when_each_hero_is_hurt(make_game):
    battle = SimulatedBattle([("troop", 1), ("single", 1), ("single", 1)])
    health = {0: 1.0, 1: 1.0}
    cards_seen = {}

    def screens(device):
        screen = scout_screen((1, 1), battle)
        for i, card in cards_seen.items():
            _hero_bar(screen, card, health[i])
        return screen

    game, device = make_game(screens)
    singles = [c for c in attack.armybar.find_cards(game.refresh(), Config().bar) if c.kind == "single"]
    cards_seen.update(enumerate(singles))
    cfg = Config()
    cfg.attack.ability_health, cfg.attack.ability_max_wait = 0.5, 30
    cfg.human.enabled = False

    original = game.wait

    def wait(seconds, **kw):  # hero 0 gets hurt after a few seconds; hero 1 never does
        original(seconds, **kw)
        if game.clock() > 5:
            health[0] = 0.3

    game.wait = wait
    start = game.clock()
    attack.fire_abilities_when_hurt(game, singles, cfg)
    centres = [c.center for c in singles]
    assert [t for t in device.taps if t in centres] == [centres[0], centres[1]]  # hurt one first
    assert game.clock() - start >= 30  # the unhurt one waited for the deadline


def test_a_bar_is_read_with_green_on_the_card_below_it(make_game):
    # 30 Nov: the card's top edge lit green a few rows under a King's bar at 90%;
    # counted into the bar's depth, the bar read as gone and his ability went off.
    import cv2

    battle = SimulatedBattle([("troop", 1), ("single", 1)])
    game, _ = make_game(lambda d: scout_screen((1, 1), battle))
    card = next(c for c in attack.armybar.find_cards(game.refresh(), Config().bar) if c.kind == "single")
    screen = scout_screen((1, 1), battle)
    left, right = card.left + 8, card.right - 8
    cv2.rectangle(screen, (left - 8, card.top - 22), (right + 8, card.top - 4), (20, 20, 20), -1)  # (dark round it)
    cv2.rectangle(screen, (left, card.top - 16), (left + int((right - left) * attack.armybar.BAR_LENGTH * 0.85) - 1, card.top - 10),
                  (40, 200, 40), -1)  # the bar: 7 rows
    lit = left + int((right - left) * 0.6) - 1
    cv2.rectangle(screen, (left, card.top + 6), (lit, card.top + 10), (40, 200, 40), -1)  # the lit edge, under the top
    for row in (card.top + 23, card.top + 26):  # and flecks of the card's art
        cv2.line(screen, (left, row), (lit, row), (40, 200, 40), 1)
    assert abs(attack.armybar.hero_health(screen, card) - 0.85) < 0.06


def test_an_ability_with_no_bar_seen_waits_for_the_timer(make_game):
    # A bar not drawn yet (or one the bot can't read) is no sign of a fall:
    # it used to fire at once, wasting the ability.
    battle = SimulatedBattle([("troop", 1), ("single", 1)])
    game, device = make_game(lambda d: scout_screen((1, 1), battle))
    card = next(c for c in attack.armybar.find_cards(game.refresh(), Config().bar) if c.kind == "single")
    cfg = Config()
    cfg.attack.ability_health, cfg.attack.ability_max_wait, cfg.attack.hero_ability_delay = 0.5, 45, 10
    cfg.human.enabled = False
    taps_at = []
    original = device.tap

    def tap(x, y, *a, **k):
        taps_at.append(game.clock())
        return original(x, y, *a, **k)

    device.tap = tap
    start = game.clock()
    attack.fire_abilities_when_hurt(game, [card], cfg)
    assert card.center in device.taps
    assert 10 <= taps_at[-1] - start < 12  # on the timer: not at once, not at the 45 s limit


def test_an_ability_fires_when_a_seen_bar_goes(make_game):
    battle = SimulatedBattle([("troop", 1), ("single", 1)])
    shown = {"bar": True}
    holder = {}

    def screens(device):
        screen = scout_screen((1, 1), battle)
        if shown["bar"] and "card" in holder:
            _hero_bar(screen, holder["card"], 0.9)
        return screen

    game, device = make_game(screens)
    card = next(c for c in attack.armybar.find_cards(game.refresh(), Config().bar) if c.kind == "single")
    holder["card"] = card
    cfg = Config()
    cfg.attack.ability_health, cfg.attack.ability_max_wait, cfg.attack.hero_ability_delay = 0.5, 45, 10
    cfg.human.enabled = False
    original = game.wait

    def wait(seconds, **kw):  # the bar shows, then vanishes at 3 s: the hero is about to fall
        original(seconds, **kw)
        if game.clock() > 3:
            shown["bar"] = False

    game.wait = wait
    start = game.clock()
    attack.fire_abilities_when_hurt(game, [card], cfg)
    assert card.center in device.taps
    assert game.clock() - start < 6


def test_history_totals_and_loot_per_hour(tmp_path):
    from datetime import datetime, timedelta

    from farmbot import history
    from farmbot.history import AttackRecord, Loot

    path = tmp_path / "attacks.csv"
    start = datetime(2026, 1, 1, 10)
    for i in range(7):  # one attack every 10 minutes, 100k gold each
        history.append(path, AttackRecord(start + timedelta(minutes=10 * i), Loot(1, 1, 1), Loot(0, 0, 0),
                                          Loot(100_000, 50_000, 1_000)))
    history.append(path, AttackRecord(datetime(2026, 1, 2, 9), Loot(1, 1, 1), None))  # gain unknown
    rows = history.read_all(path)
    assert len(rows) == 8 and rows[-1].gained is None
    days = history.daily_totals(rows)
    assert days[datetime(2026, 1, 1).date()] == (7, Loot(700_000, 350_000, 7_000))
    assert days[datetime(2026, 1, 2).date()] == (1, Loot(0, 0, 0))
    # 60 minutes of play brought in 6 attacks' gains (the first only starts the clock)
    assert history.per_hour(rows) == Loot(600_000, 300_000, 6_000)


def test_settings_files_with_removed_settings_still_load(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farmbot.toml"
    path.write_text("[search]\nmin_gold = 1000\ndead_base = true\ndead_base_collectors = 3\n"
                    "[attack]\nuse_cc = false\n", encoding="utf-8")
    assert load_config(path).search.min_gold == 1000


def test_settings_saved_with_a_byte_order_mark_still_load(tmp_path):
    from farmbot.config import load_config, save_config

    path = tmp_path / "farmbot.toml"
    path.write_text('[search]\nmin_gold = 123456\n', encoding="utf-8-sig")  # as Notepad may save it
    config = load_config(path)
    assert config.search.min_gold == 123456
    config.search.min_gold = 7
    save_config(config, path)
    assert load_config(path).search.min_gold == 7


def test_builder_collectors_are_looked_at_once_enough_time_has_passed(make_game, monkeypatch):
    from types import SimpleNamespace
    from farmbot.tasks import builder as builder_tasks
    game, _ = make_game(lambda d: _bars_screen(set()))
    cfg = Config()
    cfg.storage.builder_gold, cfg.storage.builder_elixir, cfg.storage.builder_read = 3_000_000, 3_000_000, False
    cfg.builder.collect_cart = False
    cfg.builder.collect_minutes = 30
    bot = Bot(game, cfg)
    now = [0.0]
    monkeypatch.setattr(game, "clock", lambda: now[0])
    monkeypatch.setattr(screen_check, "settle", lambda g, steps=None: screen_check.Screen.BUILDER)
    looked = []
    monkeypatch.setattr(builder_tasks, "collect_resources", lambda g, kinds=(), restore=True: looked.append(restore) or [])
    monkeypatch.setattr(builder_tasks, "attack", lambda g, c, on_stage=None, **kw: SimpleNamespace(stages=1, screen=None))
    for _ in range(7):
        assert bot.builder_cycle()
        now[0] += 12 * 60  # a battle every 12 min
    assert looked == [False] * 3  # at 0, 36 and 72 min; the view isn't dragged back after


def test_home_collectors_are_looked_at_every_few_rounds(make_game, monkeypatch):
    from farmbot.tasks import village as village_tasks
    game, _ = make_game(lambda d: _bars_screen(set()))
    cfg = _sized(Config())
    cfg.search.maintain_only = True
    cfg.bot.collect_loot_cart = False
    cfg.clan.request_troops = cfg.clan.donate = False
    cfg.bot.collect_every = 3
    bot = Bot(game, cfg)
    monkeypatch.setattr(screen_check, "settle", lambda g, steps=None: screen_check.Screen.HOME)
    looked = []
    monkeypatch.setattr(village_tasks, "collect_resources", lambda g, kinds=(): looked.append(1) or [])
    for _ in range(7):
        bot.cycle()
    assert len(looked) == 3  # rounds 1, 4 and 7


def test_builder_drags_are_never_short_enough_to_tap(make_game):
    from farmbot.tasks import builder as builder_tasks
    game, device = make_game(lambda d: blank_screen())
    swipes = []
    game.swipe = lambda x1, y1, x2, y2, ms=300: swipes.append((x2 - x1, y2 - y1))
    builder_tasks._drag(game, 500, 500, 10, -4)  # a small correction
    assert all(abs(dx) + abs(dy) >= builder_tasks.VIEW_LEAST_DRAG - 1 for dx, dy in swipes)
    assert sum(dx for dx, _ in swipes) in (9, 10, 11) and sum(dy for _, dy in swipes) in (-5, -4, -3)


def test_a_bubble_that_stays_is_not_tapped_again(make_game, monkeypatch):
    from farmbot.tasks import builder as builder_tasks
    game, _ = make_game(lambda d: blank_screen())
    taps = []
    monkeypatch.setattr(game, "has", lambda name: True)
    monkeypatch.setattr(game, "find_all", lambda name, threshold=None, region=None: [])
    monkeypatch.setattr(builder_tasks, "bubbles", lambda g, kinds, screen=None: [("gold", 400, 400)])
    monkeypatch.setattr(game, "tap", lambda x, y, jitter=0: taps.append((x, y)))
    builder_tasks._collect_in_view(game, 4, ("gold",))
    assert len(taps) == 1  # storage full: the bubble stays


def test_walls_spend_both_resources_when_both_have_spare(make_game, monkeypatch):
    from farmbot.tasks import builder as builder_tasks
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    game, _ = make_game(lambda d: blank_screen())
    monkeypatch.setattr(game, "has", lambda name: True)
    monkeypatch.setattr(builder_tasks, "restore_view", lambda g, v: True)
    monkeypatch.setattr(village_tasks, "close_all_windows", lambda g: None)
    monkeypatch.setattr(village_tasks, "deselect", lambda g: None)
    monkeypatch.setattr(game, "deselect", lambda always=False: False)
    loot = Loot(4_700_000, 4_700_000, 0)
    for module, cfg in ((builder_tasks, Config().builder), (village_tasks, Config().walls)):
        paid, opened = [], []
        if module is builder_tasks:
            cfg.walls = True
            monkeypatch.setattr(module, "_upgrade_walls", lambda g, l, b, k, kn: paid.extend(b)
                                or (3, 1_000_000, l))
        else:
            cfg.enabled = True
            monkeypatch.setattr(module, "_upgrade_walls", lambda g, c, l, b, k, kn, open_: paid.extend(b)
                                or opened.append(open_) or (3, 1_000_000, l, True))
        monkeypatch.setattr(village_tasks, "free_builders", lambda g: 1)
        reads = iter([loot, Loot(1_700_000, 1_700_000, 0)])  # before, and once the list is closed
        done = module.upgrade_walls(game, cfg, lambda *a: next(reads), {"gold": 1_000_000, "elixir": 1_000_000})
        if module is village_tasks:
            assert opened == [False, True]  # the second resource in the list still open
        assert sorted(paid) == ["elixir", "gold"] and done == 6


def _wall_game(make_game, monkeypatch):
    from farmbot.tasks import village as village_tasks
    game, _ = make_game(lambda d: blank_screen())
    monkeypatch.setattr(game, "has", lambda name: True)
    monkeypatch.setattr(village_tasks, "close_all_windows", lambda g: None)
    monkeypatch.setattr(game, "deselect", lambda always=False: False)
    monkeypatch.setattr(village_tasks, "free_builders", lambda g: 1)
    return game


def test_walls_wait_for_a_free_builder(make_game, monkeypatch):
    # "0/7" above Build: every builder busy, so the list isn't even opened.
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    game = _wall_game(make_game, monkeypatch)
    cfg = Config().walls
    cfg.enabled, cfg.use = True, "both"
    tried = []
    monkeypatch.setattr(village_tasks, "_upgrade_walls", lambda *a: tried.append(1))
    for free, walls in ((0, False), (None, True)):  # a counter that can't be read doesn't hold walls back
        tried.clear()
        monkeypatch.setattr(village_tasks, "free_builders", lambda g: free)
        try:
            village_tasks.upgrade_walls(game, cfg, lambda *a: Loot(9_000_000, 9_000_000, 0),
                                        {"gold": 0, "elixir": 0})
        except TypeError:
            pass  # the stand-in _upgrade_walls returns nothing: it was reached
        assert bool(tried) is walls


def test_the_free_builders_are_read_above_build(real_vision):
    from farmbot.tasks.build_list import free_builders
    from conftest import FakeDevice, FakeClock, fixture
    from farmbot.game import Game

    clock = FakeClock()
    screen = fixture("builders_busy.png")
    game = Game(FakeDevice(lambda d: screen), real_vision, sleep=clock.sleep, clock=clock, ui_scale=1.0)
    assert free_builders(game) == 0



def test_a_goblin_over_the_counter_means_no_free_builder(real_vision):
    from conftest import FakeDevice, FakeClock, fixture
    from farmbot.game import Game

    clock = FakeClock()
    # "1/7" under a goblin: the one free builder is the Goblin Builder, for gems.
    from farmbot.tasks.build_list import free_builders, goblins
    screen = fixture("goblin_builder.png")
    game = Game(FakeDevice(lambda d: screen), real_vision, sleep=clock.sleep, clock=clock, ui_scale=1.0)
    assert goblins(game) == {"builder"}
    assert free_builders(game) == 0


def test_no_goblin_on_a_plain_village(real_vision):
    from conftest import FakeDevice, FakeClock, fixture
    from farmbot.game import Game

    clock = FakeClock()
    from farmbot.tasks.build_list import goblins
    screen = fixture("builders_busy.png")
    game = Game(FakeDevice(lambda d: screen), real_vision, sleep=clock.sleep, clock=clock, ui_scale=1.0)
    assert goblins(game) == set()

def test_walls_are_not_tried_while_the_spare_cannot_pay_for_one(make_game, monkeypatch):
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    game = _wall_game(make_game, monkeypatch)
    cfg = Config().walls
    cfg.enabled, cfg.use = True, "both"
    tried = []
    monkeypatch.setattr(village_tasks, "_upgrade_walls",
                        lambda g, c, l, b, k, kn, o: tried.append(b) or kn.update(price=2_000_000)
                        or (0, None, l, False))
    known = {}
    keep = {"gold": 0, "elixir": 0}
    loot = Loot(1_500_000, 1_200_000, 0)
    village_tasks.upgrade_walls(game, cfg, lambda *a: loot, keep, None, known)
    assert len(tried) == 1 and known["price"] == 2_000_000  # the first time: the price is looked up
    tried.clear()
    village_tasks.upgrade_walls(game, cfg, lambda *a: loot, keep, None, known)
    assert tried == []  # 1.5M can't pay for a 2M wall: the list isn't opened
    village_tasks.upgrade_walls(game, cfg, lambda *a: Loot(1_500_000, 2_100_000, 0), keep, None, known)
    assert tried == [["elixir"]]  # only the one that pays
    tried.clear()
    village_tasks.upgrade_walls(game, cfg, lambda *a: Loot(2_500_000, 0, 0), {"gold": 1_000_000, "elixir": 0},
                                None, known)
    assert tried == []  # what's kept doesn't count
    for _ in range(village_tasks.PRICE_RECHECK):
        village_tasks.upgrade_walls(game, cfg, lambda *a: loot, keep, None, known)
    assert len(tried) == 1  # now and then the list is looked at anyway (new walls can be cheaper)


def test_walls_only_when_full_pay_from_the_full_storages_alone(make_game, monkeypatch):
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    game = _wall_game(make_game, monkeypatch)
    cfg = Config().walls
    cfg.enabled, cfg.use, cfg.only_when_full = True, "both", True
    tried = []
    monkeypatch.setattr(village_tasks, "_upgrade_walls",
                        lambda g, c, l, b, k, kn, o: tried.append(b) or (0, None, l, False))
    keep = {"gold": 0, "elixir": 0}
    loot = Loot(5_000_000, 5_000_000, 0)  # plenty to spare in both
    village_tasks.upgrade_walls(game, cfg, lambda *a: loot, keep, set(), {})
    assert tried == []  # neither full: no wall
    village_tasks.upgrade_walls(game, cfg, lambda *a: loot, keep, {"elixir"}, {})
    assert tried == [["elixir"]]  # the full one alone, though gold has as much to spare


def test_walls_upgraded_are_counted_from_what_the_storages_lost():
    from farmbot.tasks.search import Loot
    from farmbot.tasks.village import walls_done
    before = Loot(5_000_000, 105_000_000, 0)
    both = {"gold": (2, 1_000_000), "elixir": (3, 1_000_000)}
    assert walls_done(before, Loot(3_000_000, 102_000_000, 0), both) == 5
    assert walls_done(before, Loot(5_000_000, 102_000_000, 0), both) == 3  # the gold ones didn't go through
    assert walls_done(before, Loot(3_000_000, 4_956_246, 0), both) == 5  # 100M "spent": misread, as selected
    assert walls_done(before, None, both) == 5



def test_a_game_that_closes_while_loading_is_started_again(make_game):
    def screens(device):
        screen = blank_screen()
        if len(device.started) >= 2:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    game, device = make_game(screens)
    device.package = "com.android.launcher"
    original = device.start_app

    def start_app(package):
        original(package)
        if len(device.started) == 1:
            device.package = "com.android.launcher"  # the first start closes again (Android still starting up)

    device.start_app = start_app
    Bot(game, Config()).ensure_game_running()
    assert len(device.started) == 2


def test_a_just_booted_emulator_gets_time_before_the_game_starts(make_game):
    game, device = make_game(lambda d: blank_screen())
    device.package = "com.android.launcher"
    device.shell = lambda *args: "1" if args[0] == "getprop" else "12.5 30.0"  # booted 12.5 s ago
    from farmbot import bot as bot_module
    start = game.clock()
    Bot(game, Config())._wait_for_android()
    assert abs(game.clock() - start - (bot_module.BOOT_SETTLE - 12.5)) < 1


def test_game_starts_once_after_android_recovers_from_a_boot_disconnect(make_game):
    def home(_):
        screen = blank_screen()
        draw_button(screen, "buttons/battle", 200, 400)
        return screen

    game, device = make_game(home)
    cfg = Config()
    device.package = "com.android.launcher"
    boot = ("getprop", "sys.boot_completed")
    uptime = ("cat", "/proc/uptime")
    offline = DeviceError("adb failed: device offline")
    replies = iter([(boot, ""), (boot, offline), (boot, "1"), (uptime, offline),
                    (boot, "1"), (uptime, "23.16 5.56")])
    original_start = device.start_app

    def shell(*args):
        expected, result = next(replies)
        assert args == expected
        if isinstance(result, DeviceError):
            raise result
        return result

    def start_app(package):
        assert next(replies, None) is None, "game launched before boot and uptime were verified"
        original_start(package)

    device.shell = shell
    device.start_app = start_app

    Bot(game, cfg).ensure_game_running()

    assert device.started == [cfg.device.package]


@pytest.mark.parametrize("offline", [False, True], ids=["boot-incomplete", "adb-offline"])
def test_game_does_not_launch_when_android_boot_wait_expires(make_game, offline):
    game, device = make_game(lambda _: blank_screen())
    device.package = "com.android.launcher"

    def shell(*args):
        if offline:
            raise DeviceError("adb failed: device offline")
        return ""

    def start_app(_):
        pytest.fail("game launched without an Android ready signal")

    device.shell = shell
    device.start_app = start_app
    start = game.clock()

    with pytest.raises(DeviceError, match="Android.*ready"):
        Bot(game, Config()).ensure_game_running()

    assert game.clock() - start == pytest.approx(STARTUP_TIMEOUT)


def test_walls_last_before_a_battle_leave_the_view_as_it_is(make_game, monkeypatch):
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    game = _wall_game(make_game, monkeypatch)
    cfg = Config().walls
    cfg.enabled, cfg.use = True, "both"
    monkeypatch.setattr(village_tasks, "_upgrade_walls",
                        lambda g, c, l, b, k, kn, o: (1, 1_000_000, Loot(l.gold - 1_000_000, l.elixir, 0), True))
    for last, zooms_after in ((False, 1), (True, 0)):
        calls = []
        monkeypatch.setattr(game, "zoom_out", lambda: calls.append("zoom") or True)
        monkeypatch.setattr(game, "deselect", lambda always=False: calls.append("deselect") or False)
        reads = iter([Loot(3_000_000, 0, 0), Loot(2_000_000, 0, 0)])
        assert village_tasks.upgrade_walls(game, cfg, lambda *a: next(reads), {"gold": 0, "elixir": 0},
                                           last=last) == 1
        assert calls[0] == "deselect"  # before: the resources read as the village is, no zoom-out
        assert calls[1:].count("zoom") == zooms_after


def test_builder_walls_before_the_battle_are_left_selected_otherwise_dropped(make_game, monkeypatch):
    from farmbot.tasks import builder as builder_tasks
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    game, _ = make_game(lambda d: blank_screen())
    monkeypatch.setattr(game, "has", lambda name: True)
    monkeypatch.setattr(village_tasks, "close_all_windows", lambda g: None)
    monkeypatch.setattr(game, "deselect", lambda always=False: False)
    restored = []
    monkeypatch.setattr(builder_tasks, "_drop", lambda g: restored.append(True))
    monkeypatch.setattr(builder_tasks, "_upgrade_walls", lambda g, l, b, k, kn: (2, 10_000, l))
    cfg = Config().builder
    cfg.walls = True
    keep = {"gold": 0, "elixir": 0}
    for last in (True, False):
        loot = Loot(50_000, 50_000, 0)
        builder_tasks.upgrade_walls(game, cfg, lambda *a: loot, keep, {}, last=last)
        assert restored == ([] if last else [True])


def test_one_tap_on_a_gravestone_clears_them_all(make_game, monkeypatch):
    from farmbot.tasks import village

    state = {"cleared": False}

    def screen(device):
        s = blank_screen()
        if not state["cleared"]:
            draw_button(s, "collectors/gravestone", 500, 400)
            draw_button(s, "collectors/gravestone", 700, 300)
        return s

    def on_tap(x, y):
        state["cleared"] = True  # the game clears every gravestone at once

    game, device = make_game(screen, on_tap=on_tap)
    dropped = []
    monkeypatch.setattr(village, "deselect", lambda g: dropped.append(True))
    assert village.clear_gravestones(game)
    assert dropped  # whatever the tap selected is dropped
    assert any(near(device.taps[0], x + 30, y + 20) for x, y in ((500, 400), (700, 300)))
    gravestone_taps = [t for t in device.taps if near(t, 530, 420) or near(t, 730, 320)]
    assert len(gravestone_taps) == 1


def test_no_gravestones_no_taps(make_game):
    from farmbot.tasks import village

    game, device = make_game(lambda d: blank_screen())
    assert not village.clear_gravestones(game)
    assert device.taps == []


def test_walls_with_no_battle_after_them_are_dropped_and_zoomed_out(make_game, monkeypatch):
    # Walls go last and leave the view zoomed in on them for the battle to
    # zoom out; with no battle (maintain only, here), the round does it.
    from farmbot.tasks import village as village_tasks
    game, _ = make_game(lambda d: _bars_screen(set()))
    cfg = _sized(Config())
    cfg.search.maintain_only = True
    cfg.walls.enabled = True
    cfg.bot.collect_loot_cart = cfg.bot.clear_gravestones = cfg.bot.collect_resources = False
    cfg.clan.request_troops = cfg.clan.donate = False
    bot = Bot(game, cfg)
    monkeypatch.setattr(screen_check, "settle", lambda g, steps=None: screen_check.Screen.HOME)
    steps = []
    monkeypatch.setattr(village_tasks, "upgrade_walls", lambda *a, **k: steps.append("walls") or 0)
    monkeypatch.setattr(village_tasks, "deselect", lambda g: steps.append("deselect"))
    monkeypatch.setattr(game, "zoom_out", lambda: steps.append("zoom") or True)
    assert bot.cycle() is False
    walls = steps.index("walls")  # none paid for (no builder, say): still tapped and zoomed in on
    assert steps[walls + 1:] == ["deselect", "zoom"]
    assert not bot._left_selected and not bot._left_zoomed_in


def test_walls_leave_the_gold_searching_needs(make_game, monkeypatch):
    # Walls spending gold below "don't search while my gold is below" would
    # stop the battles that earn it back: they keep it.
    from farmbot.tasks import village as village_tasks
    game, _ = make_game(lambda d: _bars_screen(set()))
    cfg = _sized(Config())
    cfg.storage.gold, cfg.storage.read = 21_000_000, False
    cfg.search.min_own_gold_share, cfg.walls.keep_gold = 0.01, 0.0
    cfg.walls.enabled = True
    cfg.bot.collect_loot_cart = cfg.bot.clear_gravestones = cfg.bot.collect_resources = False
    cfg.clan.request_troops = cfg.clan.donate = False
    bot = Bot(game, cfg)
    kept = []
    monkeypatch.setattr(village_tasks, "upgrade_walls", lambda g, c, r, keep, *a, **k: kept.append(keep) or 0)
    monkeypatch.setattr(village_tasks, "deselect", lambda g: None)
    bot.maintain_village()
    assert kept[0]["gold"] == 210_000
    cfg.search.maintain_only = True  # no searching: nothing to keep for it
    bot.maintain_village()
    assert kept[1]["gold"] == 0


def test_super_troop_boosts_dont_count_against_the_battle(make_game, monkeypatch):
    # 25,968 dark, one boost (25,000), a battle that gains 2,662: the battle
    # is logged +2,662, not -22,338.
    from farmbot.tasks import search as search_tasks
    from farmbot.tasks.search import Loot

    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.attack.super_troops = True
    cfg.search.min_own_gold_share = 0
    bot = Bot(game, cfg)
    monkeypatch.setattr(screen_check, "settle", lambda g, steps=None: screen_check.Screen.HOME)
    monkeypatch.setattr(bot, "check_account", lambda: False)
    monkeypatch.setattr(bot, "maintain_village", lambda: None)
    monkeypatch.setattr(bot, "read_resources", lambda shift=0: Loot(1_000_000, 1_000_000, 25_968))
    asked = []
    monkeypatch.setattr(search_tasks, "start_search", lambda g, on, dark: asked.append((on, dark)) or 1)
    monkeypatch.setattr(search_tasks, "search", lambda *a, **k: Loot(100_000, 100_000, 3_000))
    monkeypatch.setattr(attack, "attack", lambda g, c, t, room=None, for_stars=False, village=None, push=True: None)
    monkeypatch.setattr(game, "wait_for", lambda *a, **k: False)  # the gain is settled later
    assert bot.cycle()
    assert asked == [(True, 25_968)]
    assert bot._pending.before.dark == 968  # after the boost


@pytest.mark.parametrize("stars, fought_for_stars", [((2, 5), True), ((5, 5), False), (None, False)])
def test_home_battles_are_fought_for_stars_until_the_star_bonus_is_earned(make_game, monkeypatch, stars,
                                                                          fought_for_stars):
    from farmbot import starbonus
    from farmbot.tasks import search as search_tasks
    from farmbot.tasks.search import Loot

    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.search.min_own_gold_share = 0
    bot = Bot(game, cfg)
    monkeypatch.setattr(screen_check, "settle", lambda g, steps=None: screen_check.Screen.HOME)
    monkeypatch.setattr(bot, "check_account", lambda: False)
    monkeypatch.setattr(bot, "maintain_village", lambda: None)
    monkeypatch.setattr(bot, "read_resources", lambda shift=0: Loot(1_000_000, 1_000_000, 10_000))
    menu = []  # the battle menu open: the strip is covered (the real reader then sees nothing)
    monkeypatch.setattr(starbonus, "read", lambda g: starbonus.Stars(*stars) if stars and not menu else None)
    monkeypatch.setattr(search_tasks, "start_search", lambda g, on, dark: menu.append(1) or 1)
    monkeypatch.setattr(search_tasks, "search", lambda *a, **k: menu.clear() or Loot(100_000, 100_000, 3_000))
    fought, pushed = [], []
    monkeypatch.setattr(attack, "attack", lambda g, c, t, room=None, for_stars=False, village=None, push=True:
                        fought.append(for_stars) or pushed.append(push))
    monkeypatch.setattr(game, "wait_for", lambda *a, **k: False)
    assert bot.cycle()
    assert fought == [fought_for_stars]
    assert pushed == [False]  # (fought to its end, but the sides are the army's: no push of its own)
    cfg.attack.star_bonus = False  # (switched off: farmed as ever)
    assert bot.cycle()
    assert fought[-1] is False


def test_a_big_card_with_refused_taps_is_emptied_in_the_end(make_game, caplog):
    # 50 goblins, every other tap refused (40 in all): more than one card's
    # batches hold, so the card gets another go once the rest are down.
    class HalfRefused(SimulatedBattle):
        refused, odd = 0, False

        def tap(self, x, y):
            on_card = any(c["left"] <= x <= c["left"] + 94 and 765 <= y <= 870 for c in self.cards)
            if not on_card and self.selected == 0 and self.field.contains((x, y)) and self.refused < 40:
                self.odd = not self.odd
                if self.odd:
                    self.refused += 1
                    return
            super().tap(x, y)

        def draw(self, screen):
            super().draw(screen)
            card = self.cards[0]
            if card["count"] > 0:  # a band that shifts as it empties, like a real card's count
                shade = (card["count"] * 37) % 200 + 40
                screen[790:840, card["left"] + 10:card["left"] + 90] = (shade, 255 - shade, shade // 2)

    battle = HalfRefused([("troop", 50), ("troop", 5), ("single", 1)])

    def screens(device):
        screen = scout_screen((1, 1), battle)
        # A visible result must stop the retry. Show it only after deployment.
        if not any(c["count"] for c in battle.cards):
            draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    game, _ = make_game(screens, on_tap=battle.tap)
    with caplog.at_level("INFO"):
        attack.attack(game, Config())
    assert [c["count"] for c in battle.cards] == [0, 0, 0]
    assert "deploying the rest" in caplog.text


def test_cards_with_more_units_get_more_batches():
    cfg = Config()  # 6 taps a batch, at least 12 batches
    assert attack.batches_for(None, cfg) == 12
    assert attack.batches_for(20, cfg) == 12
    assert attack.batches_for(90, cfg) == 25  # 90 goblins: 1.5 taps each, and a little over
    assert attack.batches_for(5000, cfg) == attack.MAX_BATCHES


def test_a_side_the_game_refuses_is_dropped_and_troops_go_where_they_land(make_game, caplog):
    # A base that fills the map: only the top strip takes troops, so the
    # sides whose points are lower are refused, and dropped after one batch.
    battle = SimulatedBattle([("troop", 60)], field=Rect(0, 60, 2000, 40))
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    cfg = Config()
    # Batches of 6: the simulated card's digits can look alike after some
    # other batch sizes (54 and 50), which reads as a refusal.
    cfg.human.enabled = False
    edges = {"nw": [(500, 80), (700, 80)], "ne": [(1300, 80), (1500, 80)],
             "sw": [(500, 600), (700, 650)], "se": [(1300, 600), (1500, 650)]}
    points = attack.cycle_points(edges, ["nw", "sw", "ne", "se"])
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    with caplog.at_level("INFO"):
        assert attack.deploy_card(game, cards[0], points, cfg, count=60)
    assert battle.cards[0]["count"] == 0
    assert sorted(points.live) == ["ne", "nw"]
    assert all(y < 100 for _, (x, y) in battle.deployed)
    assert "the sw side is refused" in caplog.text


def test_a_card_gets_as_many_taps_as_it_has_units(make_game, monkeypatch):
    # Taps past the last unit drop whatever the game selects next, so a
    # card of 8 gets 6 then 2, not two batches of 6.
    battle = SimulatedBattle([("troop", 8)])
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    monkeypatch.setattr(attack, "read_count", lambda game, card, cfg: battle.cards[0]["count"] or None)
    sent = []
    real_many = game.tap_many
    game.tap_many = lambda points, **kw: (sent.append(len(points)), real_many(points, **kw))
    cfg = Config()
    cfg.human.enabled = False
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], itertools.cycle([(700, 300), (900, 320)]), cfg, count=8)
    assert sent == [6, 2] and battle.cards[0]["count"] == 0


def test_a_reward_picked_between_bursts_does_not_crash_the_deploy(make_game, monkeypatch):
    # A reward popup taken between bursts leaves no screen held (place_reward_troops
    # clears it): the card is looked at afresh, not read from None.
    battle = SimulatedBattle([("troop", 8)])
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    monkeypatch.setattr(attack, "read_count", lambda game, card, cfg: battle.cards[0]["count"] or None)
    picks = []

    def took_reward(game, cfg, prior=None):
        if picks:
            return False
        picks.append(1)
        game.screen = None  # (as place_reward_troops leaves it)
        return True

    monkeypatch.setattr(attack, "took_reward", took_reward)
    cfg = Config()
    cfg.human.enabled = False
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], itertools.cycle([(700, 300), (900, 320)]), cfg, count=8)
    assert picks and battle.cards[0]["count"] == 0


@pytest.mark.parametrize("seed", range(6))
def test_human_like_batches_vary_and_never_overshoot_the_units(make_game, monkeypatch, seed):
    battle = SimulatedBattle([("troop", 8)])
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    game.rng = random.Random(seed)
    monkeypatch.setattr(attack, "read_count", lambda game, card, cfg: battle.cards[0]["count"] or None)
    sent = []
    real_many = game.tap_many
    game.tap_many = lambda points, **kw: (sent.append(len(points)), real_many(points, **kw))
    cfg = Config()
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], itertools.cycle([(700, 300), (900, 320)]), cfg, count=8)
    assert sum(sent) == 8 and battle.cards[0]["count"] == 0


def test_saved_settings_move_to_the_troop_count_digits(tmp_path):
    path = tmp_path / "farmbot.toml"
    path.write_text('[bar]\ncount_font = "fonts/loot"\n')
    assert load_config(path).bar.count_font == "fonts/count"
    path.write_text('[bar]\ncount_font = "fonts/mine"\n')
    assert load_config(path).bar.count_font == "fonts/mine"  # one of your own stays


def test_an_unanswered_battle_tap_is_tapped_again(make_game):
    from farmbot.tasks import search as search_tasks

    state = {"screen": "home", "battle_taps": 0}

    def on_tap(x, y):
        if state["screen"] == "home" and near((x, y), 230, 420):
            state["battle_taps"] += 1
            if state["battle_taps"] > 1:  # the first one goes unanswered
                state["screen"] = "menu"
        elif state["screen"] == "menu" and near((x, y), 230, 520):
            state["screen"] = "army"

    def screens(device):
        screen = blank_screen()
        if state["screen"] == "home":
            draw_button(screen, "buttons/battle", 200, 400)
        elif state["screen"] == "menu":
            draw_button(screen, "buttons/find_match", 200, 500)
        return screen

    game, _ = make_game(screens, on_tap=on_tap)
    search_tasks.start_search(game)
    assert state == {"screen": "army", "battle_taps": 2}


def test_a_window_a_collecting_tap_opens_is_closed(make_game, monkeypatch):
    from farmbot.tasks import builder as builder_tasks
    from farmbot.vision import Match
    game, _ = make_game(lambda d: blank_screen())
    T = builder_tasks.T
    state = {"window": False}
    taps = []
    monkeypatch.setattr(game, "has", lambda name: True)

    def find_all(name, threshold=None, region=None):
        if name == T.CLOSE and state["window"]:
            return [Match(name, 900, 100, 0.95, 20, 20)]
        return []

    # (the bubbles are looked for all at once, picture by picture: faked as a whole)
    monkeypatch.setattr(builder_tasks, "bubbles", lambda g, kinds, screen=None:
                        [("elixir", 400, 400)] if not state["window"] and not taps else [])

    def tap(x, y, jitter=0):
        taps.append((x, y))
        state["window"] = (x, y) != (900, 100)  # the cart's window opens; its X closes it

    monkeypatch.setattr(game, "find_all", find_all)
    monkeypatch.setattr(game, "tap", tap)
    builder_tasks._collect_in_view(game, 4, ("elixir",))
    assert taps[-1] == (900, 100) and not state["window"]


def test_the_view_is_looked_for_again_once_a_window_over_it_is_closed(make_game, monkeypatch):
    from farmbot.tasks import builder as builder_tasks
    game, _ = make_game(lambda d: blank_screen())
    shifts = iter([None, (0, 0)])
    closed, drags = [], []
    monkeypatch.setattr(builder_tasks, "view_shift", lambda ref, screen: next(shifts))
    monkeypatch.setattr(builder_tasks, "_close_window", lambda g: closed.append(1) or len(closed) == 1)
    monkeypatch.setattr(builder_tasks, "_drag", lambda *a: drags.append(a))
    assert builder_tasks._restore_view(game, blank_screen())
    assert closed == [1] and not drags


def test_the_builder_round_looks_at_the_first_base_before_collecting_moves_off_it(make_game, monkeypatch):
    from types import SimpleNamespace
    from farmbot.tasks import builder as builder_tasks
    game, _ = make_game(lambda d: _bars_screen(set()))
    cfg = Config()
    cfg.storage.builder_gold, cfg.storage.builder_elixir, cfg.storage.builder_read = 3_000_000, 3_000_000, False
    cfg.builder.clock_tower = True
    cfg.builder.collect_cart = True
    cfg.builder.cart_every_min = cfg.builder.cart_every_max = 0
    bot = Bot(game, cfg)
    order = []
    monkeypatch.setattr(screen_check, "settle", lambda g, steps=None: screen_check.Screen.BUILDER)
    monkeypatch.setattr(builder_tasks, "clock_ready", lambda g: True)  # (the bubble shows: the gems are read, then boosted)
    monkeypatch.setattr(builder_tasks, "boost_clock_tower", lambda g: order.append("clock") or False)
    monkeypatch.setattr(builder_tasks, "collect_elixir_cart", lambda g, **k: order.append("cart") or False)
    monkeypatch.setattr(builder_tasks, "collect_resources", lambda g, kinds=(), restore=True: order.append("collect") or [])
    monkeypatch.setattr(builder_tasks, "attack", lambda g, c, on_stage=None, **kw: SimpleNamespace(stages=1, screen=None))
    assert bot.builder_cycle()
    assert order == ["clock", "cart", "collect"]


def test_the_log_says_why_upgrades_wait_and_that_walls_keep_the_storage_from_filling(make_game, caplog):
    import logging
    from farmbot.tasks.search import Loot
    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.upgrade.enabled = cfg.walls.enabled = True
    cfg.storage.set("home", {"gold": 10_000_000, "elixir": 10_000_000})
    bot = Bot(game, cfg)
    bot.read_resources = lambda: Loot(4_000_000, 9_000_000, 0)
    with caplog.at_level(logging.INFO):
        bot._why_no_upgrades()
    assert "gold 40%, elixir 90%" in caplog.text and "Only when storage is full" in caplog.text
    caplog.clear()
    cfg.walls.only_when_full = True
    with caplog.at_level(logging.INFO):
        bot._why_no_upgrades()
    assert "start once a storage is full" in caplog.text and "Only when" not in caplog.text


def test_the_log_says_upgrades_wait_for_the_storage_sizes(make_game, caplog):
    import logging
    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.upgrade.enabled = True
    bot = Bot(game, cfg)
    with caplog.at_level(logging.INFO):
        bot._why_no_upgrades()
    assert "waiting to read how much the storages hold" in caplog.text


def test_a_window_over_the_loading_game_is_not_a_close(make_game):
    """Another window can have focus for a moment while the game loads; its
    process still runs, so the start isn't repeated."""
    state = {"looks": 0}

    def screens(device):
        state["looks"] += 1
        screen = blank_screen()
        if state["looks"] >= 4:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    game, device = make_game(screens)
    device.package = "com.android.launcher"
    original = device.start_app

    def start_app(package):
        original(package)
        device.package = "com.android.systemui"  # a system window has focus

    device.start_app = start_app
    def shell(*args):
        if args == ("getprop", "sys.boot_completed"):
            return "1"
        if args == ("cat", "/proc/uptime"):
            return "60.0 0.0"
        return "4187" if args[0] == "pidof" else ""

    device.shell = shell
    Bot(game, Config()).ensure_game_running()
    assert len(device.started) == 1


def test_unable_to_attack_stops_the_search(make_game):
    """"Unable to attack Village! Try again later." (a battle left midway)."""
    def screens(device):
        screen = blank_screen()
        draw_button(screen, "buttons/unable_to_attack", 300, 350)
        return screen

    game, device = make_game(screens)
    with pytest.raises(search.SearchBlocked):
        search.search(game, Config().search, Config().regions)


def test_unable_to_attack_closes_the_game_for_three_minutes(make_game):
    from farmbot import bot as bot_module

    def screens(device):
        screen = blank_screen()
        if device.started:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    game, device = make_game(screens)
    stop = device.stop_app

    def stop_app(package):
        stop(package)
        device.package = "com.android.launcher"  # closed: the launcher shows

    device.stop_app = stop_app
    bot = Bot(game, Config())
    start = game.clock()
    bot._wait_out_blocked(search.SearchBlocked("unable"))
    assert device.stopped == [Config().device.package]
    assert device.started == [Config().device.package]
    assert game.clock() - start >= bot_module.BLOCKED_WAIT


def test_walls_go_on_in_the_list_the_upgrades_left_open(make_game, monkeypatch):
    # One trip to Buildings & Heroes: the upgrades leave it open, and the
    # walls use it (their tab, sorted Cost Min) instead of closing it and
    # opening it again. What's left comes from the upgrades, not a reading.
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    game = _wall_game(make_game, monkeypatch)
    cfg = Config().walls
    cfg.enabled, cfg.use = True, "both"
    steps, seen = [], []
    monkeypatch.setattr(village_tasks, "close_all_windows", lambda g: steps.append("close"))
    monkeypatch.setattr(village_tasks, "open_tab", lambda g, tab, *a: steps.append(tab))
    monkeypatch.setattr(village_tasks, "set_filter", lambda g, *a, **k: steps.append("sort") or True)
    monkeypatch.setattr(game, "zoom_out", lambda *a, **k: steps.append("zoom") or True)
    monkeypatch.setattr(village_tasks, "free_builders", lambda g: steps.append("builders") or 1)

    def walls(g, c, loot, budget, keep, known, in_list):
        seen.append((loot, in_list))
        return 1, 1_000_000, Loot(loot.gold - 1_000_000, loot.elixir, loot.dark), True

    monkeypatch.setattr(village_tasks, "_upgrade_walls", walls)
    left = Loot(3_000_000, 0, 0)
    reads = iter([Loot(2_000_000, 0, 0)])  # after: the list closed
    handed = {"loot": left, "builders": 2}
    assert village_tasks.upgrade_walls(game, cfg, lambda *a: next(reads), {"gold": 0, "elixir": 0}, last=True,
                                       handed=handed) == 1
    assert seen[0] == (left, True)  # in the open list, with what the upgrades left
    assert steps[:2] == ["buildings", "sort"]  # no zoom-out, no builder reading, no list reopened
    assert "zoom" not in steps and "builders" not in steps


def test_walls_close_the_list_handed_over_when_they_skip(make_game, monkeypatch):
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    game = _wall_game(make_game, monkeypatch)
    cfg = Config().walls
    cfg.enabled, cfg.use = True, "both"
    closed = []
    monkeypatch.setattr(village_tasks, "close_all_windows", lambda g: closed.append(1))
    handed = {"loot": Loot(0, 0, 0), "builders": 1}  # nothing to spare
    assert village_tasks.upgrade_walls(game, cfg, lambda *a: None, {"gold": 0, "elixir": 0}, handed=handed) == 0
    assert closed  # not left open over the village


def _real(real_vision, name):
    from conftest import FakeClock, FakeDevice, fixture
    from farmbot.game import Game

    clock = FakeClock()
    screen = fixture(name)
    # (as the live run measured LDPlayer at 860x672)
    return Game(FakeDevice(lambda d: screen), real_vision, sleep=clock.sleep, clock=clock, ui_scale=1.0,
                window_scale=0.94)


def test_town_hall_2_has_one_builder_counter_and_no_dark_elixir(real_vision):
    # Before the laboratory: one counter, "[face] 2/2"; the third bar is gems.
    from farmbot.tasks import search
    from farmbot.tasks.build_list import free_builders

    game = _real(real_vision, "town_hall_2.png")
    regions = load_config(PROFILE).regions  # (the profile's, as the app)
    assert free_builders(game) == 2
    assert not search.has_dark(game, regions)
    loot = search.own_resources(game, regions)
    assert (loot.gold, loot.elixir, loot.dark) == (2_400, 2_900, 0)


def test_a_high_town_hall_keeps_its_two_counters_and_dark_elixir(real_vision):
    from farmbot.tasks import search
    from farmbot.tasks.build_list import free_builders

    game = _real(real_vision, "town_hall_high.png")
    regions = load_config(PROFILE).regions  # (the profile's, as the app)
    assert free_builders(game) == 1
    assert search.has_dark(game, regions) and search.own_resources(game, regions).dark > 0


def test_a_storage_that_looks_full_is_measured_again_before_it_is_spent(make_game):
    # Low town hall: the size was read (16,000) before new storages were
    # built; each round would spend the gold at 16,000, so it never reached
    # the Town Hall's price. Measured again, it isn't full at all.
    from datetime import datetime

    home, on_tap, _ = _storage_screens()  # 299,000 gold in storages that hold 300,000
    game, device = make_game(home, on_tap)
    config = Config()
    config.storage.gold, config.storage.elixir, config.storage.read_on = 16_000, 11_500, "2026-01-01"
    bot = Bot(game, config, now=lambda: datetime(2026, 1, 1, 9))
    assert bot.full_storages() == {"gold"}  # by the old size
    assert bot._recheck_storages("home")
    assert config.storage.of("home") == {"gold": 300_000, "elixir": 400_000}
    taps = len(device.taps)
    assert not bot._recheck_storages("home") and len(device.taps) == taps  # not again within the hour


def test_a_battle_ends_once_the_loot_taken_fills_the_storages(make_game):
    state = {"screens": 0, "ended_at": None, "ended": False}

    def screens(device):
        # 50k of each taken a screen from 500k/500k; the storages had room for 120k.
        state["screens"] += 1
        left = max(500_000 - 50_000 * state["screens"], 20_000)
        screen = scout_screen((left, left))
        draw_button(screen, "buttons/end_battle", 100, 700)
        if state["ended"] and not state.get("home"):
            draw_button(screen, "buttons/return_home", 900, 300)
        return screen

    def on_tap(x, y):
        if near((x, y), 130, 720) and not state["ended"]:
            state["ended"], state["ended_at"] = True, state["screens"]
        if state["ended"] and near((x, y), 930, 320):
            state["home"] = True

    game, _ = make_game(screens, on_tap=on_tap)
    cfg = Config()
    cfg.attack.no_loot_seconds, cfg.attack.end_at_loot_share = 60, 0
    attack.finish_battle(game, cfg, target=search.Loot(500_000, 500_000, 0), room={"gold": 120_000, "elixir": 90_000})
    assert state["ended"]
    assert 3 <= state["ended_at"] <= 5  # 150k taken (screen 3), seen twice: not before, and not long after


def test_room_counts_the_storages_picked_or_all_of_them(make_game):
    from farmbot.bot import Bot

    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.storage.gold, cfg.storage.elixir = 1_000_000, 800_000
    bot = Bot(game, cfg)
    before = search.Loot(900_000, 800_000, 0)
    assert bot._room(before, []) == {"gold": 90_000, "elixir": 0}
    assert bot._room(before, ["gold"]) == {"gold": 90_000}
    cfg.attack.end_when_full = False
    assert bot._room(before, ["gold"]) is None


def test_a_dark_storage_size_before_town_hall_7_doesnt_count(make_game, monkeypatch):
    from farmbot.bot import Bot

    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.storage.gold, cfg.storage.elixir, cfg.storage.dark = 60_000, 50_000, 360_000  # dark: copied from another farm
    bot = Bot(game, cfg)
    monkeypatch.setattr(bot, "locked", lambda: {"dark": "dark elixir comes at Town Hall 7"})
    assert bot._room(search.Loot(50_000, 50_000, 0), []) == {"gold": 9_400, "elixir": 0}
    assert bot.full_storages(loot=search.Loot(60_000, 50_000, 0)) == {"gold", "elixir"}


def test_the_loot_cart_and_full_collectors_wait_while_the_storages_are_full(make_game, monkeypatch):
    from farmbot.bot import Bot
    from farmbot.tasks import village as village_tasks

    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.storage.gold, cfg.storage.elixir = 60_000, 50_000
    bot = Bot(game, cfg)
    carts, collected = [], []
    monkeypatch.setattr(village_tasks, "collect_loot_cart", lambda g: carts.append(1) or True)
    monkeypatch.setattr(village_tasks, "collect_resources", lambda g, kinds: collected.append(kinds) or [])
    # (the ice cube has no storage: it's always looked for)
    for full, cart, kinds in (({"gold", "elixir"}, [], [("dark", "ice")]), ({"gold"}, [1], [("elixir", "dark", "ice")]),
                              (set(), [1], [("gold", "elixir", "dark", "ice")])):
        carts.clear(), collected.clear()
        bot._since_home_collect = None
        monkeypatch.setattr(bot, "full_storages", lambda *a, full=full, **k: set(full))
        bot._loot_cart()
        bot._collect()
        assert carts == cart and collected == kinds, full


def test_a_card_whose_first_taps_go_nowhere_asks_for_new_points_once(make_game):
    # The view was zoomed in: the points measured on it sit inside the base.
    battle = SimulatedBattle([("troop", 12)], field=Rect(0, 60, 2000, 40))
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    cfg = Config()
    cfg.human.enabled = False
    asked = []

    def rescue():
        asked.append(1)
        return itertools.cycle([(700, 80), (900, 80)]), None

    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], iter([(1000, 500)] * 1000), cfg, rescue=rescue)
    assert battle.cards[0]["count"] == 0 and asked == [1]
    assert sum(1 for _, (x, y) in battle.deployed) == 12


def test_a_battle_still_zoomed_in_is_zoomed_out_when_no_troop_goes_out(make_game, monkeypatch, caplog):
    # Every pinch before the battle was missed, so the view passed for zoomed
    # out; the deploy points measured on it are all refused.
    battle = SimulatedBattle([("troop", 12)], field=Rect(0, 60, 2000, 40))
    pinches = []

    def zoomed_in():
        return len(pinches) <= 2  # the game misses the first two

    def screen(d):
        shot = scout_screen((1, 1), battle)
        if zoomed_in():
            shot[150:780, 150:1100] = (40, 90, 160)  # the base fills the view
        return shot

    game, device = make_game(screen, on_tap=battle.tap)
    device.zoom_out = lambda times=2: pinches.append(times) or True
    game.deselect = lambda always=False: False
    inside = {s: [(600, 500), (800, 520)] for s in ("nw", "ne", "sw", "se")}
    outside = {s: [(600, 80), (800, 80)] for s in ("nw", "ne", "sw", "se")}
    monkeypatch.setattr(attack, "deploy_edges", lambda g, c, w=False: (inside if zoomed_in() else outside, (700, 400)))
    cfg = Config()
    cfg.human.enabled = False
    cfg.attack.battle_timeout = 1
    with caplog.at_level("INFO"), pytest.raises(RuntimeError, match="return-home"):
        attack.attack(game, cfg)
    assert battle.cards[0]["count"] == 0 and len(pinches) > 2
    assert "the view was still zoomed in" in caplog.text
    assert all(y < 100 for _, (x, y) in battle.deployed)


def test_a_rescue_that_cant_zoom_out_leaves_the_card_to_the_usual_ways(make_game):
    battle = SimulatedBattle([("troop", 6)], field=Rect(0, 60, 2000, 40))
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    cfg = Config()
    cfg.attack.deploy_lines = {side: [300, 80, 1700, 80] for side in cfg.attack.deploy_lines}
    fixed = attack.cycle_points(attack.fixed_lines(game.size[0], cfg), cfg.attack.sides)
    asked = []
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], iter([(1000, 500)] * 1000), cfg, fixed,
                              rescue=lambda: asked.append(1))  # (None: nothing to change)
    assert battle.cards[0]["count"] == 0 and asked == [1]


def streamed(ms, per_second):
    """Units a held finger drops, as measured live: one at once, then a stream from 0.4 s in."""
    return 1 + int(max(ms - 400, 0) / 1000 * per_second)


def _held_battle(make_game, monkeypatch, units, per_second=6.7, field=None, share=1.0):
    """A battle whose device can hold a finger down: the selected card streams out under it."""
    battle = SimulatedBattle([("troop", units)], **({"field": field} if field else {}))
    game, device = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    holds = []

    def press(x, y, ms):
        holds.append(ms)
        for _ in range(streamed(ms, per_second)):
            battle.tap(x, y)

    device.press = press
    game.habits = {"hold_deploy"}
    monkeypatch.setattr(attack.human, "HOLD_SHARE", share)  # (1: every go a hold, while the card is big enough)
    monkeypatch.setattr(attack, "read_count", lambda g, card, cfg: battle.cards[0]["count"] or None)
    cfg = Config()
    cfg.human.enabled = False
    return battle, game, holds, cfg


def test_a_big_card_is_streamed_with_a_held_finger_and_its_last_units_tapped(make_game, monkeypatch):
    battle, game, holds, cfg = _held_battle(make_game, monkeypatch, 40)
    edges = {s: [(500 + 40 * i, 200) for i in range(6)] for s in ("nw", "ne", "sw", "se")}
    points = attack.cycle_points(edges, ["nw", "ne", "sw", "se"])
    taps = []
    real_many = game.tap_many
    game.tap_many = lambda pts, **kw: (taps.append(len(pts)), real_many(pts, **kw))
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], points, cfg, count=40)
    assert battle.cards[0]["count"] == 0 and len(battle.deployed) == 40  # never one too many
    assert len(holds) >= 3
    assert 4 <= sum(taps) <= 12  # the last few tapped
    assert 4 <= game.hold_rate <= 7  # (the stream's 6.7, read a little low)


def test_a_hold_that_drops_nothing_goes_back_to_taps(make_game, monkeypatch):
    # The points are refused: nothing leaves the card under a held finger.
    battle, game, holds, cfg = _held_battle(make_game, monkeypatch, 20, field=Rect(0, 60, 2000, 40))
    cfg.attack.deploy_lines = {side: [300, 80, 1700, 80] for side in cfg.attack.deploy_lines}
    inside = attack.cycle_points({s: [(900, 500), (950, 520)] for s in ("nw", "ne")}, ["nw", "ne"])
    fixed = attack.cycle_points(attack.fixed_lines(game.size[0], cfg), cfg.attack.sides)
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], inside, cfg, fixed, count=20)
    assert battle.cards[0]["count"] == 0 and len(holds) == 1 and game.hold_misses == 1


def test_small_cards_and_devices_that_cant_hold_are_tapped(make_game, monkeypatch):
    battle, game, holds, cfg = _held_battle(make_game, monkeypatch, 7)
    points = attack.cycle_points({s: [(500, 200), (540, 200)] for s in ("nw", "ne")}, ["nw", "ne"])
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], points, cfg, count=7) and not holds
    battle, game, holds, cfg = _held_battle(make_game, monkeypatch, 30)
    del game.device.press
    points = attack.cycle_points({s: [(500, 200), (540, 200)] for s in ("nw", "ne")}, ["nw", "ne"])
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], points, cfg, count=30) and battle.cards[0]["count"] == 0


def test_some_battles_go_in_from_fewer_sides(make_game, monkeypatch, caplog):
    battle = SimulatedBattle([("troop", 12)])
    game, _ = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    game.habits = {"few_sides"}
    edges = {"nw": [(300, 200), (340, 200)], "ne": [(1500, 200), (1540, 200)],
             "sw": [(300, 600), (340, 600)], "se": [(1500, 600), (1540, 600)]}
    monkeypatch.setattr(attack, "deploy_edges", lambda g, c, w=False: (edges, (900, 400)))
    monkeypatch.setattr(attack.human, "fewer_sides", lambda rng, sides: ["nw", "ne"])
    cfg = Config()
    cfg.human.enabled = False
    cfg.attack.battle_timeout = 1
    with caplog.at_level("INFO"), pytest.raises(RuntimeError, match="return-home"):
        attack.attack(game, cfg)
    assert "goes in from the nw and ne sides" in caplog.text
    assert battle.cards[0]["count"] == 0 and all(y < 300 for _, (x, y) in battle.deployed)


def test_fewer_sides_that_are_refused_bring_the_other_sides_in(make_game, caplog):
    # The one side picked runs through the base: the sides kept back take the
    # troops, and the fast taps aren't switched off over it.
    battle = SimulatedBattle([("troop", 30)], field=Rect(0, 60, 2000, 40))
    game, device = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    stopped = []
    device.stop_fast_taps = lambda: stopped.append(1) or True
    cfg = Config()
    cfg.human.enabled = False
    edges = {"nw": [(500, 80), (700, 80)], "ne": [(1300, 80), (1500, 80)],
             "sw": [(500, 600), (700, 650)], "se": [(1300, 600), (1500, 650)]}
    points = attack.cycle_points(edges, ["sw"], spare=["nw", "ne", "se"])
    assert points.live == ["sw"] and points.reserve == ["nw", "ne", "se"]
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    with caplog.at_level("INFO"):
        assert attack.deploy_card(game, cards[0], points, cfg, count=30)
    assert battle.cards[0]["count"] == 0 and not stopped
    assert "bringing in nw, ne, se" in caplog.text and all(y < 100 for _, (x, y) in battle.deployed)


def test_a_card_on_refused_points_keeps_the_fast_taps_once_bursts_have_landed(make_game):
    # 30 Nov: a base whose sides were all refused switched the fast taps off
    # ("not reaching the game") though the bursts had landed that battle, and
    # every later deploy of the session went three times slower.
    battle = SimulatedBattle([("troop", 6), ("troop", 6)], field=Rect(0, 60, 2000, 40))
    game, device = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    stopped = []
    device.stop_fast_taps = lambda: stopped.append(1) or True
    cfg = Config()
    cfg.human.enabled = False
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], attack.cycle_points({"nw": [(500, 80), (700, 80)]}, ["nw"]), cfg,
                              count=6)
    assert battle.cards[0]["count"] == 0
    attack.deploy_card(game, cards[1], attack.cycle_points({"sw": [(500, 600), (700, 650)]}, ["sw"]), cfg, count=6)
    assert battle.cards[1]["count"] == 6 and not stopped  # (refused points, not lost taps)
    # Where no burst has landed yet, a stall still switches them off (an emulator they don't reach).
    fresh = SimulatedBattle([("troop", 6)], field=Rect(0, 60, 2000, 40))
    game, device = make_game(lambda d: scout_screen((1, 1), fresh), on_tap=fresh.tap)
    device.stop_fast_taps = lambda: stopped.append(1) or False
    card, = attack.armybar.find_cards(game.refresh(), cfg.bar)
    attack.deploy_card(game, card, attack.cycle_points({"sw": [(500, 600), (700, 650)]}, ["sw"]), cfg, count=6)
    assert stopped


class NextCardBattle(SimulatedBattle):
    """As the game: once a card is empty, the next one is selected by itself."""

    def tap(self, x, y):
        super().tap(x, y)
        if self.selected is not None and self.cards[self.selected]["count"] == 0 \
                and self.selected + 1 < len(self.cards):
            self.selected += 1


def test_a_hold_never_runs_into_the_next_card_even_as_the_stream_speeds_up(make_game, monkeypatch):
    battle = NextCardBattle([("troop", 60), ("troop", 20)])
    game, device = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    holds = []

    def press(x, y, ms):
        holds.append(ms)
        rate = min(5.0 * 1.25 ** (len(holds) - 1), 12.0)  # each hold a quarter quicker than the last
        for _ in range(streamed(ms, rate)):
            battle.tap(x, y)

    device.press = press
    game.habits = {"hold_deploy"}
    monkeypatch.setattr(attack, "read_count", lambda g, card, cfg: battle.cards[
        0 if card.left < 450 else 1]["count"] or None)
    cfg = Config()
    cfg.human.enabled = False
    points = attack.cycle_points({s: [(500 + 40 * i, 200) for i in range(6)] for s in ("nw", "ne")}, ["nw", "ne"])
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], points, cfg, count=60)
    assert battle.cards[0]["count"] == 0 and battle.cards[1]["count"] == 20  # the next card untouched
    assert sum(points.dropped.values()) >= 60  # the held units count towards their sides


def test_a_held_finger_slides_along_the_side_where_the_device_can(make_game, monkeypatch):
    # The troops go down in a line, as a person drags them out: the finger
    # rests on the first point (a move at once would drag the view), then
    # runs along the side's points, never across to its far end.
    battle, game, holds, cfg = _held_battle(make_game, monkeypatch, 30)
    slides = []

    def drag(path, ms):
        slides.append((path, ms))
        for i in range(streamed(ms, 6.7)):
            battle.tap(*path[min(i * len(path) // 8, len(path) - 1)])
        return True

    game.device.drag = drag
    side = [(400 + 30 * i, 200) for i in range(12)]
    edges = {"nw": side, "ne": [(x, 500) for x, _ in side]}
    points = attack.cycle_points(edges, ["nw", "ne"])
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], points, cfg, count=30)
    assert battle.cards[0]["count"] == 0 and len(battle.deployed) == 30
    assert len(slides) >= len(holds)  # mostly slid; now and then held on one spot
    for path, _ms in slides:
        assert path[0] == path[1]  # the finger rests before it moves
        assert len({y for _, y in path}) == 1  # along one side
        steps = [abs(b[0] - a[0]) for a, b in zip(path, path[1:])]
        assert max(steps) <= 130
    assert any(path[-1] != path[0] for path, _ in slides)
    assert len({p for _, p in battle.deployed}) > 8  # spread out, not on one spot
    assert points.heart() is not None


def test_a_slide_path_rests_then_moves_evenly_and_never_fast():
    import math

    from farmbot import human

    path = human.slide_path([(0, 0), (100, 0), (100, 100)], 2500)
    assert path[0] == path[1] == (0, 0) and path[-1] == (100, 100)  # time enough for all of it
    moving = path[path.count((0, 0)) - 1:]
    steps = [abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(moving, moving[1:])]
    assert max(steps) - min(steps) <= 2 and 4 <= len(path) <= 18
    for ms in (700, 1200, 1800, 2500):
        path = human.slide_path([(0, 0), (900, 0)], ms)
        still = path.count((0, 0)) - 1
        gap = ms / (len(path) - 1) / 1000
        if ms >= 1200:  # about 0.6 s of it still, when the slide is long enough
            assert 0.6 <= still * gap <= 0.8
        # Never quicker than SLIDE_SPEED: a finger that moves fast drags the view instead.
        quickest = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])) / gap
        assert quickest <= human.SLIDE_SPEED * 1.1 and path[-1][0] < 900


def test_a_big_card_goes_down_in_a_mix_of_held_fingers_and_taps(make_game, monkeypatch):
    # As a person does it: some of it streamed, some tapped, not all one way.
    import random

    battle, game, holds, cfg = _held_battle(make_game, monkeypatch, 60, share=0.5)
    game.rng = random.Random(4)
    edges = {s: [(500 + 40 * i, 200) for i in range(8)] for s in ("nw", "ne", "sw", "se")}
    points = attack.cycle_points(edges, ["nw", "ne", "sw", "se"])
    taps = []
    real_many = game.tap_many
    game.tap_many = lambda pts, **kw: (taps.append(len(pts)), real_many(pts, **kw))
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_card(game, cards[0], points, cfg, count=60)
    assert battle.cards[0]["count"] == 0 and len(battle.deployed) == 60
    assert len(holds) >= 2 and sum(taps) > 12  # both, and more taps than just the last few


def test_the_warden_is_the_first_hero_down(make_game, monkeypatch):
    battle = SimulatedBattle([("single", 1), ("single", 1), ("single", 1)])
    game, device = make_game(lambda d: scout_screen((1, 1), battle), on_tap=battle.tap)
    cfg = Config()
    cards = attack.armybar.find_cards(game.refresh(), cfg.bar)
    points = attack.cycle_points({s: [(500, 200), (540, 200)] for s in ("nw", "ne")}, ["nw", "ne"])
    warden = cards[2]
    for _ in range(5):  # whatever order the others go in
        battle.deployed.clear()
        for c in battle.cards:
            c["count"] = 1
        attack.place_singles(game, cards, points, cfg, own={warden: iter([(777, 333)] * 9)})
        x, y = battle.deployed[0][1]
        assert abs(x - 777) <= 4 and abs(y - 333) <= 4  # (the tap's own few px either way)


def _upgrade_steps(make_game, monkeypatch, order, full=("gold", "elixir")):
    """A round's upgrades and walls, in the order run: (what, its kinds, walls after)."""
    from farmbot.tasks import upgrade as upgrade_tasks
    from farmbot.tasks import village as village_tasks
    game, _ = make_game(lambda d: _bars_screen(set()))
    cfg = _sized(Config())
    cfg.upgrade.enabled = cfg.walls.enabled = True
    cfg.upgrade.order = order
    cfg.bot.collect_loot_cart = cfg.bot.clear_gravestones = cfg.bot.collect_resources = False
    cfg.clan.request_troops = cfg.clan.donate = False
    bot = Bot(game, cfg)
    monkeypatch.setattr(bot, "full_storages", lambda *a, **k: set(full))
    steps = []

    def ups(g, c, r, full, kinds=None, walls_after=None, survey=None, **k):
        steps.append(("upgrades", list(kinds), walls_after))
        return 0

    monkeypatch.setattr(upgrade_tasks, "upgrade", ups)
    monkeypatch.setattr(village_tasks, "upgrade_walls",
                        lambda *a, last=None, **k: steps.append(("walls", last)) or 0)
    monkeypatch.setattr(village_tasks, "deselect", lambda g: None)
    bot.maintain_village()
    return steps


def test_walls_last_in_the_order_go_after_every_upgrade_as_they_always_did(make_game, monkeypatch):
    steps = _upgrade_steps(make_game, monkeypatch, ["pets", "hero", "research", "building", "walls"])
    assert steps == [("upgrades", ["pets", "hero", "research", "building"], True), ("walls", True)]


def test_walls_higher_in_the_order_come_before_the_upgrades_below_them(make_game, monkeypatch):
    steps = _upgrade_steps(make_game, monkeypatch, ["pets", "walls", "hero", "research", "building"])
    # Pets first (a builder kept for the walls), then the walls (not the round's last), then the
    # rest, keeping no builder back.
    assert steps == [("upgrades", ["pets"], True), ("walls", False),
                     ("upgrades", ["hero", "research", "building"], False)]
    steps = _upgrade_steps(make_game, monkeypatch, ["walls", "pets", "hero", "research", "building"])
    assert steps == [("walls", False), ("upgrades", ["pets", "hero", "research", "building"], False)]
    # No storage full: no upgrades after them, so the walls are the round's last (put back for the battle).
    steps = _upgrade_steps(make_game, monkeypatch, ["walls", "pets", "hero", "research", "building"], full=())
    assert steps == [("walls", True)]


def _builder_upgrade_steps(make_game, monkeypatch, order, full=("gold", "elixir")):
    """The builder base round's upgrades and walls, in the order run."""
    from types import SimpleNamespace
    from farmbot.tasks import builder as builder_tasks
    from farmbot.tasks import upgrade as upgrade_tasks
    game, _ = make_game(lambda d: _bars_screen(set()))
    cfg = Config()
    cfg.storage.builder_gold, cfg.storage.builder_elixir, cfg.storage.builder_read = 3_000_000, 3_000_000, False
    cfg.builder.collect_cart = cfg.builder.collect_resources = False
    cfg.builder.upgrade = cfg.builder.walls = True
    cfg.builder.upgrade_order = order
    bot = Bot(game, cfg)
    monkeypatch.setattr(screen_check, "settle", lambda g, steps=None: screen_check.Screen.BUILDER)
    monkeypatch.setattr(bot, "full_storages", lambda *a, **k: set(full))
    steps = []
    monkeypatch.setattr(upgrade_tasks, "upgrade_builder_base",
                        lambda g, c, r, full, kinds=None, walls_after=None, **k:
                        steps.append(("upgrades", list(kinds), walls_after)) or 0)
    monkeypatch.setattr(builder_tasks, "upgrade_walls", lambda *a, last=None, **k: steps.append(("walls", last)) or 0)
    monkeypatch.setattr(builder_tasks, "attack", lambda g, c, on_stage=None, **kw: SimpleNamespace(stages=1, screen=None))
    assert bot.builder_cycle()
    return steps


def test_builder_base_walls_take_their_place_in_the_order_too(make_game, monkeypatch):
    steps = _builder_upgrade_steps(make_game, monkeypatch, ["research", "hero", "building", "walls"])
    assert steps == [("upgrades", ["research", "hero", "building"], True), ("walls", True)]  # as always
    steps = _builder_upgrade_steps(make_game, monkeypatch, ["research", "walls", "hero", "building"])
    assert steps == [("upgrades", ["research"], True), ("walls", False),
                     ("upgrades", ["hero", "building"], False)]
    steps = _builder_upgrade_steps(make_game, monkeypatch, ["walls", "research", "hero", "building"], full=())
    assert steps == [("walls", True)]  # nothing full: no upgrades after them


def _cart_bot(make_game, monkeypatch, elixir, since, calls):
    from farmbot.tasks import builder as builder_tasks
    from farmbot.tasks.search import Loot
    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.storage.builder_gold, cfg.storage.builder_elixir, cfg.storage.builder_read = 3_000_000, 3_000_000, False
    cfg.builder.collect_cart = True
    cfg.builder.cart_every_min = cfg.builder.cart_every_max = 5
    bot = Bot(game, cfg)
    bot.read_resources = lambda *a: Loot(0, elixir, 0)
    bot._since_cart = since
    monkeypatch.setattr(builder_tasks, "collect_elixir_cart",
                        lambda g, full_only=False: calls.append(full_only) or full_only)
    return bot


def test_a_full_elixir_cart_is_collected_before_its_turn(make_game, monkeypatch):
    calls = []
    bot = _cart_bot(make_game, monkeypatch, 1_000_000, 1, calls)
    assert bot._elixir_cart() and calls == [True]
    assert bot._since_cart == 0


def test_the_elixir_cart_waits_while_the_elixir_storage_is_full(make_game, monkeypatch):
    calls = []
    bot = _cart_bot(make_game, monkeypatch, 3_000_000, 9, calls)
    assert not bot._elixir_cart() and calls == []
    assert bot._since_cart == 9  # still due once there's room


def test_the_elixir_cart_is_emptied_on_its_turn_full_or_not(make_game, monkeypatch):
    calls = []
    bot = _cart_bot(make_game, monkeypatch, 1_000_000, 5, calls)
    bot._elixir_cart()
    assert calls == [False] and bot._since_cart == 0


def test_loot_taken_never_counts_more_left_than_scouting_saw():
    # Scouting read no dark elixir; in battle some was read. The share taken stays in 0-1.
    from farmbot.tasks.search import Loot

    target, left = Loot(160_000, 350_000, 0), Loot(80_000, 180_000, 2_000)
    assert 0.45 < attack.taken_share(target, left, Config()) < 0.55



def test_live_rage_between_waves_then_remaining_troops(make_game, monkeypatch):
    """Exercise the real queue, wait frames, selection border and count verification."""
    import cv2

    battle = SimulatedBattle([("troop", 6), ("spell", 1)])

    def screens(device):
        img = scout_screen((1, 1), battle)
        if battle.deployed:
            for y in (330, 346, 362):
                img[y:y+4, 960:994] = (0, 255, 0)
        if battle.selected == 1:
            cv2.rectangle(img, (504, 765), (598, 870), (255, 255, 255), 5)
        if not any(c["count"] for c in battle.cards):
            draw_button(img, "buttons/return_home", 900, 300)
        return img

    game, _ = make_game(screens, on_tap=battle.tap)
    cfg = Config()
    cfg.attack.waves = 2
    cfg.attack.wave_speed = 5
    cfg.attack.battle_timeout = 5
    cfg.human.enabled = False
    monkeypatch.setattr(attack.tactical_vision, "scan_base", lambda *a, **kw: None)
    monkeypatch.setattr(attack.roles, "pictures", lambda lib: {"rage_spell": []})
    monkeypatch.setattr(attack.roles, "identify", lambda img, cards, known: {
        c: "rage_spell" if c.left > 480 else "dragon" for c in cards})
    monkeypatch.setattr(attack, "read_count", lambda g, c, cfg: battle.cards[int(c.left > 480)]["count"] or None)
    attack.attack(game, cfg)
    assert [kind for kind, _ in battle.deployed] == ["troop"]*3 + ["spell"] + ["troop"]*3
    assert near(battle.deployed[3][1], 977, 348)


def test_fully_refused_troop_gets_one_more_turn_after_other_cards(make_game, monkeypatch):
    battle = SimulatedBattle([("troop", 2), ("troop", 3)])

    def screens(device):
        img = scout_screen((1, 1), battle)
        if not any(c["count"] for c in battle.cards):
            draw_button(img, "buttons/return_home", 900, 300)
        return img

    real_deploy = attack.deploy_card
    attempts = []

    def refuse_first(game, card, *args, **kwargs):
        attempts.append(card.left)
        if len(attempts) == 1:
            return None
        return real_deploy(game, card, *args, **kwargs)

    monkeypatch.setattr(attack, "deploy_card", refuse_first)
    game, _ = make_game(screens, on_tap=battle.tap)
    cfg = Config()
    cfg.attack.battle_timeout = 5
    attack.attack(game, cfg)
    assert len(attempts) == 3 and attempts[0] == attempts[2] != attempts[1]
    assert len(battle.deployed) == 5
