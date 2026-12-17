"""A wall row tapped twice when the list didn't take it, sides moved onto
the red line a refused tap shows, and a run's summary on Discord."""

from datetime import datetime, timedelta
from types import SimpleNamespace

from farmbot.bot import Bot
from farmbot.config import Config
from farmbot.game import T
from farmbot.notify import Notifier
from farmbot.tasks import attack, village

from conftest import blank_screen
from test_redline import base_screen, diamond_distance


class ListGame:
    """Just enough of a Game for tapping a wall row: the first ``ignored``
    taps leave the list open (the row stays), later ones select a wall."""

    def __init__(self, ignored: int, list_closes: bool = False):
        self.taps, self.ignored, self.list_closes, self.selected = [], ignored, list_closes, False
        self.row = SimpleNamespace(x=300, y=400, w=80, h=20)

    def tap_match(self, m):
        self.taps.append((m.x, m.y))
        if len(self.taps) > self.ignored:
            self.selected = True

    def wait_for(self, name, timeout):
        return self.row if self.selected and name in (T.UPGRADE, T.BB_UPGRADE) else None

    def find_all(self, name):
        return [] if self.list_closes or self.selected else [self.row]


def test_a_wall_row_the_list_didnt_take_is_tapped_again():
    game = ListGame(ignored=1)
    assert village.select_wall(game, game.row)
    assert len(game.taps) == 2


def test_a_wall_row_is_not_tapped_again_once_the_list_closed():
    game = ListGame(ignored=5, list_closes=True)
    assert not village.select_wall(game, game.row)
    assert len(game.taps) == 1  # the list closed: the row's place is the village now


def test_the_builder_base_wall_row_is_tapped_again_too():
    game = ListGame(ignored=1)
    assert village.select_wall(game, game.row, T.BB_UPGRADE)


def test_a_refused_side_moves_onto_the_red_line_it_shows():
    cfg = Config()
    inside = {s: [(600, 460), (620, 470)] for s in ("nw", "ne", "sw", "se")}  # deep in the base
    points = attack.cycle_points(inside, ["nw", "ne", "sw", "se"])
    points.landed("ne")  # troops already land there: it stays
    assert points.redraw("sw", base_screen(), cfg)
    assert "sw" in points.redrawn and "ne" not in points.redrawn - {"sw"}
    sw = [next(points.streams["sw"]) for _ in range(5)]
    assert all(diamond_distance(p) > 0.9 for p in sw)  # on the line, not in the base
    assert next(points.streams["ne"]) in inside["ne"]
    assert not points.redraw("sw", base_screen(), cfg)  # once per side


def test_no_red_line_on_screen_leaves_the_side_to_be_dropped():
    cfg = Config()
    points = attack.cycle_points({s: [(600, 460)] for s in ("nw", "sw")}, ["nw", "sw"])
    assert not points.redraw("sw", blank_screen(), cfg)
    assert points.refused("sw")


def test_the_stop_message_sums_up_the_run(make_game):
    sent = []
    cfg = Config()
    cfg.notify.desktop = True
    clock = {"now": datetime(2026, 11, 1, 9, 0)}
    game, _ = make_game(lambda d: blank_screen())
    bot = Bot(game, cfg, now=lambda: clock["now"],
              notifier=Notifier(cfg.notify, background=False, desktop=lambda title, body: sent.append((title, body))))
    bot._session_start = clock["now"]
    clock["now"] += timedelta(hours=2, minutes=5)
    bot.session.update({"walls": 37, "super troops": 2})
    bot.notifier.send("Bot stopped", "", attacks=12, fields=bot.session_fields())
    _, body = sent[0]
    assert "⚔️ Attacks: 12" in body and "⏱️ Ran for: 2h 05m" in body
    assert "🧱 Walls upgraded: 37" in body and "⭐ Super troops boosted: 2" in body
    assert "🔨 Upgrades started" not in body  # nothing to say


def test_the_gem_count_beside_an_open_list_is_not_a_gem_price():
    # With Buildings & Heroes open the resource bar moves left: its gem count
    # sits above the "Upgrade Walls" window, which asks only for gold.
    import cv2

    from conftest import REPO_TEMPLATES, fixture, paste
    from farmbot.tasks.build_list import GEM_ABOVE_BUTTON, GEM_BELOW_BUTTON, shows_gems

    gem = cv2.imread(str(REPO_TEMPLATES / "icons" / "gem.png"))
    screen, okay_y = fixture("walls_okay_list_open.png"), 566
    assert not shows_gems(screen, okay_y - GEM_ABOVE_BUTTON, okay_y + GEM_BELOW_BUTTON, gem)
    priced = screen.copy()
    paste(priced, cv2.resize(gem, None, fx=0.85, fy=0.85), 780, 545)  # a gem price on Okay
    assert shows_gems(priced, okay_y - GEM_ABOVE_BUTTON, okay_y + GEM_BELOW_BUTTON, gem)


def test_search_minimums_left_as_they_start_follow_the_storages():
    from farmbot.config import SEARCH_DEFAULTS, search_minimums_for

    full = {"gold": 21_000_000, "elixir": 21_000_000, "dark": 360_000}
    assert search_minimums_for(full, dict(SEARCH_DEFAULTS)) == {"gold": 500_000, "elixir": 500_000, "dark": 4_000}
    # Any one changed by hand: they're the player's, all left alone.
    assert search_minimums_for(full, {**SEARCH_DEFAULTS, "gold": 400_000}) == {}
    assert search_minimums_for({"gold": 21_000_000}, dict(SEARCH_DEFAULTS)) == {}  # not all read


def test_small_storages_ask_what_bases_near_them_offer():
    from farmbot.config import SEARCH_DEFAULTS, search_minimums_for
    small = {"gold": 16_000, "elixir": 16_000}
    assert search_minimums_for(small, dict(SEARCH_DEFAULTS)) == {"gold": 5_000, "elixir": 5_000}
    # what older versions set (a whole step, more than the storage holds) is refit
    old = {**SEARCH_DEFAULTS, "gold": 50_000, "elixir": 50_000}
    assert search_minimums_for(small, old) == {"gold": 5_000, "elixir": 5_000}
    # bigger storages never ask less than a smaller one would
    asks = [search_minimums_for({"gold": g, "elixir": g}, dict(SEARCH_DEFAULTS)).get("gold", 300_000)
            for g in (10_000, 50_000, 200_000, 1_000_000, 2_000_000, 4_000_000, 20_000_000)]
    assert asks == sorted(asks)


def test_amounts_from_before_1_5_3_move_to_the_new_ones():
    from farmbot.config import SEARCH_DEFAULTS, search_minimums_for
    old_th14 = {**SEARCH_DEFAULTS, "gold": 450_000, "elixir": 450_000}  # never typed in
    assert search_minimums_for({}, old_th14, town_hall=14) == {"gold": 900_000, "elixir": 900_000}
    typed = {**SEARCH_DEFAULTS, "gold": 450_000, "elixir": 420_000}
    assert search_minimums_for({}, typed, town_hall=14) == {}


def test_suggested_amounts_go_up_with_the_town_hall():
    from farmbot.config import MAX_TOWN_HALL, town_hall_minimums
    golds = [town_hall_minimums(t)["gold"] for t in range(1, MAX_TOWN_HALL + 1)]
    assert golds == sorted(golds) and all(town_hall_minimums(t)["dark"] == 0 for t in range(1, 19))
