from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from farmbot import accounts, catalog, redact, screens
from farmbot.bot import Bot
from farmbot.config import Config, load_config, save_config
from farmbot.device import AdbDevice, DeviceError
from farmbot.game import Game, Stopped
from farmbot.geometry import Rect
from farmbot.tasks import search, village
from farmbot.vision import Match


KINDS = {
    "stone": ("remove_stones", "Stone", "gold"),
    "tree": ("remove_trees", "Tree", "elixir"),
    "bush": ("remove_bushes", "Bush", "elixir"),
    "trunk": ("remove_trunks", "Trunk", "elixir"),
    "mushroom": ("remove_mushrooms", "Mushroom", "elixir"),
    "gem_box": ("remove_gem_boxes", "Gem Box", "elixir"),
}
CASES = [
    ("stone", 500, "paid"), ("stone", 10_000, "crowded"), ("stone", 20_000, "paid"),
    ("stone", 10_000, "clipped price"), ("stone", 10_001, "wrong fallback price"),
    ("tree", 2_000, "paid"), ("tree", 7_500, "paid"), ("tree", 10_000, "paid"),
    ("gem_box", 1_000, "paid"), ("gem_box", 1_000, "ambiguous"),
    ("gem_box", 1_000, "off"), ("gem_box", 1_000, "master off"), ("gem_box", 999, "price"),
    ("gem_box", 1_000, "other enabled"), ("stone", 500, "no ADB"),
    ("bush", 250, "paid"), ("bush", 251, "price"), ("bush", 250, "protected"),
    ("trunk", 1000, "bright title"), ("trunk", 1001, "price"),
    ("trunk", 1000, "seasonal title"), ("trunk", 1000, "OCR dropped suffix"),
    ("trunk", 1000, "tree title"), ("trunk", 1000, "building"), ("trunk", 1000, "floor"),
    ("mushroom", 100, "paid"), ("mushroom", 1_100, "price"),
    ("mushroom", 100, "protected"), ("mushroom", 100, "currency"), ("mushroom", 100, "floor"),
    ("tree", 2_000, "protected"), ("tree", 2_000, "currency"),
    ("stone", 500, "building"), ("stone", 500, "camera"), ("stone", 500, "account"),
    ("tree", 7_500, "bright title"), ("tree", 7_500, "seasonal title"),
    ("tree", 10_000, "bright title with foliage"),
    ("tree", 7_500, "OCR dropped suffix"),
    ("stone", 20_000, "bright title"), ("stone", 20_000, "seasonal title"),
    ("stone", 20_000, "OCR dropped suffix"), ("stone", 500, "floor"), ("tree", 10_000, "floor"), ("gem_box", 1_000, "floor"),
    ("gem_box", 1_000, "disconnect"), ("stone", 500, "wrong debit"),
    ("tree", 7_500, "unknown debit"), ("gem_box", 1_000, "other currency changed"),
]


@pytest.mark.parametrize("kind,price,case", CASES)
def test_obstacle_checkout_in_normal_home(monkeypatch, kind, price, case):
    flag, label, currency = KINDS[kind]
    cfg = Config()
    cfg.bot.remove_obstacles = case != "master off"
    for option, _, _ in KINDS.values():
        setattr(cfg.bot, option, False)
    setattr(cfg.bot, flag, case != "off")
    cfg.bot.remove_stones |= case == "other enabled"
    cfg.storage.read = False
    cfg.storage.gold = cfg.storage.elixir = 100_000
    cfg.search.min_own_gold_share = cfg.walls.keep_elixir = .05
    floor = 5_000
    balance = price + floor - (case == "floor")
    wallet = replace(search.Loot(30_000, 30_000, 9), **{currency: balance})
    expected = replace(wallet, **{currency: balance - price})
    events = []
    panel = False
    pay_sent = False
    now = 0

    bot = Bot.__new__(Bot)
    bot.config = cfg
    bot._left_selected = bot._home_fresh = bot._pending = False
    bot._account_mask = object()
    bot._now = lambda: datetime(2026, 12, 1, 12)
    monkeypatch.setattr(village, "OBSTACLE_LOOKS", ())  # (the look behind the buttons: its own test)
    bot._extra_paused, bot._extra_fails = {}, Counter()
    bot.read_army, bot._account = set(), None  # (Read my army: not asked)
    for name in ("read_storage_max", "know_village", "checkpoint", "_collect", "_loot_cart",
                 "_gravestones", "_treasury", "_craft_orders", "_snacks", "_clan_visit", "_capital",
                 "_clan_games", "_browse", "_centred", "status"):
        setattr(bot, name, Mock(__name__=name))

    def _upgrades():
        events.append("upgrades")

    bot._upgrades = _upgrades
    game = bot.game = Game(None, SimpleNamespace(scales={}))
    game.rng = None
    game.scale = 1.0
    game.ledger = Mock()
    game.uses = lambda _: False
    game.screen = np.zeros((920, 1177, 3), dtype=np.uint8)
    game.refresh = lambda: game.screen
    game.deselect = Mock()
    game.check_in_front = Mock()
    game.clock = lambda: now
    game.has = lambda _: True
    target = Match(f"obstacles/map/{kind}", 530, 380, .82 if kind == "gem_box" else .95, 22, 30)
    second = Match(target.name, 600, 350, .97, 22, 30)

    def find_all(name, threshold=None, region=None):
        # (Stones are looked for only beside the Gem Box: is it a Stone instead?)
        # (after it's removed, the round goes on to look for Stones on the map)
        assert name != "obstacles/map/stone" or case != "other enabled" or region != village.OBSTACLE_MAP or pay_sent
        if name == target.name:
            assert threshold == village.OBSTACLE_HAZE_CONFIDENCE  # (each picture then kept at its own cutoff)
            assert region == village.OBSTACLE_MAP
            if pay_sent:
                return []  # removed: gone from the map
            return [target, second] if case in {"ambiguous", "crowded"} else [target]
        if name.startswith("obstacles/map/"):
            return []  # no other kind's picture fits there better
        if not panel or case == "building":
            return []
        assert threshold == .90
        panel_currency = ("gold" if currency == "elixir" else "elixir") if case == "currency" else currency
        return {
            f"obstacles/title/{kind}": [Match(name, 589, 669, .99, 62, 24)],
            "obstacles/remove": [Match(name, 589, 774, .99, 35, 15)],
            f"obstacles/{panel_currency}": [Match(name, 589, 739, .99, 14, 14)],
        }.get(name, [])

    def select(match):
        nonlocal panel
        assert match == (second if case == "crowded" else target)
        events.append("select")
        panel = not panel  # (tapped again, a selected obstacle is dropped)

    def dispatch(x, y):
        nonlocal pay_sent, panel
        assert (x, y) == (589, 774)
        events.append("pay")
        pay_sent, panel = True, False  # (removed: its panel goes with it)
        if case == "disconnect":
            raise DeviceError("simulated ADB response loss")

    def read_bank(*_):
        if not pay_sent:
            return wallet
        if case == "unknown debit":
            return None
        if case == "wrong debit":
            return wallet
        if case == "other currency changed":
            return replace(expected, gold=expected.gold - 1)
        return expected

    def wait(seconds, **_):
        nonlocal now
        now += seconds

    game.find_all = find_all
    game.tap_match = select

    def read_price(region, _font, style=None):
        if kind == "mushroom":
            assert region == Rect(540, 696, 98, 26)
            assert style is not None and style.min_value == 225
        if case in ("clipped price", "wrong fallback price"):
            assert region in (Rect(540, 690, 98, 30), Rect(540, 696, 98, 26))
            return None if region.y == 690 else price
        return price

    game.read_number = read_price
    game.wait = wait
    game.device = SimpleNamespace() if case == "no ADB" else SimpleNamespace(tap_once=dispatch)
    for name in ("leave_battle", "clear_popups", "close_all_windows", "deselect"):
        monkeypatch.setattr(village, name, Mock())
    monkeypatch.setattr(village, "_obstacle_view_offset", lambda *_: None if case == "camera" else (0, 0))
    monkeypatch.setattr(screens, "identify", lambda *_, **__: screens.Screen.HOME)
    monkeypatch.setattr(accounts, "name_mask", lambda _: None if case == "account" else bot._account_mask)
    monkeypatch.setattr(accounts, "likeness", lambda *_: 1.0)
    alternate_titles = {"bright title", "bright title with foliage", "seasonal title", "OCR dropped suffix"}
    if case in alternate_titles:
        band = village.OBSTACLE_TITLE
        pixels = game.screen[band.y:band.y + band.h, band.x:band.x + band.w]
        pixels[12:36, 94:198] = (180, 240, 255)
        pixels[4:10, 27:35] = (180, 240, 255)  # foliage glint above the title
        pixels[22:24, 34:36] = (180, 196, 201)  # small isolated highlight
        if case == "OCR dropped suffix":
            pixels[14:35, 207:218] = (180, 196, 201)  # a pale letter the bright filter would drop
        if case == "bright title with foliage":
            pixels[19:24, 205:208] = (180, 240, 255)
            pixels[21:24, 214:218] = (180, 240, 255)

    def read_title(_, zoom):
        if case in alternate_titles:
            if zoom == 2.0:
                return [(Rect(94, 11, 104, 26), {"stone": "Stoue", "tree": "nee", "trunk": "TRONk"}[kind])]
            if case == "seasonal title":
                return [(Rect(57, 9, 178, 30), f"Winter {label}")]
            if kind == "tree" and zoom != 2.5:
                return [(Rect(94, 9, 102, 30), "Teee")]
            return [(Rect(94, 9, 102, 30), label)]
        title = {"protected": "Curious Stump", "tree title": "Tree"}.get(case, label)
        return [(Rect(100, 10, 88, 25), title)]

    monkeypatch.setattr(redact, "read_text", read_title)
    monkeypatch.setattr(search, "own_resources", read_bank)

    uncertain = {"disconnect", "wrong debit", "unknown debit", "other currency changed"}
    if case in uncertain:
        with pytest.raises(Stopped, match="debit could not be verified"):
            bot.maintain_village()
    else:
        bot.maintain_village()

    verified = case in {"paid", "crowded", "other enabled", "bright title", "bright title with foliage", "clipped price"}
    assert not bot._left_selected  # no Build list next round: nothing is left selected
    sent = case in uncertain or verified
    selected = case not in {"off", "master off", "ambiguous", "no ADB"}
    # One it won't pay for is tapped again: dropped without the Build list.
    taps = 1 if sent or case in {"camera", "account"} else 2
    assert events == ["upgrades"] + (["select"] * taps if selected else []) + (["pay"] if sent else [])
    assert not panel or case in {"camera", "account"}


def test_obstacle_setting_round_trips_with_stock_defaults(tmp_path):
    path = tmp_path / "farmbot.toml"
    cfg = load_config(None)
    assert not cfg.bot.remove_obstacles
    assert all(getattr(cfg.bot, name) is True for name, _, _ in KINDS.values())
    cfg.bot.remove_trees = cfg.bot.remove_stones = False
    save_config(cfg, path)
    cfg = load_config(path)
    assert cfg.bot.remove_gem_boxes and cfg.bot.remove_bushes and cfg.bot.remove_trunks and cfg.bot.remove_mushrooms
    assert not cfg.bot.remove_obstacles
    assert not cfg.bot.remove_trees and not cfg.bot.remove_stones


@pytest.mark.parametrize("old_tree", [False, True])
def test_legacy_obstacle_settings_keep_only_previously_enabled_kinds(tmp_path, old_tree):
    path = tmp_path / "farmbot.toml"
    path.write_text(f"[bot]\n# Keep this comment\nremove_trees = {str(old_tree).lower()}\n")
    cfg = load_config(path)
    assert cfg.bot.remove_obstacles is old_tree
    assert cfg.bot.remove_trees is old_tree
    assert all(not getattr(cfg.bot, name) for name, _, _ in KINDS.values() if name != "remove_trees")
    cfg.bot.remove_obstacles = not old_tree
    save_config(cfg, path)
    assert "# Keep this comment" in path.read_text()
    saved = load_config(path).bot
    assert saved.remove_obstacles is not old_tree
    assert saved.remove_trees is old_tree and not saved.remove_gem_boxes


@pytest.mark.parametrize("flag,contents", [
    ("remove_obstacles", 'remove_obstacles = "false"'),
    ("remove_gem_boxes", 'remove_obstacles = true\nremove_gem_boxes = "false"'),
    ("remove_trees", 'remove_trees = "true"'),
    ("remove_stones", "remove_stones = 1"),
])
def test_obstacle_settings_reject_nonbooleans_on_load(tmp_path, flag, contents):
    path = tmp_path / "farmbot.toml"
    path.write_text(f"[bot]\n{contents}\n")
    with pytest.raises(ValueError, match=rf"bot\.{flag} must be true or false"):
        load_config(path)


def test_adb_payment_tap_does_not_retry():
    device = AdbDevice.__new__(AdbDevice)
    device.adb_path, device.serial, device._server = "adb", "example", []
    device._call = Mock(side_effect=DeviceError("request may have been sent"))
    device._adb = Mock()
    with pytest.raises(DeviceError):
        device.tap_once(15, 30)
    device._call.assert_called_once_with(
        ["adb", "-s", "example", "shell", "input", "tap", "15", "30"],
        ("shell", "input", "tap", "15", "30"),
    )
    device._adb.assert_not_called()


@pytest.mark.parametrize("kind", KINDS)
def test_obstacle_pictures_can_be_added_through_the_catalog(tmp_path, kind):
    from farmbot.vision import TemplateLibrary

    library = TemplateLibrary(tmp_path)
    game = SimpleNamespace(has=library.has)
    assert not village.obstacle_pictures(game, kind)
    keys = (f"obstacles/map/{kind}", f"obstacles/title/{kind}",
            "obstacles/remove", "obstacles/gold", "obstacles/elixir")
    for key in keys:
        picture = catalog.BY_NAME[key]
        assert not picture.required and picture.folder == (key == keys[0])
        catalog.save_crop(tmp_path, picture, np.zeros((20, 30, 3), np.uint8),
                          "variant" if picture.folder else "")
    assert village.obstacle_pictures(game, kind)


def _blob(size=24):
    """A shaded round object (like a bush): bright at the top left."""
    yy, xx = np.mgrid[:size, :size]
    inside = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size / 2 - 1) ** 2
    shade = (200 - 3 * (xx + yy)).clip(40, 255).astype(np.uint8)
    picture = np.dstack([shade // 4, shade, shade // 2])
    return picture, inside


def test_a_cut_out_picture_is_found_on_any_ground(tmp_path):
    from farmbot import imagefile
    from farmbot.vision import TemplateLibrary, Vision

    picture, inside = _blob()
    rng = np.random.default_rng(1)
    cut = np.dstack([np.where(inside[..., None], picture, rng.integers(0, 255, picture.shape)),
                     np.where(inside, 255, 0)]).astype(np.uint8)
    imagefile.write(tmp_path / "thing.png", cut)
    library = TemplateLibrary(tmp_path)
    assert library.mask("thing") is not None
    vision = Vision(library)
    for ground in ((30, 90, 60), (120, 200, 200), (20, 20, 20)):  # teal, pale, dark sceneries
        screen = np.zeros((200, 300, 3), np.uint8)
        screen[:] = ground
        screen += rng.integers(0, 12, screen.shape, dtype=np.uint8)
        area = screen[80:104, 140:164]
        area[inside] = picture[inside]
        found = vision.find_all(screen, "thing", .9)
        assert [(m.x, m.y) for m in found] == [(152, 92)]


def test_a_plain_picture_has_no_mask(tmp_path):
    from farmbot import imagefile
    from farmbot.vision import TemplateLibrary

    imagefile.write(tmp_path / "plain.png", np.full((10, 10, 3), 90, np.uint8))
    imagefile.write(tmp_path / "opaque.png", np.full((10, 10, 4), 255, np.uint8))
    library = TemplateLibrary(tmp_path)
    assert library.mask("plain") is None and library.mask("opaque") is None
    assert library.get("opaque")[0][1].shape == (10, 10, 3)


def _title_line(*words):
    """``light_text``-style band (letters 0, the rest 255) with letter-sized
    marks at ``(left, top, width, height)``."""
    r = village.OBSTACLE_TITLE
    light = np.full((r.h, r.w, 3), 255, np.uint8)
    for left, top, width, height in words:
        light[top:top + height, left:left + width] = 0
    return light


def _title_match(x0=103, x1=187, top=10, bottom=34, score=.99):
    r = village.OBSTACLE_TITLE
    return Match("obstacles/title/bush", r.x + (x0 + x1) // 2, r.y + (top + bottom) // 2, score,
                 x1 - x0, bottom - top)


def test_a_short_title_needs_no_reading_when_its_picture_fills_the_line():
    letters = [(104, 10, 22, 24), (129, 16, 18, 18), (150, 14, 16, 20), (168, 14, 19, 20)]
    assert village._title_alone(_title_line(*letters), _title_match())
    # A label and a glowing building elsewhere on the map are not part of the title.
    others = [(5, 4, 60, 8), (75, 22, 20, 20), (227, 21, 21, 16)]  # (the middle one hangs below the line)
    assert village._title_alone(_title_line(*letters, *others), _title_match())


@pytest.mark.parametrize("extra", [(60, 12, 30, 22), (195, 12, 30, 22)])
def test_a_longer_title_is_not_taken_for_the_short_one(extra):
    """A seasonal name: another word on the same line, before or after."""
    letters = [(104, 10, 22, 24), (129, 16, 18, 18), (150, 14, 16, 20), (168, 14, 19, 20)]
    assert not village._title_alone(_title_line(*letters, extra), _title_match())


def test_an_unsure_title_picture_is_read_instead():
    letters = [(104, 10, 22, 24), (129, 16, 18, 18), (150, 14, 16, 20), (168, 14, 19, 20)]
    assert not village._title_alone(_title_line(*letters), _title_match(score=.95))


def test_remove_is_looked_for_beside_a_move_button():
    """With an obstacle-moving Magic Item the panel shows Remove on the left."""
    for x in (527, 589):  # with Move, and without
        assert village.OBSTACLE_ACTION.x <= x < village.OBSTACLE_ACTION.x + village.OBSTACLE_ACTION.w
        icon = village.OBSTACLE_CURRENCY
        assert icon.x <= x - 3 < icon.x + icon.w


def test_obstacles_off_the_village_or_better_another_kind_are_left():
    bush = Match("obstacles/map/bush/bush", 685, 760, .96, 20, 19)
    crown = Match("obstacles/map/bush/bush", 290, 590, .94, 20, 19)  # a Tree's crown
    scenery = Match("obstacles/map/bush/bush", 176, 760, .97, 20, 19)  # round the village
    hud = Match("obstacles/map/bush/bush", 60, 470, .97, 20, 19)  # under a button
    tree = Match("obstacles/map/tree/round", 290, 592, .99, 31, 34)

    def find_all(name, threshold=None, region=None):
        if name == "obstacles/map/bush":
            return [scenery, hud, bush, crown]
        if name == "obstacles/map/tree" and region is not None and region.x < tree.x < region.x + region.w \
                and tree.score >= threshold:
            return [tree]
        return []

    game = SimpleNamespace(find_all=find_all, has=lambda _: True)
    assert village.obstacles_on_map(game, "bush") == [bush]


def test_obstacle_map_pictures_are_cut_out_of_the_ground():
    """Every ordinary map picture is see-through round the obstacle, so the
    scenery's grass doesn't decide a match (Mushrooms are mostly grass; a
    Gem Box is too small to cut out: it draws differently as the view moves)."""
    from pathlib import Path

    from farmbot.vision import TemplateLibrary

    library = TemplateLibrary(Path(__file__).resolve().parents[1] / "templates")
    for kind in ("stone", "tree", "bush", "trunk"):
        names = [n for n, _ in library.get(f"obstacles/map/{kind}")]
        assert names and all(library.mask(n) is not None for n in names), kind
    for kind in KINDS:
        assert library.mask(library.get(f"obstacles/title/{kind}")[0][0]) is not None, kind


def test_a_picture_named_with_a_dot_is_still_found(tmp_path):
    """A look saved through the catalog may be named "mumu.4"."""
    from farmbot import imagefile
    from farmbot.vision import TemplateLibrary, Vision

    (tmp_path / "button").mkdir()
    imagefile.write(tmp_path / "button" / "mumu.4.png", np.full((12, 12, 3), 200, np.uint8))
    library = TemplateLibrary(tmp_path)
    assert library.mask("button/mumu.4") is None
    screen = np.zeros((60, 60, 3), np.uint8)
    screen[20:32, 20:32] = 200
    screen[24, 24] = 90
    assert Vision(library).find_all(screen, "button", .5)


def test_the_village_has_room_for_a_view_the_game_put_higher():
    """One emulator loads the village some 60 px higher than another: the
    obstacles along its top edges are still on it; the boat and the airship
    round it are not."""
    on = [Match("obstacles/map/tree/round", x, y, .98, 31, 34) for x, y in ((494, 90), (246, 309), (364, 203))]
    off = [Match("obstacles/map/stone/big", x, y, .97, 40, 30) for x, y in ((205, 690), (315, 780))]
    assert all(village._in_village(m) for m in on)
    assert not any(village._in_village(m) for m in off)


def _removal(monkeypatch, spots, payable):
    """remove_home_obstacle with ``spots`` on the map, where only the spots
    in ``payable`` show a price that can be paid; the selections it made and
    whether it paid."""
    selected, paid = [], []
    wallet = search.Loot(30_000, 30_000, 9)
    game = SimpleNamespace(size=village.OBSTACLE_VIEW, screen=np.zeros((920, 1177, 3), np.uint8),
                           find_all=lambda *_: [], tap_match=selected.append, wait=lambda *_, **__: None,
                           clock=lambda: len(paid) * 100, tap_once=lambda x, y: paid.append((x, y)))
    monkeypatch.setattr(screens, "identify", lambda *_, **__: screens.Screen.HOME)
    monkeypatch.setattr(village, "obstacles_on_map", lambda *_: spots)
    monkeypatch.setattr(village, "_obstacle_view_offset", lambda *_: (0, 0))
    monkeypatch.setattr(village, "deselect", Mock())
    action = Match("obstacles/remove", 589, 774, .99, 35, 15)
    monkeypatch.setattr(village, "_obstacle_payment",
                        lambda *_: (action, 2_000) if selected[-1] in payable else None)
    done = village.remove_home_obstacle(game, "tree", lambda: replace(wallet, elixir=wallet.elixir - 2_000 * len(paid)),
                                        5_000, lambda: None)
    return selected, done


def test_an_obstacle_too_dear_leaves_the_next_one(monkeypatch):
    big, small, far = (Match("obstacles/map/tree/round", x, 300, s, 31, 34) for x, s in ((500, .99), (600, .97), (700, .95)))
    selected, done = _removal(monkeypatch, [small, big, far], [small])
    assert done and selected == [big, big, small]  # (the dear one tapped again: dropped)
    others = [Match("obstacles/map/tree/round", 300 + 50 * i, 300, .99 - i / 100, 31, 34) for i in range(5)]
    selected, done = _removal(monkeypatch, others, [])
    assert not done and selected == [m for m in others[:village.OBSTACLE_TRIES] for _ in range(2)]


def test_an_obstacle_selected_when_the_bank_cant_be_read_is_let_go(monkeypatch):
    # (its panel would hide the southern obstacles the next kind looks for)
    tree = Match("obstacles/map/tree/round", 500, 300, .99, 31, 34)
    game = SimpleNamespace(size=village.OBSTACLE_VIEW, screen=np.zeros((920, 1177, 3), np.uint8),
                           tap_match=lambda m: None, wait=lambda *_, **__: None)
    monkeypatch.setattr(screens, "identify", lambda *_, **__: screens.Screen.HOME)
    monkeypatch.setattr(village, "obstacles_on_map", lambda *_: [tree])
    let_go = Mock()
    monkeypatch.setattr(village, "deselect", let_go)
    assert not village.remove_home_obstacle(game, "tree", lambda: None, 5_000, lambda: None)
    let_go.assert_called_once_with(game)


def test_a_round_removes_obstacles_one_after_another_without_the_build_list(monkeypatch):
    cfg = Config()
    cfg.bot.remove_obstacles = True
    cfg.storage.read = False
    cfg.storage.gold = cfg.storage.elixir = 100_000
    bot = Bot.__new__(Bot)
    bot.config, bot._account_mask, bot._left_selected = cfg, object(), False
    bot._now = lambda: datetime(2026, 12, 1, 12)
    monkeypatch.setattr(village, "OBSTACLE_LOOKS", ())  # (the look behind the buttons: its own test)
    bot._centred, bot.checkpoint = Mock(), Mock()
    bot.game = SimpleNamespace(device=SimpleNamespace(tap_once=Mock()), has=lambda _: True, size=(1177, 920),
                               wait=Mock(), deselect=Mock(), refresh=Mock(), find_all=lambda *_: [])
    left = {"tree": 2, "bush": 3}
    tried = []

    def remove(game, kind, *_):
        tried.append(kind)
        if left.get(kind, 0):
            left[kind] -= 1
            return True
        return False

    monkeypatch.setattr(village, "remove_home_obstacle", remove)
    monkeypatch.setattr(village, "close_all_windows", Mock())
    monkeypatch.setattr(village, "deselect", Mock())
    monkeypatch.setattr(screens, "identify", lambda *_, **__: screens.Screen.HOME)
    bot._remove_home_obstacles()
    assert left == {"tree": 0, "bush": 0}
    assert tried.count("bush") == 4 and tried[-6:] == list(village.MAP_KINDS)  # a last look finds none
    village.deselect.assert_not_called()
    bot.game.deselect.assert_not_called()
    assert not bot._left_selected


def test_hazy_scenery_pictures_and_trunks_have_their_own_cutoffs():
    """A haze picture counts from .60 (the fog tints each obstacle its own
    way), a Trunk from .84; any other Tree picture still needs .90."""
    spots = {"obstacles/map/tree": [Match("obstacles/map/tree/haze-1", 400, 400, .65, 25, 32),
                                    Match("obstacles/map/tree/pine-5", 500, 400, .85, 25, 32),
                                    Match("obstacles/map/tree/haze-2", 600, 400, .58, 25, 32)],
             "obstacles/map/trunk": [Match("obstacles/map/trunk/log-2", 450, 450, .85, 22, 18),
                                     Match("obstacles/map/trunk/log", 650, 450, .83, 22, 18)]}

    def find_all(name, threshold, region):
        return [m for m in spots.get(name, []) if m.score >= threshold] if region == village.OBSTACLE_MAP else []

    game = SimpleNamespace(find_all=find_all, has=lambda _: True)
    assert [m.name for m in village.obstacles_on_map(game, "tree")] == ["obstacles/map/tree/haze-1"]
    assert [m.name for m in village.obstacles_on_map(game, "trunk")] == ["obstacles/map/trunk/log-2"]



def test_a_stone_below_its_own_cutoff_does_not_throw_out_a_pine():
    """Only another kind's picture that passes its own cutoff counts as that
    kind: the haze's rocks came to .68 of a Stone over a pine's .60."""
    spots = {"obstacles/map/tree": [Match("obstacles/map/tree/haze-1", 400, 400, .62, 25, 32)],
             "obstacles/map/stone": [Match("obstacles/map/stone/rock-5", 402, 398, .68, 25, 25)]}

    def find_all(name, threshold, region):
        return [m for m in spots.get(name, []) if m.score >= threshold]

    game = SimpleNamespace(find_all=find_all, has=lambda _: True)
    assert [m.name for m in village.obstacles_on_map(game, "tree")] == ["obstacles/map/tree/haze-1"]
    spots["obstacles/map/stone"][0] = Match("obstacles/map/stone/rock-5", 402, 398, .93, 25, 25)
    assert village.obstacles_on_map(game, "tree") == []


def test_a_gem_box_two_pictures_match_is_one_and_its_haze_picture_needs_70():
    """Two pictures on one obstacle are one candidate (a Gem Box is only
    removed when exactly one shows); a haze Gem Box counts from .70."""
    spots = [Match("obstacles/map/gem_box/haze-1", 455, 746, .84, 23, 12),
             Match("obstacles/map/gem_box/variant-01", 458, 742, .81, 21, 25)]

    def find_all(name, threshold, region):
        return [m for m in spots if m.score >= threshold] if name == "obstacles/map/gem_box" else []

    game = SimpleNamespace(find_all=find_all, has=lambda _: True)
    assert [m.name for m in village.obstacles_on_map(game, "gem_box")] == ["obstacles/map/gem_box/haze-1"]
    spots[:] = [Match("obstacles/map/gem_box/haze-1", 455, 746, .66, 23, 12)]
    assert village.obstacles_on_map(game, "gem_box") == []


def test_the_village_moves_with_a_dragged_map():
    """An obstacle under the Free! button is reachable once the map has been
    dragged left (the diamond goes along, the buttons stay put); scenery
    beyond the dragged village's edge stays out."""
    assert not village._in_village(Match("x", 1100, 468, 1, 20, 20))  # under the Free! button
    assert village._in_village(Match("x", 1100 - 230, 468, 1, 20, 20), (-230, 0))
    assert not village._in_village(Match("x", 1000, 468, 1, 20, 20), (-230, 0))  # past the village's tip
    assert not village._in_village(Match("x", 588, 790, 1, 20, 20), (0, -170))  # below the raised south tip


def test_an_obstacle_against_a_button_is_left():
    """Its middle just outside the Free! gems button, its tap could still open the shop."""
    hud = village.OBSTACLE_HUD[1]
    beside = Match("obstacles/map/mushroom/haze-1", hud.x - 3, hud.y + 95, .95, 20, 16)
    clear = Match("obstacles/map/mushroom/haze-1", hud.x - 30, hud.y + 95, .95, 20, 16)
    assert not village._in_village(beside)
    assert village._in_village(clear)


def test_the_map_is_dragged_to_look_behind_the_buttons_then_put_back(monkeypatch):
    """Once the centred view has nothing left, the map is dragged each way
    in turn; what shows is cleared with the diamond moved along, and the
    view is put back after each look."""
    import farmbot.bot as bot_module
    cfg = Config()
    cfg.bot.remove_obstacles = True
    cfg.storage.read = False
    cfg.storage.gold = cfg.storage.elixir = 100_000
    bot = Bot.__new__(Bot)
    bot.config, bot._account_mask, bot._left_selected = cfg, object(), False
    clock = [datetime(2026, 12, 1, 12)]
    bot._now = lambda: clock[0]
    bot._centred, bot.checkpoint = Mock(), Mock()
    drags, at = [], [0, 0]  # the map's offset from the centred view

    def drag(cx, cy, dx, dy):
        drags.append((dx, dy))
        # A drag goes 10% further than asked: the view comes back in two.
        at[0] += round(dx * 1.1)
        at[1] += round(dy * 1.1)

    screen = np.zeros((2, 2, 3), np.uint8)
    bot.game = SimpleNamespace(device=SimpleNamespace(tap_once=Mock()), has=lambda _: True, size=(1177, 920),
                               wait=Mock(), deselect=Mock(), refresh=lambda: screen, screen=screen,
                               find_all=lambda *_: [], _drag_view=drag)
    left_behind = {(-253, 0): 1}  # one obstacle behind the Free! button
    shifts = []

    def remove(game, kind, read_bank, floor, checkpoint, shift=(0, 0)):
        shifts.append(shift)
        if left_behind.get(shift):
            left_behind[shift] -= 1
            return True
        return False

    monkeypatch.setattr(village, "remove_home_obstacle", remove)
    monkeypatch.setattr(village, "close_all_windows", Mock())
    monkeypatch.setattr(screens, "identify", lambda *_, **__: screens.Screen.HOME)
    monkeypatch.setattr(bot_module, "view_shift", lambda *_: tuple(at))
    monkeypatch.setattr(bot_module, "off_centre", lambda *_: tuple(at) if max(map(abs, at)) > 20 else None)
    bot._remove_home_obstacles()
    looks = [d for d in drags if d in village.OBSTACLE_LOOKS]
    assert looks == list(village.OBSTACLE_LOOKS) and len(drags) > len(looks)  # each put back after
    assert max(map(abs, at)) <= 20
    assert left_behind == {(-253, 0): 0}
    assert any(x < -200 for x, _ in shifts) and any(x > 200 for x, _ in shifts)  # the diamond moved by what the drag did


def test_obstacles_are_removed_once_a_day_and_the_day_is_kept_beside_the_village(tmp_path):
    """Each village's own day: a new Bot (a restart) reads when they last ran."""
    clock = [datetime(2026, 12, 1, 12)]

    def fresh():
        bot = Bot.__new__(Bot)
        bot._now = lambda: clock[0]
        bot._account = "Ava"
        bot._village_path = lambda name: tmp_path / f"{name}.village.json"
        return bot

    bot = fresh()
    assert bot._obstacles_due("home") and bot._obstacles_due("builder")
    bot._obstacles_done("home")
    assert not bot._obstacles_due("home") and bot._obstacles_due("builder")
    assert (tmp_path / "Ava.obstacles.json").exists()
    clock[0] += timedelta(hours=23)
    assert not fresh()._obstacles_due("home")  # (a restart doesn't bring it forward)
    clock[0] += timedelta(hours=1)
    assert fresh()._obstacles_due("home")

