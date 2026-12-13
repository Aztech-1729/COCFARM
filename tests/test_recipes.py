"""attack.recipe: one of the game's saved army recipes made the army, found
by its name and its buttons' words (Battle, Edit Army, Saved Recipes)."""

import os

import cv2
import numpy as np
import pytest

from farmbot.config import Config
from farmbot.geometry import Rect
from farmbot.tasks import recipes as R

BROWN = (40, 70, 115)  # BGR: the window's wood
GREEN = (60, 200, 110)  # BGR: its buttons (hue ~44)
NAME_H = 12


def _row(screen, name_y, use=True):
    """One recipe drawn: its name at (145, name_y), then Use, Edit and Share,
    one above the other on the right, as the game lays them out."""
    for top in ((name_y + 27,) if use else ()) + (name_y + 75, name_y + 122):
        screen[top:top + 32, 1001:1069] = GREEN
    name = Rect(145, name_y, 60, NAME_H)
    edit = Rect(1018, name_y + 84, 34, 11)
    return name, edit


def _screen():
    return np.full((920, 1177, 3), BROWN, np.uint8)


@pytest.mark.parametrize("read, wanted, found", [
    ("ARMY 2", "Army 2", True),
    ("ARMY S", "Army 5", True),  # (the OCR's S for a 5)
    ("Lava loon", "lava  Loon", True),
    ("ARMY 2", "Army 1", False),
    ("ARMY 11", "Army 1", False),
    ("Army 1 Edit", "Army 1", False),  # (a line saying more than the name)
])
def test_a_recipe_is_found_by_its_name(read, wanted, found):
    lines = [(Rect(0, 0, 50, 10), "Saved Recipes"), (Rect(145, 273, 60, 12), read)]
    assert (R.find_name(lines, wanted) is not None) is found


def test_its_use_is_the_green_button_over_its_own_edit():
    screen = _screen()
    name1, edit1 = _row(screen, 273)
    name2, edit2 = _row(screen, 473)
    lines = [(name1, "ARMY 1"), (edit1, "Edit"), (name2, "ARMY 2"), (edit2, "Edit")]
    assert R._edit_for(lines, name2) == edit2 and R._edit_for(lines, name1) == edit1
    use = R._green_above(screen, edit2, name2)
    assert use is not None and use.y == 473 + 27 and use.h == 32  # its own Use, not the recipe's above
    assert R._green_above(_screen(), edit2, name2) is None  # no button there
    cut = _screen()
    _row(cut, 473, use=False)
    cut[500:504, 1001:1069] = GREEN  # (a sliver: the button scrolled off the top)
    assert R._green_above(cut, edit2, name2) is None


class _Game:
    """The army window's Saved Recipes tab: ``pages`` of (recipe name, its
    row's top) shown one after another as the list scrolls."""

    def __init__(self, pages):
        self.pages, self.page, self.taps, self.swipes = pages, -1, [], 0
        self.size, self.screen = (1177, 920), None
        self.lines = []

    def refresh(self):
        screen, self.lines = _screen(), [(Rect(527, 215, 121, 14), "Saved Recipes")]
        if self.page >= 0:
            for name, y in self.pages[min(self.page, len(self.pages) - 1)]:
                n, e = _row(screen, y)
                self.lines += [(n, name.upper()), (e, "Edit")]
        self.screen = screen
        return screen

    def tap(self, x, y, jitter=0):
        self.taps.append((x, y))
        self.page = max(self.page, 0)  # (the tab)

    def swipe(self, *args):
        self.swipes += 1
        self.page += 1

    def wait(self, seconds, exact=False):
        pass


@pytest.fixture
def game_window(monkeypatch):
    from farmbot import wordbuttons
    from farmbot.tasks import clan

    closed = []
    monkeypatch.setattr(clan, "_open_army", lambda game: Rect(0, 0, 1, 1))
    monkeypatch.setattr(clan, "_close_army", lambda game: closed.append(True))
    monkeypatch.setattr(wordbuttons, "read", lambda image: _current[0].lines)
    _current = []

    def make(pages):
        game = _Game(pages)
        _current[:] = [game]
        return game

    return make, closed


def test_use_is_pressed_on_the_recipe_named_scrolling_to_it(game_window):
    make, closed = game_window
    game = make([[("Army 1", 273), ("Army 2", 473)], [("Army 3", 283), ("Army 4", 483)]])
    assert R.use_recipe(game, "Army 4") is True
    assert game.swipes == 1 and game.taps[-1] == (1001 + 34, 483 + 27 + 16)  # its Use's middle
    assert closed == [True]


def test_a_recipe_not_there_is_looked_for_to_the_end_of_the_list_and_nothing_pressed(game_window):
    make, closed = game_window
    game = make([[("Army 1", 273), ("Army 2", 473)], [("Army 3", 283)]])
    assert R.use_recipe(game, "Lavaloon") is False
    assert len(game.taps) == 1  # the tab only
    assert game.swipes == 2 and closed == [True]  # (the last swipe moved nothing: the end)


def test_the_bot_uses_the_recipe_once_each_time_it_changes(monkeypatch):
    from farmbot import bot as B

    used = []
    results = iter([True, None, None, None, False])
    monkeypatch.setattr(R, "use_recipe", lambda game, name: used.append(name) or next(results))
    b = B.Bot.__new__(B.Bot)
    b.config, b.game, b._recipe_done, b._recipe_tries = Config(), None, None, 0
    b._army_recipe()
    assert used == []  # none set: the army is left as it is
    b.config.attack.recipe = " Army  2 "
    b._army_recipe()
    b._army_recipe()
    assert used == ["Army 2"]  # once
    b.config.attack.recipe = "Lavaloon"
    for _ in range(5):
        b._army_recipe()
    assert used == ["Army 2"] + ["Lavaloon"] * B.RECIPE_TRIES  # couldn't look: a few visits, then not again
    b.config.attack.recipe = "Hogs"
    b._army_recipe()
    b._army_recipe()
    assert used[-1] == "Hogs" and used.count("Hogs") == 1  # not there: not looked for every visit


def test_a_setup_keeps_its_recipe(tmp_path):
    from farmbot import setups

    attack = Config().attack
    attack.recipe = "Army 2"
    path = tmp_path / setups.FILE
    setups.save(path, "Ava's dragons", attack)
    assert setups.attack_of(setups.load_all(path)["Ava's dragons"]).recipe == "Army 2"
    cfg = Config()
    cfg.attack.recipe = "x" * 41
    with pytest.raises(ValueError, match="attack.recipe"):
        cfg.validate()


# ---------------------------------------------------------------------------
# Reading the list (read_recipes): each recipe's panel drawn from the shipped
# pictures (templates/army) and the cards' "xN" glyphs (templates/fonts/recipe).

TEMPLATES = os.path.join(os.path.dirname(__file__), "..", "templates")
CARD = 56  # px: a recipe's card (the list's cards are smaller than My Army's)
FRAME = (235, 190, 110)  # BGR: a card's light blue frame
ARCHER, GIANT, RAGE, SKY_WAGON, VALKYRIE = 4000001, 4000003, 26000002, 4000188, 4000012
WARDEN, CHAMPION = 28000002, 28000004


def _picture(slug):
    return cv2.imread(os.path.join(TEMPLATES, "army", f"{slug}.png"))


def _glyph(name):
    return cv2.imread(os.path.join(TEMPLATES, "fonts", "recipe", f"{name}.png"), cv2.IMREAD_GRAYSCALE)


def _card(screen, slug, x, y, count=None, size=CARD):
    """A card: its frame, the unit's picture where its art is, and its "xN"
    in the top left (the game's glyphs, each over the last one's rim)."""
    from farmbot.tasks import army as A

    screen[y:y + size, x:x + size] = FRAME
    screen[y + 3:y + size - 3, x + 3:x + size - 3] = (200, 150, 90)
    top, bottom, left, right = A.ART
    art = Rect(x + int(size * left), y + int(size * top), int(size * (right - left)), int(size * (bottom - top)))
    screen[art.y:art.y + art.h, art.x:art.x + art.w] = cv2.resize(_picture(slug), (art.w, art.h))
    if count is not None:
        gx = x + 1
        for name in ["x", *list(str(count).replace("11", "T"))]:
            glyph = _glyph("11" if name == "T" else name)
            h, w = glyph.shape
            screen[y + 1:y + 1 + h, gx:gx + w] = cv2.cvtColor(glyph, cv2.COLOR_GRAY2BGR)
            gx += w - 2


def _panel(screen, top, cards=(), heroes=(), castle=(), header=(0, 0, 0, 0), name="Ava's army"):
    """One recipe as the list shows it, its name at (145, top): the header's
    totals (as the OCR reads them), the cards' row, the heroes' row (each
    portrait with two equipment icons and a pet beside it), the castle icon
    and the Clan Castle's troops right of it, and Use, Edit, Share. Returns
    its OCR lines."""
    name_rect, edit = _row(screen, top)
    for i, (slug, n) in enumerate(cards):
        _card(screen, slug, 116 + 61 * i, top + 29, n)
    y = top + 97
    for i, slug in enumerate(heroes):
        x = 116 + 122 * i
        _card(screen, slug, x, y, size=54)
        screen[y:y + 25, x + 58:x + 83] = (40, 160, 230)  # (equipment)
        screen[y:y + 25, x + 87:x + 112] = (200, 60, 160)
        screen[y + 29:y + 54, x + 58:x + 112] = (230, 220, 210)  # (the pet)
    screen[y + 18:y + 34, 620:636] = (255, 255, 255)  # the castle icon
    for i, slug in enumerate(castle):
        _card(screen, slug, 647 + 61 * i, y, 1)
    totals = [f"{n}/{m}" for n, m in zip(header, (352, 11, 3, 66))]
    return [(name_rect, name), (edit, "Edit")] + [
        (Rect(x, top + 2, 50, 11), t) for x, t in zip((685, 785, 866, 933), totals)]


def _vision():
    from farmbot.vision import TemplateLibrary, Vision

    return Vision(TemplateLibrary(TEMPLATES), 0.8)


def _pictures():
    from farmbot.tasks import army as A

    return A._pictures(TEMPLATES)


def _read_one(lines, screen):
    found = R.panels(lines, screen)
    assert len(found) == 1
    return R.read_panel(screen, lines, found[0], _pictures(), _vision())


def test_a_recipe_panel_is_read_with_its_counts_and_heroes():
    screen = _screen()
    lines = _panel(screen, 273, cards=[("archer", 23), ("giant", 11), ("rage_spell", 4), ("sky_wagon", 1)],
                   heroes=("grand_warden", "royal_champion"), header=(23 + 55, 8, 1, 0))
    name, army, unread = _read_one(lines, screen)
    assert (name, unread) == ("Ava's army", False)
    assert army == [{"id": ARCHER, "count": 23}, {"id": GIANT, "count": 11}, {"id": RAGE, "count": 4},
                    {"id": SKY_WAGON, "count": 1}, {"id": WARDEN, "count": 1}, {"id": CHAMPION, "count": 1}]


def test_a_panel_whose_totals_dont_add_up_is_kept_unread(caplog):
    screen = _screen()
    lines = _panel(screen, 273, cards=[("archer", 23), ("giant", 11)], header=(79, 0, 0, 0))
    with caplog.at_level("INFO"):
        assert _read_one(lines, screen) == ("Ava's army", None, True)
    assert "78" in caplog.text and "79" in caplog.text  # (why, in the log)
    screen = _screen()  # a card the bot has no picture for: unread too, never left out
    lines = _panel(screen, 273, cards=[("archer", 23)], header=(23, 0, 0, 0))
    screen[302 + 20:302 + 40, 116 + 15:116 + 40] = (0, 0, 255)
    assert _read_one(lines, screen) == ("Ava's army", None, True)


def test_unknown_housing_doesnt_make_a_recipe_unread(monkeypatch):
    from farmbot import army

    screen = _screen()
    lines = _panel(screen, 273, cards=[("archer", 23), ("giant", 11)], header=(5, 0, 0, 0))
    real = army.housing
    monkeypatch.setattr(army, "housing", lambda unit: None if unit == GIANT else real(unit))
    name, read, unread = _read_one(lines, screen)
    assert not unread and read == [{"id": ARCHER, "count": 23}, {"id": GIANT, "count": 11}]  # (troops not checked)


def test_an_empty_recipe_is_an_empty_army():
    screen = _screen()
    lines = _panel(screen, 273, header=(0, 0, 0, 0), name="Max")
    assert _read_one(lines, screen) == ("Max", [], False)
    screen = _screen()
    lines = _panel(screen, 273, header=(20, 0, 0, 0), name="Max")  # (its header says troops, none read)
    assert _read_one(lines, screen) == ("Max", None, True)


def test_clan_castle_troops_are_not_read():
    screen = _screen()
    lines = _panel(screen, 273, cards=[("archer", 23)], heroes=("royal_champion",), castle=("valkyrie",),
                   header=(23, 0, 0, 60))
    name, army, unread = _read_one(lines, screen)
    assert not unread and VALKYRIE not in [e["id"] for e in army]
    assert army == [{"id": ARCHER, "count": 23}, {"id": CHAMPION, "count": 1}]


def test_panels_are_found_by_their_edit_buttons():
    screen = _screen()
    lines = [(Rect(231, 215, 82, 13), "MY ARMY"), (Rect(528, 215, 121, 14), "Saved Recipes")]
    lines += _panel(screen, 273, name="Army 1") + _panel(screen, 473, name="Army 2")
    lines += _panel(screen, 800, name="Army 3")  # (its Share below the screen's bottom: not whole)
    found = R.panels(lines, screen)
    assert len(found) == 2 and [p.y for p in found] == sorted(p.y for p in found)
    assert found[0].y <= 273 < found[0].y + found[0].h and found[1].y <= 473 < found[1].y + found[1].h
    assert found[0].y + found[0].h <= 473  # (one recipe each)
    top_cut = [(r, t) for r, t in _panel(_screen(), 473, name="Army 2") if t != "Army 2"]
    assert R.panels([*top_cut, (Rect(231, 380, 82, 13), "340/352")], screen) == []  # (no name: a total isn't one)
    tabs = [(Rect(231, 400, 82, 13), "MY ARMY"), (Rect(528, 400, 121, 14), "Saved Recipes")]
    assert R.panels(top_cut + tabs, screen) == []  # (nor the tab over it)


def test_reading_stops_when_a_scroll_shows_nothing_new(monkeypatch, game_window):
    make, closed = game_window
    game = make([[("Army 1", 273), ("Army 2", 473)], [("Army 2", 273), ("Army 3", 473)],
                 [("Army 2", 273), ("Army 3", 473)]])
    reads = []

    def read_panel(screen, lines, panel, pictures, vision):
        name = next(t for r, t in lines if r.y == panel.y)  # (a panel starts at its name's top)
        reads.append(name)
        return name, [], False

    monkeypatch.setattr(R, "read_panel", read_panel)
    monkeypatch.setattr("farmbot.tasks.army._library_pictures", lambda game: ())
    assert R.read_recipes(game) == [("ARMY 1", [], False), ("ARMY 2", [], False), ("ARMY 3", [], False)]
    assert reads == ["ARMY 1", "ARMY 2", "ARMY 3"]  # each once
    assert len(game.taps) == 1 and game.swipes == 2 and closed == [True]  # the tab; the swipes only


def test_the_recipes_cant_be_read_without_the_window(monkeypatch):
    from farmbot.tasks import clan

    monkeypatch.setattr(clan, "_open_army", lambda game: None)
    assert R.read_recipes(object()) is None

