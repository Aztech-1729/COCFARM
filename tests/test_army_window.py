"""Reading My Army (Battle, Edit Army): each card told by its picture
(templates/army), its count by the "xN" in its top left, each row's space
by its "n/m" label, and the heroes by the hero each column's Select Hero
window shows. The screens are drawn from the shipped pictures."""

import logging

import cv2
import numpy as np
import pytest

from farmbot.geometry import Rect
from farmbot.tasks import army as A
from farmbot.vision import TemplateLibrary, Vision

import os

TEMPLATES = os.path.join(os.path.dirname(__file__), "..", "templates")
BROWN = (55, 72, 108)  # BGR: the army window's rows
FRAME = (235, 190, 110)  # BGR: a card's light blue frame
CARD = 81  # px: a My Army card
HERO_HSV = (124, 160, 151)  # a hero column's purple
LABELS = [(Rect(533, 70, 41, 13), "19/19"), (Rect(105, 296, 30, 12), "4/4"), (Rect(541, 295, 64, 12), "352/352"),
          (Rect(549, 443, 51, 13), "11/11"), (Rect(916, 443, 40, 13), "1/3"),
          (Rect(549, 599, 51, 13), "55/60"), (Rect(640, 599, 30, 13), "4/4")]


def _counts(game):
    return [_count(x, y, n) for _, x, y, n in game.cards if n is not None]


def _labels(troops=0, spells=0, sieges=0, heroes=0):
    """LABELS with each row's n: the room its units take."""
    used = {"4/4": heroes, "352/352": troops, "11/11": spells, "1/3": sieges}
    return [(r, f"{used[t]}/{t.split('/')[1]}") if t in used and r.y < 590 else (r, t) for r, t in LABELS]
SPACE = {"troop": 352, "spell": 11, "siege": 3}
BARCH, ARCHER, BOWLER = 4000195, 4000001, 4000022
TOTEM, SKY_WAGON = 26000120, 4000188
HEROES = ("grand_warden", "royal_champion", "barbarian_king", "minion_prince")
HERO_IDS = [28000002, 28000004, 28000000, 28000006]


def _picture(slug):
    return cv2.imread(os.path.join(TEMPLATES, "army", f"{slug}.png"))


def _card(screen, slug, x, y, size=CARD):
    """A card as the game draws one: its frame, and the unit's picture where
    the card's art is."""
    screen[y:y + size, x:x + size] = FRAME
    screen[y + 4:y + size - 4, x + 4:x + size - 4] = (200, 150, 90)
    top, bottom, left, right = A.ART
    art = Rect(x + int(size * left), y + int(size * top), int(size * (right - left)), int(size * (bottom - top)))
    picture = _picture(slug) if isinstance(slug, str) else slug
    screen[art.y:art.y + art.h, art.x:art.x + art.w] = cv2.resize(picture, (art.w, art.h))


def _screen():
    return np.full((920, 1177, 3), BROWN, np.uint8)


def _count(x, y, n):
    return Rect(x + 4, y + 3, 24, 12), f"x{n}"


class _Game:
    """The army window on My Army: ``cards`` (slug, x, y, count) drawn on
    it, ``columns`` heroes in their columns; tapping a column opens its
    Select Hero window (its hero's card at the top) and tapping it again
    closes it."""

    def __init__(self, cards=(), columns=(), lines=None, draw=None):
        self.cards, self.columns, self.draw, self.window = cards, columns, draw, True
        self.lines = list(self._labels() if lines is None else lines)
        self.lines += [_count(x, y, n) for _, x, y, n in cards if n is not None]
        self.size, self.screen, self.taps, self.open = (1177, 920), None, [], None
        self.vision = Vision(TemplateLibrary(TEMPLATES), 0.8)

    def _labels(self, more=()):
        """LABELS with the room the cards' units take (as the game counts it)."""
        from farmbot import army

        ids = A.picture_ids()
        used = {"troop": 0, "spell": 0, "siege": 0}
        for slug, x, y, n in list(self.cards) + list(more):
            if isinstance(slug, str) and n:
                used["troop" if y < 400 else "siege" if x >= 890 else "spell"] += army.housing(ids[slug]) * n
        return _labels(used["troop"], used["spell"], used["siege"], len(self.columns))

    def find(self, name, *args, **kwargs):
        return Rect(500, 620, 600, 80) if self.window else None  # (the Clan Castle's row: the window is open)

    def _column(self, i):
        return Rect(77 + 108 * i, 316, 103, 400)  # (as the game draws them: ~5 px apart)

    def refresh(self):
        screen = _screen()
        purple = cv2.cvtColor(np.uint8([[HERO_HSV]]), cv2.COLOR_HSV2BGR)[0, 0]
        for i, _ in enumerate(self.columns):
            c = self._column(i)
            screen[c.y:c.y + c.h, c.x:c.x + c.w] = purple
        for slug, x, y, _ in self.cards:
            _card(screen, slug, x, y)
        if self.draw:
            self.draw(screen)
        if self.open is not None:
            c = self._column(self.open)
            screen[200:500, c.x + 120:c.x + 560] = (82, 73, 70)
            _card(screen, self.columns[self.open], c.x + 138, 240, 102)
        self.screen = screen
        return screen

    def tap(self, x, y, jitter=0):
        self.taps.append((x, y))
        hit = next((i for i, c in enumerate(map(self._column, range(len(self.columns))))
                    if c.x <= x < c.x + c.w and c.y <= y < c.y + c.h), None)
        if hit is not None:
            self.open = None if self.open == hit else hit

    def wait(self, seconds, exact=False):
        pass


@pytest.fixture(autouse=True)
def _ocr(monkeypatch):
    from farmbot import wordbuttons

    games = []
    monkeypatch.setattr(wordbuttons, "read", lambda image: games[-1].lines if games else [])
    return games


def _troops():
    return [("barch_squad", 520, 322, 23), ("archer", 605, 322, 1), ("bowler", 690, 322, 1)]


def test_my_army_is_read_with_its_counts_and_space(_ocr):
    game = _Game(_troops())
    _ocr.append(game)
    army, space = A.read_army(game)
    assert army == [{"id": BARCH, "count": 23}, {"id": ARCHER, "count": 1}, {"id": BOWLER, "count": 1}]
    assert space == SPACE


def test_an_unknown_card_fails_the_read(_ocr):
    noise = np.random.default_rng(4).integers(0, 255, (40, 40, 3), dtype=np.uint8)
    game = _Game([*_troops(), (noise, 775, 322, 2)])
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="troop card .* 4th"):
        A.read_army(game)


def test_spells_and_siege_machines_are_read_in_their_own_rows(_ocr):
    game = _Game([("barch_squad", 520, 322, 23), ("totem_spell", 520, 470, 11), ("sky_wagon", 900, 470, 1)])
    _ocr.append(game)
    army, space = A.read_army(game)
    assert army == [{"id": BARCH, "count": 23}, {"id": TOTEM, "count": 11}, {"id": SKY_WAGON, "count": 1}]
    assert space == SPACE


def test_heroes_are_read_from_each_columns_select_hero_window(_ocr):
    game = _Game(_troops(), columns=HEROES)
    _ocr.append(game)
    army, _ = A.read_army(game)
    assert army[3:] == [{"id": i, "count": 1} for i in HERO_IDS]
    assert game.open is None  # every window closed again


def test_a_count_that_cant_be_read_fails_the_read(_ocr):
    game = _Game([("barch_squad", 520, 322, 23), ("archer", 605, 322, None)])
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="troop card .* 2nd"):
        A.read_army(game)


def _glyphs(screen, x, y, text):
    """``text`` drawn in My Army's white digits (the shipped ``fonts/army`` glyphs), from (x, y)."""
    for ch in text:
        if ch == "x":
            mask = np.zeros((11, 8), np.uint8)
            cv2.line(mask, (0, 3), (7, 10), 255, 2)
            cv2.line(mask, (7, 3), (0, 10), 255, 2)
        else:
            name = "request/slash_1" if ch == "/" else f"army/{ch}_1"
            mask = cv2.imread(os.path.join(TEMPLATES, "fonts", f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (max(round(mask.shape[1] * 11 / mask.shape[0]), 3), 11), interpolation=cv2.INTER_NEAREST)
        h, w = mask.shape
        area = screen[y:y + h, x:x + w]
        area[mask > 127] = (255, 255, 255)
        x += w + 2


def test_labels_and_counts_the_ocr_misses_are_read_from_their_digits(_ocr):
    def draw(screen):
        _glyphs(screen, 551, 444, "0/11")
        _glyphs(screen, 918, 444, "0/3")
        _glyphs(screen, 609, 326, "x7")

    game = _Game([("barch_squad", 520, 322, 23), ("archer", 605, 322, None)],
                 lines=[r for r in LABELS if r[1] in ("19/19", "352/352")], draw=draw)
    _ocr.append(game)
    army, space = A.read_army(game)
    assert army == [{"id": BARCH, "count": 23}, {"id": ARCHER, "count": 7}]
    assert space == SPACE


@pytest.mark.parametrize("read", ["0/3521!", "0/352 (B", "3S2/3S2"])
def test_a_label_misread_is_never_taken_for_the_space(read):
    lines = [(Rect(541, 291, 73, 19), read), (Rect(549, 443, 51, 13), "0/11"), (Rect(897, 441, 54, 14), "0,0/3")]
    with pytest.raises(A.ArmyReadError):
        A.read_space(lines)


def test_read_space_takes_each_rows_room():
    assert A.read_space(LABELS) == SPACE
    assert A.read_space([(Rect(541, 295, 64, 12), "0/352"), (Rect(549, 443, 30, 13), "0/11")]) == {"troop": 352, "spell": 11}


def test_card_id_knows_a_greyed_card_and_no_card_it_has_no_picture_for():
    screen = _screen()
    _card(screen, "healing_spell", 100, 100, 110)
    _card(screen, "clone_spell", 300, 100, 110)
    assert A.card_id(screen, Rect(100, 100, 110, 110)) == 26000001
    assert A.card_id(screen, Rect(300, 100, 110, 110)) == 26000016
    grey = cv2.cvtColor(cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    grey = cv2.convertScaleAbs(grey, alpha=0.6, beta=80)  # (the picker's greyed cards are paler)
    assert A.card_id(grey, Rect(100, 100, 110, 110)) == 26000001
    noise = np.random.default_rng(1).integers(0, 255, (920, 1177, 3), dtype=np.uint8)
    assert A.card_id(noise, Rect(100, 100, 110, 110)) is None


def test_every_picture_is_a_unit_and_names_one_id():
    ids = A.picture_ids()
    assert ids  # (the shipped pictures)
    from farmbot import army

    assert all(army.kind_of(i) for i in ids.values())
    assert ids["baby_dragon"] == 4000023  # the home village's, not the Builder Base's
    assert ids["meteor_golem"] == 4000177  # the one the home village's export lists
    assert A.picture_name(4000041) == A.picture_name(4000023) == "baby_dragon"
    assert A.picture_name(4000177) == A.picture_name(4000167) == "meteor_golem"


SPELLS = ["lightning_spell", "healing_spell", "rage_spell", "freeze_spell",
          "jump_spell", "invisibility_spell", "poison_spell", "haste_spell"]
VIEW = (517, 881)  # px: where the spell row's cards show
PITCH = 53  # px: the spell cards' spacing, squeezed so each covers part of the one before


class _Scrolling(_Game):
    """My Army with more spells than fit: the cards squeezed together and
    the row scrolling sideways under a swipe, its last card stopping at the
    row's end."""

    def __init__(self, spells, counts):
        super().__init__([("barch_squad", 520, 322, 23)], draw=self._row)
        self.spells, self.counts, self.offset, self.swipes = spells, counts, 0, []
        self.most = 521 + (len(spells) - 1) * PITCH + CARD - (VIEW[1] - 2)
        self.lines = self._labels([(slug, 521, 470, n) for slug, n in zip(spells, counts)]) + _counts(self)

    def _row(self, screen):
        canvas = np.full((920, 1600, 3), BROWN, np.uint8)  # (wider than the frame: the row runs on past it)
        for i, (slug, n) in enumerate(zip(self.spells, self.counts)):
            x = 521 + i * PITCH - self.offset
            canvas[470:470 + CARD, x - 2:x] = (20, 20, 20)  # (the card's shadow on the one before)
            _card(canvas, slug, x, 470)
            _glyphs(canvas, x + 4, 474, f"x{n}")
        screen[460:570, VIEW[0]:VIEW[1]] = canvas[460:570, VIEW[0]:VIEW[1]]

    def swipe(self, x1, y1, x2, y2, duration_ms=500):
        self.swipes.append((x1, x2))
        self.offset = min(max(self.offset + x1 - x2, 0), self.most)


def test_a_row_with_more_cards_than_fit_is_scrolled_read_and_scrolled_back(_ocr):
    counts = [2, 1, 3, 1, 1, 2, 1, 11]  # (the last read from its digits after the swipe)
    game = _Scrolling(SPELLS, counts)
    _ocr.append(game)
    army, _ = A.read_army(game)
    ids = A.picture_ids()
    assert army == [{"id": BARCH, "count": 23}] + [{"id": ids[s], "count": n} for s, n in zip(SPELLS, counts)]
    assert len(game.swipes) == 2 and game.swipes[0][0] > game.swipes[0][1]  # one along the row, one back
    assert game.offset == 0  # back at its start


def test_a_row_cut_off_that_wont_scroll_fails_the_read(_ocr):
    game = _Scrolling(SPELLS, [1] * len(SPELLS))
    game.most = 0  # (a swipe moves nothing)
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="spell row .* doesn't scroll"):
        A.read_army(game)


def test_a_swipe_that_skips_cards_fails_the_read(_ocr):
    spells = [*SPELLS, "earthquake_spell", "clone_spell", "skeleton_spell", "bat_spell", "overgrowth_spell"]
    game = _Scrolling(spells, [1] * len(spells))
    swipe = game.swipe
    game.swipe = lambda x1, y1, x2, y2, duration_ms=500: swipe(x1 * 3 if x1 > x2 else x1, y1, x2, y2, duration_ms)  # (a fling)
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="scrolled past cards"):
        A.read_army(game)


def test_nothing_is_read_or_tapped_when_the_army_window_isnt_open(_ocr):
    game = _Game(_troops(), columns=HEROES)
    game.window = False
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="army window isn't open"):
        A.read_army(game)
    assert game.taps == []


def test_fewer_hero_columns_than_the_heroes_label_says_fails_the_read(_ocr):
    game = _Game(_troops(), columns=HEROES[:3])
    game.lines = _labels(352, 0, 0, 4) + _counts(game)
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="3 hero columns .* says 4"):
        A.read_army(game)


def test_two_cards_matching_one_unit_fail_the_read(_ocr):
    game = _Game([("barch_squad", 520, 322, 22), ("archer", 605, 322, 1), ("archer", 690, 322, 1)])
    game.lines = _labels(352) + _counts(game)
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match=r"two troop cards .*\(Archer\)"):
        A.read_army(game)


def test_a_row_that_reads_empty_while_its_label_says_used_fails_the_read(_ocr):
    game = _Game(_troops())
    game.lines = _labels(352, 11) + _counts(game)  # (no spell card drawn)
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="spell row reads empty"):
        A.read_army(game)


def test_a_row_whose_housing_doesnt_add_up_to_its_label_fails_the_read(_ocr):
    game = _Game(_troops())
    game.lines = _labels(351) + _counts(game)
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="troop row reads 352 used, its label says 351"):
        A.read_army(game)


def test_two_ones_touching_at_a_corner_are_two_digits_not_a_zero():
    one = cv2.imread(os.path.join(TEMPLATES, "fonts", "count", "1_1.png"), cv2.IMREAD_GRAYSCALE)
    one = cv2.resize(one, (max(round(one.shape[1] * 11 / one.shape[0]), 3), 11), interpolation=cv2.INTER_NEAREST)
    gap = np.zeros((11, 2), np.uint8)
    gap[0] = 255  # (joined along the top row only, as "11/11" was seen live)
    joined = np.hstack([one, gap, one])
    digits = A._digits(A._split([(0, joined)]), Vision(TemplateLibrary(TEMPLATES), 0.8).font(A.COUNT_FONT))
    assert digits == "11"


# A label's "4" (of "145/352") and a card's "x4" as My Army drew them live: the battle bar's digits read both as 9s.
_FOURS = (["000111110", "000111110", "001101110", "001100110", "011100110",
           "111111111", "111111111", "000001111", "000000110", "000000110"],
          ["00111110", "00111111", "01110111", "01100111", "11100111",
           "11111111", "11111111", "11111111", "00000111", "00000110"])


@pytest.mark.parametrize("rows", _FOURS, ids=["label", "count"])
def test_my_armys_4_is_read_as_a_4_not_a_9(rows):
    mask = np.array([[255 if c == "1" else 0 for c in row] for row in rows], np.uint8)
    assert A._digits([mask], A._digit_font(Vision(TemplateLibrary(TEMPLATES), 0.8))) == "4"


def test_a_count_whose_digits_touch_by_a_paler_seam_is_read_whole():
    """"x10" as drawn live: the 1 and the 0 joined by a seam paler than
    the digits (V ~200), which read as one piece ("0": no count) or as
    "19"."""
    screen = np.full((920, 1177, 3), (60, 120, 230), np.uint8)  # (a card's art: saturated)
    card = Rect(600, 320, 80, 80)
    _glyphs(screen, card.x + 4, card.y + 4, "x")
    one, zero = (cv2.imread(os.path.join(TEMPLATES, "fonts", "army", f"{ch}_1.png"), cv2.IMREAD_GRAYSCALE) for ch in "10")
    x = card.x + 14
    for mask, gap in ((one, 1), (zero, 0)):
        h, w = mask.shape
        screen[card.y + 4:card.y + 4 + h, x:x + w][mask > 127] = (255, 255, 255)
        if gap:
            screen[card.y + 6:card.y + 2 + h, x + w:x + w + gap] = (200, 200, 200)  # (the seam: grey, paler than white)
        x += w + gap
    assert A._count(screen, card, [], Vision(TemplateLibrary(TEMPLATES), 0.8)) == 10


def test_a_label_whose_1_and_0_touch_is_cut_between_them():
    """"10" of a "10/11" label as drawn live, one piece: cut in even
    halves it read "13"; the cut goes where the column is empty at its top
    and bottom (between the glyphs), not through the 0's hole."""
    rows = ["11100111111110", "11100111111110", "11111111001111", "11111110000111", "11111110000111",
            "11111110000111", "11111110000111", "11111110000111", "11101111111111", "01000111111110"]
    joined = np.array([[255 if c == "1" else 0 for c in row] for row in rows], np.uint8)
    assert A._digits(A._split([(0, joined)]), A._digit_font(Vision(TemplateLibrary(TEMPLATES), 0.8))) == "10"


def test_a_thin_rim_over_the_siege_cards_isnt_taken_for_their_top():
    """The siege row's band holds a 2 px line over its cards, 4 px above
    them: taken as the cards' top, they were 87 px, not 81, and the second
    machine (Battle Blimp) wasn't found."""
    card = np.zeros((136, 213), bool)
    card[7:9, 5:180] = True  # (the rim)
    card[13:94, 8:89] = card[13:94, 94:175] = True  # (two cards, 81 px)
    assert A._card_rows(card) == (13, 81)


# ---------------------------------------------------------------------------
# Building My Army (farmbot.tasks.army_build)

from farmbot.tasks import army_build as B  # noqa: E402

DRAGON, RAGE, QUEEN, DUKE = 4000008, 26000002, 28000001, 28000007
PICKS = {"troop": ["minion", "hog_rider", "valkyrie", "golem", "witch", "lava_hound", "ice_golem", "headhunter",
                   "barbarian", "archer", "giant", "goblin", "wall_breaker", "balloon", "wizard", "healer", "pekka",
                   "miner", "baby_dragon", "yeti", "electro_dragon", "dragon_rider", "dragon", "bowler"],
         "spell": ["lightning_spell", "healing_spell", "rage_spell", "freeze_spell", "jump_spell", "clone_spell"],
         "siege": ["wall_wrecker", "battle_blimp", "sky_wagon"]}
PANEL = Rect(25, 612, 1135, 290)  # the picker's dark panel
PANEL_BGR = (51, 53, 64)
PICK = 110  # px: a picker's card
BINS = {"troop": (1083, 300), "spell": (870, 447), "siege": (1083, 447)}  # each row's bin, right of its label
BANDS = {"troop": Rect(511, 309, 595, 130), "spell": Rect(511, 458, 383, 130), "siege": Rect(896, 458, 210, 130)}
X_SPOT, OKAY_SPOT, STRAY_OKAY = (1083, 213), (731, 567), (300, 850)
HERO_ORDER = ("barbarian_king", "archer_queen", "grand_warden", "royal_champion", "minion_prince", "dragon_duke")


def _stamp(screen, name, centre):
    picture = cv2.imread(os.path.join(TEMPLATES, f"{name}.png"))
    h, w = picture.shape[:2]
    screen[centre[1] - h // 2:centre[1] - h // 2 + h, centre[0] - w // 2:centre[0] - w // 2 + w] = picture


def _inside(rect, x, y, tall=1.0):
    return rect.x <= x < rect.x + rect.w and rect.y <= y < rect.y + tall * rect.h


def _near(spot, x, y, reach=12):
    return abs(x - spot[0]) <= reach and abs(y - spot[1]) <= reach


class _Building(_Game):
    """My Army that changes under taps: a row's bin asks "Remove ...?" and its
    Okay empties the row; a tap on a row opens its picker (cards that scroll
    sideways under a swipe, opening where they were left; the window's X
    closes it), where a tap on a coloured card adds one of its unit; in a
    hero's Select Hero window, a tap on a hero's card (the column's own, or
    one in no column) puts that hero in the column. The X with no picker
    open closes the whole window."""

    def __init__(self, army, columns=(), free=(), picks=PICKS, grey=()):
        self.army = {row: [list(e) for e in army.get(row, [])] for row in A.ROWS}
        self.picks, self.grey, self.free = picks, set(grey), list(free)
        self.picker, self.asking, self.offset, self.offsets = None, None, 0, {}
        self.swipes, self.added, self.pressed, self.drop = [], [], [], 0
        self.close_after, self.bins_ask, self.stray_okay, self.stray = None, True, False, []
        self.column_taps, self.lose, self.kick, self.kicked_at = 0, set(), set(), None  # (by column tap, from 1)
        self.columns, self.draw, self.window = list(columns), None, True
        self.size, self.screen, self.taps, self.open = (1177, 920), None, [], None
        self.vision = Vision(TemplateLibrary(TEMPLATES), 0.8)

    @property
    def cards(self):
        at = {"troop": (520, 322), "spell": (520, 470), "siege": (900, 470)}
        return [(slug, at[row][0] + 85 * i, at[row][1], n) for row in A.ROWS for i, (slug, n) in enumerate(self.army[row])]

    @property
    def lines(self):
        return self._labels() + _counts(self)

    def _fits(self, slug):
        from farmbot import army

        room = {"troop": 352, "spell": 11, "siege": 3}[self.picker]
        used = sum(army.housing(A.picture_ids()[s]) * n for s, n in self.army[self.picker])
        return slug not in self.grey and used + army.housing(A.picture_ids()[slug]) <= room

    def _slots(self):
        return [(slug, Rect(PANEL.x + 12 + (PICK + 5) * (k // 2) - self.offset, 657 + (PICK + 9) * (k % 2), PICK, PICK))
                for k, slug in enumerate(self.picks[self.picker])]

    def _most(self):
        return max(12 + (PICK + 5) * ((len(self.picks[self.picker]) + 1) // 2) - PANEL.w, 0)

    def _choices(self):
        c = self._column(self.open)
        heroes = sorted([self.columns[self.open], *self.free], key=HERO_ORDER.index)
        return [(slug, Rect(c.x + 145 + 101 * k, 364, 84, 84)) for k, slug in enumerate(heroes)]

    def refresh(self):
        screen = super().refresh()
        if not self.window:
            screen[:] = (90, 160, 60)  # (the village)
            return screen
        _stamp(screen, "buttons/close/army", X_SPOT)
        for row, spot in BINS.items():
            if self.army[row]:
                _stamp(screen, "buttons/army_bin/" + ("spell" if row == "spell" else "troop"), spot)
        if self.open is not None:
            for slug, r in self._choices():
                choice = os.path.exists(os.path.join(TEMPLATES, "army", f"{slug}@choice.png"))
                _card(screen, f"{slug}@choice" if choice else slug, r.x, r.y, r.w)
        if self.picker is not None:
            screen[PANEL.y:PANEL.y + PANEL.h, PANEL.x:PANEL.x + PANEL.w] = PANEL_BGR
            for slug, r in self._slots():
                x0, x1 = max(r.x, PANEL.x), min(r.x + PICK, PANEL.x + PANEL.w)
                if x0 >= x1:
                    continue
                card = np.zeros((PICK, PICK, 3), np.uint8)
                _card(card, slug, 0, 0, PICK)
                if not self._fits(slug):
                    card = cv2.cvtColor(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                screen[r.y:r.y + PICK, x0:x1] = card[:, x0 - r.x:x1 - r.x]
        if self.asking is not None:
            _stamp(screen, "buttons/okay/large", OKAY_SPOT)
        if self.stray_okay:
            _stamp(screen, "buttons/okay/large", STRAY_OKAY)  # (some other window's Okay, no question up)
        return screen

    def find(self, name, threshold=None, region=None):
        from farmbot.game import T

        if not self.window:
            return None
        if name == T.CASTLE_ROW:
            return Rect(500, 620, 600, 80) if self.picker is None and self.asking is None else None
        found = self.vision.find_all(self.screen if self.screen is not None else self.refresh(), name, threshold, region)
        return found[0] if found else None

    def tap(self, x, y, jitter=0):
        self.taps.append((x, y))
        if not self.window:
            return
        if self.picker is None and self.asking is None and self.open is None and y >= 590:
            self.stray.append((x, y))  # (the Clan Castle row, or a stray Okay: never meant to be tapped)
        if self.asking is not None:
            if _near(OKAY_SPOT, x, y, 20):
                self.army[self.asking] = []
            self.asking = None
            return
        if self.picker is not None:
            if _near(X_SPOT, x, y):
                self.offsets[self.picker], self.picker = self.offset, None
                return
            hit = next((s for s, r in self._slots() if _inside(r, x, y) and PANEL.x <= x < PANEL.x + PANEL.w), None)
            if hit is not None:
                self.pressed.append(hit)
            if hit is not None and self.drop and self._fits(hit):
                self.drop -= 1  # (a tap the game didn't take)
                return
            if hit is not None and self._fits(hit):
                self.added.append(hit)
                row = self.army[self.picker]
                entry = next((e for e in row if e[0] == hit), None)
                if entry:
                    entry[1] += 1
                else:
                    row.append([hit, 1])
                if self.close_after is not None and len(self.added) == self.close_after:
                    self.offsets[self.picker], self.picker = self.offset, None  # (the picker closed by itself)
            return
        if self.open is not None:
            hit = next((s for s, r in self._choices() if _inside(r, x, y, 1.3)), None)
            if hit is not None:
                if hit != self.columns[self.open]:
                    self.free.remove(hit)
                    self.free.append(self.columns[self.open])
                    self.columns[self.open] = hit
                return
        column = next((i for i in range(len(self.columns)) if _inside(self._column(i), x, y)), None)
        if column is not None:
            self.column_taps += 1
            if self.column_taps in self.kick:  # (the game left the army window: the village shows)
                self.window, self.kicked_at = False, len(self.taps)
                return
            if self.column_taps in self.lose:  # (a tap the game didn't take)
                return
            self.open = None if self.open == column else column
            return
        if self.open is not None:
            return
        if _near(X_SPOT, x, y):
            self.window = False
            return
        row = next((row for row, spot in BINS.items() if self.army[row] and _near(spot, x, y)), None)
        if row is not None:
            self.asking = row if self.bins_ask else None
            return
        row = next((row for row, band in BANDS.items() if _inside(band, x, y)), None)
        if row is not None:
            self.picker, self.offset = row, self.offsets.get(row, 0)

    def swipe(self, x1, y1, x2, y2, duration_ms=500):
        self.swipes.append((x1, x2))
        if self.picker is not None and PANEL.y <= y1 < PANEL.y + PANEL.h:
            self.offset = min(max(self.offset + x1 - x2, 0), self._most())


@pytest.fixture
def _window(monkeypatch):
    """clan._open_army / _close_army on the fake: the window opens (if it
    can), and closing it is noted."""
    from farmbot.tasks import clan

    closed = []
    monkeypatch.setattr(clan, "_open_army", lambda game: Rect(532, 564, 645, 80) if game.window else None)
    monkeypatch.setattr(clan, "_close_army", lambda game: closed.append(game))
    return closed


def test_the_army_is_built_and_checked(_ocr, _window):
    game = _Building({"troop": [("archer", 1)]})
    _ocr.append(game)
    assert B.build_army(game, [{"id": DRAGON, "count": 3}, {"id": RAGE, "count": 2}]) == (True, SPACE)
    assert game.army == {"troop": [["dragon", 3]], "spell": [["rage_spell", 2]], "siege": []}
    assert game.added == ["dragon"] * 3 + ["rage_spell"] * 2  # only the cards found by picture, each its count
    assert game.swipes  # (the Dragon was off the picker: found by swiping it along)
    assert game.picker is None and game.asking is None and game.window  # every picker closed by its X, not the window
    assert _window == [game]


@pytest.mark.parametrize("why", ["no picture", "grey"])
def test_a_card_not_found_is_left_out_and_the_rest_built(_ocr, _window, caplog, why):
    picks = {**PICKS, "troop": [s for s in PICKS["troop"] if s != "dragon"]} if why == "no picture" else PICKS
    game = _Building({"troop": [("archer", 1)], "spell": [("healing_spell", 1)]}, picks=picks,
                     grey={"dragon"} if why == "grey" else ())
    _ocr.append(game)
    wanted = [{"id": DRAGON, "count": 3}, {"id": ARCHER, "count": 2}, {"id": RAGE, "count": 2}]
    with caplog.at_level(logging.INFO, logger="farmbot.tasks.army_build"):
        assert B.build_army(game, wanted) == (True, SPACE)
    assert game.army == {"troop": [["archer", 2]], "spell": [["rage_spell", 2]], "siege": []}
    assert "dragon" not in game.pressed  # (a grey card is never tapped)
    assert "Dragon left out" in caplog.text and "put back" not in caplog.text
    assert game.picker is None and game.window


@pytest.mark.parametrize("why", ["no picture", "grey"])
def test_an_army_whose_troops_are_all_left_out_puts_the_old_army_back(_ocr, _window, caplog, why):
    picks = {**PICKS, "troop": [s for s in PICKS["troop"] if s != "dragon"]} if why == "no picture" else PICKS
    game = _Building({"troop": [("archer", 1)], "spell": [("healing_spell", 1)]}, picks=picks,
                     grey={"dragon"} if why == "grey" else ())
    _ocr.append(game)
    with caplog.at_level(logging.INFO, logger="farmbot.tasks.army_build"):
        assert B.build_army(game, [{"id": DRAGON, "count": 3}, {"id": RAGE, "count": 2}]) == (False, SPACE)
    assert game.army == {"troop": [["archer", 1]], "spell": [["healing_spell", 1]], "siege": []}
    assert "dragon" not in game.pressed
    assert "none of its troops" in caplog.text and "put back" in caplog.text
    assert game.picker is None and game.window


def test_the_army_is_fitted_to_the_space_my_army_shows(_ocr, _window):
    from farmbot import army

    game = _Building({"troop": [("archer", 1)]})
    _ocr.append(game)
    wanted = [{"id": DRAGON, "count": 20}]  # 400 space; My Army holds 352
    seen = []

    def fit(space):
        seen.append(space)
        return army.fit(wanted, army.Have(None, space))[0]

    assert B.build_army(game, wanted, fit=fit) == (True, SPACE)
    assert seen == [SPACE] and game.army["troop"] == [["dragon", 17]]


def test_anything_going_wrong_after_the_rows_are_emptied_puts_the_old_army_back(_ocr, _window, caplog, monkeypatch):
    game = _Building({"troop": [("archer", 1)]})
    _ocr.append(game)
    real, calls = B._fill_row, []

    def broken(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise IndexError("a card's edge off the screen")
        return real(*args, **kwargs)

    monkeypatch.setattr(B, "_fill_row", broken)
    with caplog.at_level(logging.INFO, logger="farmbot.tasks.army_build"):
        assert B.build_army(game, [{"id": DRAGON, "count": 3}]) == (False, SPACE)
    assert game.army["troop"] == [["archer", 1]]
    assert "IndexError" in caplog.text and "put back" in caplog.text


def test_a_put_back_that_breaks_is_none(_ocr, _window, monkeypatch):
    game = _Building({"troop": [("archer", 1)]})
    game.close_after = 2
    _ocr.append(game)
    monkeypatch.setattr(B, "_put_back", lambda *a: (_ for _ in ()).throw(KeyError("troop")))
    assert B.build_army(game, [{"id": DRAGON, "count": 3}]) == (None, SPACE)
    assert _window == [game]


def test_stop_mid_build_ends_it_and_says_so(_ocr, _window, caplog, monkeypatch):
    from farmbot.game import Stopped

    game = _Building({"troop": [("archer", 1)]})
    _ocr.append(game)

    def stop(*args, **kwargs):
        raise Stopped()

    monkeypatch.setattr(B, "_fill_row", stop)
    with caplog.at_level(logging.INFO, logger="farmbot.tasks.army_build"), pytest.raises(Stopped):
        B.build_army(game, [{"id": DRAGON, "count": 3}])
    assert "half built" in caplog.text and _window == [game]


def test_nothing_buildable_leaves_my_army_alone(_ocr, _window):
    game = _Building({"troop": [("archer", 1)]}, columns=HEROES)
    _ocr.append(game)
    assert B.build_army(game, []) == (True, SPACE)
    assert game.taps == [] and game.swipes == []  # (not even the heroes' Select Hero windows)


def test_the_army_already_there_is_left_alone_whatever_its_order(_ocr, _window):
    game = _Building({"troop": [("archer", 2)], "spell": [("rage_spell", 1)]})
    _ocr.append(game)
    assert B.build_army(game, [{"id": RAGE, "count": 1}, {"id": ARCHER, "count": 2}]) == (True, SPACE)
    assert game.taps == []


def test_a_window_that_doesnt_open_is_none(_ocr, _window):
    game = _Building({"troop": [("archer", 1)]})
    game.window = False
    _ocr.append(game)
    assert B.build_army(game, [{"id": DRAGON, "count": 1}]) == (None, None)
    assert game.taps == []


def test_wanted_heroes_go_into_the_columns_of_heroes_not_wanted(_ocr, _window):
    game = _Building({"troop": [("archer", 1)]}, columns=HEROES, free=["archer_queen", "dragon_duke"])
    _ocr.append(game)
    wanted = [{"id": ARCHER, "count": 1}] + [{"id": i, "count": 1} for i in (QUEEN, 28000006, 28000002, 28000004)]
    assert B.build_army(game, wanted) == (True, SPACE)
    assert game.columns == ["grand_warden", "royal_champion", "archer_queen", "minion_prince"]
    assert game.open is None and game.picker is None


def test_a_hero_that_cant_be_picked_is_left_out_and_its_column_kept(_ocr, _window, caplog):
    game = _Building({"troop": [("archer", 1)]}, columns=HEROES, free=["archer_queen"])
    _ocr.append(game)
    wanted = [{"id": ARCHER, "count": 1}] + [{"id": i, "count": 1} for i in (QUEEN, DUKE, 28000002, 28000004)]
    with caplog.at_level(logging.INFO, logger="farmbot.tasks.army_build"):
        assert B.build_army(game, wanted) == (True, SPACE)
    assert game.columns == ["grand_warden", "royal_champion", "archer_queen", "minion_prince"]
    assert game.open is None
    assert "Dragon Duke left out" in caplog.text and "put back" not in caplog.text


def test_a_hero_tap_the_game_didnt_take_isnt_followed_by_a_closing_tap(_ocr):
    game = _Building({"troop": [("archer", 1)]}, columns=HEROES)
    game.lose = {1}  # (the 1st column's opening tap)
    _ocr.append(game)
    with pytest.raises(A.ArmyReadError, match="Select Hero window didn't open"):
        A.read_army(game)
    assert game.column_taps == 1 and game.open is None  # (a 2nd tap would have opened it and left it open)


@pytest.mark.parametrize("how", ["lose", "kick"])
def test_picking_a_hero_never_taps_blind_to_close_select_hero(_ocr, _window, how):
    game = _Building({"troop": [("archer", 1)]}, columns=HEROES, free=["archer_queen"])
    setattr(game, how, {2 * len(HEROES) + 1})  # (the pick's opening tap, after the read's two a column)
    _ocr.append(game)
    wanted = [{"id": i, "count": 1} for i in (QUEEN, 28000002, 28000004, 28000006)]
    result, _ = B.build_army(game, wanted)
    if how == "kick":  # (the game left the army window: nothing tapped on the village)
        assert result is None and len(game.taps) == game.kicked_at
    else:
        assert result is False and game.open is None and game.columns == list(HEROES)


def test_a_hero_swap_is_undone_even_when_it_isnt_confirmed(_ocr, _window, monkeypatch):
    game = _Building({"troop": [("archer", 1)]}, columns=HEROES, free=["archer_queen"])
    _ocr.append(game)
    real, looks = B._top_hero, []

    def unsure(screen, column, troop, pictures):  # (the window's top misread right after the pick)
        looks.append(1)
        found = real(screen, column, troop, pictures)
        return None if found == QUEEN and len(looks) == 2 else found

    monkeypatch.setattr(B, "_top_hero", unsure)
    wanted = [{"id": i, "count": 1} for i in (QUEEN, 28000002, 28000004, 28000006)]
    assert B.build_army(game, wanted) == (False, SPACE)
    assert game.columns == list(HEROES) and game.open is None


def test_a_card_whose_art_has_the_rows_brown_across_it_is_still_one_card(_ocr):
    def draw(screen):  # (the Wall Wrecker's art is the rows' brown in places: it breaks the card's pixel rows)
        screen[500:502, 900:981] = BROWN
        screen[505:509, 900:981] = BROWN
        screen[553:554, 900:981] = (30, 30, 30)  # (and a thin shadow line just under it)

    game = _Game([("barch_squad", 520, 322, 23), ("wall_wrecker", 900, 470, 1)], draw=draw)
    _ocr.append(game)
    army, _ = A.read_army(game)
    assert army[-1] == {"id": 4000051, "count": 1}


@pytest.mark.parametrize("drawn, used", [("395/352", 345), ("340/352", 340)])
def test_a_labels_digits_read_as_more_than_its_room_arent_taken(drawn, used):
    screen = _screen()
    _glyphs(screen, 543, 296, drawn)
    read = {"troop": (Rect(541, 295, 64, 12), 345, 352)}  # (as the OCR read it)
    vision = Vision(TemplateLibrary(TEMPLATES), 0.8)
    assert A._glyph_counts(read, screen, vision)["troop"][1] == used


def test_taps_a_card_didnt_take_are_tapped_again(_ocr, _window):
    game = _Building({"troop": [("archer", 1)]})
    game.drop = 2
    _ocr.append(game)
    assert B.build_army(game, [{"id": DRAGON, "count": 3}]) == (True, SPACE)
    assert game.army["troop"] == [["dragon", 3]] and game.pressed.count("dragon") == 5


def test_heroes_alone_leave_the_rows_untouched(_ocr, _window):
    game = _Building({"troop": [("archer", 1)], "spell": [("rage_spell", 1)]}, columns=HEROES, free=["archer_queen"])
    _ocr.append(game)
    wanted = [{"id": i, "count": 1} for i in (QUEEN, 28000002, 28000004, 28000006)]
    assert B.build_army(game, wanted) == (True, SPACE)
    assert game.army == {"troop": [["archer", 1]], "spell": [["rage_spell", 1]], "siege": []}
    assert game.columns == ["grand_warden", "royal_champion", "archer_queen", "minion_prince"]
    assert not any(_near(spot, x, y) for spot in BINS.values() for x, y in game.taps)  # (no bin tapped)
    assert game.pressed == []


def test_a_picker_that_closes_mid_build_isnt_tapped_through(_ocr, _window, caplog):
    game = _Building({"troop": [("archer", 1)]})
    game.close_after = 2  # (the picker closes after the 2nd Dragon: the Clan Castle row shows where its cards were)
    _ocr.append(game)
    with caplog.at_level(logging.INFO, logger="farmbot.tasks.army_build"):
        assert B.build_army(game, [{"id": DRAGON, "count": 3}]) == (False, SPACE)
    assert "picker isn't open any more" in caplog.text
    assert game.stray == []  # (no tap landed under the rows with the picker gone)
    assert game.army["troop"] == [["archer", 1]]


def test_okay_is_pressed_only_on_the_bins_question(_ocr, _window, caplog):
    game = _Building({"troop": [("archer", 1)]})
    game.bins_ask, game.stray_okay = False, True  # (the bin asks nothing; another Okay shows elsewhere)
    _ocr.append(game)
    with caplog.at_level(logging.INFO, logger="farmbot.tasks.army_build"):
        assert B.build_army(game, [{"id": DRAGON, "count": 3}]) == (False, SPACE)
    assert not any(_near(STRAY_OKAY, x, y, 54) for x, y in game.taps)
    assert game.stray == [] and "didn't ask to remove" in caplog.text
    assert game.army["troop"] == [["archer", 1]]


def test_a_9_drawn_with_a_flat_foot_is_read_as_a_9_not_a_4():
    """The 9 of a "296/300" label as My Army drew it on a second account
    (cut from "29", drawn as one piece): read as a 4, the label said 246
    and the read failed."""
    rows = [".######.", ".#######", ".###.###", "####.###", "########",
            "....####", "....####", "....####", "..#####."]
    mask = np.array([[255 if c == "#" else 0 for c in row] for row in rows], np.uint8)
    assert A._digits([mask], A._digit_font(Vision(TemplateLibrary(TEMPLATES), 0.8))) == "9"


def test_a_card_whose_art_is_the_rows_brown_is_taken_at_the_other_rows_size():
    """An Earthquake Spell's art is mostly the rows' own brown: its card
    showed as a 25 px strip at its top, not an 80 px card. All My Army's
    cards are one size: the troop row's says how big."""
    band = np.zeros((136, 377), bool)
    band[13:38, 8:88] = True  # (the card's top: its frame and the "x10")
    yy, xx = np.mgrid[38:92, 8:88]
    band[38:92, 8:88] = (yy + xx) % 2 == 0  # (the art: half of it the panel's colour, in every row)
    band[92:94, 8:88] = True
    assert A._card_rows(band)[1] < 40  # (alone: cut short)
    assert A._card_rows(band, 80) == (13, 80)


def test_the_cards_size_is_the_largest_in_any_row():
    screen = np.zeros((300, 400, 3), np.uint8)
    screen[:] = A.PANEL_BGR
    screen[20:100, 10:90] = (200, 120, 60)  # (a troop card, 80 px)
    screen[170:195, 10:90] = (200, 120, 60)  # (a spell card seen only at its top)
    bands = {"troop": Rect(0, 0, 400, 136), "spell": Rect(0, 150, 400, 136)}
    assert A.card_size(screen, bands) == 80
