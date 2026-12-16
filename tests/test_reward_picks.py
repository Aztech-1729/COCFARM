"""Event "Pick a Reward!" popups: the card set for each popup is taken."""

from farmbot.geometry import Rect
from farmbot.tasks import village


class Game:
    """A popup up until a tap lands (``missed``: that many taps the game doesn't take)."""

    def __init__(self, picks, missed=0):
        self.reward_picks, self.rewards_seen, self.taps, self.screen = picks, 0, [], None
        self.up, self.missed, self.now = True, missed, 0.0

    def has(self, name):
        return True

    def find(self, name):
        return Rect(300, 100, 200, 40) if self.up else None

    def tap(self, x, y, jitter=0):
        self.taps.append(x)
        if self.missed:
            self.missed -= 1
        else:
            self.up = False

    def wait(self, seconds):
        self.now += seconds

    def clock(self):
        return self.now

    def show(self, later=True):
        """The next popup up (``later``: a while after the last, as popups come)."""
        self.up = True
        if later:
            self.now += 10.0
        return self

    def refresh(self):
        return None


def test_each_popup_takes_its_own_card(monkeypatch):
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: [(200, 400), (400, 400), (600, 400)])
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    game = Game(("right", "left", "middle"))
    for _ in range(3):
        assert village.pick_reward(game.show())
    assert game.taps == [600, 200, 400]
    assert game.reward_picked
    assert village.pick_reward(game.show()) and game.taps[-1] == 400  # (a fourth: as the final one)


def test_a_missed_tap_keeps_the_popups_own_choice(monkeypatch):
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: [(200, 400), (400, 400), (600, 400)])
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    game = Game(("right", "left", "middle"), missed=2)  # (both taps of the first look missed)
    assert village.pick_reward(game)
    assert game.taps == [600, 600] and game.rewards_seen == 0 and not getattr(game, "reward_picked", False)
    assert village.pick_reward(game)  # (the next look: still the first popup's card)
    assert game.taps[-1] == 600 and game.rewards_seen == 1
    assert village.pick_reward(game.show()) and game.taps[-1] == 200  # (the second: left)


def test_outside_a_battle_the_recommended_card_is_taken(monkeypatch):
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: [(200, 400), (600, 400)])
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    monkeypatch.setattr(village, "recommended_card", lambda screen, cards, y: 0)
    game = Game(None)
    assert village.pick_reward(game) and game.taps == [200]


def test_with_no_thumbs_up_the_right_card_is_taken(monkeypatch):
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: [(200, 400), (600, 400)])
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    monkeypatch.setattr(village, "recommended_card", lambda screen, cards, y: None)
    game = Game(None)
    assert village.pick_reward(game) and game.taps == [600]


def _bar(*cards):
    """A look at the bar: (left, kind, spent) each."""
    from farmbot.armybar import Card
    return [(Card(left, left + 80, 800, 900, kind, 50.0), spent) for left, kind, spent in cards]


def test_a_new_card_is_found_where_it_came_in():
    from farmbot.tasks import attack
    before = _bar((20, "troop", True), (110, "single", False), (200, "spell", False))
    # a troop at the left: every card moved one card along
    assert attack.came_in(before, _bar((20, "troop", False), (110, "troop", True), (200, "single", False),
                                       (290, "spell", False))) == (0, 90)
    # in the place of a spent troop card the game dropped: nothing moved (live, 11 Dec)
    assert attack.came_in(before, _bar((20, "troop", False), (110, "single", False), (200, "spell", False))) == (0, 0)
    # a spell among the spells, at the end
    assert attack.came_in(before, _bar((20, "troop", True), (110, "single", False), (200, "spell", False),
                                       (290, "spell", False))) == (3, 0)
    assert attack.came_in(before, before) is None
    # a hero card coming back to colour is no reward
    assert attack.came_in(_bar((110, "single", True)), _bar((110, "single", False))) is None


def test_taps_on_the_bar_follow_each_card_that_came_in():
    from farmbot.game import Game
    game = Game.__new__(Game)
    game.bar_shift, game.bar_top = ((20 - 8, 90), (200 - 8, 90)), 700
    assert game.bar_x(50, 750) == 140  # (moved by the first only)
    assert game.bar_x(250, 750) == 430  # (by both)
    assert game.bar_x(5, 750) == 5 and game.bar_x(250, 600) == 250  # (left of them; above the bar)


def _thumbs(cards, marked, banner_y=167):
    import cv2
    import numpy as np
    screen = np.full((920, 1177, 3), 40, np.uint8)
    top = banner_y + village.REWARD_CARDS[0]
    for i in marked:
        x = cards[i][0]
        cv2.rectangle(screen, (x + 90, top - 15), (x + 125, top + 20), (30, 120, 240), -1)
    return screen


def test_the_recommended_card_has_the_thumbs_up():
    cards = [(274, 482), (592, 482), (910, 482)]
    assert village.recommended_card(_thumbs(cards, [0]), cards, 167) == 0
    assert village.recommended_card(_thumbs(cards, []), cards, 167) is None
    assert village.recommended_card(_thumbs(cards, [0, 2]), cards, 167) == 2  # several: the rightmost
    assert village.recommended_card(_thumbs(cards, [0, 1, 2]), cards, 167) == 2
    assert village.recommended_card(_thumbs(cards, [0, 1]), cards, 167) == 1


def test_recommended_takes_the_thumbs_up_card_else_the_right_one(monkeypatch):
    cards = [(274, 482), (592, 482), (910, 482)]
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: cards)
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    game = Game(("recommended",))
    game.screen = _thumbs(cards, [1], banner_y=100)  # (the fake popup's banner is at y=100)
    assert village.pick_reward(game) and game.taps == [592]
    game.screen = _thumbs(cards, [], banner_y=100)
    assert village.pick_reward(game.show()) and game.taps[-1] == 910


def test_a_popup_still_sliding_in_is_looked_at_again(monkeypatch):
    looks = []
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: [(274, 482), (592, 482), (910, 482)][:len(looks) + 1])
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    game = Game(("left",))
    game.refresh = lambda: looks.append(1)
    assert village.pick_reward(game)
    assert game.taps == [274] and len(looks) >= 2  # (left once all three were in)


def test_a_full_card_is_skipped_and_each_choice_keeps_its_slot(monkeypatch):
    # (11 Dec, live: the left card "Full!", greyed out, not found; the banner's centre at x=300 here)
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    two = [(300, 400), (615, 400)]  # the middle and right slots
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: two)
    game = Game(("middle", "right", "left"))
    assert village.pick_reward(game) and game.taps == [300]  # middle: the middle one, not the second found
    assert village.pick_reward(game.show()) and game.taps[-1] == 615
    assert village.pick_reward(game.show()) and game.taps[-1] == 300  # left full: the nearest other


def test_a_banner_flickering_back_as_a_popup_closes_is_no_new_popup(monkeypatch):
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: [(200, 400), (400, 400), (600, 400)])
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    game = Game(("right", "left", "middle"))
    assert village.pick_reward(game) and game.taps == [600]
    assert not village.pick_reward(game.show(later=False)) and game.taps == [600]  # (at once: the same one closing)
    game.now += village.REWARD_AFTERGLOW
    assert village.pick_reward(game) and game.taps[-1] == 200  # (later: the second, left)


def test_a_card_slow_to_come_in_is_still_followed_and_used(monkeypatch):
    from farmbot.tasks import attack

    class G:
        now, bar_shift, reward_cards, reward_pending, reward_picked = 0.0, (), [], None, True

        def clock(self):
            return self.now

        def wait(self, seconds, exact=False):
            self.now += seconds

    game = G()
    before = _bar((20, "troop", True), (110, "single", False))
    late = _bar((20, "troop", False), (110, "troop", True), (200, "single", False))
    looks = iter([before] * 12 + [late] * 5)  # (in about 5 s: past the 3 s waited)
    monkeypatch.setattr(attack, "_raw_bar", lambda game, cfg: next(looks))
    placed = []
    monkeypatch.setattr(attack, "place_reward_troops", lambda game, cfg: placed.append(game.reward_cards[-1]))
    attack.follow_bar(game, None, before)  # (not in the 3 s waited)
    assert game.reward_pending and not game.reward_cards
    while game.reward_pending:
        game.now += 0.5
        attack.check_late_reward(game, None)
    assert placed == [(20, "troop", 1)] and game.bar_shift == ((12, 90),)


def test_no_card_is_new_when_the_bar_wasnt_read_before():
    # The popup darkens the bar: read under it, no card is found. Every card after
    # the pick then looked new and the first one left was used up: all ten
    # Earthquakes cast on one spot, or the rest of the troops placed at once (live, 12 Dec).
    from farmbot.tasks import attack
    after = _bar((20, "troop", False), (110, "single", False), (200, "spell", False), (290, "spell", False))
    assert attack.came_in([], after) is None
    assert attack.came_in(None, after) is None


def test_a_bar_dark_under_the_popup_is_read_again_before_a_new_card_is_told(monkeypatch):
    from farmbot.tasks import attack

    class G:
        now, bar_shift, bar_top, reward_cards, reward_pending, reward_picked = 0.0, (), None, [], None, True

        def clock(self):
            return self.now

        def wait(self, seconds, exact=False):
            self.now += seconds

    game = G()
    bar = _bar((20, "troop", False), (110, "single", False), (200, "spell", False), (290, "spell", False))
    santa = bar + _bar((380, "spell", False))  # the reward's spell, in the next slot
    # still dark as the popup closes, then the bar as it was, then the reward's card in
    looks = iter([[], [], bar, bar, santa] + [santa] * 20)
    monkeypatch.setattr(attack, "_raw_bar", lambda game, cfg: next(looks))
    attack.follow_bar(game, None, [])
    assert [left for left, _, _ in game.reward_cards] == [380]  # never the Earthquakes at 200, nor the troops


def test_the_bar_is_read_from_the_screen_before_the_popup(monkeypatch):
    from farmbot.tasks import attack

    class G:
        bar_shift = ()

        def __init__(self):
            self.raw = "popup"

        def _rescale(self):
            self.screen = self.raw
            return self.screen

    seen = {"popup": [], "before": [card for card, _ in _bar((20, "troop", False), (200, "spell", False))]}
    monkeypatch.setattr(attack.armybar, "find_cards", lambda screen, cfg: seen[screen])
    monkeypatch.setattr(attack.armybar, "is_spent", lambda screen, card, cfg: False)

    class Cfg:
        bar = None

    game = G()
    assert [c.left for c, _ in attack._bar_on(game, Cfg, "before")] == [20, 200]
    assert game.raw == "popup"  # (the screen now is put back)
    assert attack._bar_on(game, Cfg, "popup") is None and attack._bar_on(game, Cfg, None) is None


def test_reward_card_is_detected_when_prior_bar_was_all_spent(monkeypatch):
    import numpy as np
    from farmbot.tasks import attack

    class G:
        bar_shift = ()

        def __init__(self, prior):
            self.raw = prior
            self.screen = prior

        def _rescale(self):
            self.screen = self.raw
            return self.screen

        def has(self, _):
            return False

    prior = np.full((920, 1177, 3), 120, dtype=np.uint8)
    monkeypatch.setattr(attack.armybar, "find_cards", lambda screen, cfg: [])

    class Cfg:
        bar = None

    before = attack._bar_on(G(prior), Cfg, prior)
    assert before is not None and len(before) == 1 and before[0][1] is True
    frost_yeti = _bar((35, "troop", False))
    assert attack.came_in(before, frost_yeti) == (0, 0)


def test_ice_event_troop_card_with_pale_blue_frame_is_detected():
    import cv2
    import numpy as np
    from farmbot import armybar
    from farmbot.config import Config

    cfg = Config().bar
    cfg.band = [0, -130, 0, 110]
    cfg.card_width = 90
    screen = np.zeros((920, 1177, 3), dtype=np.uint8)
    # Draw an Ice Minion-like card at x=47..137, y=790..900: pale ice-blue HSV ~(101, 65, 110)
    card_hsv = np.zeros((110, 90, 3), dtype=np.uint8)
    card_hsv[:, :] = (101, 65, 110)
    card_bgr = cv2.cvtColor(card_hsv, cv2.COLOR_HSV2BGR)
    screen[790:900, 47:137] = card_bgr
    # Crisp dark borders so edge_columns detects x=47 and x=137
    screen[790:900, 44:47] = (10, 10, 10)
    screen[790:900, 137:140] = (10, 10, 10)
    # Top-right white "x19" count + bottom-left level badge "6"
    screen[794:810, 106:128] = (245, 245, 245)
    screen[875:892, 54:72] = (245, 245, 245)

    cards = armybar.find_cards(screen, cfg)
    assert len(cards) == 1
    assert cards[0].kind == "troop"
    assert not armybar.is_spent(screen, cards[0], cfg)


def test_a_real_popup_hides_the_bars_cards():
    # (a reward popup kept live, 12 Dec: Rock, Elixir, Santa's Surprise over a battle)
    from conftest import fixture
    from farmbot import armybar
    from farmbot.config import Config

    screen = fixture("pick_reward_santa_dim_bar.png")
    assert armybar.find_cards(screen, Config().bar) == []  # (why the bar is read from the screen before it)


def test_a_popup_gone_on_the_second_look_is_not_tapped(monkeypatch):
    # A closing popup's banner seen once more, past the afterglow, its cards already gone:
    # the fallback tap (the right card's place) landed on the base (live, 12 Dec).
    monkeypatch.setattr(village, "reward_cards", lambda screen, x, y: [])
    monkeypatch.setattr(village, "_keep_reward_screen", lambda screen: None)
    game = Game(("middle",))

    def refresh():
        game.up = False  # (gone on the look again)

    game.refresh = refresh
    assert not village.pick_reward(game)
    assert game.taps == [] and not getattr(game, "reward_picked", False)


def test_recommended_is_the_default_pick():
    from farmbot.config import Config

    acfg = Config().attack
    assert (acfg.reward_first, acfg.reward_second, acfg.reward_final) == ("recommended",) * 3


def test_unshifted_hero_appearance_change_is_not_mistaken_for_reward():
    import numpy as np
    from farmbot.tasks import attack

    before_img = np.zeros((920, 1177, 3), dtype=np.uint8)
    after_img = np.zeros((920, 1177, 3), dtype=np.uint8)
    # Distinct hero portrait textures at x=546..626 so matchTemplate drops below 0.62,
    # while the spell slot at x=650..730 stays identical across both frames.
    before_img[810:895, 550:622, 0] = 220
    after_img[810:895, 550:622, 2] = 220
    before_img[825:875, 560:610, 1] = np.arange(50, dtype=np.uint8)[:, None] * 4
    after_img[825:875, 560:610, 1] = np.arange(49, -1, -1, dtype=np.uint8)[:, None] * 4
    for img in (before_img, after_img):
        img[815:890, 655:725, 0] = 180
        img[825:875, 665:715, 2] = np.arange(50, dtype=np.uint8)[None, :] * 5

    bar = _bar((20, "troop", True), (546, "single", False), (650, "spell", False))
    assert attack._detect_came_in(bar, bar, before_img, after_img) is None
