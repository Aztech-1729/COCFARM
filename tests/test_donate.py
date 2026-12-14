"""Donating from the donate window: naming the cards, choosing, filling."""

import cv2
import numpy as np

from farmbot.config import ClanConfig, Config
from farmbot.game import Game, T
from farmbot.tasks import donate as D
from farmbot.units import BY_NAME, slug

from conftest import REPO_TEMPLATES, FakeDevice, fixture


def _pictures():
    return D._pictures(str(REPO_TEMPLATES / "donate"))


def test_cards_are_named_and_greyed_out_ones_told_apart():
    cards = D.read_cards(fixture("donate_0.webp"), D.TROOP_ROWS, _pictures())
    assert [c.name for c in cards] == [
        "Super Barbarian", "Archer", "Super Giant", "Sneaky Goblin", "Wall Breaker", "Balloon", "Wizard",
        "Barbarian", "Super Archer", "Giant", "Goblin", "Super Wall Breaker", "Rocket Balloon", "Super Wizard"]
    assert [c.name for c in cards if not c.available] == ["Super Archer"]  # the grey one
    end = D.read_cards(fixture("donate_3.webp"), D.TROOP_ROWS, _pictures())
    assert {"Wall Wrecker", "Battle Blimp", "Log Launcher", "Siege Barracks"} <= {c.name for c in end}  # siege at the end
    assert not any(c.available for c in end if BY_NAME[c.name].kind == "siege")


def test_a_greyed_out_card_with_a_light_stripe_isnt_split_and_lost():
    # A grey card's picture can have a stripe as light as the gap between
    # cards (issue 29's grey Barbarian): it's still one card.
    screen = fixture("donate_0.webp").copy()
    cards = D.read_cards(screen, D.TROOP_ROWS, _pictures())
    archer = next(c for c in cards if c.name == "Archer")
    part = screen[archer.y:archer.y + archer.h, archer.x:archer.x + archer.w]
    part[:] = cv2.cvtColor(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    stripe = archer.x + archer.w * 3 // 4
    screen[archer.y:archer.y + archer.h, stripe:stripe + 2] = D.GAP_BGR
    again = D.read_cards(screen, D.TROOP_ROWS, _pictures())
    assert len(again) == len(cards)
    assert [c for c in again if c.name == "Archer" and not c.available]


def test_why_a_main_unit_got_nothing_is_said():
    assert "asks for other units" in D.why_not("Wizard", {"Wizard"}, {"Archer"}, asked=True, fill=True)
    assert "asks for other units" in D.why_not("Bowler", set(), {"Archer"}, asked=True, fill=True)  # not paged to
    assert "Fill the rest" in D.why_not("Wizard", {"Wizard"}, set(), asked=True, fill=False)
    assert "not unlocked" in D.why_not("Wizard", {"Wizard"}, set(), asked=False, fill=True)
    assert "no card for it" in D.why_not("Wizard", set(), set(), asked=False, fill=True)
    assert "no room left" in D.why_not("Wizard", {"Wizard"}, {"Wizard"}, asked=False, fill=True)


def test_every_unit_picture_is_a_known_unit():
    from farmbot.units import BY_SLUG

    stems = {p.stem.split("@")[0] for p in (REPO_TEMPLATES / "donate").glob("*.png")}
    assert stems and stems <= set(BY_SLUG)


def _card(name, housing_name=None, available=True, x=0):
    return D.DonateCard(name, x, 0, 88, 114, available)


def test_main_units_go_first_in_their_order_then_the_biggest_that_fits():
    cards = [_card("Archer"), _card("Super Barbarian", x=100), _card("Giant", x=200), _card("Valkyrie", x=300),
             _card("Golem", available=False, x=400)]
    assert D.choose(cards, ["Golem", "Giant", "Archer"], fill=True).name == "Giant"  # Golem is grey
    assert D.choose(cards, [], fill=True).name == "Valkyrie"  # 8 space: the biggest in colour
    assert D.choose(cards, ["Bowler"], fill=False) is None  # not on show, and no filling
    assert D.choose([_card(None), _card("Archer")], [], fill=True).name == "Archer"  # unknown units last
    siege = [_card("Archer"), _card("Wall Wrecker", x=100)]
    assert D.choose(siege, [], fill=True).name == "Archer"  # filling never gives a siege machine
    assert D.choose(siege, ["Wall Wrecker"], fill=False).name == "Wall Wrecker"


def test_never_donates_with_gems():
    screen = fixture("donate_0.webp").copy()
    cards = D.read_cards(screen, D.TROOP_ROWS, _pictures())
    assert not D.pays_with_gems(screen, cards)
    for c in cards:  # paint every price icon gem green
        cv2.rectangle(screen, (c.x + int(c.w * 0.8), c.y + int(c.h * 0.84)), (c.x + c.w - 4, c.y + int(c.h * 0.95)),
                      (60, 200, 60), -1)
    assert D.pays_with_gems(screen, cards)


class _Request:
    """The real donate window, where each tap uses up housing space and the
    cards that no longer fit grey out, as in the game."""

    def __init__(self, space):
        self.space = space
        self.screen = fixture("donate_0.webp").copy()
        self.cards = D.read_cards(self.screen, D.TROOP_ROWS, _pictures())
        self.given = []
        self._grey_out()

    def _grey_out(self):
        for c in self.cards:
            if BY_NAME[c.name].housing > self.space:
                part = self.screen[c.y:c.y + c.h, c.x:c.x + c.w]
                grey = cv2.cvtColor(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                self.screen[c.y:c.y + c.h, c.x:c.x + c.w] = grey

    def tap(self, x, y):
        for c in self.cards:
            if c.x <= x < c.x + c.w and c.y <= y < c.y + c.h and BY_NAME[c.name].housing <= self.space:
                self.space -= BY_NAME[c.name].housing
                self.given.append(c.name)
                self._grey_out()
                count(self.screen, len(self.given))


def count(screen, n, dy=0):
    """The window's "Donate Troops: n/N" counter shows ``n``, as the game's does after a donation."""
    cv2.rectangle(screen, (590, 240 + dy), (700, 262 + dy), (225, 230, 230), -1)
    cv2.putText(screen, f"{n}/15", (592, 258 + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 2)


def _donate(request, cfg, real_vision):
    from conftest import FakeClock

    device = FakeDevice(lambda d: request.screen.copy(), request.tap)
    clock = FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock, reference_height=920)
    return D.donate_open_window(game, cfg)


def test_fills_a_request_main_first_then_biggest_that_fits(real_vision):
    request = _Request(space=10)
    cfg = ClanConfig(donate=True, donate_main=["Super Barbarian"], donate_fill=True)
    given = _donate(request, cfg, real_vision)
    # 10 space: two Super Barbarians (5 each) fill it; nothing else fits after.
    assert request.given == ["Super Barbarian", "Super Barbarian"] and given == 2 and request.space == 0


def test_fill_uses_the_biggest_troop_that_still_fits(real_vision):
    request = _Request(space=13)
    cfg = ClanConfig(donate=True, donate_main=["Wizard"], donate_fill=True)
    _donate(request, cfg, real_vision)
    # Wizard (4) x3 = 12, then the 1 space left goes to the biggest that fits: a 1-space troop.
    assert request.given[:3] == ["Wizard"] * 3 and request.space == 0
    assert BY_NAME[request.given[3]].housing == 1



def test_older_settings_files_keep_their_donate_choice(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farmbot.toml"
    path.write_text('[clan]\ndonate = true\ndonate_troop = "yeti"\ndonate_siege = "battle_blimp"\n'
                    'donate_spell = "Rage Spell"\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg.clan.donate_main == ["Yeti"] and cfg.clan.donate_siege == ["Battle Blimp"]
    assert cfg.clan.donate_spells == ["Rage Spell"]
    path.write_text('[clan]\ndonate_main = ["Giant", "Wall Wrecker"]\n', encoding="utf-8")  # 0.3.0: one list
    cfg = load_config(path)
    assert cfg.clan.donate_main == ["Giant"] and cfg.clan.donate_siege == ["Wall Wrecker"]
    assert slug("P.E.K.K.A") == "pekka" and isinstance(Config().clan.donate_main, list)


def test_a_window_lower_down_with_spells_in_colour(real_vision):
    # Another account's window, opened from a request near the bottom of the
    # chat: it sits lower, found by its title. Its spells are in colour.
    from conftest import FakeClock

    screen = fixture("donate_low.webp")
    game = Game(FakeDevice(lambda d: screen), real_vision, sleep=FakeClock().sleep, reference_height=920)
    game.refresh()
    dy = D._title_dy(game)
    assert dy is not None and dy > 50
    troops = D.read_cards(screen, D.TROOP_ROWS, _pictures(), dy)
    assert [c.name for c in troops][:4] == ["Super Barbarian", "Archer", "Giant", "Goblin"]
    spells = D.read_cards(screen, D.SPELL_ROWS, _pictures(), dy)
    assert [c.name for c in spells] == ["Lightning Spell", "Healing Spell", "Rage Spell", "Jump Spell", "Freeze Spell",
                                        "Clone Spell", "Invisibility Spell"] and all(c.available for c in spells)
    assert not D.pays_with_gems(screen, troops + spells)


def test_ice_hound_is_told_from_super_witch():
    # Both cost 900 dark elixir and take 40 space, side by side in the window.
    from conftest import FakeClock

    screen = fixture("donate_icehound.webp")
    game = Game(FakeDevice(lambda d: screen), D_vision(), sleep=FakeClock().sleep, reference_height=920)
    game.refresh()
    names = [c.name for c in D.read_cards(screen, D.TROOP_ROWS, _pictures(), D._title_dy(game))]
    assert names[:5] == ["Super Valkyrie", "Golem", "Super Witch", "Ice Hound", "Super Bowler"]


def D_vision():
    from farmbot.vision import TemplateLibrary, Vision

    return Vision(TemplateLibrary(REPO_TEMPLATES), default_threshold=0.85)


def test_a_request_naming_its_units_is_given_from_the_screen_it_opens_on(real_vision):
    # The units asked for lead the row in colour (the rest is grey): tapped
    # where they are, without scrolling the row.
    screen = fixture("donate_asked.png").copy()
    taps = []
    swipes = []
    dy = real_vision.find(screen, T.DONATE_WINDOW).y - D.TITLE_Y
    device = FakeDevice(lambda d: screen.copy(), lambda x, y: (taps.append((x, y)), count(screen, len(taps), dy)))
    device.swipe = lambda *args: swipes.append(args)
    from conftest import FakeClock
    clock = FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock, reference_height=920)
    assert D._give(game, D.TROOP_ROWS, [], True, _pictures(), 1) == 1
    assert len(taps) == 1 and 464 <= taps[0][0] <= 464 + 92  # the Balloon at the front
    assert swipes == []


def test_the_castle_is_told_from_the_room_in_the_requests_bubble(real_vision):
    font = real_vision.font(D.ROOM_FONT)
    for name, button, room in (("donate_asked.png", (391, 779), (55, 3, 2)),
                               ("donate_asked.png", (391, 445), (50, 3, 1)),
                               ("donate_low.webp", (391, 783), (45, 3, 1)),
                               ("donate_icehound.webp", (391, 783), (45, 3, 1)),
                               # Town Hall 19's castle: "0/60" (the font had no 6, 13 Dec)
                               ("donate_room_60.png", (391, 779), (60, 4, 2))):
        screen = fixture(name)
        assert tuple(D.read_room(screen, font, button, kind) for kind in ("troops", "spells", "siege")) == room


def test_with_no_main_troops_the_castle_levels_preset_is_given(real_vision):
    request = _Request(space=10)
    chat = request.screen.copy()  # its bubble: 35/45 troops, 3/3 spells, 1/1 siege: a level 10 castle
    cfg = ClanConfig(donate=True, donate_fill=True, donate_presets={"10": ["1 Wizard", "2 Archer"], "9": ["2 Goblin"]})
    from conftest import FakeClock

    device = FakeDevice(lambda d: request.screen.copy(), request.tap)
    clock = FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock, reference_height=920)
    D.donate_open_window(game, cfg, chat, (391, 519))
    # As many of each as the preset says, then the room left (4) topped up with the biggest that fits.
    assert request.given[:3] == ["Wizard", "Archer", "Archer"] and request.space == 0
    assert request.given[3] == "Wizard"


def test_without_filling_a_preset_gives_only_what_it_lists(real_vision):
    request = _Request(space=10)
    chat = request.screen.copy()  # a level 10 castle
    cfg = ClanConfig(donate=True, donate_fill=False, donate_presets={"10": ["1 Wizard", "2 Archer"]})
    from conftest import FakeClock

    device = FakeDevice(lambda d: request.screen.copy(), request.tap)
    clock = FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock, reference_height=920)
    assert D.donate_open_window(game, cfg, chat, (391, 519)) == 3
    assert request.given == ["Wizard", "Archer", "Archer"] and request.space == 4


def _donate_from_chat(request, cfg, real_vision):
    from conftest import FakeClock

    chat = request.screen.copy()  # its bubble: a level 10 castle
    device = FakeDevice(lambda d: request.screen.copy(), request.tap)
    clock = FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock, reference_height=920)
    return D.donate_open_window(game, cfg, chat, (391, 519))


def test_the_same_army_goes_to_every_request_with_its_counts(real_vision):
    # "Same to everyone": the army, counts and all, whatever the castle's level; the level's preset isn't used.
    request = _Request(space=10)
    cfg = ClanConfig(donate=True, donate_fill=False, donate_by="same", donate_army=["1 Wizard", "Archer"],
                     donate_presets={"10": ["2 Goblin"]})
    assert _donate_from_chat(request, cfg, real_vision) == 7
    assert request.given == ["Wizard"] + ["Archer"] * 6 and request.space == 0


def test_by_level_the_old_lists_are_left_alone(real_vision):
    # "By Clan Castle level": the level's preset, even with main troops still in the file from before.
    request = _Request(space=10)
    cfg = ClanConfig(donate=True, donate_fill=False, donate_by="level", donate_main=["Giant"],
                     donate_presets={"10": ["1 Wizard", "2 Archer"]})
    assert _donate_from_chat(request, cfg, real_vision) == 3
    assert request.given == ["Wizard", "Archer", "Archer"]


def test_an_old_settings_file_with_a_unit_limit_still_loads(tmp_path):
    path = tmp_path / "farmbot.toml"
    path.write_text("[clan]" + chr(10) + "max_donations_per_request = 15" + chr(10), encoding="utf-8")
    from farmbot.config import load_config

    assert not hasattr(load_config(path).clan, "max_donations_per_request")


def test_a_name_alone_in_the_preset_gives_as_many_as_fit_in_its_order(real_vision):
    request = _Request(space=13)
    chat = request.screen.copy()  # a level 10 castle
    cfg = ClanConfig(donate=True, donate_fill=False, donate_presets={"10": ["Super Wizard", "Wizard", "Archer"]})
    from conftest import FakeClock

    device = FakeDevice(lambda d: request.screen.copy(), request.tap)
    clock = FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock, reference_height=920)
    D.donate_open_window(game, cfg, chat, (391, 519))
    # The Super Wizard (10) first; then no Wizard (4) fits the 3 left, so Archers fill it.
    assert request.given == ["Super Wizard", "Archer", "Archer", "Archer"] and request.space == 0


def test_a_bubble_that_cant_be_read_is_kept_to_learn_from(real_vision, tmp_path, monkeypatch):
    from conftest import FakeClock

    monkeypatch.setattr(D, "ROOM_SCREENS", tmp_path / "room")
    clock = FakeClock()
    game = Game(FakeDevice(lambda d: fixture("donate_0.webp")), real_vision, sleep=clock.sleep, clock=clock,
                reference_height=920)
    assert D.read_castle(game, np.zeros((920, 1177, 3), np.uint8), (391, 519)) is None
    assert len(list((tmp_path / "room").glob("*.png"))) == 1


def test_ldplayers_brighter_room_text_is_read(real_vision):
    # At the usual cut its edges join the "0" and "/" of "0/50" (a level 11 castle).
    font = real_vision.font(D.ROOM_FONT)
    screen = fixture("ld_request_room.png")
    assert tuple(D.read_room(screen, font, (391, 779), kind) for kind in ("troops", "spells", "siege")) == (50, 3, 1)


def test_a_request_naming_a_spell_gets_it_too(real_vision):
    # Minion, Rocket Balloon, Super Dragon and 3 Earthquake asked for: only
    # those are in colour, so the spell is filled as the troops are.
    screen = fixture("ld_donate_named_spell.png")
    pictures = _pictures()
    dy = real_vision.find(screen, T.DONATE_WINDOW).y - D.TITLE_Y
    troops, spells = D.read_cards(screen, D.TROOP_ROWS, pictures, dy), D.read_cards(screen, D.SPELL_ROWS, pictures, dy)
    assert D.names_units(troops, spells)
    assert D.choose(spells, [], True).name == "Earthquake Spell"
    # A request that names nothing has every card you can give in colour.
    low = fixture("donate_low.webp")
    dy = real_vision.find(low, T.DONATE_WINDOW).y - D.TITLE_Y
    assert not D.names_units(D.read_cards(low, D.TROOP_ROWS, pictures, dy), D.read_cards(low, D.SPELL_ROWS, pictures, dy))

def test_a_request_full_of_troops_still_gets_its_siege_machine(real_vision, monkeypatch):
    """Discord, 4 Dec: siege machines weren't always given. A tap the game
    turned down (the troops' room full) ended the whole request, so the
    siege step never came: troops, siege machines and spells each have
    their own room."""
    request = _Request(space=10)
    cfg = ClanConfig(donate=True, donate_main=["Archer"], donate_siege=["Wall Wrecker"], donate_fill=False)
    kinds = []

    def give(game, rows, main, fill, pictures, limit, counts=None, to_end=False, asked=False, why="each", told=None):
        kinds.append("siege" if to_end else "troops")
        if not to_end:
            raise D.Refused(2)  # two troops in, then the room was full
        return 1

    monkeypatch.setattr(D, "_give", give)
    assert _donate(request, cfg, real_vision) == 3
    assert kinds == ["troops", "siege"]


def test_a_window_that_closes_while_paging_gets_no_tap(monkeypatch):
    # The request filled by someone else while the row was paged on: scroll_row
    # says None (as at the row's end), and the screen from before the scroll
    # still showed the window open; a card on it was tapped on a closed window.
    shown_open, shown_closed = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)

    class Shown:
        screen = shown = shown_open
        taps = []

        def refresh(self):
            self.screen = self.shown
            return self.screen

        def tap(self, x, y):
            self.taps.append((x, y))

        def wait(self, seconds, exact=False):
            pass

    def scroll_row(game, rows, dy, to_end=False, back=False):
        game.screen = game.shown = shown_closed  # (the window closed as the row moved)
        return None

    monkeypatch.setattr(D, "_title_on", lambda game, screen: 0 if screen is shown_open else None)
    monkeypatch.setattr(D, "read_cards", lambda screen, rows, pictures, dy: [_card("Barbarian")])
    monkeypatch.setattr(D, "scroll_row", scroll_row)
    game = Shown()
    assert D._give(game, D.TROOP_ROWS, ["Giant"], True, None, 5) == 0
    assert game.taps == []


def _steps(monkeypatch, cfg, troops, spells=()):
    """The steps ``donate_open_window`` takes for a window showing these cards: (kind, main units) each."""
    from types import SimpleNamespace
    steps = []

    def give(game, rows, main, fill, pictures, limit, counts=None, to_end=False, asked=False, why="each", told=None):
        steps.append(("spells" if rows == D.SPELL_ROWS else "siege" if to_end else "troops", list(main)))
        return 0

    monkeypatch.setattr(D, "wait_for_cards", lambda game: 0)
    monkeypatch.setattr(D, "_pictures", lambda folder: [])
    monkeypatch.setattr(D, "read_cards", lambda screen, rows, pictures, dy=0: list(spells if rows == D.SPELL_ROWS else troops))
    monkeypatch.setattr(D, "pays_with_gems", lambda screen, cards: False)
    monkeypatch.setattr(D, "_title_on", lambda game, screen: 0)
    monkeypatch.setattr(D, "_give", give)
    game = SimpleNamespace(screen=np.zeros((10, 10, 3), np.uint8), vision=SimpleNamespace(library=SimpleNamespace(root=".")))
    D.donate_open_window(game, cfg)
    return steps


def _siege_step(steps):
    return [main for kind, main in steps if kind == "siege"]


def test_a_request_naming_a_siege_machine_gets_it_though_none_is_picked(monkeypatch):
    """A request for siege machines alone got nothing unless one was picked
    in the settings: the filling gives the troops and spells a request
    names, never a siege machine."""
    asked = [_card("Log Launcher"), _card("Troop Launcher", x=100), _card("Dragon", available=False, x=200)]
    cfg = ClanConfig(donate=True, donate_by="", donate_main=["Dragon"], donate_fill=True)
    assert _siege_step(_steps(monkeypatch, cfg, asked)) == [["Log Launcher", "Troop Launcher"]]
    # One picked as well comes first, once.
    cfg.donate_siege = ["Troop Launcher"]
    assert _siege_step(_steps(monkeypatch, cfg, asked)) == [["Troop Launcher", "Log Launcher"]]
    # By castle level too.
    by_level = ClanConfig(donate=True, donate_by="level", donate_fill=True)
    assert _siege_step(_steps(monkeypatch, by_level, asked)) == [["Log Launcher", "Troop Launcher"]]
    # Without "Fill the rest", only what's picked.
    cfg.donate_fill, cfg.donate_siege = False, []
    assert _siege_step(_steps(monkeypatch, cfg, asked)) == []


def test_a_request_naming_only_siege_machines_leaves_the_troops_in_colour_and_still_gets_them(monkeypatch):
    """Seen live (13 Dec): a request naming a Wall Wrecker and a Battle
    Blimp, from a castle with room for troops, showed them leading the row
    and every troop after them in colour too. The request didn't count as
    naming its units then, and only troops were given."""
    window = [_card("Wall Wrecker"), D.DonateCard("Battle Blimp", 0, 120, 88, 114, True), _card("Barbarian", x=100),
              D.DonateCard("Archer", 100, 120, 88, 114, True), _card("Dragon", x=200)]
    cfg = ClanConfig(donate=True, donate_by="level", donate_fill=True)
    assert _siege_step(_steps(monkeypatch, cfg, window)) == [["Wall Wrecker", "Battle Blimp"]]


def test_a_siege_machine_named_after_troops_is_given_too(monkeypatch):
    """Seen live (13 Dec): a request naming a Bowler, a Sneaky Goblin and a
    Log Launcher showed the troops first, then the Log Launcher, the rest
    grey. Only siege machines leading the row were taken as asked for, so
    the Log Launcher was passed over."""
    window = [_card("Bowler"), D.DonateCard("Sneaky Goblin", 0, 120, 88, 114, True), _card("Log Launcher", x=100),
              D.DonateCard("Dragon", 100, 120, 88, 114, False), _card("Archer", available=False, x=200)]
    cfg = ClanConfig(donate=True, donate_by="level", donate_fill=True)
    assert _siege_step(_steps(monkeypatch, cfg, window)) == [["Log Launcher"]]


def test_a_siege_machine_named_in_a_request_part_filled_is_given(monkeypatch):
    """Seen live (13 Dec): a request naming a Giant, a Battle Drill and Bat
    Spells, its Giant given already. The Giant's card stays first, grey, so
    no siege machine led the row and the Battle Drill was passed over."""
    window = [_card("Giant", available=False), D.DonateCard("Barbarian", 0, 120, 88, 114, False),
              _card("Battle Drill", x=100), D.DonateCard("Archer", 100, 120, 88, 114, False),
              _card("Goblin", available=False, x=200)]
    cfg = ClanConfig(donate=True, donate_by="level", donate_fill=True)
    assert _siege_step(_steps(monkeypatch, cfg, window)) == [["Battle Drill"]]
    # An open request whose troops have no room left: its siege machines at the end.
    full = [_card("Giant", available=False), _card("Archer", available=False, x=100), _card("Battle Drill", x=200)]
    assert D.asked_siege(full) == []


def test_siege_machines_after_the_troops_were_not_asked_for(monkeypatch):
    """A request that names nothing shows every card in colour, the siege
    machines at the row's end: none is given unless it is picked."""
    cfg = ClanConfig(donate=True, donate_by="", donate_main=["Dragon"], donate_fill=True)
    open_request = [_card("Archer"), _card("Dragon", x=100), _card("Log Launcher", x=200)]
    assert _siege_step(_steps(monkeypatch, cfg, open_request)) == []
    # A grey siege machine leading the row can't be given either.
    grey = [_card("Log Launcher", available=False), _card("Archer", x=100)]
    assert _siege_step(_steps(monkeypatch, cfg, grey)) == []


def _bubble(names, dimmed=False):
    """A chat screen with a request bubble whose "Requested:" strip shows these
    units' icons (their pictures on a coloured tile), its Donate button at
    (391, 779); ``dimmed``: as it shows behind an open donate window."""
    screen = np.full((920, 1177, 3), 35, np.uint8)
    screen[10:60, 20:370] = 130  # the chat's header bar
    pictures = dict(_pictures())
    x, y = 391 - 340, 779 - 122
    for name in names:
        picture = cv2.resize(cv2.cvtColor(pictures[name], cv2.COLOR_GRAY2BGR), (60, 41))
        tile = np.full((70, 66, 3), (100, 90, 80), np.uint8)  # dull, as the Wizard's is
        tile[14:55, 3:63] = picture
        screen[y:y + 70, x:x + 66] = tile
        x += 70
    return (screen // 2).astype(np.uint8) if dimmed else screen


def test_the_units_a_request_names_are_read_off_its_bubble():
    """Requests name their units in the bubble's "Requested:" strip. The
    donate window only greys the cards that no longer fit, so the window
    can't tell them: a named Lightning Spell went ungiven (13 Dec)."""
    names = ["Wizard", "Balloon", "Lightning Spell"]
    assert D.requested_units(_bubble(names), (391, 779), _pictures()) == names
    assert D.requested_units(_bubble([]), (391, 779), _pictures()) == []


def test_the_bubble_is_read_behind_an_open_donate_window_too():
    """Seen live (13 Dec): with the window open the chat is at half
    brightness, and a named Wizard's icon was lost: only the Balloon was given."""
    names = ["Wizard", "Balloon", "Healer"]
    assert D.requested_units(_bubble(names, dimmed=True), (391, 779), _pictures()) == names


def test_an_icon_with_a_dark_band_down_it_is_one_icon():
    """Seen live (13 Dec): an Earthquake Spell's icon read as two pieces (20
    and 48 px, 1 px apart), each too narrow for an icon: it went unread."""
    names = ["Earthquake Spell", "Bat Spell", "Wall Wrecker"]
    screen = _bubble(names)
    x0 = 391 - 340
    screen[:, x0 + 20:x0 + 22] = 35  # a dark band down the first icon
    assert D.requested_units(screen, (391, 779), _pictures()) == names


def test_what_a_bubble_has_been_given_is_read_with_its_room(real_vision):
    font = real_vision.font(D.ROOM_FONT)
    for name, button, siege in (("donate_asked.png", (391, 779), (1, 2)), ("donate_asked.png", (391, 445), (1, 1)),
                                ("donate_low.webp", (391, 783), (0, 1)), ("donate_room_60.png", (391, 779), (0, 2))):
        assert D.read_room_used(fixture(name), font, button, "siege") == siege


def test_filling_gives_a_siege_machine_when_the_request_has_room_for_one(monkeypatch):
    """Seen live (13 Dec): a request with its siege machine's room empty got
    none: only picked or named ones were given. Filling gives any in colour."""
    cfg = ClanConfig(donate=True, donate_by="level", donate_fill=True)
    window = [_card("Archer"), _card("Dragon", x=100), _card("Wall Wrecker", x=200)]
    monkeypatch.setattr(D, "siege_room_left", lambda game, request, button: True)
    assert _siege_step(_steps(monkeypatch, cfg, window)) == [D.SIEGE_NAMES]
    # Its room full (or unread): none.
    monkeypatch.setattr(D, "siege_room_left", lambda game, request, button: False)
    assert _siege_step(_steps(monkeypatch, cfg, window)) == []
    # Without "Fill the rest": none.
    monkeypatch.setattr(D, "siege_room_left", lambda game, request, button: True)
    cfg.donate_fill = False
    assert _siege_step(_steps(monkeypatch, cfg, window)) == []


def test_the_units_a_request_names_are_given_before_the_rest(monkeypatch):
    """Seen live (13 Dec): a request naming a Lightning Spell got the
    castle's preset Rage Spell instead, its room then full."""
    from types import SimpleNamespace
    reads = iter([["Wizard", "Lightning Spell"], ["Wizard"], [], ["Lightning Spell"], []])
    calls = []

    def give(game, rows, main, fill, pictures, limit, counts=None, to_end=False, asked=False, why="each", told=None):
        calls.append(("spells" if rows == D.SPELL_ROWS else "troops", list(main), fill))
        return 1 if main else 0

    monkeypatch.setattr(D, "wait_for_cards", lambda game: 0)
    monkeypatch.setattr(D, "_pictures", lambda folder: [])
    monkeypatch.setattr(D, "read_cards", lambda screen, rows, pictures, dy=0: [])
    monkeypatch.setattr(D, "pays_with_gems", lambda screen, cards: False)
    monkeypatch.setattr(D, "_title_on", lambda game, screen: 0)
    monkeypatch.setattr(D, "read_castle", lambda game, screen, button: None)
    monkeypatch.setattr(D, "siege_room_left", lambda game, request, button: False)
    monkeypatch.setattr(D, "requested_units", lambda screen, button, pictures, cards=(): next(reads))
    monkeypatch.setattr(D, "_give", give)
    game = SimpleNamespace(screen=np.zeros((10, 10, 3), np.uint8), vision=SimpleNamespace(library=SimpleNamespace(root=".")),
                           refresh=lambda: np.zeros((10, 10, 3), np.uint8))
    cfg = ClanConfig(donate=True, donate_by="", donate_main=["Dragon"], donate_spells=["Rage Spell"], donate_fill=True)
    D.donate_open_window(game, cfg, np.zeros((10, 10, 3), np.uint8), (391, 779))
    assert calls[:2] == [("troops", ["Wizard"], False), ("spells", ["Lightning Spell"], False)]
    assert ("troops", ["Dragon"], True) in calls[2:] and ("spells", ["Rage Spell"], False) in calls[2:]
