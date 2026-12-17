"""Clan Castle requests on time, and the clan chat's donations: every
request waiting is filled, the ones coming in meanwhile too, and a request
that fills up from others' donations is left at once."""

from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from farmbot.config import ClanConfig
from farmbot.game import Game
from farmbot.tasks import clan, donate as D
from farmbot.units import BY_NAME

from conftest import REPO_TEMPLATES, FakeClock, FakeDevice, fixture
from test_donate import count


def _game(real_vision, screens, on_tap=None):
    clock = FakeClock()
    device = FakeDevice(screens, on_tap)
    return Game(device, real_vision, sleep=clock.sleep, clock=clock, reference_height=920), device, clock


# -- the request's timer ---------------------------------------------------

@pytest.mark.parametrize("name, seconds", [("request_timer_10m.webp", 600), ("request_timer_3m.webp", 180),
                                           ("request_timer_59s.webp", 59), ("request_timer_7s.webp", 7),
                                           ("request_free.webp", None)])
def test_the_request_timer_is_read_with_its_unit(real_vision, name, seconds):
    # Live MuMu screens (Nov 2026). Before, "59s" read as 596 s (the "s" as
    # a 6) and "3m" as 5 minutes: the request went out minutes late.
    screen = fixture(name)
    game, _, _ = _game(real_vision, lambda d: screen.copy())
    game.refresh()
    assert clan.request_cooldown(game) == seconds


def test_the_soonest_a_rounded_up_timer_can_be_over():
    assert clan.soonest(600) == 540  # "10m" right after a request: 9 to 10 minutes
    assert clan.soonest(60) == 0  # "1m": any moment
    assert clan.soonest(59) == 59  # seconds are exact


class _RequestButton:
    """The chat's Request button as the game shows it: its timer runs down
    with the clock; free, it opens the request window, whose Send sends."""

    def __init__(self, clock, cooldown):
        self.clock, self.free_at, self.state = clock, clock.now + cooldown, "chat"
        self.timer = {59: fixture("request_timer_59s.webp"), 600: fixture("request_timer_10m.webp")}
        self.free, self.window = fixture("request_free.webp"), fixture("request_window.webp")
        self.sent = 0

    def screen(self, _device):
        if self.state == "window":
            return self.window.copy()
        left = self.free_at - self.clock.now
        if left > 60:
            return self.timer[600].copy()
        return (self.timer[59] if left > 0 else self.free).copy()

    def tap(self, x, y):
        if self.state == "window":
            self.state, self.sent = "chat", self.sent + 1
            self.free_at = self.clock.now + 600
        elif self.clock.now >= self.free_at:
            self.state = "window"


def _request_game(real_vision, cooldown):
    clock = FakeClock()
    button = _RequestButton(clock, cooldown)
    game = Game(FakeDevice(button.screen, button.tap), real_vision, sleep=clock.sleep, clock=clock,
                reference_height=920)
    return game, button, clock


def test_a_request_free_in_under_a_minute_is_waited_for_and_sent(real_vision):
    game, button, clock = _request_game(real_vision, 50)
    sent, wait = clan.request_troops(game, ClanConfig(request_troops=True), close=False)
    assert sent and button.sent == 1
    assert 50 <= clock.now <= 50 + clan.WAIT_LOOK + 10  # sent within a look of the timer running out
    assert wait == 600  # the new timer, read off the button


def test_a_long_cooldown_isnt_waited_for(real_vision):
    game, button, clock = _request_game(real_vision, 500)
    sent, wait = clan.request_troops(game, ClanConfig(request_troops=True), close=False)
    assert not sent and button.sent == 0 and wait == 600 and clock.now < 5


# -- the bot's clan visit ---------------------------------------------------

@pytest.fixture
def visiting(real_vision, monkeypatch):
    from farmbot import screens
    from test_login import _bot

    bot, game, _, _ = _bot(real_vision, fixture("home.webp"))
    bot.config.clan.request_troops = bot.config.clan.donate = True
    clock = [1000.0]
    game.clock = lambda: clock[0]
    done = []

    def request(game, cfg, close=True):
        done.append(("request", clock[0]))
        return True, 600.0

    def donate(game, cfg, close=True):
        done.append(("donate", clock[0]))
        raise RuntimeError("the game crashed while donating")

    monkeypatch.setattr(clan, "in_clan", lambda game, close=True: True)
    monkeypatch.setattr(clan, "request_troops", request)
    monkeypatch.setattr(clan, "donate", donate)
    monkeypatch.setattr(clan, "close_chat", lambda game: None)
    monkeypatch.setattr(screens, "settle", lambda game, steps=None: screens.Screen.HOME)
    return bot, clock, done


def test_the_request_goes_first_and_donations_failing_never_hold_it_up(visiting):
    bot, clock, done = visiting
    for minutes in range(0, 60, 10):  # a visit each round, donating failing every time
        clock[0] = 1000.0 + minutes * 60 + 5
        bot._clan_visit()
    requests = [t for what, t in done if what == "request"]
    assert len(requests) == 6  # every 10 minutes, as the game allows
    assert done[0][0] == "request"  # before donating
    assert bot._extra_off("_donate") and not bot._extra_off("_request_troops")


def test_with_emptying_the_request_goes_from_the_army_window(visiting, monkeypatch):
    bot, clock, done = visiting
    bot.config.clan.empty_castle = True
    free = [False]
    monkeypatch.setattr(clan, "request_from_army",
                        lambda game, cfg: done.append(("army", clock[0])) or free[0])
    bot._clan_visit()  # on cooldown: looked at again the next round
    assert [what for what, _ in done][:1] == ["army"] and "request" not in [w for w, _ in done]
    free[0] = True
    clock[0] += 60
    done.clear()
    bot._clan_visit()  # free: sent (no chat request), then not again before the interval
    assert [what for what, _ in done][:1] == ["army"]
    clock[0] += 9 * 60
    done.clear()
    bot._clan_visit()
    assert "army" not in [what for what, _ in done]
    clock[0] += 60 + 5
    done.clear()
    bot._clan_visit()  # the interval over (no early look: the army window can't wait a cooldown out)
    assert [what for what, _ in done][:1] == ["army"]


def test_the_game_crashing_while_donating_never_pauses_requests(visiting, monkeypatch):
    from farmbot import screens

    bot, clock, done = visiting

    def crashed(game, steps=None):
        raise screens.StuckError("the game is gone")

    monkeypatch.setattr(screens, "settle", crashed)
    for minutes in (0, 10):  # the round fails (the game restarts) each time
        clock[0] = 1000.0 + minutes * 60 + 5
        with pytest.raises(screens.StuckError):
            bot._clan_visit()
    clock[0] = 1000.0 + 20 * 60 + 5
    bot._clan_visit()  # donations left alone now; the request still goes
    assert [what for what, _ in done].count("request") == 3
    assert bot._extra_off("_donate") and not bot._extra_off("_request_troops")
    assert not bot._extra_off("_clan_visit")


def test_the_request_is_due_when_its_timer_can_run_out(visiting):
    bot, clock, done = visiting
    bot._request_troops()  # at 1000 s: the button then shows "10m" (9 to 10 minutes)
    clock[0] = 1000 + 540 - clan.WAIT_OUT - 1
    bot._request_troops()
    assert len(done) == 1  # too soon
    clock[0] += 2  # close enough to wait the rest out in the chat
    bot._request_troops()
    assert len(done) == 2


# -- donating ----------------------------------------------------------------

def _pictures():
    return D._pictures(str(REPO_TEMPLATES / "donate"))


class _Window:
    """A donate window whose troop rows page along as the game's do
    (donate_0 to donate_3, the siege machines at the end), each tap giving
    one unit while it fits. ``filled_by_others``: after that many of ours,
    others' donations fill the castle; the game then turns ours down."""

    def __init__(self, space, coloured=(), filled_by_others=None, only=None):
        self.pages = [fixture(f"donate_{i}.webp") for i in range(4)]
        for name in coloured:
            self._colour(name)
        if only is not None:
            # Every card grey but these (a request that names its units).
            for screen in self.pages:
                for c in D.read_cards(screen, D.TROOP_ROWS, _pictures()):
                    if c.name not in only:
                        part = screen[c.y:c.y + c.h, c.x:c.x + c.w]
                        part[:] = cv2.cvtColor(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        self.page, self.space, self.given, self.taps, self.swipes = 0, space, [], 0, 0
        self.filled_by_others = filled_by_others

    def _colour(self, name):
        # A siege machine the request has room for: its card in colour.
        for screen in self.pages:
            for c in D.read_cards(screen, D.TROOP_ROWS, _pictures()):
                if c.name == name:
                    art = D._art(screen[c.y:c.y + c.h, c.x:c.x + c.w])
                    art[:] = cv2.convertScaleAbs(art * [0.5, 0.9, 1.3])

    def screen(self, _device):
        return self.pages[self.page].copy()

    def swipe(self, x1, y1, x2, y2, *rest):
        self.swipes += 1
        if x2 > x1:  # a flick back towards the row's start
            self.backs = getattr(self, "backs", 0) + 1
            self.page = max(self.page - 1, 0)
        else:
            self.page = min(self.page + 1, len(self.pages) - 1)

    def tap(self, x, y):
        self.taps += 1
        if self.filled_by_others is not None and len(self.given) >= self.filled_by_others:
            return  # turned down: the window stays as it was
        for c in D.read_cards(self.pages[self.page], D.TROOP_ROWS, _pictures()):
            if c.x <= x < c.x + c.w and c.y <= y < c.y + c.h and c.available:
                if BY_NAME[c.name].housing <= self.space:
                    self.space -= BY_NAME[c.name].housing
                    self.given.append(c.name)
                    for screen in self.pages:
                        count(screen, len(self.given))
                        self._grey_out(screen)

    def _grey_out(self, screen):
        # As the game does: a card that no longer fits goes grey.
        for c in D.read_cards(screen, D.TROOP_ROWS, _pictures()):
            if c.available and BY_NAME[c.name].housing > self.space:
                part = screen[c.y:c.y + c.h, c.x:c.x + c.w]
                part[:] = cv2.cvtColor(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def _open(real_vision, window):
    game, device, _ = _game(real_vision, window.screen, window.tap)
    device.swipe = window.swipe
    return game


def test_a_request_filled_by_others_meanwhile_is_left_after_one_more_try(real_vision, caplog):
    # Others' donations fill the castle while the window is open: the game
    # turns the next donation down and nothing in the window changes.
    window = _Window(space=40, filled_by_others=2)
    cfg = ClanConfig(donate=True, donate_main=["Wizard"], donate_fill=True)
    with caplog.at_level("INFO"):
        given = D.donate_open_window(_open(real_vision, window), cfg)
    assert given == 2 and window.given == ["Wizard", "Wizard"]
    assert window.taps == 4  # turned down, tried once more (a missed tap?), then no more
    assert "No more troops for this request" in caplog.text


def test_the_rows_are_paged_through_to_a_main_troop_further_along(real_vision):
    window = _Window(space=6)
    cfg = ClanConfig(donate=True, donate_main=["Bowler"], donate_fill=False)
    assert D.donate_open_window(_open(real_vision, window), cfg) == 1
    assert window.given == ["Bowler"] and window.swipes >= 2  # on the third page


def test_the_siege_machine_picked_is_given_from_the_rows_end(real_vision):
    # Before, the bot gave troops and spells and closed: the siege machines
    # were never on the screen the window opens on.
    window = _Window(space=4 + 1, coloured=["Log Launcher"])  # a Wizard, and room for the siege machine
    cfg = ClanConfig(donate=True, donate_main=["Wizard"], donate_siege=["Log Launcher"], donate_fill=False)
    D.donate_open_window(_open(real_vision, window), cfg)
    assert window.given == ["Wizard", "Log Launcher"] and window.page == 3


def test_the_row_isnt_flicked_to_its_end_for_a_unit_in_colour_where_it_opens(real_vision):
    # (A request naming a siege machine may show it first.) Here a Wizard
    # stands in for it: in colour on the opening screen, given there.
    window = _Window(space=4)
    game = _open(real_vision, window)
    assert D._give(game, D.TROOP_ROWS, ["Wizard"], False, _pictures(), 1, to_end=True) == 1
    assert window.given == ["Wizard"] and window.swipes == 0


def test_without_a_main_troop_wanted_the_rows_arent_paged(real_vision):
    # Filling gives the biggest in colour where the window opens (what a
    # request names leads the row): no paging through to the end each time.
    window = _Window(space=0, filled_by_others=0)  # full already
    D.donate_open_window(_open(real_vision, window), ClanConfig(donate=True, donate_fill=True))
    assert window.swipes == 0 and window.taps == 2  # turned down twice: left


def test_a_request_naming_its_units_gets_them_without_paging_away(real_vision, caplog):
    # Issue 29: only what the request names is in colour, at the front of
    # the rows. The main troop isn't among them: before, the rows were
    # paged on to it (grey), away from the only cards in colour, and
    # nothing was given or said.
    window = _Window(space=10, only=["Super Barbarian", "Barbarian"])
    cfg = ClanConfig(donate=True, donate_main=["Bowler"], donate_fill=True)
    with caplog.at_level("INFO"):
        given = D.donate_open_window(_open(real_vision, window), cfg)
    assert given >= 1 and set(window.given) <= {"Super Barbarian", "Barbarian"}
    assert window.swipes == 0
    assert "Not donating Bowler: greyed out: the request asks for other units" in caplog.text


def test_with_filling_off_a_named_request_says_why_nothing_is_given(real_vision, caplog):
    window = _Window(space=10, only=["Super Barbarian", "Barbarian"])
    cfg = ClanConfig(donate=True, donate_main=["Wizard"], donate_fill=False)
    with caplog.at_level("INFO"):
        assert D.donate_open_window(_open(real_vision, window), cfg) == 0
    assert window.taps == 0 and window.swipes == 0
    assert "Not donating Wizard" in caplog.text and "Fill the rest" in caplog.text


def test_filling_goes_back_to_the_rows_start_after_paging_to_a_grey_main_troop(real_vision):
    # Only the Archer in colour, not at the front (so not a named request):
    # the rows are paged on to the Bowler, grey there, then flicked back
    # to fill with the Archer.
    window = _Window(space=3, only=["Archer"])
    cfg = ClanConfig(donate=True, donate_main=["Bowler"], donate_fill=True)
    assert D.donate_open_window(_open(real_vision, window), cfg) == 3
    assert window.given == ["Archer"] * 3 and getattr(window, "backs", 0) >= 1


def test_paging_goes_on_to_the_main_troop_past_a_page_with_nothing_in_colour(real_vision):
    # The second page has nothing in colour, the Bowler is on the third:
    # it's paged on to and given first, then the rows flicked back to fill.
    window = _Window(space=6 + 1, only=["Archer", "Bowler"])
    cfg = ClanConfig(donate=True, donate_main=["Bowler"], donate_fill=True)
    assert D.donate_open_window(_open(real_vision, window), cfg) == 2
    assert window.given == ["Bowler", "Archer"] and window.backs >= 1


def test_a_row_is_flicked_until_it_stops_however_long_it_is(real_vision):
    # The full list of units: more than a few flicks long.
    base = fixture("donate_0.webp")
    rng = np.random.default_rng(1)
    y0, y1 = D._row_band(D.TROOP_ROWS, 0)
    pages = []
    for _ in range(7):
        page = base.copy()
        page[y0:y1, D.PANEL_X[0]:D.PANEL_X[1]] = rng.integers(0, 255, (y1 - y0, D.PANEL_X[1] - D.PANEL_X[0], 3))
        pages.append(page)
    at = [0]

    def swipe(x1, y1, x2, y2, *rest):
        at[0] = min(at[0] + 1, len(pages) - 1) if x2 < x1 else max(at[0] - 1, 0)

    game, device, _ = _game(real_vision, lambda d: pages[at[0]].copy())
    device.swipe = swipe
    game.refresh()
    D._flick_along(game, D.TROOP_ROWS, 0)
    assert at[0] == 6
    D._flick_along(game, D.TROOP_ROWS, 0, back=True)
    assert at[0] == 0


def test_the_pause_before_the_next_tap_is_a_persons(real_vision):
    # The first look after a tap follows the human habits (an exact wait
    # wouldn't); the looks after it are polls.
    window = _Window(space=4)
    game = _open(real_vision, window)
    waits = []
    plain = game.wait
    game.wait = lambda seconds, exact=False: (waits.append((seconds, exact)), plain(seconds, exact))
    assert D._give(game, D.TROOP_ROWS, ["Wizard"], False, _pictures(), 1) == 1
    assert waits[0] == (D.TAP_LOOKS[0], False)


def test_a_window_with_nothing_in_colour_isnt_paged_through(real_vision, caplog):
    # Full (others filled it) or no elixir: every card grey, the cheapest
    # too. Paging on to the main troop would only find it grey.
    window = _Window(space=10, only=[])
    cfg = ClanConfig(donate=True, donate_main=["Bowler"], donate_fill=True)
    with caplog.at_level("INFO"):
        assert D.donate_open_window(_open(real_vision, window), cfg) == 0
    assert window.swipes == 0 and window.taps == 0
    assert "No troop can be given" in caplog.text


class _Chat:
    """Clan chat with requests, each with a Donate button; one opens its
    window (donate_0), whose taps fill it, the window closing as the
    request fills and its button going. ``late``: a request that comes in
    once the first one is done."""

    BLOCK = (365, 580)  # the request in clan_chat.webp: its name to its time
    BUTTON_Y = 520

    def __init__(self, tops, late=None):
        self.base = fixture("clan_chat.webp")
        self.chat = self.base.copy()
        self.requests = []  # [button y, space left, window or None]
        self.late = late
        for i, top in enumerate(tops):
            self._add(top, i)
        self.open = None
        self.opened = []

    def _add(self, top, i):
        y0, y1 = self.BLOCK
        self.chat[top:top + y1 - y0, :495] = self.base[y0:y1, :495]
        cv2.putText(self.chat, f"player {i}", (70, top + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        self.requests.append([top + self.BUTTON_Y - y0, 10, None])

    def screen(self, _device):
        if self.open is not None:
            return self.requests[self.open][2].screen.copy()
        return self.chat.copy()

    def tap(self, x, y):
        if self.open is not None:
            request = self.requests[self.open]
            if x < 440:
                self._close()
                return
            request[2].tap(x, y)
            request[1] = request[2].space
            if request[1] == 0:  # full: the window closes and its button goes
                self.chat[request[0] - 25:request[0] + 25, 320:465] = self.chat[request[0] - 25:request[0] + 25, 160:305]
                self._close()
            return
        for i, request in enumerate(self.requests):
            if 320 <= x <= 465 and abs(y - request[0]) < 25 and request[1] > 0:
                from test_donate import _Request

                request[2] = request[2] or _Request(space=request[1])
                self.open = i
                self.opened.append(i)

    def _close(self):
        self.open = None
        if self.late is not None:
            top, self.late = self.late, None
            self._add(top, len(self.requests))


def test_every_request_waiting_is_filled_and_one_coming_in_meanwhile_too(real_vision):
    chat = _Chat(tops=[365, 600], late=150)
    game, _, clock = _game(real_vision, chat.screen, chat.tap)
    cfg = ClanConfig(donate=True, donate_main=["Wizard"], donate_fill=True)
    given = clan.donate(game, cfg, close=False)
    assert [r[1] for r in chat.requests] == [0, 0, 0]  # all three filled
    assert sorted(chat.opened) == [0, 1, 2]  # each opened once
    assert given == sum(len(r[2].given) for r in chat.requests)
    assert clock.now < 20  # no long pauses between donations


def test_a_request_with_nothing_to_give_is_opened_once(real_vision):
    chat = _Chat(tops=[365])
    game, _, _ = _game(real_vision, chat.screen, chat.tap)
    # Only a unit that isn't in the window: nothing to give, the window closed again.
    clan.donate(game, ClanConfig(donate=True, donate_main=["Golem"], donate_fill=False), close=False)
    assert chat.opened == [0] and chat.open is None


@pytest.mark.parametrize(("outcomes", "expected"), [
    ([True], True),
    ([False], True),  # already empty
    ([None], None),  # removal failed
    ([clan.REQUEST_OPEN, True], True),
    ([clan.REQUEST_OPEN, False], True),
    ([clan.REQUEST_OPEN, None], None),
    ([clan.REQUEST_OPEN, clan.REQUEST_OPEN], None),
])
def test_request_only_after_confirming_castle_empty(monkeypatch, outcomes, expected):
    game = Mock(spec=Game)
    game.has.return_value = True
    monkeypatch.setattr(clan, "_close_chat", Mock())
    monkeypatch.setattr(clan, "_open_army", Mock(return_value="original row"))
    monkeypatch.setattr(clan, "_drop_open_request", Mock(return_value="reopened row"))
    close = Mock()
    monkeypatch.setattr(clan, "_close_army", close)
    remove = Mock(side_effect=outcomes)
    monkeypatch.setattr(clan, "_remove", remove)
    assert clan.request_from_army(game, ClanConfig(empty_castle=True)) is expected
    assert remove.call_count == len(outcomes)
    if len(outcomes) == 2:
        remove.assert_called_with(game, "reopened row")
    if expected:
        game.click.assert_called_once_with(clan.T.CASTLE_REQUEST)
        game.click_when_visible.assert_called_once_with(clan.T.REQUEST_SEND, timeout=clan.SEND_TIMEOUT)
    else:
        game.click.assert_not_called()
        game.click_when_visible.assert_not_called()
    close.assert_called_once_with(game)
