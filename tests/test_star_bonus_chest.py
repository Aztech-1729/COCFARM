"""The Star Bonus chest ("Tap!") comes a moment after the Star Bonus
window's Claim: clearing popups waits for it and opens it, rather than
stopping and leaving the chest over the Battle button (a search then
fails: "find-a-match button did not appear")."""
from farmbot.game import T
from farmbot.tasks import village
from conftest import blank_screen


def test_the_chest_after_claim_is_waited_for_and_opened(make_game, monkeypatch):
    game, _ = make_game(lambda d: blank_screen())
    claimed, opened = [], []

    def click(name, *a, **k):
        if name == T.STAR_BONUS_CLAIM and not claimed:
            claimed.append(game.clock())
            return True
        return False

    def chest_room(g, refresh=False):
        if refresh:
            g.refresh()
        # the chest shows 5.0 s after Claim (slow zoom-in animation after the popup settles)
        return ("chest", False) if claimed and not opened and g.clock() >= claimed[0] + 5.0 else None

    monkeypatch.setattr(game, "click", click)
    monkeypatch.setattr(game, "has", lambda name: name == T.STAR_BONUS_CLAIM)
    monkeypatch.setattr(village, "chest_room", chest_room)
    monkeypatch.setattr(village, "open_event_chests", lambda g, limit=3: opened.append(1) or 1)
    assert village.clear_popups(game, rounds=2) == 2
    assert opened == [1]


def test_no_chest_costs_only_a_few_seconds(make_game, monkeypatch):
    game, _ = make_game(lambda d: blank_screen())
    claimed = []
    monkeypatch.setattr(game, "click", lambda name, *a, **k: name == T.STAR_BONUS_CLAIM and not claimed
                        and claimed.append(1) is None)
    monkeypatch.setattr(game, "has", lambda name: name == T.STAR_BONUS_CLAIM)
    monkeypatch.setattr(village, "chest_room", lambda g, refresh=False: None)
    start = game.clock()
    assert village.clear_popups(game) == 1
    assert game.clock() - start <= 1.5 + village.STAR_CHEST_WAIT + 1
