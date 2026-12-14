"""A ground push (Valkyries, say) from one side: the heroes can lead before
the Earthquakes, and the Rage Spells go one at a time ahead of the troops,
not all at once round the base."""
import math

import pytest

from farmbot.config import Config, load_config
from farmbot.tasks import attack


def _ring(cx=600, cy=450, rx=300, ry=220, n=40):
    ring = [(round(cx + rx * math.cos(a / n * math.tau)), round(cy + ry * math.sin(a / n * math.tau)))
            for a in range(n)]
    q = n // 4
    return {"se": ring[:q], "sw": ring[q:2 * q], "nw": ring[2 * q:3 * q], "ne": ring[3 * q:]}


def _out(p, cx=600, cy=450, rx=300, ry=220):
    return math.hypot((p[0] - cx) / rx, (p[1] - cy) / ry)


def test_rages_go_one_at_a_time_each_further_in_on_the_push_side():
    plan = attack.rage_plan(3, 100.0, _ring(), (600, 450), ["ne"])
    times = [t for t, _ in plan]
    spots = [p for _, p in plan]
    assert len(plan) == 3
    assert times[0] > 100.0 and times[1] - times[0] >= 4 and times[2] - times[1] >= 4  # spaced, not one burst
    outs = [_out(p) for p in spots]
    assert outs[0] > outs[1] > outs[2] > 0.1  # each further in, never past the core
    assert all(x >= 600 and y <= 450 for x, y in spots)  # all on the ne side's way in


def test_an_unread_count_still_spreads_the_rages_out():
    assert len(attack.rage_plan(None, 0.0, _ring(), (600, 450), ["sw"])) == 3


def test_a_rage_ahead_is_one_spell_not_the_whole_card(monkeypatch):
    taps = []

    class Game:
        later_spells = []
        screen = None
        clock = staticmethod(lambda: 50.0)

        def tap(self, x, y, jitter=0):
            taps.append((x, y))

    game = Game()
    card = type("Card", (), {"center": (10, 600), "kind": "spell"})()
    game.later_spells = [attack.LaterSpell(card, "push", 40.0, (500, 300), 1, one=True),
                         attack.LaterSpell(card, "push", 60.0, (520, 330), 1, one=True)]
    monkeypatch.setattr(attack, "_wait", lambda *a, **k: None)
    monkeypatch.setattr(attack, "cast_at", lambda *a, **k: pytest.fail("the whole card was cast"))
    attack.cast_due(game, Config())
    assert taps == [(10, 600), (500, 300)]  # the card, then its one spot
    assert len(game.later_spells) == 1  # the next one waits for its time


def test_the_push_settings_round_trip(tmp_path):
    cfg = Config()
    assert cfg.attack.push_lead == "quakes" and cfg.attack.rage_ahead is False  # (as before, by default)
    (tmp_path / "f.toml").write_text('[attack]\npush_lead = "heroes"\nrage_ahead = true\n')
    loaded = load_config(tmp_path / "f.toml")
    assert loaded.attack.push_lead == "heroes" and loaded.attack.rage_ahead is True
    (tmp_path / "bad.toml").write_text('[attack]\npush_lead = "troops"\n')
    with pytest.raises(ValueError, match="push_lead"):
        load_config(tmp_path / "bad.toml")


def test_with_the_heroes_leading_the_troops_drop_in_the_middle_of_the_opening():
    """30 Nov: Valkyries dropped along the whole stretch walked round outside the opening."""
    side = [(300 + 20 * i, 200 + 15 * i) for i in range(15)]  # one side's points, 25 px apart
    at = side[7]
    tight = attack.tight_front(side, at, 860)
    assert at in tight and len(tight) <= 3  # the middle and its neighbours only
    assert all(math.dist(p, at) <= attack.TIGHT_REACH for p in tight)
    wide = attack.lootspots.front(side, at, 860)
    assert len(wide) > len(tight)  # (narrower than the usual stretch)


def test_the_rages_keep_pace_with_slow_troops():
    """30 Nov: the second Rage, 6 s later and 0.2 further in, landed well ahead of the Valkyries."""
    (t1, p1), (t2, p2) = attack.rage_plan(2, 0.0, _ring(), (600, 450), ["ne"])
    assert t2 - t1 >= 8
    assert _out(p1) - _out(p2) <= 0.15  # a short step in, where they'll be


def test_leading_heroes_go_close_either_side_of_the_drop():
    """30 Nov: heroes at the funnel's far ends left the front of the drop standing;
    the Valkyries hit that and walked round the base."""
    side = [(300 + 20 * i, 200 + 15 * i) for i in range(30)]
    at = side[15]
    near = attack.funnel_ends({"ne": side}, ["ne"], at, 860, attack.HERO_LEAD_REACH)
    far = attack.funnel_ends({"ne": side}, ["ne"], at, 860)
    reach = attack.lootspots.scaled(attack.lootspots.FRONT_REACH, 860)
    assert near and far
    assert all(math.dist(p, at) <= reach for p in near)  # within the stretch the troops face
    assert near[0][0] < at[0] < near[1][0] or near[1][0] < at[0] < near[0][0]  # one each side
    assert min(math.dist(p, at) for p in far) > max(math.dist(p, at) for p in near)


def test_two_rages_due_at_once_go_one_per_look(monkeypatch):
    """30 Nov: Rages timed from the drop can be due together when the battle's looks come late;
    two at once land on top of each other."""
    taps = []

    class Game:
        later_spells = []
        screen = None
        clock = staticmethod(lambda: 50.0)

        def tap(self, x, y, jitter=0):
            taps.append((x, y))

    game = Game()
    card = type("Card", (), {"center": (10, 600), "kind": "spell"})()
    game.later_spells = [attack.LaterSpell(card, "push", 30.0, (500, 300), 1, one=True),
                         attack.LaterSpell(card, "push", 40.0, (520, 330), 1, one=True)]
    monkeypatch.setattr(attack, "_wait", lambda *a, **k: None)
    attack.cast_due(game, Config())
    assert taps == [(10, 600), (500, 300)]
    attack.cast_due(game, Config())
    assert taps[2:] == [(10, 600), (520, 330)]
