"""Ending a battle once the Overall Damage or the stars reach what's set
(attack.end_at_damage / end_at_stars, builder.end_at_damage / end_at_stars)."""

import pytest

from conftest import fixture
from farmbot import result
from farmbot.config import BuilderConfig, Config
from farmbot.tasks import attack


def _font():
    from test_league_bonus import _font as font

    return font()


@pytest.mark.parametrize("name, lit", [
    ("battle_live.webp", ["silver"]),  # Home: one white star
    # (Clan Capital raids: the same corner, the stars not earned dark.)
    ("capital_fortress_fine.webp", ["silver", "silver"]),  # two, the third dark
    ("capital_rings.webp", ["silver"]),  # one, two dark
    ("battle_dragons_out.jpg", []),  # 0%: none shown
    ("bb_copter.webp", ["silver", "bronze", "bronze"]),  # 124%: the second base's first star on the first
    ("bb_mixed.webp", []),  # 40%: three dark ones
])
def test_the_stars_lit_during_a_battle(name, lit):
    assert result.battle_stars(fixture(name)) == lit


@pytest.mark.parametrize("name", ["th2_battle.webp", "bar_queen_bob.webp"])
def test_no_stars_read_while_scouting(name):
    assert result.battle_stars(fixture(name)) is None


def test_stars_earned_at_home_and_on_the_builder_base():
    assert result.stars_earned(["silver", "silver"]) == 2
    # Builder Base: the first base's three bronze, one turned silver by the second base's first star.
    assert result.stars_earned(["silver", "bronze", "bronze"], builder=True) == 4
    assert result.stars_earned(["bronze", "bronze"], builder=True) == 2
    assert result.stars_earned(["silver"] * 3, builder=True) == 6


def test_builder_base_damage_reads_past_100():
    assert result.overall_damage(fixture("bb_copter.webp"), _font(), most=200) == 124
    assert result.overall_damage(fixture("bb_copter.webp"), _font()) is None  # (home: never over 100)


def _home_battle(make_game, monkeypatch, cfg, damage=None, stars=None, no_loot=False, **kwargs):
    """A home battle whose loot never changes; ``damage(look)`` and
    ``stars(look)`` what the corner shows. Returns the look End Battle was
    pressed at and when (s into the battle), or Nones."""
    from conftest import draw_button
    from test_flow import near, scout_screen

    state = {"looks": 0}

    def screen_of(device):
        state["looks"] += 1
        screen = scout_screen((20_000, 20_000))
        draw_button(screen, "buttons/end_battle", 100, 700)
        return screen

    def on_tap(x, y):
        if near((x, y), 130, 720) and "ended_at" not in state:
            state["ended_at"], state["ended_t"] = state["looks"], game.clock() - started

    game, _ = make_game(screen_of, on_tap=on_tap)
    started = game.clock()
    monkeypatch.setattr(attack, "damage_font", lambda g: object())
    monkeypatch.setattr(attack.result, "overall_damage",
                        lambda screen, font: damage(state["looks"]) if damage else None)
    monkeypatch.setattr(attack.result, "battle_stars",
                        lambda screen: ["silver"] * stars(state["looks"]) if stars else [])
    cfg.attack.end_when_no_loot, cfg.attack.end_at_loot_share, cfg.attack.end_when_full = no_loot, 0, False
    cfg.attack.no_loot_seconds = 5
    cfg.attack.battle_timeout = 60
    try:
        attack.finish_battle(game, cfg, **kwargs)
    except attack.ResultNotFound:
        pass  # (no result screen drawn: only when it was left matters)
    return state.get("ended_at"), state.get("ended_t")


def test_a_home_battle_ends_at_the_damage_set(make_game, monkeypatch):
    cfg = Config()
    cfg.attack.end_at_damage = 0.6
    ended, when = _home_battle(make_game, monkeypatch, cfg, damage=lambda look: 30 + look * 2)
    assert ended is not None and when < 30  # (well before the time limit, 60 s)
    assert 30 + (ended - 1) * 2 >= 60  # not before 60% was read (twice)


def test_a_home_battle_ends_at_the_stars_set(make_game, monkeypatch):
    cfg = Config()
    cfg.attack.end_at_stars = 2
    ended, when = _home_battle(make_game, monkeypatch, cfg, stars=lambda look: min(look // 10, 3))
    assert ended is not None and ended >= 21 and when < 30  # two stars from the 20th look, read twice


def test_rising_damage_doesnt_hold_off_leaving_when_the_loot_stops(make_game, monkeypatch):
    """Rising damage keeps a league battle going (defences give damage, no
    loot); with only End at this damage set, the loot rule stays as it was."""
    cfg = Config()
    cfg.attack.end_at_damage = 0.95
    ended, when = _home_battle(make_game, monkeypatch, cfg, damage=lambda look: min(30 + look, 90), no_loot=True)
    assert ended is not None and when < 15  # no loot for ~5 s (and a little spread), the damage still rising


def test_league_battles_leave_at_the_league_damage_only():
    cfg = Config()
    cfg.attack.end_at_damage, cfg.attack.end_at_stars = 0.5, 1
    league = attack.league_settings(cfg).attack
    assert (league.end_at_damage, league.end_at_stars) == (0, 0)


def test_a_misread_star_doesnt_end_a_home_battle(make_game, monkeypatch):
    cfg = Config()
    cfg.attack.end_at_stars = 1
    ended, when = _home_battle(make_game, monkeypatch, cfg, stars=lambda look: 1 if look == 5 else 0)
    assert when is None or when >= 60  # (only the time limit, 60 s, ends it)


def test_both_off_a_home_battle_isnt_ended_by_damage_or_stars(make_game, monkeypatch):
    ended, when = _home_battle(make_game, monkeypatch, Config(), damage=lambda look: 100,
                                stars=lambda look: 3)
    assert when is None or when >= 60  # (only the time limit, 60 s, ends it)


def test_a_battle_fought_for_stars_isnt_ended_at_the_damage_set(make_game, monkeypatch):
    cfg = Config()
    cfg.attack.end_at_damage, cfg.attack.end_at_stars = 0.5, 1
    ended, when = _home_battle(make_game, monkeypatch, cfg, damage=lambda look: 80, stars=lambda look: 1,
                                for_stars=True)
    assert when is None or when >= 60  # (the time limit)


def _builder_battle(make_game, monkeypatch, cfg, damage=None, lit=None):
    """A one-base builder battle that ends by itself after 60 s. Returns
    when (s) End Battle was pressed, or None."""
    from conftest import blank_screen
    from farmbot.game import T
    from farmbot.tasks import builder

    game, _ = make_game(lambda d: blank_screen())
    game.clock.now = 0.0
    ended = []
    monkeypatch.setattr(builder, "start_battle", lambda g: None)
    monkeypatch.setattr(builder, "deploy_stage", lambda g, c, first=False: (0.0, []))
    monkeypatch.setattr(builder, "stage_reset", lambda g: False)
    monkeypatch.setattr(builder, "_finish", lambda g, stages: builder.BattleResult(stages))
    monkeypatch.setattr(builder, "end_battle", lambda g: ended.append(game.clock()) or True)
    monkeypatch.setattr(attack, "damage_font", lambda g: object())
    monkeypatch.setattr(builder.result, "overall_damage",
                        lambda screen, font, most=100: None if not damage or damage(game.clock()) > most
                        else damage(game.clock()))
    monkeypatch.setattr(builder.result, "battle_stars", lambda screen: lit(game.clock()) if lit else [])
    real_find = game.find
    monkeypatch.setattr(game, "find", lambda name, *a, **k: game.clock() > 60
                        if name == T.BB_RETURN_HOME else real_find(name, *a, **k))
    builder.attack(game, cfg)
    return ended[0] if ended else None


def test_a_builder_battle_ends_at_the_damage_set_both_bases_together(make_game, monkeypatch):
    cfg = BuilderConfig(troop_abilities=False, speed_up=False, use_hero=False, end_at_damage=1.2)
    ended = _builder_battle(make_game, monkeypatch, cfg, damage=lambda t: round(t * 4))  # 120% at 30 s
    assert ended is not None and 30 <= ended < 33


def test_a_builder_battle_ends_at_the_stars_set(make_game, monkeypatch):
    # The first base's three bronze stars by 20 s; at 40 s the second base's first star.
    def lit(t):
        return ["bronze"] * 3 if t < 40 else ["silver", "bronze", "bronze"]

    cfg = BuilderConfig(troop_abilities=False, speed_up=False, use_hero=False, end_at_stars=4)
    ended = _builder_battle(make_game, monkeypatch, cfg, lit=lit)
    assert ended is not None and 40 <= ended < 43


def test_both_off_a_builder_battle_isnt_ended_by_damage_or_stars(make_game, monkeypatch):
    cfg = BuilderConfig(troop_abilities=False, speed_up=False, use_hero=False)
    assert _builder_battle(make_game, monkeypatch, cfg, damage=lambda t: 200, lit=lambda t: ["silver"] * 3) is None


def test_the_settings_are_in_the_form():
    from farmbot.form import apply_form, form_values, validate

    cfg = Config()
    form = form_values(cfg)
    assert form["attack.end_at_damage"] == "0" and str(form["builder.end_at_stars"]) == "0"  # off at first
    form["attack.end_at_damage"], form["attack.end_at_stars"] = "65", "2"
    form["builder.end_at_damage"], form["builder.end_at_stars"] = "150", "5"
    assert not validate(form)[1]
    apply_form(cfg, form)
    assert (cfg.attack.end_at_damage, cfg.attack.end_at_stars) == (0.65, 2)
    assert (cfg.builder.end_at_damage, cfg.builder.end_at_stars) == (1.5, 5)
    form["builder.end_at_stars"] = "7"
    assert "builder.end_at_stars" in validate(form)[1]


def test_end_when_full_turned_off_in_the_window_is_kept():
    # It wasn't a form field: the window showed it off, the bot kept it on and ended battles on full storages
    # (Discord, 11 Dec 2026). The Clock Tower's switch was the same.
    from farmbot.form import apply_form, form_values

    cfg = Config()
    apply_form(cfg, {**form_values(cfg), "attack.end_when_full": False, "builder.clock_tower": False})
    assert cfg.attack.end_when_full is False and cfg.builder.clock_tower is False
    assert form_values(cfg)["attack.end_when_full"] is False
