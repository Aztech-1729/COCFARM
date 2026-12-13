"""Builder base: reading the troop bar and picking where to go in, on real
860 x 672 battle screens."""

from farmbot.config import BuilderConfig, Config, load_config, PROFILE
from farmbot.tasks import builder

from conftest import fixture


def states(screen, cfg=BuilderConfig()):
    return "".join(builder.card_state(screen, builder.slot_x(i, cfg), cfg)[0] for i in range(1, 11))


def test_card_states_before_and_during_a_battle():
    # Before: six Night Witch cards ready, four empty slots.
    assert states(fixture("bb_ready.webp")) == "rrrrrreeee"
    assert not builder.hero_out(fixture("bb_ready.webp"), BuilderConfig())
    # During: three witches dead, three on the field, the hero out.
    assert states(fixture("bb_mixed.webp")) == "dddoooeeee"
    assert builder.hero_out(fixture("bb_mixed.webp"), BuilderConfig())
    assert [s.index for s in builder.ready_troops(fixture("bb_ready.webp"), BuilderConfig())] == [1, 2, 3, 4, 5, 6]


def test_second_base_cards_carry_over_and_are_deployed():
    # The second base: survivors 1, 3, 4, 6 carried over (dark blue), 2 and 5
    # dead, 7 a fresh extra troop (purple); the hero carried over, hurt: its
    # health bar shows, but it's waiting to be placed again.
    screen = fixture("bb_stage2.webp")
    assert states(screen) == "rdrrdrreee"
    assert [s.index for s in builder.ready_troops(screen, BuilderConfig())] == [1, 3, 4, 6, 7]
    assert not builder.hero_out(screen, BuilderConfig())


def test_corner_is_far_from_the_base_or_as_configured():
    screen = fixture("bb_ready.webp")
    cfg = BuilderConfig()
    side, point = builder.pick_corner(screen, cfg)
    assert side in builder.CORNERS and point == builder.CORNERS[side]
    cx, cy = builder.base_centre(screen)
    assert 450 < cx < 800 and 250 < cy < 600  # the buildings sit mid-map
    cfg.corner = "top"
    assert builder.pick_corner(screen, cfg) == ("top", builder.CORNERS["top"])


def test_builder_settings_round_trip_through_the_form():
    from farmbot.form import apply_form, form_values

    cfg = Config()
    form = form_values(cfg)
    form.update({"bot.mode": "builder", "builder.corner": "left", "builder.ability_batch": "3",
                 "builder.hero_ability_after": "12.5"})
    apply_form(cfg, form)
    assert (cfg.bot.mode, cfg.builder.corner, cfg.builder.ability_batch, cfg.builder.hero_ability_after) == \
        ("builder", "left", 3, 12.5)
    assert load_config(PROFILE).bot.mode == "home"


def test_cart_interval_range_is_checked():
    from farmbot.form import validate, form_values

    form = form_values(Config())
    assert (form["builder.cart_every_min"], form["builder.cart_every_max"]) == ("5", "5") or \
        (form["builder.cart_every_min"], form["builder.cart_every_max"]) == (5, 5)
    form.update({"builder.cart_every_min": "6", "builder.cart_every_max": "3"})
    assert "builder.cart_every_max" in validate(form)[1]


def test_cart_tag_is_told_apart_from_collector_bubbles():
    assert builder._in_cart_area(755, 141)  # the cart by the dock
    assert not builder._in_cart_area(509, 495)  # an elixir collector


def test_empty_slots_over_water_are_not_cards():
    # The rocky map: the empty slots show blue water, like carried-over cards.
    assert states(fixture("bb_rocky.webp")) == "rrrrrreeee"


def test_refused_points_move_towards_the_base():
    assert builder._toward((200, 468), (640, 448), 0.15) == (266, 465)


def test_wall_upgrade_buttons_are_told_apart():
    # A selected builder wall: "Upgrade More" (no price) and "Upgrade" (gold).
    from farmbot.tasks.village import cost_kind

    screen = fixture("bb_wall_selected.webp")
    assert cost_kind(screen, 403, 840, builder.BB_ICON_OFFSET) == "gold"
    assert cost_kind(screen, 277, 832, builder.BB_ICON_OFFSET) is None


def test_price_button_is_found_in_the_upgrade_window():
    screen = fixture("bb_wall_upgrade.webp")
    x, y = builder._green_button(screen, (101, 588, 1061, 858))
    assert 480 < x < 700 and 700 < y < 790


def test_hero_health_is_read_from_the_bar_over_its_card():
    cfg = BuilderConfig()
    assert builder.hero_health(fixture("bb_ready.webp"), cfg) is None  # not placed yet: no bar
    assert builder.hero_health(fixture("bb_mixed.webp"), cfg) == 1.0
    health = builder.hero_health(fixture("bb_stage2.webp"), cfg)  # badly hurt, carried to the second base
    assert 0.2 < health < 0.35


def test_hero_picker_slots_stop_at_its_edge():
    # The picker (cropped from y=560): its right border is at x=240, so a
    # third slot would fall on the battle screen behind it (Boost Army).
    picker = fixture("bb_picker.webp")
    assert builder._picker_right_edge(picker, 115, 607 - 560) == 240


def _game(real_vision, screens):
    from farmbot.game import Game

    from conftest import FakeClock, FakeDevice

    device = FakeDevice(screens)
    clock = FakeClock()
    return Game(device, real_vision, sleep=clock.sleep, clock=clock), device


def test_the_hero_on_the_card_is_recognised(real_vision):
    cfg = BuilderConfig()
    game, _ = _game(real_vision, lambda d: fixture("bb_ready.webp"))
    assert builder.current_hero(game, fixture("bb_ready.webp"), cfg) == "machine"
    assert builder.current_hero(game, fixture("bb_stage2.webp"), cfg) == "machine"  # hurt, carried over
    assert builder.current_hero(game, fixture("bb_copter.webp"), cfg) == "copter"


def test_first_hero_is_chosen_from_the_picker(real_vision):
    # The Battle Copter is on the card; the Battle Machine is wanted.
    cfg = BuilderConfig()
    copter = fixture("bb_copter.webp")
    with_picker = copter.copy()
    picker = fixture("bb_picker.webp")  # cropped from y=560
    with_picker[560:560 + picker.shape[0], :picker.shape[1]] = picker
    game, device = _game(real_vision, lambda d: with_picker if d.taps else copter)
    assert builder.choose_hero(game, cfg, "machine")
    _swap, pick = device.taps[0], device.taps[-1]
    assert len(device.taps) == 2
    # Tapped the left portrait (the Battle Machine), not the copter beside it.
    x, y = round(pick[0] / game.scale), round(pick[1] / game.scale)
    assert abs(x - 80) < 10 and abs(y - 690) < 10
    # Already the wanted hero: nothing to do.
    game, device = _game(real_vision, lambda d: copter)
    assert not builder.choose_hero(game, cfg, "copter") and not device.taps


def test_an_obstructed_defensive_layout_is_attacked_anyway(real_vision):
    # Now and then, after asking for a battle: "Defensive Layout obstructed",
    # Cancel or Attack. The bot presses Attack.
    from conftest import FakeClock, FakeDevice, fixture
    from farmbot.game import Game
    from farmbot.tasks.village import attack_despite_obstructed_layout

    taps = []
    clock = FakeClock()
    screen = fixture("layout_obstructed.webp")
    game = Game(FakeDevice(lambda d: screen, lambda x, y: taps.append((x, y))), real_vision,
                sleep=clock.sleep, clock=clock, reference_height=920)
    game.refresh()
    assert attack_despite_obstructed_layout(game)
    [(x, y)] = taps
    assert 610 < x < 850 and 520 < y < 615  # the green Attack, not Cancel
    blank = Game(FakeDevice(lambda d: fixture("bb_start_attack.webp")), real_vision, sleep=clock.sleep,
                 clock=clock, reference_height=920)
    blank.refresh()
    assert not attack_despite_obstructed_layout(blank)


def test_full_collectors_red_tags_are_found_by_their_icon():
    # A full builder base collector wears a red tag with its resource's icon
    # (gold coin or elixir drop) instead of a bubble.
    from farmbot.game import normalize

    tags = builder.full_tags(normalize(fixture("bb_village.webp")))
    assert sorted(kind for kind, _, _ in tags) == ["elixir", "gold"]
    for name in ("home.webp", "scout.webp", "battle_live.webp", "donate_0.webp", "army.webp"):
        assert builder.full_tags(normalize(fixture(name))) == [], name


def _hero_battle(make_game, monkeypatch, charges_at):
    """A one-base builder battle that ends after 60 s; ``charges_at(t)``:
    the hero's full ability bars t seconds after it landed. Returns when
    the hero's card was tapped (s after landing)."""
    from conftest import blank_screen
    from farmbot.config import BuilderConfig
    from farmbot.game import T
    from farmbot.tasks import builder

    game, _ = make_game(lambda d: blank_screen())
    cfg = BuilderConfig(troop_abilities=False, speed_up=False, hero_ability_after=15)
    landed = 100.0
    game.clock.now = landed  # (the FakeClock)
    taps = []
    monkeypatch.setattr(builder, "start_battle", lambda g: None)
    monkeypatch.setattr(builder, "deploy_stage", lambda g, c, first=False: (landed, []))
    monkeypatch.setattr(builder, "stage_reset", lambda g: False)
    monkeypatch.setattr(builder, "hero_charges", lambda s, c: charges_at(game.clock() - landed))
    monkeypatch.setattr(builder, "_finish", lambda g, stages: builder.BattleResult(stages))
    monkeypatch.setattr(game, "tap", lambda x, y, **k: taps.append(round(game.clock() - landed, 1))
                        if (x, y) == (cfg.hero_x, cfg.card_y) else None)
    real_find = game.find
    monkeypatch.setattr(game, "find", lambda name, *a, **k: game.clock() - landed > 60
                        if name == T.BB_RETURN_HOME else real_find(name, *a, **k))
    builder.attack(game, cfg)
    return taps


def test_the_builder_hero_fires_its_ability_each_time_all_three_bars_are_full(make_game, monkeypatch):
    # One bar on landing, two at 14 s, three at 26 s (the full third one
    # flashing): fired; they empty and refill (three again at 54 s): fired again.
    def charges(t):
        if t < 26:
            return 1 if t < 14 else 2
        if t < 27:
            return 3 if int(t * 2) % 2 else 2
        return 0 if t < 34 else 1 if t < 44 else 2 if t < 54 else 3 if t < 55 else 0
    taps = _hero_battle(make_game, monkeypatch, charges)
    assert len(taps) == 2 and 26 <= taps[0] < 27 and 54 <= taps[1] < 55


def test_without_the_charge_bars_the_builder_hero_fires_once_by_the_timer(make_game, monkeypatch):
    taps = _hero_battle(make_game, monkeypatch, lambda t: 0)
    assert len(taps) == 1 and 15 <= taps[0] < 16


CLOCK_STEPS = ("bb_clock_ready.png", "bb_clock_selected.png", "bb_free_boost_window.png",
               "bb_clock_boosted.png", "bb_clock_done.png")


def _taps_on_screen(game, device):
    return [(round(x / game.scale), round(y / game.scale)) for x, y in device.taps]


def test_the_clock_towers_free_boost_is_used(real_vision):
    # Bubble → tower selected → "Free Boost!" → its window → Boost → deselect.
    screens = [fixture(n) for n in CLOCK_STEPS]
    game, device = _game(real_vision, lambda d: screens[min(len(d.taps), len(screens) - 1)])
    assert builder.boost_clock_tower(game)
    taps = _taps_on_screen(game, device)
    assert len(taps) == 4
    bubble, free, confirm = taps[:3]
    assert abs(bubble[0] - 767) < 12 and abs(bubble[1] - 321) < 12
    assert abs(free[0] - 652) < 15 and abs(free[1] - 778) < 15
    assert abs(confirm[0] - 592) < 20 and abs(confirm[1] - 587) < 15
    # Never the blue magic-item Boost right of "Free Boost!".
    assert not any(715 <= x <= 835 and 690 <= y <= 800 for x, y in taps)


def test_no_clock_no_taps(real_vision):
    game, device = _game(real_vision, lambda d: fixture("bb_clock_done.png"))
    assert not builder.boost_clock_tower(game)
    assert not device.taps


def test_without_the_free_boost_window_nothing_is_confirmed(real_vision):
    # "Free Boost!" tapped but its window never opens: no Boost is pressed.
    ready, selected = fixture("bb_clock_ready.png"), fixture("bb_clock_selected.png")
    game, device = _game(real_vision, lambda d: selected if d.taps else ready)
    assert not builder.boost_clock_tower(game)
    taps = _taps_on_screen(game, device)
    assert not any(500 <= x <= 690 and 550 <= y <= 625 for x, y in taps)  # where the window's Boost would be
    assert not any(715 <= x <= 835 and 690 <= y <= 800 for x, y in taps)


def test_a_boat_behind_the_battle_button_is_dragged_into_view_first(real_vision):
    # The view had settled low: the boat was behind the Battle button, and a
    # tap there opened the battle menu instead of sailing.
    from farmbot.game import Game
    from farmbot.tasks import builder

    from conftest import FakeClock, FakeDevice, fixture

    low, clear = fixture("home_boat_behind_battle.png"), fixture("home_boat_clear.png")
    swipes = []
    device, clock = FakeDevice(lambda d: clear if swipes else low), FakeClock()
    device.swipe = lambda *a, **k: swipes.append(a)
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock)
    x, y = builder._home_boat(game)
    assert abs(x - 341) <= 3 and abs(y - 699) <= 3
    assert len(swipes) == 1
    # In full view but 45 px above the button: a tap there opened the battle menu.
    near = fixture("home_boat_near_battle.png")
    device, clock = FakeDevice(lambda d: near), FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock)
    boat = builder._find_scaled(game, builder.T.BB_HOME_BOAT)
    assert boat is not None and builder._behind_battle(game, boat)
    assert not builder._behind_battle(game, (341, 699))


def test_no_boat_however_the_view_is_dragged_gives_up(real_vision):
    from farmbot.game import Game
    from farmbot.tasks import builder

    from conftest import FakeClock, FakeDevice, fixture

    low = fixture("home_boat_behind_battle.png")
    swipes = []
    device, clock = FakeDevice(lambda d: low), FakeClock()
    device.swipe = lambda *a, **k: swipes.append(a)
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock)
    assert builder._home_boat(game) is None
    assert len(swipes) == builder.HOME_BOAT_DRAGS


def test_a_scenery_with_its_own_boat_is_found_by_the_marker_above_it(real_vision):
    # A scenery draws a ghost ship where the boat is, elsewhere on the shore:
    # the usual boat's picture isn't there, only the game's pin above the ship.
    from farmbot.game import Game
    from farmbot.tasks import builder

    from conftest import FakeClock, FakeDevice, fixture

    screen = fixture("home_scenery_boat.png")
    device, clock = FakeDevice(lambda d: screen), FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock)
    assert builder._find_scaled(game, builder.T.BB_HOME_BOAT) is None
    x, y = builder._home_boat(game)
    assert abs(x - 445) <= 4 and 420 <= y <= 445  # the ship under the pin, not the pin


def _wall_buttons_on(name, real_vision):
    from farmbot.cli import StillDevice
    from farmbot.game import Game

    game = Game(StillDevice(fixture(name)), real_vision)
    game.refresh()
    return builder._wall_buttons(game)


def test_builder_wall_upgrade_button_in_the_old_look(real_vision):
    assert "gold" in _wall_buttons_on("bb_wall_selected.webp", real_vision)


def test_builder_wall_upgrade_button_in_the_home_look(real_vision):
    # Since the November 2026 update a selected builder base wall shows the
    # home village's Upgrade button (the Build list stays open beside it).
    buttons = _wall_buttons_on("bb_wall_selected_home_look.webp", real_vision)
    assert "gold" in buttons
    assert buttons["gold"].x < 400  # under the wall, not in the list
