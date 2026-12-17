"""Contracts for combat goals, frame continuity and optional vision upgrades."""

import shutil
from types import SimpleNamespace

import pytest

from conftest import SimulatedBattle, blank_screen, draw_button, draw_loot
from farmbot import combat, learner, live_spells, vision52
from farmbot.config import Config, dump_config, load_config
from farmbot.tactical_vision import DefenseScan, Detection
from farmbot.tasks import attack


def scan(*points):
    rows = tuple(Detection("ad", 0.8, (x - 10, y - 10, x + 10, y + 10), (x, y)) for x, y in points)
    return DefenseScan(rows, 1.0, "test", (860, 672), townhall_level=11)


def test_objective_is_per_battle_and_serializes(tmp_path):
    cfg = Config()
    assert combat.settings(cfg, False, False) == (cfg, False, False)
    cfg.attack.objective = "max_stars"
    cfg.attack.league_bonus = True
    actual, full, push = combat.settings(cfg, False, False)
    assert full and push and actual.attack.unit_roles and not actual.attack.league_bonus
    assert not actual.attack.concurrent_speed_up and cfg.attack.league_bonus
    path = tmp_path / "settings.toml"
    path.write_text(dump_config(cfg))
    assert load_config(path).attack.objective == "max_stars"
    cfg.attack.objective = "balanced"
    assert combat.settings(cfg, False, False)[1:] == (False, False)
    cfg.attack.objective = "unknown"
    with pytest.raises(ValueError, match="attack.objective"):
        cfg.validate()


def test_route_never_invents_a_deploy_point():
    edges = {"nw": [(x, 200) for x in range(100, 400, 10)], "ne": [(480, 260)]}
    rows = scan((110, 250), (120, 270), (90, 230), (130, 250), (420, 400))
    args = (
        rows,
        edges,
        {"nw": "red line", "ne": "guess"},
        list(edges),
        "air",
        {"dragon"},
        (),
        {},
        {},
    )
    routes = combat.routes(*args)
    assert len(routes) == 5
    assert all(r.sides == ("nw",) and r.start in edges["nw"] for r in routes)
    front = routes[0].corridor(edges, 860)
    assert set(front["nw"]) <= set(edges["nw"])
    assert routes[0].start[0] > 200
    assert not combat.routes(rows, edges, {}, *args[3:])


def test_funnel_repeats_and_reacquires():
    points = ((250, 220), (470, 220), (520, 320))
    full = scan(*points)
    memory = combat.Battlefield(full)
    assert memory.flanks(points[:2]) == points[:2]
    partial = scan(*points[1:])
    memory.update(partial, 1.0)
    memory.update(partial, 1.0)
    memory.update(None, 2.0)
    assert memory.misses[points[0]] == 1
    memory.update(partial, 3.0)
    assert memory.misses[points[0]] == 2
    memory.update(full, 4.0)
    assert memory.misses[points[0]] == 0


def test_warden_requires_fresh_injuries_and_unfrozen_threats():
    full = scan((310, 220), (335, 220))
    memory = combat.Battlefield(full)
    memory.update(full, 1.0)
    battle = live_spells.Battle({}, None, None, stamp=1.0)
    group = live_spells.Pack((310, 230), [(300, 230)] * 3, 2, seen=3, injured=2, friendly=True)
    battle.packs = [group]
    assert memory.pressure(battle, 1.1)
    assert not memory.pressure(battle, 2.0)
    battle.reserve("freeze", (315, 220), 60, 1.0)
    assert not memory.pressure(battle, 1.1)


def test_learned_parameters_and_star_history(tmp_path):
    battle = live_spells.Battle({}, None, None, params=learner.TACTICAL_ARMS["heavy_core_freeze"])
    assert battle.gap("rage") < live_spells.GAPS["rage"]
    assert battle.gap("heal") == live_spells.GAPS["heal"]
    store = learner.BattleLearner(tmp_path / "learner.json")
    arch = "max_stars|" + combat.matchup(["dragon", "balloon"], 11, 12)
    assert arch == "max_stars|balloon+dragon|up"
    assert store.record_outcome(arch, "balanced_th", taken=1.0) is None
    assert (
        store.record_outcome(arch, "balanced_th", stars=3, taken=0.0, failures=["spells_unused"])
        == 1.0
    )
    assert store.record_outcome(arch, "balanced_th", stars=2, damage=99, taken=1.0) < 1.0
    store.sanitize()
    assert store._data["history"][0]["reward"] == 1.0


@pytest.mark.parametrize(
    "pending", ["later_spells", "abilities_waiting", "reward_cards", "unfinished_pages"]
)
def test_no_speedup_during_pending_actions(pending):
    game = SimpleNamespace(
        combat_v2=True,
        later_spells=[],
        abilities_waiting=False,
        reward_cards=[],
        unfinished_pages=set(),
        reward_needs_sweep=False,
        recharging=[],
        reward_pending=None,
        check_bar_end=False,
    )
    setattr(game, pending, True)
    assert not attack.speed_up(game, Config())


def test_r8_overlay_and_bad_export_fallback(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("COCFARM_R8_DIR", str(tmp_path))
    for src, name in (
        (vision52.DETAIL, "detail_r8.onnx"),
        (vision52.HALL, "hall_r8.onnx"),
        (vision52.MODEL, vision52.MODEL.name),
    ):
        shutil.copy(src, tmp_path / name)
    assert vision52._load_detector("cpu").model_path.parent == tmp_path
    (tmp_path / "detail_r8.onnx").write_bytes(b"incomplete")
    assert vision52._load_detector("cpu").model_path == vision52.MODEL


@pytest.mark.parametrize("goal", ["max_stars", "balanced"])
def test_attack_integration(make_game, monkeypatch, goal):
    army = SimulatedBattle([("troop", 11), ("troop", 2)])

    def screen(_device):
        image = blank_screen()
        draw_loot(image, 200, 300)
        draw_button(image, "buttons/next", 1700, 620)
        army.draw(image)
        return image

    game, _ = make_game(screen, on_tap=army.tap)
    cfg = Config()
    cfg.attack.objective = goal
    cfg.attack.league_bonus = True
    cfg.attack.tactical_funnel = False
    observed = []

    def finish(game, cfg, target, room, for_stars, league):
        observed.append((for_stars, league))

    fake = scan((310, 220), (400, 320), (500, 420), (600, 320), (670, 270))
    monkeypatch.setattr(attack.tactical_vision, "scan_base", lambda *a, **k: fake)
    monkeypatch.setattr(attack, "finish_battle", finish)
    attack.attack(game, cfg, push=False)
    assert observed == [(goal == "max_stars", False)]
    assert game.learner_arch.startswith(goal + "|")
    assert sum(c["count"] for c in army.cards) == 0


def test_clone_and_invisibility_require_supported_targets():
    battle = live_spells.Battle({}, None, None, height=672)
    group = live_spells.Pack(
        (300, 230), [(301, 228), (302, 230), (304, 235)], 2, seen=4, injured=2, friendly=True
    )
    battle.packs = [group]
    assert battle.choose("clone", 1.0, 860) is None
    group.origin = "balloon"
    assert battle.choose("clone", 1.0, 860)
    assert battle.choose("invisible", 1.0, 860) is None
    assert battle.choose("invisible", 1.0, 860, scan((300, 230))) is None
    assert battle.choose("invisible", 1.0, 860, scan((600, 330)))
    assert "clone_spell" not in attack._live_keys(SimpleNamespace(combat_v2=False))


def test_air_entry_biases_stay_on_the_legal_corridor():
    route = combat.Route(("ne",), (240, 200), 1.0)
    points = [(240, 200), (265, 200), (290, 200), (315, 200)]
    live = scan((320, 225))
    assert route.air_opening("balloon", points, live)[0] == (315, 200)
    assert route.air_opening("electro_dragon", points, live)[0] == (240, 200)
    assert not route.air_opening("golem", points, live)


def test_ground_freeze_does_not_choose_an_air_defense():
    battle = live_spells.Battle({}, None, None, army_kind="ground")
    group = live_spells.Pack((310, 230), [(300, 230)] * 3, 2, seen=3, injured=2, friendly=True)
    battle.packs = [group]
    assert not battle.choose("freeze", 1.0, 860, scan((325, 230)))
    battle.army_kind = "air"
    assert battle.choose("freeze", 1.0, 860, scan((325, 230)))


def test_matched_report_excludes_missing_results():
    from scripts.combat_results import report

    arch = "balanced|th11_13|wide|core|air|dragon|up"
    rows = list(
        report(
            [
                {"archetype": arch, "stars": 3, "damage": 100},
                {"archetype": arch, "stars": None, "failures": ["spells_unused"]},
                {"archetype": arch, "stars": 2, "damage": 78},
            ]
        )
    )
    assert rows == [("balanced", "th11_13", "air", "dragon", "up", 3, 2, 1, 50.0, 89.0, 1)]
