"""The battle code's pure logic pinned to exact outputs, recorded on main's
code once the battle work had landed (REFACTOR_NOTES.md, "Still to pin after
the battle work lands"): deploy-point planning in ``tasks/attack.py``,
``plan.py``, the ``human.py`` draws, the view maths in ``game.py`` and the
search minimums in ``config.py``.

Inputs are made up (seeded), so the recording can be published:
``tests/golden/battle_logic.json``. After a deliberate change, record again:

    set COCFARM_RECORD_GOLDEN=1
    python -m pytest tests/test_battle_logic_golden.py
"""

import itertools
import json
import os
import random
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from detection_baseline import plain

GOLDEN = Path(__file__).parent / "golden" / "battle_logic.json"
SIDES = ["nw", "ne", "sw", "se"]
CENTRE = (1000, 460)


def _try(f, *args, **kwargs):
    """``f``'s answer, or the name of what it raised (pinned as well)."""
    try:
        return f(*args, **kwargs)
    except Exception as e:
        return {"raises": type(e).__name__}


def _edges(rng: random.Random, n: int = 8, gaps: bool = True) -> dict:
    """Deploy points round a diamond base, a little off the line at random;
    now and then a side left out (cut off by the screen, say)."""
    corners = {"nw": ((600, 460), (1000, 160)), "ne": ((1000, 160), (1400, 460)),
               "sw": ((600, 460), (1000, 760)), "se": ((1000, 760), (1400, 460))}
    out = {}
    for side, ((x1, y1), (x2, y2)) in corners.items():
        if gaps and rng.random() < 0.15:
            continue
        k = rng.randrange(2, n + 1)
        out[side] = [(round(x1 + (x2 - x1) * (i + 0.5) / k + rng.uniform(-6, 6)),
                      round(y1 + (y2 - y1) * (i + 0.5) / k + rng.uniform(-6, 6))) for i in range(k)]
    return out or {"nw": [(700, 400), (800, 330)]}


def _origins(rng: random.Random, edges: dict) -> dict:
    return {s: rng.choice(["red line", "building ring", "fixed line"]) for s in edges}


def plan_cases(rng: random.Random) -> dict:
    from farmbot import plan

    out = {k: [] for k in ("opposite_pair", "focus_sides", "focus_toward", "push_spot", "nearest_side",
                           "nearest_point")}
    for _ in range(15):
        edges = _edges(rng)
        origins = _origins(rng, edges)
        sides = list(edges)
        out["opposite_pair"].append(plan.opposite_pair(edges, origins, SIDES))
        for how in ("spread", "side", "corner"):
            out["focus_sides"].append(plan.focus_sides(edges, origins, SIDES, how, random.Random(rng.random())))
            toward = [(rng.randrange(600, 1400), rng.randrange(160, 760)) for _ in range(rng.randrange(1, 4))]
            out["focus_toward"].append(plan.focus_sides(edges, origins, SIDES, how, None, toward))
        center = rng.choice([None, CENTRE, (rng.randrange(800, 1200), rng.randrange(300, 600))])
        for depth in (-0.2, 0, 0.35, 1, 1.4):
            out["push_spot"].append(plan.push_spot(edges, center, sides[:rng.randrange(1, len(sides) + 1)], depth))
        place = (rng.randrange(2000), rng.randrange(920))
        side = plan.nearest_side(edges, sides, place)
        out["nearest_side"].append(side)
        out["nearest_point"].append(plan.nearest_point(edges, side, place))
    return out


def attack_cases(rng: random.Random) -> dict:
    from farmbot import roles
    from farmbot.config import Config
    from farmbot.tasks import attack
    from farmbot.tasks.search import Loot

    cfg = Config()
    out = {k: [] for k in ("in_corner", "fixed_lines", "cycle_points", "deploy_points", "spell_points",
                           "spell_spot", "spell_aim", "quake_spots", "path_spots", "quake_front", "tight_front",
                           "funnel_ends", "step_out", "base_center", "rim_points", "rage_plan", "role_spot",
                           "batches_for", "taken_share", "storages_filled", "league_settings")}
    for width, height in ((1600, 920), (2000, 920), (2400, 1080)):
        for p in [(rng.randrange(width), rng.randrange(height)) for _ in range(6)] + [(width - 5, height - 5)]:
            out["in_corner"].append(attack.in_corner(p, width, height))
        out["fixed_lines"].append(_try(attack.fixed_lines, width, cfg))
    for _ in range(10):
        edges = _edges(rng)
        sides = list(edges)
        center = rng.choice([None, CENTRE])
        seed = rng.random()
        points = attack.cycle_points(edges, sides, random.Random(seed), rng.random() < 0.5, spare=())
        out["cycle_points"].append(list(itertools.islice(points, 20)))
        dp = attack.DeployPoints(edges, sides[:1], random.Random(seed), True, spare=sides[1:])
        out["deploy_points"].append([dp.take(rng.randrange(1, 6)) for _ in range(5)] + [dp.live, dp.reserve])
        out["spell_points"].append(list(itertools.islice(
            attack.spell_points(edges, center, rng.uniform(0.2, 0.8), random.Random(seed)), 8)))
        for how in ("middle", "random"):
            out["spell_spot"].append(attack.spell_spot(edges, center, how, random.Random(seed),
                                                       rng.choice([None, (900, 400)])))
        focus = rng.choice([None, sides[:1], sides[:2]])
        for spot in ("middle", "random"):
            acfg = replace(cfg.attack, spell_spot=spot)
            out["spell_aim"].append(_try(attack.spell_aim, edges, center, focus, acfg, random.Random(seed)))
        out["quake_spots"].append(list(itertools.islice(
            attack.quake_spots((990, 470), edges, center, random.Random(seed)), 6)))
        out["path_spots"].append(_try(lambda: list(itertools.islice(
            attack.path_spots(edges, center, sides[:2]), 8))))
        troop_edges = _edges(rng, gaps=False)
        out["quake_front"].append(_try(attack.quake_front, edges, troop_edges, center, sides, focus,
                                       _origins(rng, edges), random.Random(seed), 2000))
        at = (rng.randrange(700, 1300), rng.randrange(250, 650))
        flat = [p for s in sides for p in edges[s]]
        out["tight_front"].append(attack.tight_front(flat, at, 2000))
        out["funnel_ends"].append(_try(attack.funnel_ends, edges, sides[:2], at, 2000))
        out["step_out"].append(attack.step_out(flat[0], CENTRE, rng.uniform(0, 80)))
        out["step_out"].append(attack.step_out(CENTRE, CENTRE, 30))
        out["base_center"].append(attack.base_center(edges))
        out["rim_points"].append(attack.rim_points(edges, center, rng.randrange(0, 7), random.Random(seed)))
        out["rage_plan"].append(_try(attack.rage_plan, rng.choice([None, 0, 1, 3, 5]), rng.uniform(0, 30),
                                     edges, center, sides[:2]))
        for role in (roles.POISON, "freeze", "heal"):
            out["role_spot"].append(_try(attack.role_spot, role, focus, troop_edges, edges, center, sides,
                                         rng.choice([None, (1010, 450)]), cfg))
    for count in (None, 0, 1, 5, 12, 30, 80):
        out["batches_for"].append(attack.batches_for(count, cfg))
    for _ in range(12):
        target = Loot(rng.randrange(10**6), rng.randrange(10**6), rng.randrange(10**4))
        left = Loot(rng.randrange(10**6), rng.randrange(10**6), rng.randrange(10**4))
        room = rng.choice([{}, {"gold": rng.randrange(10**6)}, {"gold": 1, "elixir": 1, "dark": 1}])
        out["taken_share"].append(attack.taken_share(target, left, cfg))
        out["storages_filled"].append(attack.storages_filled(target, left, room))
    out["league_settings"].append(attack.league_settings(cfg).attack)
    return out


def human_cases(rng: random.Random) -> dict:
    from farmbot import human

    seed = rng.random()
    r = random.Random(seed)
    out = {}
    for on in (True, False):
        k = "on" if on else "off"
        out[f"pause_{k}"] = [human.pause(r, s, on) for s in (0, 0.2, 1, 3.5, 10)]
        out[f"pauses_{k}"] = [human.pauses(r, n, s, on) for n, s in ((0, 1), (1, 0.5), (4, 2))]
        out[f"batch_{k}"] = [human.batch(r, t, on) for t in (0, 1, 5, 20)]
        out[f"share_{k}"] = [human.share(r, left, w, on) for left, w in ((0, 1), (10, 1), (10, 3), (37, 4))]
        out[f"walk_{k}"] = [human.walk(r, list(range(n)), on) for n in (0, 1, 6)]
        out[f"order_{k}"] = [human.order(r, list("abcd"), on)]
        out[f"ability_times_{k}"] = [human.ability_times(r, n, d, on) for n, d in ((0, 1), (3, 2.0))]
        out[f"threshold_{k}"] = [human.threshold(r, h, on) for h in (0.2, 0.5, 0.9)]
        out[f"linger_{k}"] = [human.linger(r, s, on) for s in (0, 2, 8)]
        out[f"end_wait_{k}"] = [human.end_wait(r, s, on) for s in (0, 3)]
        out[f"end_share_{k}"] = [human.end_share(r, s, on) for s in (0.3, 0.6, 0.95)]
        out[f"collect_gap_{k}"] = [human.collect_gap(r, e, on) for e in (1, 3, 6)]
    out["offset"] = [human.offset(r, j) for j in (0, 3, 10)]
    out["swipe"] = [_try(human.swipe, r, 100, 200, 600, 220, 300), _try(human.swipe, r, 0, 0, 0, 0, 100)]
    out["reaction"] = [human.reaction(r), human.reaction(r, False)]
    out["extras"] = [human.pause_extra(2), human.pauses_extra(3, 1), human.linger_extra(4), human.hold_extra(),
                     human.swipe_extra(400), human.look_extra(0.5), human.result_extra(), human.end_wait_extra(3),
                     human.scout_extra(), human.tired_extra(2)]
    out["hold_ms"] = [human.hold_ms(r) for _ in range(5)]
    out["curve"] = [human.curve(r, 100, 100, 700, 400, n) for n in (1, 2, 8)]
    out["look"] = [human.look(r, human.look_centre(c, p)) for c in (0, 0.5, 1) for p in (True, False)]
    out["result_look"] = [human.result_look(r)]
    out["edge_minutes"] = [human.edge_minutes(r) for _ in range(3)]
    out["scout_drag"] = [human.scout_drag(r) for _ in range(3)]
    days = [date(2026, 11, 20) + timedelta(days=i) for i in range(10)]
    out["day_factor"] = [human.day_factor("Ava", d) for d in days]
    out["day_off"] = [human.day_off("Max", d, e) for d in days for e in (0, 3, 7)]
    out["tiredness"] = [human.tiredness(m) for m in (0, 10, 60, 240)]
    out["tired"] = [human.tired(s, t) for s in (1, 3) for t in (0, 0.1, 0.25)]
    out["distraction"] = [human.distraction(r) for _ in range(5)]
    out["browse_gap"] = [human.browse_gap(r) for _ in range(3)]
    out["fewer_sides"] = [human.fewer_sides(r, s) for s in (["nw"], SIDES[:2], SIDES) for _ in range(3)]
    out["hold_units"] = [human.hold_units(r, n) for n in (0, 1, 5, 20)]
    out["hold_length"] = [human.hold_length(u, rate) for u in (0, 1, 8) for rate in (None, 0.01, 0.05)]
    out["slide_path"] = [_try(human.slide_path, [(0, 0), (100, 0), (100, 100)], ms) for ms in (0, 300, 1000)]
    out["hold_rate"] = [human.hold_rate(d, ms, k) for d, ms, k in ((0, 0, None), (5, 400, None), (8, 300, 0.02))]
    return out


def game_cases(rng: random.Random) -> dict:
    import cv2

    from farmbot import game

    nprng = np.random.default_rng(int(rng.random() * 2**32))
    big = nprng.integers(0, 256, (700, 1100, 3), dtype=np.uint8)
    big = cv2.GaussianBlur(big, (5, 5), 0)
    view = big[50:650, 50:1050]
    out = {"pinch_slid": [], "view_shift": [], "view_scale": []}
    for dx, dy in ((0, 0), (40, 0), (-30, 25), (5, 2)):
        moved = big[50 + dy:650 + dy, 50 + dx:1050 + dx]
        out["pinch_slid"].append(game.pinch_slid(view, moved))
        out["view_shift"].append(game.view_shift(view, moved))
    for s in (1.0, 1.25, 0.8):
        h, w = view.shape[:2]
        zoomed = cv2.resize(cv2.resize(view, None, fx=s, fy=s), (w, h)) if s != 1.0 else view.copy()
        if s > 1:
            zoomed = cv2.resize(view, None, fx=s, fy=s)[:h, :w]
        out["view_scale"].append(_try(lambda: None if game.view_scale(view, zoomed) is None
                                      else round(game.view_scale(view, zoomed), 3)))
    out["pinch_slid"].append(game.pinch_slid(view, view[:300]))
    out["view_scale"].append(game.view_scale(view, view[:300]))
    return out


def config_cases(rng: random.Random) -> dict:
    from farmbot import config

    out = {"town_hall_minimums": [config.town_hall_minimums(t) for t in range(1, config.MAX_TOWN_HALL + 1)],
           "search_minimums_for": [], "unreachable": []}
    current = [dict(config.SEARCH_DEFAULTS), config.town_hall_minimums(9), {"gold": 1, "elixir": 2, "dark": 3}]
    for _ in range(12):
        storage = {k: rng.randrange(10**7) for k in ("gold", "elixir", "dark") if rng.random() < 0.8}
        for cur in current:
            out["search_minimums_for"].append(config.search_minimums_for(
                storage, cur, rng.choice([None, 5, 12, config.MAX_TOWN_HALL]), rng.random() < 0.2))
        mins = {k: rng.randrange(10**7) for k in ("gold", "elixir", "dark")}
        out["unreachable"].append(config.unreachable_minimums(mins))
    out["unreachable_note"] = [config.unreachable_note(r, m, a) for r in ("gold", "dark")
                               for m in (5_000_000, 90_000) for a in (True, False)]
    return out


CASES = {f.__name__.removesuffix("_cases"): f for f in
         (plan_cases, attack_cases, human_cases, game_cases, config_cases)}


def compute(name: str) -> object:
    return json.loads(json.dumps(plain(CASES[name](random.Random(name)))))


def test_record_golden_when_asked():
    if os.environ.get("COCFARM_RECORD_GOLDEN") != "1":
        pytest.skip("set COCFARM_RECORD_GOLDEN=1 to record tests/golden/battle_logic.json")
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps({name: compute(name) for name in CASES}, indent=1, sort_keys=True) + "\n",
                      encoding="utf-8")


@pytest.mark.parametrize("name", sorted(CASES))
def test_battle_logic_matches_the_recording(name):
    if os.environ.get("COCFARM_RECORD_GOLDEN") == "1":
        pytest.skip("recording")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert compute(name) == golden[name]
