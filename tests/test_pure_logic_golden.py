"""Pure logic pinned to exact outputs before the refactor (REFACTOR_NOTES.md,
Phase 2): coordinate maths, deploy-point spreading, loot judging, card
ordering, Builder Base and Raid Weekend helpers.

Inputs are made up (seeded), so the recording can be published:
``tests/golden/pure_logic.json``. After a deliberate change, record again:

    set COCFARM_RECORD_GOLDEN=1
    python -m pytest tests/test_pure_logic_golden.py
"""

import json
import os
import random
from dataclasses import replace
from datetime import datetime, timedelta, UTC
from pathlib import Path

import pytest

from detection_baseline import plain

GOLDEN = Path(__file__).parent / "golden" / "pure_logic.json"


def _points(rng: random.Random, n: int, w: int = 2000, h: int = 920) -> list[tuple[int, int]]:
    return [(rng.randrange(w), rng.randrange(h)) for _ in range(n)]


def geometry_cases(rng: random.Random) -> dict:
    from farmbot import geometry
    from farmbot.geometry import Rect

    out = {}
    out["points_along"] = [geometry.points_along(a, b, n) for a, b, n in
                           [(p, q, rng.randrange(0, 9)) for p, q in zip(_points(rng, 12), _points(rng, 12))]]
    out["split_evenly"] = [geometry.split_evenly(t, p) for t, p in [(rng.randrange(0, 60), rng.randrange(-1, 8)) for _ in range(15)]]
    out["middle"] = [geometry.middle(_points(rng, rng.randrange(1, 8))) for _ in range(10)]
    out["scaled"] = [geometry.scaled(rng.uniform(0, 860), w) for w in (860, 1177, 2000, 1280)]
    rects = [Rect(rng.randrange(-300, 300), rng.randrange(-300, 300), rng.randrange(-200, 400), rng.randrange(-200, 400))
             for _ in range(12)]
    out["rect_resolve"] = [r.resolve(2000, 920) for r in rects]
    out["rect_around"] = [r.around(p) for r, p in zip(rects, _points(rng, 12))]
    out["rect_center"] = [r.center for r in rects]
    out["rect_contains"] = [r.resolve(2000, 920).contains(p) for r, p in zip(rects, _points(rng, 12))]
    return out


def redline_cases(rng: random.Random) -> dict:
    from farmbot import redline

    return {"spread": [redline.spread(_points(rng, rng.randrange(0, 20)), rng.randrange(-1, 15)) for _ in range(20)]}


def text_cases(rng: random.Random) -> dict:
    from farmbot import text

    cases = []
    for _ in range(25):
        x, boxes = 0, []
        for _ in range(rng.randrange(0, 10)):
            w = rng.choice([10, 11, 12, 6, 20])
            boxes.append((x, w))
            x += w + rng.choice([1, 2, 2, 8, 30])
        cases.append(text.digit_groups(boxes))
    return {"digit_groups": cases}


def roles_cases(rng: random.Random) -> dict:
    from farmbot import roles
    from farmbot.armybar import Card

    names = [*roles.TROOP_ROLES, *roles.SPELL_ROLES, "unknown_thing", None]
    cards = [Card(i * 100, i * 100 + 90, 800, 900, rng.choice(["troop", "spell", "single"]), 0.5) for i in range(12)]
    found = {c: n for c in cards if (n := rng.choice(names)) is not None}
    return {
        "troop_rank": [roles.troop_rank(n) for n in names],
        "troop_order": [c.left for c in roles.troop_order(cards, found)],
        "is_breaker": [roles.is_breaker(c, found) for c in cards],
        "spell_role": [roles.spell_role(c, found) for c in cards],
        "label": [roles.label(c, found) for c in cards],
        "grouped": list(roles.grouped([(1, 2), (3, 4)], 3)),
    }


def castle_cases(rng: random.Random) -> dict:
    from farmbot import castle, units

    entries = ["Barbarian", "Archer x3", "barbarian:2", "Electro Dragon 1", "nonsense", "", "Lightning Spell x2",
               "Wall Wrecker", "Super Barbarian 4"]
    return {
        "castle_for": [castle.castle_for(t, s, g) for t, s, g in
                       [(rng.randrange(0, 60), rng.choice([None, 0, 1, 2, 3]), rng.choice([None, 0, 1])) for _ in range(15)]],
        "parse_entry": [castle.parse_entry(e) for e in entries],
        "preset": castle.preset(entries),
        "slug": [units.slug(n) for n in ("Barbarian", "Electro Dragon", "P.E.K.K.A", "Baby Dragon", "Lightning Spell")],
    }


def timings_cases(rng: random.Random) -> dict:
    from farmbot import timings

    seconds = [0, 0.4, 1, 59, 60, 61, 3599, 3600, 7322, 86400, rng.uniform(0, 100000)]
    return {"duration": [timings.duration(s) for s in seconds], "cost": [timings.cost(s) for s in seconds]}


def lootspots_cases(rng: random.Random) -> dict:
    from farmbot import lootspots
    from farmbot.lootspots import Spot
    from farmbot.tasks.search import Loot

    out = {"heart": [], "heaps": [], "front": [], "depth": [], "by_layout": []}
    for _ in range(10):
        spots = [Spot(rng.choice(["elixir", "taught"]), p, round(rng.uniform(5, 400), 3)) for p in _points(rng, rng.randrange(0, 12))]
        loot = rng.choice([None, Loot(rng.randrange(10**6), rng.randrange(10**6), rng.randrange(10**4))])
        out["heart"].append(lootspots.heart(spots, 2000, loot))
        heaps = lootspots.heaps(spots, 2000, loot)
        out["heaps"].append(heaps)
        edge = _points(rng, 8)
        at = (rng.randrange(2000), rng.randrange(920))
        out["front"].append(lootspots.front(edge, at, 2000))
        out["depth"].append(lootspots.depth(at, (1000, 460), edge))
        edges = {s: _points(rng, 5) for s in ("nw", "ne", "sw", "se")}
        if heaps:  # (its caller only asks with loot found)
            out["by_layout"].append(lootspots.by_layout([p for p, _ in heaps], edges, ["nw", "ne", "sw", "se"]))
    return out


def search_cases(rng: random.Random) -> dict:
    from farmbot.config import Config
    from farmbot.tasks import search
    from farmbot.tasks.search import Loot

    base = Config().search
    criteria = [base, replace(base, min_gold=200_000, min_elixir=200_000, min_dark=1_000)]
    loots = [Loot(rng.randrange(1_500_000), rng.randrange(1_500_000), rng.randrange(15_000)) for _ in range(20)]
    out = {}
    out["loot_value"] = [search.loot_value(l, c) for c in [None, *criteria] for l in loots]
    out["is_worth_attacking"] = [search.is_worth_attacking(l, c) for c in criteria for l in loots]
    out["eased"] = [search.eased(c, n) for c in criteria for n in (0, 1, 10, 30, 80, 200)]
    out["closeness"] = [search.closeness(l, c) for c in criteria for l in loots]
    out["full_by_amount"] = [sorted(search.full_by_amount(l, {"gold": 1_000_000, "elixir": 900_000, "dark": 10_000}))
                             for l in loots]
    out["unboosted"] = [search.unboosted(l, b) for l, b in zip(loots, [0, 1, 2, 3, 5] * 4)]
    return out


def builder_cases(rng: random.Random) -> dict:
    from farmbot.config import Config
    from farmbot.tasks import builder

    cfg = Config().builder
    spots = [(rng.choice(["gold", "elixir", "gems"]), x, y) for x, y in _points(rng, 9)]
    return {
        "slot_x": [builder.slot_x(i, cfg) for i in range(12)],
        "slot_x_without_hero": [builder.slot_x(i, builder.without_hero(cfg)) for i in range(12)],
        "toward": [builder._toward(a, b, s) for a, b, s in zip(_points(rng, 8), _points(rng, 8), [0, 0.2, 0.5, 1, 1.5, 0.33, 0.7, 0.9])],
        "tap_order": builder._tap_order(spots),
        "near": [builder._near(p, _points(rng, 5), 300) for p in _points(rng, 8)],
        "around": [builder._around(p, m) for p, m in zip(_points(rng, 5), [0, 10, 40, 100, 3])],
    }


def capital_cases(rng: random.Random) -> dict:
    from farmbot.tasks import capital

    start = datetime(2026, 11, 26, 3, 0, tzinfo=UTC)  # a Thursday
    times = [start + timedelta(hours=h) for h in range(0, 24 * 8, 5)]
    tracks = []
    for _ in range(10):
        t, x, y, track = 0.0, rng.uniform(0, 1000), rng.uniform(0, 900), []
        for _ in range(rng.randrange(0, 12)):
            t += rng.uniform(0.1, 0.8)
            x, y = x + rng.uniform(-20, 20), y + rng.uniform(-20, 20)
            track.append((round(t, 3), round(x, 2), round(y, 2)))
        tracks.append(track)
    return {
        "slot_x": [capital.slot_x(i) for i in range(10)],
        "weekend_end": [capital.weekend_end(t) for t in times],
        "raid_weekend": [capital.raid_weekend(t) for t in times],
        "heading": [capital._heading(tr) for tr in tracks],
    }


CASES = {f.__name__.removesuffix("_cases"): f for f in
         (geometry_cases, redline_cases, text_cases, roles_cases, castle_cases, timings_cases,
          lootspots_cases, search_cases, builder_cases, capital_cases)}


def compute(name: str) -> object:
    return json.loads(json.dumps(plain(CASES[name](random.Random(name)))))


def test_record_golden_when_asked():
    if os.environ.get("COCFARM_RECORD_GOLDEN") != "1":
        pytest.skip("set COCFARM_RECORD_GOLDEN=1 to record tests/golden/pure_logic.json")
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps({name: compute(name) for name in CASES}, indent=1, sort_keys=True) + "\n",
                      encoding="utf-8")


@pytest.mark.parametrize("name", sorted(CASES))
def test_pure_logic_matches_the_recording(name):
    if os.environ.get("COCFARM_RECORD_GOLDEN") == "1":
        pytest.skip("recording")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert compute(name) == golden[name]
