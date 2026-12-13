"""The upgrades under way: names, started since the last reading, done once."""

from farmbot import tracker
from farmbot.townhall import Village

T = 1_800_000_000


def _v(stamp=T, rising=None, finishing=None, bb=None, levels=None):
    rising = rising or {}
    finishing = {**{i: tuple(e for _, e in r) for i, r in rising.items()}, **(finishing or {})}
    return Village(town_hall=14, timestamp=stamp, rising=rising, finishing=finishing, bb_rising=bb or {},
                   levels=levels or {})


def test_names():
    assert tracker.Job("home", 1000009, 18, T, "builders").name == "Archer Tower → 19"
    assert tracker.Job("home", 4000001, 0, T, "lab").name == "Archer research"
    assert tracker.Job("builder", 1000055, 8, T, "builders").name == "Crusher → 9"
    assert tracker.Job("builder", "lab", 0, T, "lab").name == "Star Laboratory research"


def test_jobs_soonest_first_with_levels():
    v = _v(rising={1000009: ((18, T + 7200),)}, finishing={4000001: (T + 3600,)}, levels={4000001: 9},
           bb={1000055: ((8, T + 60),)})
    assert [(j.name, j.slot) for j in tracker.jobs(v, T)] == [
        ("Crusher → 9", "builders"), ("Archer research → 10", "lab"), ("Archer Tower → 19", "builders")]
    assert tracker.jobs(v, T + 3600) == tracker.jobs(v, T)[2:]  # (ended ones aren't under way)


def test_first_reading_starts_nothing():
    assert tracker.started(None, _v(rising={1000009: ((18, T + 60),)}), T) == []


def test_a_new_job_is_started():
    before = _v(rising={1000009: ((18, T + 60),)})
    after = _v(stamp=T + 10, rising={1000009: ((18, T + 60), (18, T + 9000)), 1000008: ((5, T + 500),)})
    assert {j.name for j in tracker.started(before, after, T + 10)} == {"Archer Tower → 19", "Cannon → 6"}


def test_an_end_moved_is_done_once():
    w = tracker.Watch()
    assert w.see(_v(rising={1000009: ((18, T + 3600),)}), T) == []
    sooner = _v(stamp=T + 600, rising={1000009: ((18, T + 1800),)})  # (boosted: it ends sooner now)
    assert w.see(sooner, T + 600) == []
    assert [j.name for j in w.see(sooner, T + 1801)] == ["Archer Tower → 19"]
    assert w.see(sooner, T + 3601) == []


def test_gone_from_a_newer_reading_is_done():
    w = tracker.Watch()
    w.see(_v(rising={1000009: ((18, T + 3600),)}), T)
    assert [j.name for j in w.see(_v(stamp=T + 60), T + 60)] == ["Archer Tower → 19"]


def test_done_before_first_seen_is_not_news():
    assert tracker.Watch().see(_v(rising={1000009: ((18, T - 60),)}), T) == []


def test_time_left():
    j = tracker.Job("home", 1, 0, T + 2 * 86400 + 4 * 3600 + 59, "builders")
    assert tracker.left(j, T) == "2d 4h"
    assert tracker.left(tracker.Job("home", 1, 0, T + 9 * 3600 + 12 * 60, "builders"), T) == "9h 12m"
    assert tracker.left(tracker.Job("home", 1, 0, T + 30, "builders"), T) == "under a minute"


def test_panel():
    v = _v(rising={1000009: ((18, T + 2 * 86400 + 4 * 3600),)}, finishing={4000001: (T + 3600,)},
           bb={1000055: ((8, T + 3 * 3600 + 5 * 60),)})
    v.builders, v.builder_base_builders, v.bob_level = 6, 2, 2
    v.bb_troop_max, v.bb_defense_max, v.bb_hero_total, v.gear_ups = 16, 8, 38, 3
    assert tracker.panel(v, T) == [
        ("Home village 1/6 busy", [("Archer Tower → 19", "2d 4h")]),
        ("Builder Base 1/2 busy", [("Crusher → 9", "3h 5m")]),
        ("Laboratory", [("Archer research", "1h 0m")]),
        ("B.O.B: 1 of 4 done · Gear Up 3/3 · troop 16/18 · defense 8/9 · heroes 38/45", []),
    ]
    assert tracker.panel(None, T) == []
    assert tracker.panel(_v(), T) == []
