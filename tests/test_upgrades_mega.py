"""Tests for Search/Dead-base Pack 1, Attack AI Pack 2, Agent REST API Pack 3, and Presets."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np

from farmbot import accounts, apidocs, basescore, form, lootspots, presets, roles, screens, townhall, web, web_controller
from farmbot.armybar import Card
from farmbot.config import Config, RegionsConfig, SearchConfig, ZoneConfig
from farmbot.tasks import attack, search, upgrade


# ------------------------------------------------------------------ Pack 1: Search & Dead-base & B.O.B


def test_is_worth_attacking_combined_and_dead_base():
    cfg = SearchConfig(
        min_gold=300_000,
        min_elixir=300_000,
        min_dark=1_000,
        match_any=False,
        min_total_loot=900_000,
        dead_base_only=False,
        dead_min_total=450_000,
    )
    assert search.is_worth_attacking(search.Loot(450_000, 450_000, 2_500), cfg, is_dead=False)
    # 300k + 300k + 1k*100 = 700k < 900k combined total, so alive fails even though each min passes:
    assert not search.is_worth_attacking(search.Loot(300_000, 300_000, 1_000), cfg, is_dead=False)
    # Dead base fallback (dead_min_total = 450k) accepts 250k+250k when is_dead=True:
    assert search.is_worth_attacking(search.Loot(250_000, 250_000, 0), cfg, is_dead=True)

    dead_only = SearchConfig(min_gold=100_000, min_elixir=100_000, dead_base_only=True, dead_min_total=250_000)
    assert not search.is_worth_attacking(search.Loot(900_000, 900_000, 5_000), dead_only, is_dead=False)
    assert search.is_worth_attacking(search.Loot(150_000, 150_000, 0), dead_only, is_dead=True)


def test_search_loot_range_balanced_and_any():
    balanced = SearchConfig(
        min_gold=800_000,
        min_elixir=800_000,
        min_dark=3_500,
        range_enabled=True,
        range_mode="balanced",
        range_gold=700_000,
        range_elixir=700_000,
        range_dark=0,
    )
    assert search.effective_floors(balanced) == (700_000, 700_000, 3_500)
    # Close base from screenshot: 849,434 gold + 784,490 elixir (1.63M >= 1.50M midpoint) -> accepted
    assert search.is_worth_attacking(search.Loot(849_434, 784_490, 7_213), balanced)
    # Below floor (690k < 700k) -> rejected even with high other resource
    assert not search.is_worth_attacking(search.Loot(950_000, 690_000, 7_000), balanced)
    # Double low (710k + 710k = 1.42M < 1.50M midpoint) -> rejected in balanced mode
    assert not search.is_worth_attacking(search.Loot(710_000, 710_000, 4_000), balanced)

    # Any-in-range mode accepts anything meeting every floor [700k..800k+]
    any_range = SearchConfig(
        min_gold=800_000,
        min_elixir=800_000,
        min_dark=3_500,
        range_enabled=True,
        range_mode="any",
        range_gold=700_000,
        range_elixir=700_000,
    )
    assert search.is_worth_attacking(search.Loot(710_000, 710_000, 4_000), any_range)
    assert not search.is_worth_attacking(search.Loot(710_000, 710_000, 3_000), any_range)


def test_fast_search_timings_and_ocr_hints(monkeypatch):
    assert search.FAST_SEARCH_POLL < search.SEARCH_POLL
    assert search.FAST_LOOT_SETTLE < search.LOOT_SETTLE
    assert search.FAST_NEXT_DELAY < 2.0

    calls = []

    def fake_loot_number(game, regions, name, *, check_yellow=True, allow_rapid=True):
        calls.append((name, check_yellow, allow_rapid))
        return 123_456 if name != "loot_dark" else 0

    monkeypatch.setattr(search, "_loot_number", fake_loot_number)
    game = SimpleNamespace(_ocr_hints={"check_yellow": False, "dark_rapid": False})
    got = search.read_loot(game, RegionsConfig())
    assert got == search.Loot(123_456, 123_456, 0)
    assert calls == [
        ("loot_gold", False, True),
        ("loot_elixir", False, True),
        ("loot_dark", False, False),
    ]


def test_dead_base_info_outer_collectors_vs_storages():
    h, w = 720, 1280
    outline = [(200, 180), (1080, 180), (1080, 530), (200, 530)]
    pink_bgr = (200, 80, 210)  # HSV ~ (145, 158, 210) matches ELIXIR

    # Dead base: 3 small outer elixir collector spots clear of HUD excludes, 0 storages
    dead_img = np.zeros((h, w, 3), dtype=np.uint8)
    for cx, cy in ((420, 210), (810, 210), (1020, 355)):
        cv2.circle(dead_img, (cx, cy), 5, pink_bgr, -1)
    info_dead = basescore.dead_base(dead_img, ZoneConfig(), loot=search.Loot(250_000, 250_000, 0), outline=outline)
    assert info_dead is not None
    assert info_dead.is_dead is True
    assert info_dead.storage_count == 0
    assert info_dead.outer_collectors >= 2

    # Active base: huge center storage globe (radius 12 -> ~204px > COLLECTOR_MAX_AREA), no outer collectors
    live_img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.circle(live_img, (640, 365), 12, pink_bgr, -1)
    info_live = lootspots.dead_base_info(live_img, outline, loot=search.Loot(300_000, 300_000, 0))
    assert info_live is not None
    assert info_live.is_dead is False
    assert info_live.storage_count >= 1


def test_bob_rush_constants():
    assert "B.O.B Control" in upgrade.BOB_RUSH_BUILDINGS
    assert "Multi Mortar" in upgrade.BOB_RUSH_BUILDINGS
    assert "Mega Tesla" in upgrade.BOB_RUSH_BUILDINGS
    assert "Baby Dragon" in upgrade.BOB_RUSH_RESEARCH
    assert "Power P.E.K.K.A" in upgrade.BOB_RUSH_RESEARCH


# ------------------------------------------------------------------ Pack 2: Attack AI & Roles


def test_breaker_group_and_live_clusters():
    swb = Card(10, 450, 60, 70, "troop", 0.8)
    wb = Card(80, 450, 60, 70, "troop", 0.8)
    found = {swb: "super_wall_breaker", wb: "wall_breaker"}
    assert roles.breaker_group(swb, found) == 1
    assert roles.breaker_group(wb, found) == roles.BREAKER_GROUP

    h, w = 540, 960
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Two green friendly HP bars near (420, 240), one far at (720, 300)
    cv2.rectangle(img, (410, 235), (432, 239), (40, 240, 40), -1)
    cv2.rectangle(img, (425, 250), (447, 254), (40, 240, 40), -1)
    cv2.rectangle(img, (715, 300), (727, 303), (40, 240, 40), -1)
    # Two red enemy HP bars near (510, 260)
    cv2.rectangle(img, (500, 258), (526, 262), (20, 30, 250), -1)
    cv2.rectangle(img, (505, 272), (528, 276), (20, 30, 250), -1)

    green_pt = attack.live_troop_cluster(img)
    red_pt = attack.live_threat_cluster(img)
    assert green_pt is not None and abs(green_pt[0] - 428) < 40 and abs(green_pt[1] - 244) < 30
    assert red_pt is not None and abs(red_pt[0] - 515) < 40 and abs(red_pt[1] - 266) < 30


def test_air_defense_targets_sorted_by_side():
    read = SimpleNamespace(
        kind="air",
        air_defenses=[(620, 320), (260, 150), (440, 220)],
    )
    edges = {"top-left": [(220, 120), (320, 110)]}
    targets = attack.air_defense_targets(read, edges, ["top-left"])
    assert len(targets) == 3
    assert targets[0] == (260, 150)


def test_new_config_fields_validate_roundtrip():
    cfg = Config()
    vals = form.form_values(cfg)
    for key in (
        "search.fast_search",
        "search.min_total_loot",
        "search.dead_base_only",
        "search.dead_min_total",
        "attack.star_bonus_recipe",
        "attack.smart_spells",
        "attack.zaps_per_target",
        "attack.concurrent_speed_up",
        "ranked.recipe",
        "war.recipe",
        "web.api_control",
        "upgrade.pets_only",
        "builder.bob_rush",
        "builder.upgrade_only",
        "builder.upgrade_research_only",
        "builder.upgrade_new_buildings",
        "builder.upgrade_hall",
    ):
        assert key in vals
    parsed, errors = form.validate(vals)
    assert not errors
    assert parsed is not None


# ------------------------------------------------------------------ Pack 3: Agent REST API + Docs + Presets


class _FakeEvents:
    def put(self, item):
        kind, payload = item
        if kind == "call":
            payload()


class _FakeWindow:
    def __init__(self, tmp_path: Path):
        self.config_path = tmp_path / "farmbot.toml"
        self.config = Config()
        self.config.web.token = "secret-test-key"
        self.config.web.api_control = True
        self.config.notify.discord_webhook = "https://discord.com/api/webhooks/123/abc"
        self.config.notify.telegram_token = "99999:ABCDEF"
        self.pause_event = threading.Event()
        self._is_running = False
        self.actions: list[str] = []

    def village_file(self, profile):
        return self.config_path.parent / "village.json"

    def current_village(self):
        return getattr(self, "_village", None)

    def _running(self) -> bool:
        return self._is_running

    def collect(self) -> dict:
        return form.form_values(self.config)

    def _set_value(self, path: str, value) -> None:
        vals = self.collect()
        vals[path] = value
        form.apply_form(self.config, vals)

    def _autosave(self) -> bool:
        _, errs = form.validate(self.collect())
        return not errs

    def start(self, *, show: bool = True) -> None:
        self._is_running = True
        self.actions.append("start")

    def stop(self) -> None:
        self.pause_event.set()
        self.actions.append("pause")

    def stop_soon(self) -> None:
        self._is_running = False
        self.actions.append("stop")

    def stop_now(self) -> None:
        self._is_running = False
        self.actions.append("stop_now")


class _FakeHub:
    def __init__(self, tmp_path: Path):
        self.events = _FakeEvents()
        self.win = _FakeWindow(tmp_path)

    def farm_windows(self) -> dict[int, _FakeWindow]:
        return {1: self.win}


def _http_json(url: str, *, method: str = "GET", headers: dict[str, str] | None = None, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_agent_rest_api_full_flow(tmp_path):
    hub = _FakeHub(tmp_path)
    ctl = web_controller.WebController(hub)
    srv = web.Dashboard(
        lambda: {"version": "test", "updated": "now", "farms": [], "tiles": [], "accounts": [], "recent": []},
        port=0,
        lan=False,
        token="secret-test-key",
        controller=ctl,
        api_control=True,
    )
    base = f"http://127.0.0.1:{srv.port}"
    try:
        # 1. Missing / wrong auth -> 403
        try:
            urllib.request.urlopen(f"{base}/api/v1/info", timeout=5)
            raise AssertionError("Expected 403 without token")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        # 2. X-API-Key & Bearer auth both succeed
        status, info = _http_json(f"{base}/api/v1/info", headers={"X-API-Key": "secret-test-key"})
        assert status == 200 and info["api_control"] is True and info["farms"] == [1]

        status, spec = _http_json(f"{base}/openapi.json", headers={"Authorization": "Bearer secret-test-key"})
        assert status == 200 and spec["openapi"].startswith("3.1")
        assert "/api/v1/config" in spec["paths"]

        # 3. Interactive docs page returns HTML
        req = urllib.request.Request(f"{base}/docs?token=secret-test-key")
        with urllib.request.urlopen(req, timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200 and "COCFARM" in html and "/api/v1/config" in html

        # 4. Secrets are redacted in GET /api/v1/config
        status, cfg_res = _http_json(f"{base}/api/v1/config", headers={"X-API-Key": "secret-test-key"})
        assert status == 200
        assert cfg_res["config"]["web"]["token"] == "(set)"
        assert cfg_res["config"]["notify"]["discord_webhook"] == "(set)"

        # 5. PATCH /api/v1/config updates nested and dotted settings cleanly
        status, patch_res = _http_json(
            f"{base}/api/v1/config",
            method="PATCH",
            headers={"X-API-Key": "secret-test-key"},
            body={"changes": {"search.fast_search": True, "search.min_total_loot": 650000, "attack.smart_spells": True}},
        )
        assert status == 200 and patch_res["ok"] is True
        assert hub.win.config.search.fast_search is True
        assert hub.win.config.search.min_total_loot == 650000
        assert hub.win.config.attack.smart_spells is True

        # 6. Apply 1-click preset
        status, preset_res = _http_json(
            f"{base}/api/v1/config/preset",
            method="POST",
            headers={"X-API-Key": "secret-test-key"},
            body={"preset": "bob_rush"},
        )
        assert status == 200, preset_res
        assert preset_res["preset"] == "bob_rush"
        assert hub.win.config.builder.bob_rush is True
        assert hub.win.config.bot.mode == "auto"

        # 7. NL fallback command applies without Ollama
        status, ai_res = _http_json(
            f"{base}/api/v1/ai/command",
            method="POST",
            headers={"X-API-Key": "secret-test-key"},
            body={"prompt": "set min gold 420k, dead base, fast search, auto mode", "apply": True},
        )
        assert status == 200 and ai_res["applied"] is True
        assert hub.win.config.search.dead_base_only is True
        assert hub.win.config.search.min_gold == 420000

        # 8. Control mode + start/stop
        status, ctl_res = _http_json(
            f"{base}/api/v1/control/1/start",
            method="POST",
            headers={"X-API-Key": "secret-test-key"},
            body={},
        )
        assert status == 200 and hub.win.actions[-1] == "start"

        # 8b. Village endpoint works with a parsed Village export & Advice
        hub.win._village = townhall.parse(json.dumps({
            "timestamp": 1797121270,
            "buildings": [{"data": 1000001, "lvl": 7, "cnt": 1}, {"data": 1000015, "lvl": 1, "cnt": 2}],
            "units": [{"data": 4000000, "lvl": 4}],
        }))
        status, v_res = _http_json(f"{base}/api/v1/village", headers={"X-API-Key": "secret-test-key"})
        assert status == 200 and v_res["ok"] is True and v_res["town_hall"] == 7
        assert isinstance(v_res["advice"], list)

        # 9. Read-only mode blocks mutating requests cleanly with 403
        srv.api_control = False
        status, ro_err = _http_json(
            f"{base}/api/v1/config/preset",
            method="POST",
            headers={"X-API-Key": "secret-test-key"},
            body={"preset": "max_farm"},
        )
        assert status == 403 and ro_err["ok"] is False

        # Sanity check presets, docs visuals & allowlisted asset serving
        assert len(presets.PRESETS) >= 5
        assert apidocs.openapi_spec(base, "test")["info"]["version"] == "test"
        for asset in ("cocfarm.png", "docs_hero.jpg", "docs_architecture.jpg"):
            with urllib.request.urlopen(f"{base}/assets/{asset}?token=secret-test-key", timeout=5) as ar:
                assert ar.status == 200 and len(ar.read()) > 1000
        try:
            urllib.request.urlopen(f"{base}/assets/../config.py?token=secret-test-key", timeout=5)
            raise AssertionError("Expected 404 for unknown/traversal asset")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
    finally:
        srv.close()


def test_tap_tutorial_overlay_detects_orange_arrow_and_dialogue():
    h, w = 720, 1280
    img = np.full((h, w, 3), 25, dtype=np.uint8)
    # Draw an upward orange tutorial arrow (BGR ~(20, 145, 250) -> H~17, S~235, V~250)
    arrow_pts = np.array([[640, 350], [700, 415], [665, 415], [665, 465], [615, 465], [615, 415], [580, 415]], np.int32)
    cv2.fillPoly(img, [arrow_pts], (20, 145, 250))

    taps: list[tuple[int, int]] = []
    game = SimpleNamespace(screen=img, tap=lambda x, y: taps.append((x, y)))
    assert screens._tap_tutorial_overlay(game) is True
    assert len(taps) == 1
    assert abs(taps[0][0] - 640) <= 10 and taps[0][1] < 350  # tapped target above upward arrow

    # Dimmed NPC dialogue with no arrow
    dim = np.full((h, w, 3), 50, dtype=np.uint8)
    taps.clear()
    game2 = SimpleNamespace(screen=dim, tap=lambda x, y: taps.append((x, y)))
    assert screens._tap_tutorial_overlay(game2, allow_dialogue=False) is False
    assert screens._tap_tutorial_overlay(game2, allow_dialogue=True) is True
    assert len(taps) == 1

    # Static orange graphic must not loop at the exact same coordinates
    taps.clear()
    game._tutorial_taps = []
    for _ in range(2):
        game.screen = img
        assert screens._tap_tutorial_overlay(game, allow_dialogue=True) is True
    assert len(taps) == 2
    assert taps[1] != taps[0]


def test_for_account_defers_on_clipped_builder_base_ocr(tmp_path):
    profs = accounts.Profiles(tmp_path / "profiles")
    cfg = Config()
    cfg.profiles.active = "(AYAZ)"
    home_mask = np.zeros((12, 84), dtype=np.uint8)
    home_mask[:, 5:79] = 255
    profs.create("(AYAZ)", cfg, home_mask)

    clipped_bb_mask = np.zeros((12, 40), dtype=np.uint8)
    clipped_bb_mask[:, 2:38] = 255
    matched, made = accounts.for_account(profs, cfg, clipped_bb_mask, lambda _m: "t AYA")
    assert matched is None and made is False

    other_mask = np.zeros((12, 60), dtype=np.uint8)
    other_mask[:, 10:50:2] = 255
    other, made_other = accounts.for_account(profs, cfg, other_mask, lambda _m: "SecondAcct")
    assert other == "SecondAcct" and made_other is True
