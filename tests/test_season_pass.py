from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from farmbot.game import T
from farmbot.tasks import season_pass
from farmbot.vision import Match, TemplateLibrary, Vision

PASS_UI = Path(r"C:\Users\Ayaz ahmed\.gemini\antigravity\brain\47bcfc65-b3de-4d48-a256-74ce05a7cbad\pass_ui")
CHECKS = Path(r"C:\Users\Ayaz ahmed\.gemini\antigravity\brain\47bcfc65-b3de-4d48-a256-74ce05a7cbad\farm_checks")
TEMPLATES = Path("templates")


def _vis() -> Vision:
    return Vision(TemplateLibrary(TEMPLATES))


def test_season_pass_templates_exist():
    vis = _vis()
    for name in season_pass.PICTURES:
        assert vis.library.has(name), f"missing template {name}"


@pytest.mark.skipif(not (PASS_UI / "home.png").is_file(), reason="pass_ui fixture not present")
def test_find_silver_and_gold_pass_buttons_and_badge():
    vis = _vis()
    home = cv2.imread(str(PASS_UI / "home.png"))

    class FakeGame:
        size = (home.shape[1], home.shape[0])
        screen = home

        def has(self, name):
            return vis.library.has(name)

        def find(self, name, threshold=None, region=None):
            return vis.find(home, name, threshold=threshold, region=region)

    btn = season_pass.find_button(FakeGame())
    assert btn is not None and btn.score >= 0.90
    assert season_pass.badge(home, btn) is not None

    f3_path = CHECKS / "farm3.jpg"
    if f3_path.is_file():
        f3 = cv2.imread(str(f3_path))
        fg3 = SimpleNamespace(
            size=(f3.shape[1], f3.shape[0]),
            screen=f3,
            has=lambda n: vis.library.has(n),
            find=lambda n, threshold=None, region=None: vis.find(f3, n, threshold=threshold, region=region),
        )
        btn3 = season_pass.find_button(fg3)
        assert btn3 is not None and btn3.score >= 0.90


@pytest.mark.skipif(not (PASS_UI / "pass_open.png").is_file(), reason="pass_ui fixture not present")
def test_find_claims_ignores_purchase_card_and_finds_real_rewards():
    vis = _vis()
    po = cv2.imread(str(PASS_UI / "pass_open.png"))
    tmpl = vis.library.get(T.SEASON_PASS_CLAIM)[0][1]
    hits = season_pass.find_claims(po, tmpl)
    assert len(hits) >= 2
    # Must NEVER match the left-side "Unlock Big Perks! $0.89" purchase card.
    assert all(cx >= int(po.shape[1] * season_pass.TRACK_LEFT) for cx, _, _ in hits)
    # Book of Heroes (x~1000) and middle Chest (x~700) must both be found.
    xs = [cx for cx, _, _ in hits]
    assert any(640 <= x <= 760 for x in xs)
    assert any(960 <= x <= 1080 for x in xs)

    # Home screen must have zero Claim! hits.
    home = cv2.imread(str(PASS_UI / "home.png"))
    assert season_pass.find_claims(home, tmpl) == []


def test_claim_rewards_respects_missing_badge_and_unclaimable_skip(monkeypatch):
    vis = _vis()
    tmpl = vis.library.get(T.SEASON_PASS_CLAIM)[0][1]
    if tmpl.ndim == 3:
        tmpl = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
    th, tw = tmpl.shape[:2]

    # Synthetic home screen (no red badge).
    home = np.zeros((920, 1177, 3), dtype=np.uint8)
    pass_btn = Match(T.SEASON_PASS_BTN, 213, 873, 0.99, 46, 38)
    taps = []

    class FakeGame:
        size = (1177, 920)
        screen = home
        vision = vis

        def has(self, name):
            return vis.library.has(name)

        def refresh(self):
            return self.screen

        def wait(self, s):
            pass

        def tap_match(self, m):
            taps.append((m.name, m.x, m.y))

        def tap(self, x, y, jitter=0):
            taps.append(("tap", x, y))

        def swipe(self, *args):
            pass

        def find(self, name, threshold=None, region=None):
            if name == T.SEASON_PASS_BTN:
                return pass_btn
            return None

        def find_all(self, name, threshold=None, region=None):
            return []

        def prefetch(self, *args, **kwargs):
            pass

    fg = FakeGame()
    assert season_pass.claim_rewards(fg) == 0
    assert taps == []

    # With a red badge and one unclaimable Claim! badge, it taps ONCE, skips, and closes cleanly.
    pass_scr = np.zeros((920, 1177, 3), dtype=np.uint8)
    # Paint neon-green Claim! mask at (700, 540).
    sub = pass_scr[540:540 + th, 700:700 + tw]
    sub[tmpl > 127] = (30, 245, 60)
    close_btn = Match(T.CLOSE, 1127, 46, 0.99, 30, 30)
    state = {"open": False}

    def fake_tap_match(m):
        taps.append((m.name, m.x, m.y))
        if m.name == T.SEASON_PASS_BTN:
            state["open"] = True
            fg.screen = pass_scr
        elif m.name == T.CLOSE:
            state["open"] = False
            fg.screen = home

    def fake_find(name, threshold=None, region=None):
        if name == T.SEASON_PASS_BTN and not state["open"]:
            return pass_btn
        if name == T.SEASON_PASS_REWARDS and state["open"]:
            return Match(T.SEASON_PASS_REWARDS, 480, 48, 0.99, 125, 56)
        return None

    def fake_find_all(name, threshold=None, region=None):
        if name == T.CLOSE and state["open"]:
            return [close_btn]
        return []

    fg.tap_match = fake_tap_match
    fg.find = fake_find
    fg.find_all = fake_find_all
    monkeypatch.setattr(season_pass, "badge", lambda screen, btn: None if state["open"] else np.ones((10, 10), np.uint8))

    assert season_pass.claim_rewards(fg) == 0
    claim_taps = [t for t in taps if t[0] == "tap"]
    assert len(claim_taps) == 1
    assert state["open"] is False
    assert any(t[0] == T.CLOSE for t in taps)


def test_bot_season_pass_waits_when_badge_unchanged(monkeypatch):
    from datetime import UTC, datetime, timedelta

    from farmbot import bot as bot_mod
    from farmbot.config import Config

    cfg = Config()
    cfg.bot.claim_season_pass = True
    mark = np.ones((12, 12), dtype=np.uint8) * 255
    calls = []
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)

    class FakeBot:
        config = cfg
        game = SimpleNamespace(screen=np.zeros((920, 1177, 3), dtype=np.uint8), refresh=lambda: None)
        _pass_badge = None

        def _now(self):
            return now

    monkeypatch.setattr(season_pass, "available", lambda g: True)
    monkeypatch.setattr(season_pass, "find_button", lambda g: Match(T.SEASON_PASS_BTN, 213, 873, 0.99, 46, 38))
    monkeypatch.setattr(season_pass, "badge", lambda s, b: mark)
    monkeypatch.setattr(season_pass, "claim_rewards", lambda g: (calls.append(1) or 1))

    fb = FakeBot()
    bot_mod.Bot._season_pass(fb)
    assert len(calls) == 1
    assert fb._pass_badge is not None
    # Same badge within LOOK_EVERY must NOT reopen Season Pass.
    bot_mod.Bot._season_pass(fb)
    assert len(calls) == 1
    # After LOOK_EVERY elapses it checks again.
    now = now + season_pass.LOOK_EVERY + timedelta(seconds=1)
    bot_mod.Bot._season_pass(fb)
    assert len(calls) == 2
