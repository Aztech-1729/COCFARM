"""Regression tests for 24x7 fullscreen-gaming resilience."""

import cv2
import numpy as np
import pytest

from farmbot import bot as botmodule
from farmbot import gui
from farmbot.device import AdbDevice, DeviceError
from farmbot.game import T
from farmbot.tasks import search


def _make_device() -> AdbDevice:
    dev = object.__new__(AdbDevice)
    dev.adb_path = "adb"
    dev._server = []
    dev.serial = "127.0.0.1:5555"
    dev._direct = False
    dev._port = 15037
    dev._shell_v2 = None
    dev._raw_screencap = False
    dev._size = None
    return dev


def test_adb_restarts_server_after_repeated_drop(monkeypatch):
    monkeypatch.setattr("farmbot.device.time.sleep", lambda _s: None)
    dev = _make_device()
    events: list[str] = []
    calls = [0]

    def fake_call(_cmd, _args):
        calls[0] += 1
        events.append(f"call:{calls[0]}")
        if calls[0] == 1:
            raise DeviceError("device offline")
        if calls[0] == 2:
            raise DeviceError("adb timed out")
        return b"ok"

    dev._call = fake_call
    dev.connect = lambda afresh=False: events.append(f"connect:{afresh}")
    dev._restart_adb_server = lambda: events.append("restart_server")

    assert dev._adb("shell", "echo") == b"ok"
    assert events == ["call:1", "connect:True", "call:2", "restart_server", "connect:True", "call:3"]


def test_screencap_retries_empty_png_once(monkeypatch):
    monkeypatch.setattr("farmbot.device.time.sleep", lambda _s: None)
    dev = _make_device()
    sample = np.zeros((16, 16, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", sample)
    assert ok
    payloads = iter([b"", bytes(encoded)])
    dev._adb = lambda *_a, **_kw: next(payloads)

    img = dev._screencap()
    assert img.shape == (16, 16, 3)


def test_wait_for_base_recovers_dropped_battle_and_find_match_taps(monkeypatch):
    monkeypatch.setattr(search, "_unable_to_attack", lambda _g: False)
    monkeypatch.setattr(search, "refresh_for_new_content", lambda _g: False)

    t = [0.0]
    clicks: list[object] = []

    class FakeGame:
        def __init__(self):
            self.screen = np.zeros((10, 10, 3), dtype=np.uint8)
            self._state = "home"

        def clock(self) -> float:
            return t[0]

        def refresh(self) -> None:
            pass

        def find(self, tmpl) -> bool:
            return tmpl == T.NEXT and self._state == "base"

        def has(self, tmpl) -> bool:
            if self._state == "home":
                return tmpl == T.BATTLE
            if self._state == "menu":
                return tmpl == T.FIND_MATCH
            return False

        def click(self, tmpl) -> bool:
            clicks.append(tmpl)
            if tmpl == T.BATTLE:
                self._state = "menu"
                return True
            if tmpl == T.FIND_MATCH:
                self._state = "base"
                return True
            return False

        def recalibrate(self, _tmpl) -> bool:
            return False

        def wait(self, seconds: float, **_kw) -> None:
            t[0] += seconds

    assert search._wait_for_base(FakeGame(), timeout=25.0, poll=1.0) is True
    assert clicks == [T.BATTLE, T.FIND_MATCH]


def test_rolling_restart_distinguishes_search_vs_emulator_faults():
    search_fail = botmodule.RoundsFailed("3 rounds failed")
    try:
        raise search.NextNotFound("missed tap")
    except Exception as inner:
        try:
            raise search_fail from inner
        except botmodule.RoundsFailed as wrapped:
            assert gui._needs_emulator_restart(wrapped) is False
            assert gui._rolling_restart_wait(wrapped) == gui.RESTART_WAITS[0]

    try:
        raise DeviceError("adb timed out")
    except Exception as inner:
        try:
            raise botmodule.RoundsFailed("3 rounds failed") from inner
        except botmodule.RoundsFailed as wrapped_dev:
            assert gui._needs_emulator_restart(wrapped_dev) is True
            assert gui._rolling_restart_wait(wrapped_dev) == gui.RESTART_WAITS[-1]


def test_ldplayer_launch_sinks_instance_using_title(monkeypatch, tmp_path):
    from farmbot import ldplayer
    from farmbot.config import Config

    cfg = Config().device
    cfg.mode = "ldplayer"
    cfg.launch_emulator = True
    cfg.ldplayer_index = 0

    install = ldplayer.Install(tmp_path / "LDPlayer14", 14)
    inst = ldplayer.Instance(0, "LDPlayer", False, 860, 672, 240)
    monkeypatch.setattr(ldplayer, "pick_install", lambda _c, _i: install)
    monkeypatch.setattr(ldplayer, "instances", lambda _i, _r: [inst])
    monkeypatch.setattr(ldplayer, "sharing_farm", lambda *a: None)
    monkeypatch.setattr(ldplayer, "read_settings", lambda _i, _idx: {})
    monkeypatch.setattr(ldplayer, "setup_needed", lambda _inst, _s, _c: {})
    monkeypatch.setattr(ldplayer, "clear_port", lambda *a, **k: False)
    monkeypatch.setattr(ldplayer, "is_bluestacks", lambda _s: False)
    monkeypatch.setattr(ldplayer, "switch_off_ad_apps", lambda *a, **k: None)
    monkeypatch.setattr(ldplayer, "start_ad_watch", lambda *a, **k: None)
    monkeypatch.setattr(ldplayer, "_foreground_window", lambda: 12345)

    sunk: list[tuple[str, int]] = []
    monkeypatch.setattr(ldplayer, "_sink_emulator_after_launch", lambda hint, hwnd: sunk.append((hint, hwnd)))

    launched: list[list[str]] = []

    class FakeDev:
        def connect(self):
            pass

        def shell(self, *args):
            return "1" if args == ("getprop", "sys.boot_completed") else ""

        def foreground_package(self):
            return "com.android.launcher3"

    dev = ldplayer.open_device(
        cfg,
        find=lambda: [install],
        make=lambda _s, _a: FakeDev(),
        run=lambda cmd: launched.append(cmd) or "",
        sleep=lambda _s: None,
        clock=lambda: 0.0,
        owner_of=lambda _p: None,
    )
    assert dev is not None
    assert sunk == [("LDPlayer", 12345)]
    assert any("launch" in c for cmd in launched for c in cmd)


def test_wait_for_base_detects_crash_to_launcher_immediately(make_game):
    from conftest import blank_screen
    from farmbot.game import GameNotInFront

    game, device = make_game(lambda _d: blank_screen())
    game.package = "com.supercell.clashofclans"
    device.foreground_package = lambda: "app.lawnchair"
    with pytest.raises(GameNotInFront, match="app.lawnchair"):
        search._wait_for_base(game, timeout=40, poll=0.01)
    assert game.clock() < 1


def test_update_game_skips_when_play_store_already_in_front(make_game, monkeypatch):
    from conftest import blank_screen
    from farmbot import gameupdate, wordbuttons
    from farmbot.config import Config

    game, device = make_game(lambda _d: blank_screen())
    device.foreground_package = lambda: gameupdate.STORE
    monkeypatch.setattr(wordbuttons, "read", lambda _img: pytest.fail("must not OCR Play Store"))
    bot = botmodule.Bot(game, Config())
    assert bot._update_game("com.supercell.clashofclans") is False


def test_settle_checks_foreground_before_word_or_tutorial_taps(make_game, monkeypatch):
    from conftest import blank_screen
    from farmbot import screens, wordbuttons
    from farmbot.game import GameNotInFront

    game, device = make_game(lambda _d: blank_screen())
    game.package = "com.supercell.clashofclans"
    device.foreground_package = lambda: "app.lawnchair"
    monkeypatch.setattr(wordbuttons, "tap_safe_word", lambda _g: pytest.fail("must not tap launcher"))
    monkeypatch.setattr(screens, "_tap_tutorial_overlay", lambda *_a, **_k: pytest.fail("must not tap launcher"))
    with pytest.raises(GameNotInFront, match="app.lawnchair"):
        screens.settle(game, steps=5)


def test_tactical_vision_serializes_session_run(monkeypatch, tmp_path):
    import threading
    from farmbot import tactical_vision

    dummy = tmp_path / "m.onnx"
    dummy.write_bytes(b"onnx")
    active = {"n": 0, "max": 0}
    lock = threading.Lock()

    class FakeInput:
        name = "images"

    class FakeSess:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, *_a, **_k):
            with lock:
                active["n"] += 1
                active["max"] = max(active["max"], active["n"])
            try:
                import time
                time.sleep(0.03)
                return [np.zeros((1, 26, 10), dtype=np.float32)]
            finally:
                with lock:
                    active["n"] -= 1

    monkeypatch.setattr(tactical_vision, "_get_session", lambda *a, **k: FakeSess())
    monkeypatch.setattr(tactical_vision, "load_policy", lambda *a, **k: {
        "classes": ["c"] * 22, "input_size": 64, "default_conf": 0.25, "default_iou": 0.45,
        "cross_iou": 0.55, "class_conf": {},
    })
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    threads = [threading.Thread(target=tactical_vision.scan_base, args=(img,), kwargs={"model_path": dummy}) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert active["max"] == 1


def test_update_check_during_disconnect_skips_ocr(make_game):
    from farmbot.config import Config

    def offline():
        raise DeviceError("device offline")

    game, device = make_game(lambda _d: pytest.fail("no screenshot while disconnected"))
    device.foreground_package = offline
    assert not botmodule.Bot(game, Config())._update_game("com.supercell.clashofclans")


def test_adb_restarts_server_when_first_reconnect_is_refused(monkeypatch):
    monkeypatch.setattr("farmbot.device.time.sleep", lambda _s: None)
    dev = _make_device()
    events: list[str] = []
    connect_calls = [0]

    def fake_call(_cmd, _args):
        events.append("call")
        if len(events) == 1:
            raise DeviceError("cannot connect to 127.0.0.1:5557: No connection could be made because the target machine actively refused it. (10061)")
        return b"ok"

    def fake_connect(afresh=False):
        connect_calls[0] += 1
        events.append(f"connect:{afresh}")
        if connect_calls[0] == 1:
            raise DeviceError("could not connect to 127.0.0.1:5557: No connection could be made because the target machine actively refused it. (10061)")

    dev._call = fake_call
    dev.connect = fake_connect
    dev._restart_adb_server = lambda: events.append("restart_server")

    assert dev._adb("shell", "echo") == b"ok"
    assert events == ["call", "connect:False", "restart_server", "connect:True", "call"]


def test_bot_recover_dismisses_play_store_and_escalates_second_failure(make_game, monkeypatch):
    from farmbot.config import Config

    game, device = make_game(lambda _d: np.zeros((10, 10, 3), dtype=np.uint8))
    game.package = "com.supercell.clashofclans"
    stopped: list[str] = []
    started: list[str] = []
    reopened: list[int] = []
    device.foreground_package = lambda: "com.android.vending"
    device.stop_app = lambda pkg: stopped.append(pkg)
    device.start_app = lambda pkg: started.append(pkg)
    stream_stopped = [0]
    device.stop_stream = lambda: stream_stopped.__setitem__(0, stream_stopped[0] + 1)

    bot = botmodule.Bot(game, Config(), reopen_device=lambda: reopened.append(1) or device)
    bot.ensure_game_running = lambda: started.append("ready")
    bot._check_display = lambda: None
    bot.errors = 1
    bot.recover()
    assert stopped == ["com.android.vending", "com.supercell.clashofclans"]
    assert reopened == []
    assert stream_stopped[0] >= 1

    bot.errors = 2
    bot.recover()
    assert reopened == [1]


def test_cli_cmd_run_recovers_from_rounds_failed_in_emulator_mode(tmp_path, monkeypatch):
    from farmbot import cli

    cfg_path = tmp_path / "farmbot.toml"
    cfg_path.write_text('[device]\nmode = "ldplayer"\nlaunch_emulator = true\n', encoding="utf-8")

    monkeypatch.setattr(cli, "_device", lambda args, cfg, retry=False: "dev0")
    monkeypatch.setattr(cli, "Game", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_vision", lambda cfg: None)
    monkeypatch.setattr(cli.catalog, "missing", lambda *a, **k: [])
    monkeypatch.setattr(cli.catalog, "slow_exit", lambda *a, **k: False)
    monkeypatch.setattr(cli.bluestacks, "restart_emulator", lambda _cfg: "dev1")

    sleeps: list[float] = []
    monkeypatch.setattr("farmbot.cli.threading.Event.wait", lambda _self, timeout=None: sleeps.append(timeout) or False)

    runs: list[object] = []

    class FakeBot:
        def __init__(self, game, run_cfg, reopen_device=None):
            self.attacks = 0
            self.cfg = run_cfg

        def run(self):
            runs.append(self.cfg.bot.max_attacks)
            if len(runs) == 1:
                self.attacks = 1
                raise botmodule.RoundsFailed("transient crash")

    monkeypatch.setattr(cli, "Bot", FakeBot)
    rc = cli.cmd_run(cli.build_parser().parse_args(["-c", str(cfg_path), "run", "--max-attacks", "2"]))
    assert rc == 0
    assert runs == [2, 1]
    assert sleeps == [15]


def test_opencv_opencl_disabled():
    import cv2
    from farmbot import imagefile

    imagefile.configure_opencv()
    assert not cv2.ocl.useOpenCL()
