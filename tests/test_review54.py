"""Regression coverage for profile, API, capture and training boundaries."""
import json
import queue
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from farmbot import accounts, apidocs, autotrain, learner, model_store, stream_capture, training_data, web, web_controller
from farmbot.config import Config
from farmbot.tasks import attack
from scripts.train_v4 import promotion_allowed


def test_ambiguous_identity(tmp_path, monkeypatch):
    profiles = accounts.Profiles(tmp_path)
    cfg = Config()
    cfg.profiles.active = "Alice"
    profiles.path("Alice").touch()
    monkeypatch.setattr(profiles, "match", lambda _: ("Alice", 0.1))
    assert accounts.for_account(profiles, cfg, None, lambda _: "Alicia") == (None, False)


def test_expired_queue_item_cannot_mutate(monkeypatch):
    hub = SimpleNamespace(events=queue.Queue())
    ctl = web_controller.WebController(hub)
    monkeypatch.setattr(web_controller, "CALL_TIMEOUT", 0.01)
    seen = []

    def request():
        try:
            ctl._on_ui(lambda: seen.append("late write"))
        except web.ApiError as exc:
            seen.append(exc.status)

    thread = threading.Thread(target=request)
    thread.start()
    thread.join(2)
    hub.events.get_nowait()[1]()
    assert seen == [504]


def test_write_contract(monkeypatch):
    assert not Config().web.api_control
    assert not Config().attack.training_capture
    ctl = web_controller.WebController(None)
    monkeypatch.setattr(autotrain, "run_cycle", lambda **options: options)
    for name in ["dry_run", "force", "promote"]:
        for invalid in ["false", 0, None]:
            with pytest.raises(web.ApiError):
                ctl.run_autotrain({name: invalid})
    assert ctl.run_autotrain({})["dry_run"]
    assert not ctl.run_autotrain({"promote": False})["promote"]
    spec = apidocs.openapi_spec("http://localhost", "test")["paths"]
    for path in ["autotrain", "learn", "operations"]:
        assert "get" in spec[f"/api/v1/{path}"]
    for path in ["autotrain/run", "autotrain/rollback", "learn/reset"]:
        assert "post" in spec[f"/api/v1/{path}"]


def test_stream_cleanup_after_early_exception():
    calls = []
    game = SimpleNamespace(device=SimpleNamespace(stop_stream=lambda: calls.append("closed")))

    @attack._with_stream_cleanup
    def broken(game):
        raise RuntimeError("lost frame")

    with pytest.raises(RuntimeError):
        broken(game)
    assert calls == ["closed"]


def test_backend_failure_falls_back(monkeypatch):
    reader = stream_capture.H264StreamReader("adb", [], "test", (640, 480), ffmpeg_path="ffmpeg")
    monkeypatch.setattr(stream_capture, "_has_pyav", lambda: True)
    monkeypatch.setattr(stream_capture, "_scrcpy_server_info", lambda _: ("jar", "3"))
    calls = []

    def fail(*args):
        calls.append("scrcpy")
        raise OSError("unavailable")

    monkeypatch.setattr(reader, "_run_scrcpy_pyav", fail)
    monkeypatch.setattr(reader, "_run_ffmpeg_screenrecord", lambda _: calls.append("ffmpeg"))
    reader._run_loop()
    assert calls == ["scrcpy", "ffmpeg"]


def test_capture_write_failure_is_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    assert learner.save_example(tmp_path, np.zeros((2, 2)), {}, 1) is None
    assert not list(tmp_path.iterdir())


def test_failed_model_publish_preserves_pair(tmp_path, monkeypatch):
    base = tmp_path / "test.onnx"
    base.write_bytes(b"before")
    base.with_suffix(".json").write_text("{}")
    with pytest.raises(TypeError):
        model_store.promote(base, base, {"invalid": object()})

    def smoke(path):
        if path != base:
            raise ValueError("invalid candidate")

    monkeypatch.setattr(model_store, "smoke", smoke)
    with pytest.raises(ValueError, match="invalid candidate"):
        model_store.promote(base, base, {})
    assert model_store.active(base) == base
    assert base.read_bytes() == b"before" and base.with_suffix(".json").read_text() == "{}"


def test_dataset_is_reviewed_only_and_disjoint(tmp_path):
    (tmp_path / "classes.txt").write_text("townhall")
    rows = [{"needs_review": True, "image": "missing.png"}]
    for i, split in enumerate(("train", "valid")):
        image = np.random.default_rng(i).integers(0, 255, (80, 80, 3), dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / f"{i}.png"), image)
        (tmp_path / f"{i}.txt").write_text("0 0.5 0.5 0.3 0.3")
        rows.append(dict(image=f"{i}.png", label=f"{i}.txt", cluster_id=str(i), split=split,
                         verified=True, needs_review=False))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"items": rows, "village_clusters": 2}))
    dest = tmp_path / "snapshot"
    data, samples = training_data.snapshot(tmp_path, dest, [])
    assert data.is_file() and len(samples) == 2
    with pytest.raises(FileExistsError):
        training_data.snapshot(tmp_path, dest, [])
    with pytest.raises(ValueError, match="overlap"):
        training_data.snapshot(tmp_path, tmp_path / "overlap", [tmp_path / "0.png"])
    rows[-1]["cluster_id"] = "0"
    manifest.write_text(json.dumps({"items": rows, "village_clusters": 1}))
    assert len(autotrain._manifest(tmp_path)[0]) == 1
    with pytest.raises(ValueError, match="shared"):
        training_data.snapshot(tmp_path, tmp_path / "conflict", [])


def test_missing_evidence_blocks_promotion():
    raw = {"images": 12, "median_us": 20, "no_th": 1, "dup_th": 0}
    metrics = {"mAP50_95": 0.4, "recall": 0.7, "precision": 0.8}
    assert promotion_allowed(True, metrics, metrics, raw, raw)
    assert not promotion_allowed(True, metrics, None, raw, raw)
    for change in [{"images": 0}, {"median_us": 50}, {"dup_th": 1}]:
        assert not promotion_allowed(True, metrics, metrics, raw | change, raw)


def test_running_operation_returns_status(monkeypatch):
    hub = SimpleNamespace(events=queue.Queue())
    ctl = web_controller.WebController(hub)
    monkeypatch.setattr(web_controller, "CALL_TIMEOUT", 0.25)
    release = threading.Event()
    seen = []

    def request():
        try:
            ctl._on_ui(lambda: release.wait(3))
        except web.ApiError as exc:
            seen.append(exc)

    thread = threading.Thread(target=request)
    thread.start()
    worker = threading.Thread(target=hub.events.get(timeout=1)[1])
    worker.start()
    thread.join(2)
    try:
        assert seen[0].status == 202
        key = seen[0].details["id"]
        assert ctl.operation(key)["state"] == "running"
    finally:
        release.set()
        worker.join(2)
    assert ctl.operation(key)["state"] == "completed"


def test_failed_save_restores_values(tmp_path, monkeypatch):
    from test_upgrades_mega import _FakeHub

    hub = _FakeHub(tmp_path)
    ctl = web_controller.WebController(hub)
    old = hub.win.collect()
    monkeypatch.setattr(hub.win, "_autosave", lambda: False)
    with pytest.raises(web.ApiError):
        ctl.patch_config(1, {"attack.training_capture": True})
    assert hub.win.collect() == old


def test_capture_same_profile_separate_farms():
    a, b = Config(), Config()
    a.profiles.active = b.profiles.active = "same"
    a.bot.history = "farm1/a.csv"
    b.bot.history = "farm2/a.csv"
    assert learner.capture_owner(a) != learner.capture_owner(b)


def test_cuda_required_even_for_forced_run(tmp_path, monkeypatch):
    monkeypatch.setattr(autotrain, "find_train_python", lambda: "python")
    monkeypatch.setattr(autotrain, "_probe_cuda", lambda *args, **kwargs: False)
    result = autotrain.run_cycle(dataset_dir=tmp_path, dry_run=False, force=True)
    assert not result["ok"] and "CUDA" in result["error"]


def test_failed_reply_does_not_repeat_input(monkeypatch):
    from farmbot.device import AdbDevice, DeviceError
    from test_device import FakeRunner

    device = AdbDevice("test", "adb", FakeRunner())
    device._size = (860, 672)
    device._touchscreen()
    calls = []

    def disconnect(*args, **kwargs):
        calls.append(args)
        raise DeviceError("closed by the adb server")

    monkeypatch.setattr(device, "shell", disconnect)
    with pytest.raises(DeviceError):
        device.tap_many([(10, 20)])
    assert len(calls) == 1 and "while" in calls[0][0]


def test_model_download_rejects_wrong_checksum(monkeypatch, tmp_path):
    import io
    from farmbot import tactical_vision as vision

    def opener(*_args):
        return SimpleNamespace(open=lambda *_a, **_kw: io.BytesIO(b"wrong"))

    monkeypatch.setattr(vision.urllib.request, "build_opener", opener)
    monkeypatch.setattr(vision, "_download_attempted", False)
    monkeypatch.setenv("COCFARM_MODELS_DIR", str(tmp_path))
    assert vision.ensure_model() is None
    assert not list(tmp_path.iterdir())


def test_farm_paths_concurrent_writers_and_reset(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    def farm(number):
        cfg = Config()
        cfg.home = tmp_path / str(number)
        cfg.bot.history = "logs/attacks.csv"
        path = learner.learner_path(cfg)
        assert path == cfg.home / "logs" / learner.LEARNER_FILE
        return learner.BattleLearner(path)

    a, b, other = farm(2), farm(2), farm(3)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda item: item.record_outcome("test", "balanced_th", stars=2), [a, b, other] * 5))
    assert a.summary()["total_episodes"] == 10
    b.reset()
    assert not a.summary()["total_episodes"]
    a.record_outcome("test", "balanced_th", stars=1)
    assert b.summary()["total_episodes"] == 1
    assert other.summary()["total_episodes"] == 5


def test_bad_plan_preserves_picks(tmp_path):
    from test_upgrades_mega import _FakeHub

    ctl = web_controller.WebController(_FakeHub(tmp_path))
    initial = ctl.set_thplan(1, 12, ["Cannon"], [])["plans"]
    assert initial["12"]["only"] == ["Cannon"]
    for bad in [None, False, "", "Cannon", ["unknown"], [4], {}]:
        with pytest.raises(web.ApiError) as exc:
            ctl.set_thplan(1, 12, bad, [])
        assert exc.value.status == 400
        with pytest.raises(web.ApiError):
            ctl.patch_config(1, {"upgrade.plans": {"12": {"only": [], "research_only": bad}}})
        assert ctl.get_thplans(1)["plans"] == initial
    assert ctl.set_thplan(1, 12, [], [])["plans"] == {}


def test_match_any_ignores_disabled_floors():
    from farmbot.tasks.search import Loot, is_worth_attacking

    c = Config().search
    c.match_any = c.dead_base_only = True
    c.min_gold = c.min_elixir = 800000
    c.min_dark = 0
    c.min_total_loot = 1500000
    c.dead_min_total = 200000
    assert not is_worth_attacking(Loot(0, 0, 0), c, is_dead=True)
    assert is_worth_attacking(Loot(200000, 0, 0), c, is_dead=True)
    c.dead_base_only = False
    c.min_gold = c.min_elixir = 0
    assert not is_worth_attacking(Loot(1, 1, 0), c)
    assert is_worth_attacking(Loot(750000, 750000, 0), c)
    c.min_total_loot = 0
    assert is_worth_attacking(Loot(1, 1, 0), c)


def test_outline_cache_owns_frame(monkeypatch):
    from farmbot import basescore, bot

    game = SimpleNamespace(screen=np.zeros((2, 2)))
    state = SimpleNamespace(game=game, config=Config(), _scout_cache=None)
    monkeypatch.setattr(basescore, "edge", lambda screen, zone: [screen.sum()])
    first = bot.Bot._scout_outline(state)
    assert state._scout_cache[0] is game.screen
    assert bot.Bot._scout_outline(state) is first
    game.screen = np.ones((2, 2))
    assert bot.Bot._scout_outline(state) == [4]


def test_uncertain_account_defers_round(make_game):
    from test_accounts import village
    from farmbot.bot import AccountPending, Bot

    game, _ = make_game(lambda d: village("Rex"))
    names = iter([None, "Rex"])
    bot = Bot(game, Config(), on_account=lambda *args: next(names))
    game.refresh()
    with pytest.raises(AccountPending):
        bot.check_account()
    assert bot._account is None
    assert bot.check_account() and bot._account == "Rex"


def test_incompatible_promotion_fails_before_training(tmp_path, monkeypatch):
    import sys
    from scripts import train_v4

    (tmp_path / "baseline.json").write_text(json.dumps({"classes": ["townhall"]}))
    (tmp_path / "classes.txt").write_text("townhall\nnew")
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(tmp_path / "data.yaml"),
                                      "--baseline-onnx", str(tmp_path / "baseline.onnx"), "--promote"])
    with pytest.raises(ValueError, match="identical baseline classes"):
        train_v4.main()


def test_reward_shift_cannot_hide_return_or_move_tap(make_game):
    from conftest import blank_screen, draw_button
    from farmbot.game import T

    def screen(device):
        frame = blank_screen()
        if not device.taps:
            draw_button(frame, T.RETURN_HOME, 500, 770)
        return frame

    game, device = make_game(screen)
    game.bar_shift, game.bar_top = ((448, 99),), 740
    game.during_wait = attack._reward_watch(game, Config())
    game.refresh()
    assert not game.find(T.RETURN_HOME)  # the reward removed part of the label
    attack.finish_battle(game, Config())
    assert not game.bar_shift and game.bar_top is None and game.during_wait is None
    (x, y), = device.taps
    assert 500 <= x <= 560 and 770 <= y <= 810
    assert game.clock() < 4 and not device.stopped


def test_live_bar_preserved_until_result(make_game):
    from conftest import blank_screen

    game, _ = make_game(lambda d: blank_screen())
    game.bar_shift, game.bar_top = ((448, 99),), 740
    view = game.refresh()
    assert not attack._result_visible(game)
    assert game.screen is view and game.bar_x(500, 780) == 599


@pytest.mark.parametrize("ability", [attack.fire_abilities_on_time, attack.fire_abilities_when_hurt])
def test_victory_interrupts_hero_wait(make_game, ability):
    from conftest import blank_screen, draw_button
    from farmbot.armybar import Card
    from farmbot.game import T

    frame = blank_screen()
    draw_button(frame, T.RETURN_HOME, 500, 770)
    game, device = make_game(lambda d: frame)
    game.bar_shift, game.bar_top = ((448, 99),), 740
    game.refresh()
    cfg = Config()
    cfg.attack.hero_ability_delay = 15
    assert ability(game, [Card(320, 410, 765, 870, "single", 100)], cfg)
    assert game.clock() < 1 and not device.taps


def test_transient_frame_after_missed_return_is_rechecked(make_game):
    from conftest import blank_screen, draw_button
    from farmbot.game import T

    looks = iter([True, False, True])

    def screenshot(device):
        frame = blank_screen()
        if len(device.taps) < 2 and next(looks, True):
            draw_button(frame, T.RETURN_HOME, 500, 770)
        return frame

    game, device = make_game(screenshot)
    assert attack.return_home(game) and len(device.taps) == 2


def test_latest_stream_frame_consumed_once_and_invalidated_by_tap(monkeypatch):
    from farmbot.device import AdbDevice

    reader = stream_capture.H264StreamReader("adb", [], "test", (4, 3))
    device = AdbDevice("test", server_port=0)
    device._stream = reader
    frame = np.ones((3, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(device, "_screencap", lambda: frame * 3)
    monkeypatch.setattr(device, "_adb", lambda *a, **kw: b"")
    reader._store_frame(frame)
    reader._store_frame(frame * 2)
    assert device.screenshot().min() == 2
    assert device.screenshot().min() == 3
    reader._store_frame(frame)
    device.tap(1, 2)
    assert device.screenshot().min() == 3


def test_watchdog_covers_midstream_freeze_and_restarts(monkeypatch):
    reader = stream_capture.H264StreamReader("adb", [], "test", (4, 3))
    monkeypatch.setattr(stream_capture, "STALL_GRACE_S", 0.01)
    monkeypatch.setattr(stream_capture, "STARTUP_GRACE_S", 0.01)
    for first_frame in [True, False]:
        killed = threading.Event()
        reader._procs = [SimpleNamespace(poll=lambda: None, terminate=killed.set, wait=lambda **kw: None)]
        reader._start_watchdog()
        if first_frame:
            reader._store_frame(np.zeros((3, 4, 3), dtype=np.uint8))
        assert killed.wait(3)
    assert reader.stats()["stalls"] == 2
    reader.close()


def test_chunked_pipe_drops_incomplete_final_frame(monkeypatch):
    import io

    class Pipe(io.BytesIO):
        def readinto(self, buf):
            return super().readinto(buf[:5])

    reader = stream_capture.H264StreamReader("adb", [], "test", (4, 3), ffmpeg_path="ffmpeg")
    outputs = iter([io.BytesIO(), Pipe(bytes([1] * 36 + [2] * 36 + [3] * 35))])
    monkeypatch.setattr(stream_capture.subprocess, "Popen",
                        lambda *args, **kw: SimpleNamespace(stdout=next(outputs), poll=lambda: 0))
    reader._run_ffmpeg_screenrecord(0)
    assert reader.stats()["frames"] == 2
    assert np.all(reader.latest(max_age=5) == 2)
    reader.close()


def test_builder_hall_opt_out_never_becomes_unrestricted():
    from farmbot.tasks.upgrade import _builder_picks

    cfg = Config().builder
    cfg.upgrade_hall = False
    assert "Builder Hall" not in _builder_picks(cfg)
    cfg.bob_rush = True
    assert "Builder Hall" not in _builder_picks(cfg)
    cfg.upgrade_only = ["Builder Hall"]
    assert _builder_picks(cfg) == ()


def test_th19_plan_roundtrip(tmp_path):
    from test_upgrades_mega import _FakeHub

    ctl = web_controller.WebController(_FakeHub(tmp_path))
    assert ctl.set_thplan(1, 19, ["Cannon"], [])["plans"]["19"]["only"] == ["Cannon"]
    with pytest.raises(web.ApiError):
        ctl.set_thplan(1, 20, [], [])


@pytest.mark.parametrize("recovered", [False, True])
def test_screencap_accounts_for_adb_latency_and_stream_recovery(monkeypatch, recovered):
    from farmbot.device import AdbDevice

    reader = stream_capture.H264StreamReader("adb", [], "test", (4, 3))
    device = AdbDevice("test", server_port=0)
    device._stream = reader
    clock = [10.]
    monkeypatch.setattr(stream_capture.time, "monotonic", lambda: clock[0])
    frame = np.ones((3, 4, 3), dtype=np.uint8)

    def slow_adb():
        clock[0] += .4
        if recovered:
            reader._store_frame(frame * 2)
        clock[0] += .05
        return frame

    monkeypatch.setattr(device, "_screencap", slow_adb)
    assert device.screenshot().min() == (2 if recovered else 1)
    assert device.frame_at == (10.4 if recovered else 10.)
    assert reader.latest() is None
