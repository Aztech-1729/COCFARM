"""The limit on open emulators (BlueStacks, LDPlayer and MuMu together): the queue, the bot's hand-off hook,
and the farm worker with stand-in emulators (nothing native is started)."""
import json
import queue
import threading
import time
from datetime import datetime
from types import SimpleNamespace

import pytest

from farmbot import bluestacks, claims, gui, instances
from farmbot import bot as botmodule
from farmbot.bluestacks import open_device_retrying
from farmbot.claims import claim, release
from farmbot.config import Config
from farmbot.device import DeviceError, NoAnswer


def eventually(check, seconds=3.0):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


# -- the queue ---------------------------------------------------------------
def test_queue_admits_up_to_the_limit_in_order_and_stop_cancels():
    farms, stop, pause = instances.FarmQueue(2), threading.Event(), threading.Event()
    assert farms.acquire(1, stop, pause) and farms.acquire(2, stop, pause)
    got = []
    third = threading.Thread(target=lambda: got.append(farms.acquire(3, stop, threading.Event())))
    third.start()
    eventually(lambda: farms.waiting == [3])
    assert not got and farms.should_yield(1)
    farms.release(1)
    third.join(2)
    assert got == [True] and farms.active == {2, 3}
    stop4 = threading.Event()
    fourth = threading.Thread(target=lambda: got.append(farms.acquire(4, stop4, threading.Event())))
    fourth.start()
    eventually(lambda: farms.waiting == [4])
    stop4.set()
    fourth.join(2)
    assert got == [True, False] and farms.waiting == [] and farms.active == {2, 3}


def test_paused_waiter_lets_the_next_go_and_does_not_force_a_hand_off():
    farms, stop = instances.FarmQueue(1), threading.Event()
    assert farms.acquire(1, stop, threading.Event())
    paused, got = threading.Event(), []
    paused.set()
    t2 = threading.Thread(target=lambda: got.append((2, farms.acquire(2, stop, paused))))
    t2.start()
    eventually(lambda: farms.waiting == [2])
    assert not farms.should_yield(1)  # (only a paused farm waits)
    t3 = threading.Thread(target=lambda: got.append((3, farms.acquire(3, stop, threading.Event()))))
    t3.start()
    eventually(lambda: farms.waiting == [2, 3])
    farms.release(1)
    eventually(lambda: (3, True) in got)
    assert farms.active == {3} and farms.waiting == [2]
    paused.clear()
    farms.release(3)
    t2.join(2)
    assert (2, True) in got
    t3.join(2)


def test_raising_the_limit_admits_and_lowering_keeps_the_open_ones():
    farms, stop = instances.FarmQueue(1), threading.Event()
    assert farms.acquire(1, stop, threading.Event())
    got = []
    t = threading.Thread(target=lambda: got.append(farms.acquire(2, stop, threading.Event())))
    t.start()
    eventually(lambda: farms.waiting == [2])
    farms.set_limit(2)
    t.join(2)
    assert got == [True]
    farms.set_limit(1)
    assert farms.active == {1, 2} and farms.should_yield(1)


def test_no_limit_lets_everyone_in():
    farms, stop = instances.FarmQueue(0), threading.Event()
    assert all(farms.acquire(n, stop, threading.Event()) for n in range(1, 13))
    assert not farms.should_yield(1)


def test_limit_is_saved_beside_the_farms(tmp_path):
    assert instances.active_limit(tmp_path) == 0
    instances.save_active_limit(3, tmp_path)
    assert instances.active_limit(tmp_path) == 3
    (tmp_path / instances.FOLDER / "limit.json").write_text('"junk"', encoding="utf-8")
    assert instances.active_limit(tmp_path) == 0


# -- the bot's hook ----------------------------------------------------------
def make_bot(monkeypatch, attacks=2):
    bot = botmodule.Bot.__new__(botmodule.Bot)
    bot.config = Config()
    bot.config.bot.max_attacks = attacks
    bot.game = SimpleNamespace(device=None)
    bot.attacks, bot.gained, bot.errors = 0, None, 0
    bot._now = datetime.now
    bot._maintenance_since, bot.left_until, bot.storage_full = None, None, False
    for name in ["_check_display", "_log_device", "checkpoint", "_deploy_alert", "_progress_update",
                 "take_break", "status", "_rest_after_round", "_round_over", "_settle_attack",
                 "_save_error_screen", "_extra_failed"]:
        setattr(bot, name, lambda *args: None)
    bot.pause_reason = lambda: None
    bot.playing = lambda: "home"
    bot.session_fields = dict
    bot._diagnostics = lambda: ""
    bot.notifier = SimpleNamespace(send=lambda *a, **k: None, alert=lambda *a, **k: None)
    monkeypatch.setattr(botmodule.language, "warn_once", lambda *a: None)
    return bot


def test_hand_off_after_each_round_but_the_last(monkeypatch):
    bot = make_bot(monkeypatch)
    seen = []

    def cycle():
        seen.append("round")
        bot.attacks += 1
        return True
    bot.cycle = cycle
    bot._hand_off = lambda seconds: seen.append(("hand_off", seconds)) or False
    bot.run()
    assert seen == ["round", ("hand_off", 0), "round"]


def test_long_wait_uses_the_hand_off_or_rests():
    bot = botmodule.Bot.__new__(botmodule.Bot)
    seen = []
    bot._rest = lambda s: seen.append(("rest", s))
    bot._hand_off = lambda s: seen.append(("hand_off", s)) or True
    bot._wait_offline(600)
    bot._hand_off = lambda s: False
    bot._wait_offline(30)
    bot._hand_off = None
    bot._wait_offline(5)
    assert seen == [("hand_off", 600), ("rest", 30), ("rest", 5)]


# -- the farm worker, with stand-in emulators --------------------------------
@pytest.fixture
def world(monkeypatch):
    w = SimpleNamespace(open=set(), most=0, opened=[], closed=[], gate=threading.Event(), threads=[])

    def open_device(cfg, *a, **k):
        w.open.add(cfg.bluestacks_instance)
        w.opened.append(cfg.bluestacks_instance)
        w.most = max(w.most, len(w.open))
        return object()

    def close(cfg, *a, only_instance=False, **k):
        assert only_instance  # never every BlueStacks window
        w.closed.append(cfg.bluestacks_instance)
        w.open.discard(cfg.bluestacks_instance)

    monkeypatch.setattr(bluestacks, "open_device_retrying", open_device)
    monkeypatch.setattr(bluestacks, "close_emulator", close)
    monkeypatch.setattr(bluestacks, "players", lambda **kwargs: [])
    monkeypatch.setattr(claims, "claim", lambda *a: None)
    monkeypatch.setattr(claims, "release", lambda *a: None)
    monkeypatch.setattr("farmbot.vision.TemplateLibrary", lambda *a: None)
    monkeypatch.setattr("farmbot.vision.Vision", lambda *a: None)

    class Game:
        def __init__(self, device, vision, stop_event, **k):
            self.device, self.stop_event, self.screen = device, stop_event, None
    monkeypatch.setattr("farmbot.game.Game", Game)

    class Bot:
        """Two rounds, a hand-off after the first (as Bot.run does)."""
        def __init__(self, game, config, hand_off=None, **k):
            self.game, self.config, self.hand_off = game, config, hand_off
            self.rounds = 0
            self.left_until = None

        def _check_display(self): pass
        def ensure_game_running(self): pass
        def pause_reason(self): return None
        def use_device(self, device): self.game.device = device

        def run(self):
            while not w.gate.is_set() and not self.game.stop_event.is_set():
                time.sleep(0.005)
            for _ in range(2):
                self.rounds += 1
                if self.rounds == 1:
                    self.hand_off(0)
    monkeypatch.setattr("farmbot.bot.Bot", Bot)
    yield w
    w.gate.set()
    for stop, thread in w.threads:
        stop.set()
        thread.join(3)
    for table in (instances.active, instances.hooks, instances.accounts_playing):
        table.clear()
    instances.connected.clear()


def worker(world, n, hub, mode="bluestacks", launch=True):
    config = Config()
    config.device.mode = mode
    config.device.bluestacks_instance = f"instance-{n}"
    config.device.launch_emulator = launch
    stop = threading.Event()
    window = SimpleNamespace(farm=n, hub=hub, config=config, separate=False, events=queue.Queue(),
                             pause_event=threading.Event(), reread_switch_list=threading.Event(),
                             read_army=set(), _account_from_bot=lambda *a: None,
                             village_file=lambda *a: None, _wait_to_restart=lambda *a: False)
    thread = threading.Thread(target=gui.FarmbotWindow._run_bot, args=(window, stop))
    world.threads.append((stop, thread))
    thread.start()
    return thread


def test_four_farms_take_turns_two_at_a_time(world, monkeypatch):
    checks = []

    def players(*, strict):
        checks.append(strict)
        return []

    monkeypatch.setattr(bluestacks, "players", players)
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(2))
    threads = [worker(world, n, hub) for n in range(1, 5)]
    eventually(lambda: len(hub.farm_queue.waiting) == 2 and len(world.open) == 2)
    world.gate.set()
    for t in threads:
        t.join(5)
        assert not t.is_alive()
    assert world.most == 2
    assert not world.open and not hub.farm_queue.active
    assert sorted(set(world.opened)) == [f"instance-{n}" for n in range(1, 5)]
    assert checks == [True]  # a clean reopen does not rescan during each handoff


@pytest.mark.parametrize("handoff", [True, False], ids=["round-handoff", "worker-exit"])
def test_five_farms_wait_for_real_exit_at_cap_three(world, monkeypatch, handoff):
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(3))
    original_close = bluestacks.close_emulator

    def close(cfg, *args, **kwargs):
        if cfg.bluestacks_instance == "instance-1" and "instance-1" in world.open:
            raise DeviceError("Could not confirm the emulator closed")
        original_close(cfg, *args, **kwargs)

    def run(bot):
        if bot.config.device.bluestacks_instance == "instance-1":
            world.gate.wait(15)
            if handoff:
                bot.hand_off(0)
        else:
            bot.game.stop_event.wait(15)

    monkeypatch.setattr(bluestacks, "close_emulator", close)
    monkeypatch.setattr(bluestacks, "emulator_closed", lambda cfg: cfg.bluestacks_instance not in world.open,
                        raising=False)
    monkeypatch.setattr("farmbot.bot.Bot.run", run)
    first, _, _ = worker_window(world, 1, hub)
    _, stop2, _ = worker_window(world, 2, hub)
    worker_window(world, 3, hub)
    eventually(lambda: len(world.open) == 3)
    for n in (4, 5):
        worker_window(world, n, hub)
        eventually(lambda: n in hub.farm_queue.waiting)
    try:
        world.gate.set()
        eventually(lambda: "Close BlueStacks instance-1" in statuses(first)
                   or "instance-4" in world.open)
        assert world.open == {"instance-1", "instance-2", "instance-3"}
        assert hub.farm_queue.active == {1, 2, 3}
        world.open.remove("instance-1")
        eventually(lambda: "instance-4" in world.open)
        assert "instance-5" not in world.open
        stop2.set()
        eventually(lambda: "instance-5" in world.open)
        assert world.most == 3
    finally:
        world.open.discard("instance-1")


def test_reopened_controller_waits_for_unowned_bluestacks_players(world, monkeypatch, tmp_path):
    monkeypatch.setattr(claims, "FOLDER", tmp_path)
    monkeypatch.setattr(claims, "_alive", lambda pid: False)
    monkeypatch.setattr(claims, "_started", lambda pid: None)
    monkeypatch.setattr(claims, "claim", claim)
    monkeypatch.setattr(claims, "release", release)
    monkeypatch.setattr(bluestacks, "_owned_players", {})
    name = claims.account_name("ExampleFarm")
    assert claim(name, 1, pid=12345) is None
    stale = next(tmp_path.glob("*.json"))
    assert json.loads(stale.read_text())["pid"] == 12345
    assert not claims._holder(json.loads(stale.read_text()), 56789)

    survivors = [(200, "instance-1"), (201, "")]
    seen = []
    unavailable = threading.Event()

    def players(*, strict):
        assert strict
        snapshot = survivors.copy()
        failed = unavailable.is_set()
        seen.append((tuple(snapshot), failed))
        if failed:
            raise DeviceError("Could not read the BlueStacks player inventory")
        return snapshot

    monkeypatch.setattr(bluestacks, "players", players)
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(3))
    workers = [worker_window(world, 1, hub)]
    eventually(lambda: hub.farm_queue.waiting or world.open)
    workers.extend(worker_window(world, n, hub) for n in range(2, 6))
    notices = []
    first, _, _ = workers[0]
    eventually(lambda: notices.extend(statuses(first)) or "Close BlueStacks" in notices or world.open)
    assert world.open == set()
    assert hub.farm_queue.active == set()
    assert "Close BlueStacks" in notices
    assert not world.closed and json.loads(stale.read_text())["pid"] == 12345

    del survivors[1:]
    eventually(lambda: (((200, "instance-1"),), False) in seen)
    assert not world.open and not world.closed
    unavailable.set()
    survivors.clear()
    eventually(lambda: ((), True) in seen)
    assert not world.open and not world.closed
    unavailable.clear()
    eventually(lambda: len(world.open) == 3 and len(hub.farm_queue.waiting) == 2)
    world.gate.set()
    for _, _, thread in workers:
        thread.join(5)
        assert not thread.is_alive()
    assert set(world.opened) == {f"instance-{n}" for n in range(1, 6)}
    assert world.most == 3 and not world.open and not hub.farm_queue.active


def test_stop_during_restart_reconciliation_never_opens_a_player(world, monkeypatch):
    probing, finish_probe = threading.Event(), threading.Event()

    def players(*, strict):
        probing.set()
        assert finish_probe.wait(3)
        return []

    monkeypatch.setattr(bluestacks, "players", players)
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(3))
    _, stop, thread = worker_window(world, 1, hub)
    change_limit = threading.Thread(target=hub.farm_queue.set_limit, args=(2,))
    try:
        assert probing.wait(3)
        stop.set()
        change_limit.start()
        change_limit.join(1)
        assert not change_limit.is_alive()
    finally:
        finish_probe.set()
    thread.join(3)
    assert not thread.is_alive()
    assert not world.opened and not world.closed and not hub.farm_queue.active


def test_editing_the_binding_does_not_move_a_running_turn(world, monkeypatch):
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(1))
    acquired, released = [], []
    monkeypatch.setattr(claims, "claim", lambda name, farm: acquired.append((farm, name)))
    monkeypatch.setattr(claims, "release", released.append)
    first, _, first_thread = worker_window(world, 1, hub)
    eventually(lambda: "instance-1" in world.open)
    second = worker(world, 2, hub)
    eventually(lambda: 2 in hub.farm_queue.waiting)

    first.config.device.bluestacks_instance = "idle-instance"
    world.gate.set()
    for thread in (first_thread, second):
        thread.join(3)
        assert not thread.is_alive()

    assert world.closed[0] == "instance-1"
    assert world.opened.count("instance-1") == 2
    assert set(world.opened) == {"instance-1", "instance-2"}
    assert world.most == 1 and not world.open
    first_claim = acquired[0][1]
    assert first_claim.endswith("instance-1") and first_claim in released


@pytest.mark.parametrize("startup_timeout", [True, False], ids=["startup-retry", "watchdog"])
def test_capped_bluestacks_recovery_requires_verified_close(world, monkeypatch, startup_timeout):
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(1))
    opened, close_modes = [], []
    original_close = bluestacks.close_emulator
    original_init = botmodule.Bot.__init__

    def open_device(cfg, *, sleep):
        opened.append(cfg.bluestacks_instance)
        if startup_timeout and len(opened) == 1:
            raise NoAnswer("The emulator has not answered")
        return object()

    def close(cfg, *args, only_instance=False):
        close_modes.append(only_instance)
        if len(close_modes) == 1:
            if only_instance:
                raise DeviceError("Could not confirm BlueStacks exited")
            return
        original_close(cfg, *args, only_instance=only_instance)

    def retry(cfg, *args, closer=close):
        return open_device_retrying(cfg, lambda _: None, opener=open_device, closer=closer)

    def init(bot, *args, reopen_device, **kwargs):
        original_init(bot, *args, **kwargs)
        bot.reopen_device = reopen_device

    monkeypatch.setattr(bluestacks, "open_device_retrying", retry)
    monkeypatch.setattr(bluestacks, "close_emulator", close)
    monkeypatch.setattr(bluestacks, "mute", lambda device: None)
    monkeypatch.setattr(botmodule.Bot, "__init__", init)
    monkeypatch.setattr(botmodule.Bot, "run", lambda bot: bot.reopen_device() if not startup_timeout else None)

    thread = worker(world, 1, hub)
    thread.join(3)
    assert not thread.is_alive()
    assert close_modes == [True, True]
    assert opened == ["instance-1"]
    assert not hub.farm_queue.active


def test_no_limit_leaves_the_emulator_open_as_before(world, monkeypatch):
    def unavailable(**kwargs):
        pytest.fail("An uncapped worker must skip the startup inventory")

    monkeypatch.setattr(bluestacks, "players", unavailable)
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(0))
    world.gate.set()
    worker(world, 1, hub).join(3)
    assert world.opened == ["instance-1"] and not world.closed


def test_mixed_emulators_share_the_limit(world):
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(2))
    modes = ["bluestacks", "ldplayer", "mumu", "mumu"]
    threads = [worker(world, n, hub, mode=mode) for n, mode in enumerate(modes, 1)]
    eventually(lambda: len(hub.farm_queue.waiting) == 2 and len(world.open) == 2)
    world.gate.set()
    for t in threads:
        t.join(5)
        assert not t.is_alive()
    assert world.most == 2 and not world.open
    assert sorted(set(world.opened)) == [f"instance-{n}" for n in range(1, 5)]


def test_non_bluestacks_queue_does_not_need_bluestacks_inventory(world, monkeypatch):
    checks = []

    def unavailable(*, strict):
        checks.append(strict)
        raise DeviceError("Could not read the BlueStacks player inventory")

    monkeypatch.setattr(bluestacks, "players", unavailable)
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(1))
    threads = [worker(world, n, hub, mode) for n, mode in enumerate(("ldplayer", "mumu"), 1)]
    eventually(lambda: len(world.open) == 1 and len(hub.farm_queue.waiting) == 1)
    world.gate.set()
    for thread in threads:
        thread.join(3)
        assert not thread.is_alive()
    assert not checks and world.most == 1 and not world.open
    assert set(world.opened) == {"instance-1", "instance-2"}


def test_farms_the_limit_cant_close_are_not_queued(world):
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(1))
    world.gate.set()
    a = worker(world, 1, hub, launch=False)  # an emulator you open yourself
    b = worker(world, 2, hub, mode="manual")  # a phone or emulator by its ADB address
    a.join(3), b.join(3)
    assert not world.closed and not hub.farm_queue.active


def statuses(thread_window):
    out = []
    while not thread_window.events.empty():
        kind, data = thread_window.events.get()
        if kind == "status":
            out.append(data)
    return out


def worker_window(world, n, hub, run=None):
    """worker(), keeping the window: Pause and the status lines."""
    config = Config()
    config.device.mode = "bluestacks"
    config.device.bluestacks_instance = f"instance-{n}"
    config.device.launch_emulator = True
    stop = threading.Event()
    window = SimpleNamespace(farm=n, hub=hub, config=config, separate=False, events=queue.Queue(),
                             pause_event=threading.Event(), reread_switch_list=threading.Event(),
                             read_army=set(), _account_from_bot=lambda *a: None,
                             village_file=lambda *a: None, _wait_to_restart=lambda *a: False)
    thread = threading.Thread(target=gui.FarmbotWindow._run_bot, args=(window, stop))
    world.threads.append((stop, thread))
    thread.start()
    return window, stop, thread


def test_pause_while_queued_says_paused_so_stop_can_switch_it_off(world):
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(1))
    worker_window(world, 1, hub)
    eventually(lambda: world.open == {"instance-1"})
    window, stop, thread = worker_window(world, 2, hub)
    eventually(lambda: hub.farm_queue.waiting == [2])
    window.pause_event.set()  # what Switch off does first
    seen = []
    eventually(lambda: seen.extend(statuses(window)) or any(s.startswith("Paused by you") for s in seen))
    stop.set()  # what Switch off does on hearing it
    thread.join(3)
    assert not thread.is_alive() and "instance-2" not in world.opened


def test_pause_during_a_long_wait_says_paused_and_stop_frees_the_slot(world, monkeypatch):
    def run(bot):
        bot.hand_off(600)  # a break: the emulator closes meanwhile
    monkeypatch.setattr("farmbot.bot.Bot.run", run)
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(1))
    window, stop, thread = worker_window(world, 1, hub)
    eventually(lambda: world.closed == ["instance-1"])
    assert not hub.farm_queue.active  # another farm could play now
    window.pause_event.set()
    seen = []
    eventually(lambda: seen.extend(statuses(window)) or any(s.startswith("Paused by you") for s in seen))
    stop.set()
    thread.join(3)
    assert not thread.is_alive() and not world.open and world.opened == ["instance-1"]


def test_stop_while_a_close_is_unconfirmed_still_ends_the_farm(world, monkeypatch):
    """A player that can't be confirmed closed (another BlueStacks window
    whose command line Windows hides) keeps the slot, but Stop still ends
    the farm instead of leaving its worker waiting for ever."""
    hub = SimpleNamespace(farm_queue=instances.FarmQueue(1))

    def close(cfg, *args, **kwargs):
        raise DeviceError("Could not confirm BlueStacks instance closed")

    monkeypatch.setattr(bluestacks, "close_emulator", close)
    monkeypatch.setattr(bluestacks, "emulator_closed", lambda cfg: False, raising=False)
    window, stop, thread = worker_window(world, 1, hub)
    eventually(lambda: "instance-1" in world.open)
    stop.set()
    thread.join(5)
    assert not thread.is_alive()
    assert not hub.farm_queue.active
