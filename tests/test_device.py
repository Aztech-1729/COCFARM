"""Quick taps: the touchscreen is found and taps are written into it."""

import struct

from farmbot.device import AdbDevice, DeviceError, TouchScreen, parse_touchscreen, touch_events

GETEVENT = """\
add device 1: /dev/input/event6
  name:     "Android Power Button"
add device 2: /dev/input/event2
  name:     "AT Translated Set 2 keyboard"
  events:
    KEY (0001): 0029  002a  002b  0035  0036  0037
add device 3: /dev/input/event4
  name:     "BlueStacks Virtual Touch"
  events:
    ABS (0003): 0035  : value 0, min 0, max 32767, fuzz 0, flat 0, resolution 0
                0036  : value 0, min 0, max 16383, fuzz 0, flat 0, resolution 0
"""


def test_finds_the_touchscreen_not_the_keyboard():
    assert parse_touchscreen(GETEVENT) == TouchScreen("/dev/input/event4", 32767, 16383)
    assert parse_touchscreen("add device 1: /dev/input/event0\n  name: \"Power Button\"\n") is None


def test_touch_events_scale_points_to_the_device_range():
    touch = TouchScreen("/dev/input/event4", 32767, 32767)
    data = touch_events([(0, 0), (859, 671)], (860, 672), touch)
    events = [struct.unpack("<qqHHi", data[i:i + 24])[2:] for i in range(0, len(data), 24)]
    assert len(events) == 12  # six per tap, so every tap is one fixed-size block
    assert events[:6] == [(3, 0x35, 0), (3, 0x36, 0), (0, 2, 0), (0, 0, 0), (0, 2, 0), (0, 0, 0)]
    assert events[6:8] == [(3, 0x35, 32767), (3, 0x36, 32767)]


class FakeRunner:
    def __init__(self, getevent=GETEVENT, fail_push=False):
        self.calls, self.getevent, self.fail_push = [], getevent, fail_push

    def __call__(self, cmd):
        args = cmd[3:]
        self.calls.append(args)
        if args[:2] == ["shell", "getevent"]:
            return self.getevent.encode()
        if args[:2] == ["shell", "getprop"]:
            return b"x86_64\n"
        if args[0] == "push" and self.fail_push:
            raise DeviceError("push refused")
        return b""


def test_tap_many_writes_one_burst_into_the_touchscreen():
    runner = FakeRunner()
    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device._size = (860, 672)
    device.tap_many([(10, 20), (30, 40), (50, 60)])
    pushes = [c for c in runner.calls if c[0] == "push"]
    shells = [c for c in runner.calls if c[0] == "shell" and "while" in c[1]]
    assert len(pushes) == 1 and len(shells) == 1
    assert "-lt 3" in shells[0][1] and "of=/dev/input/event4 bs=144" in shells[0][1]


def test_without_dd_taps_are_written_with_tail_and_head():
    # Android 14's toybox has no dd ("dd: no such tool").
    runner = FakeRunner()

    def no_dd(cmd):
        if cmd[3:5] == ["shell", "echo | dd of=/dev/null 2>&1; true"]:
            return b"dd: no such tool\n"
        return runner(cmd)

    device = AdbDevice("127.0.0.1:5555", "adb", no_dd)
    device._size = (860, 672)
    device.tap_many([(10, 20), (30, 40)])
    burst = next(c for c in runner.calls if c[0] == "shell" and "while" in c[1])[1]
    assert "dd if=" not in burst
    assert "tail -c +$((i*144+1)) /data/local/tmp/farmbot_taps | head -c 144 > /dev/input/event4" in burst
    assert device.zoom_out()
    pinch = runner.calls[-1][1]
    assert "dd if=" not in pinch and "head -c" in pinch
    assert "cat /data/local/tmp/farmbot_release > /dev/input/event4" in pinch


def test_tap_many_falls_back_to_input_tap():
    runner = FakeRunner(getevent="")  # no touchscreen found
    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device._size = (860, 672)
    device.tap_many([(10, 20), (30, 40)], pause=0.1)
    assert runner.calls[-1] == ["shell", "input tap 10 20; sleep 0.10; input tap 30 40"]

    runner = FakeRunner(fail_push=True)  # found, but writing to it fails: fall back for good
    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device._size = (860, 672)
    device.tap_many([(1, 2)])
    device.tap_many([(3, 4)])
    assert runner.calls[-1] == ["shell", "input tap 3 4"]
    assert sum(c[0] == "push" for c in runner.calls) == 1


def test_a_touchscreen_look_that_failed_is_tried_again_later(monkeypatch):
    # One shell call that failed as the emulator started (not "none there")
    # used to mean no fast taps and no pinch for the rest of the session.
    import farmbot.device as device_module

    now = [100.0]
    monkeypatch.setattr(device_module.time, "monotonic", lambda: now[0])
    runner = FakeRunner()
    failing = [True]

    def flaky(cmd):
        if cmd[3:5] == ["shell", "getevent"] and failing:
            failing.pop()
            raise DeviceError("protocol fault (no status)")
        return runner(cmd)

    device = AdbDevice("127.0.0.1:5555", "adb", flaky)
    device._size = (860, 672)
    assert device._touchscreen() is None
    assert device._touchscreen() is None  # (not looked for again at once)
    assert not any(c[:2] == ["shell", "getevent"] for c in runner.calls)
    now[0] += device_module.TOUCH_LOOK_AGAIN
    assert device._touchscreen() == TouchScreen("/dev/input/event4", 32767, 16383)


def test_a_device_with_no_touchscreen_is_not_looked_at_again(monkeypatch):
    import farmbot.device as device_module

    now = [100.0]
    monkeypatch.setattr(device_module.time, "monotonic", lambda: now[0])
    runner = FakeRunner(getevent="")
    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device._size = (860, 672)
    assert device._touchscreen() is None
    now[0] += 10 * device_module.TOUCH_LOOK_AGAIN
    assert device._touchscreen() is None
    assert sum(c[:2] == ["shell", "getevent"] for c in runner.calls) == 1


def test_pinch_moves_two_fingers_together_then_lifts_them():
    import struct

    from farmbot.device import TouchScreen, pinch_events

    touch = TouchScreen("/dev/input/event4", 32767, 32767)
    frames, release = pinch_events((500, 300), 300, 50, 4, (1000, 600), touch)
    events = [struct.unpack("<qqHHi", frames[i:i + 24]) for i in range(0, len(frames), 24)]
    assert len(events) == 5 * 7  # per frame: two fingers (x, y, mt-sync) and a sync
    xs = [e[4] for e in events if e[3] == 0x35]
    first, last = xs[:2], xs[-2:]
    assert abs(first[1] - first[0]) > abs(last[1] - last[0])  # closer together: zooms out
    assert len(release) == 2 * 24


def test_game_installed_is_read_from_the_package_list():
    from farmbot import gamecheck

    class Shell:
        def __init__(self, out):
            self.out = out

        def shell(self, *args):
            return self.out

    assert gamecheck.installed(Shell("package:com.supercell.clashofclans\n"), "com.supercell.clashofclans")
    assert not gamecheck.installed(Shell(""), "com.supercell.clashofclans")
    assert not gamecheck.installed(Shell("package:com.supercell.clashofclans.beta\n"), "com.supercell.clashofclans")


def test_a_dropped_connection_is_reconnected_once():
    from farmbot.device import AdbDevice, DeviceError

    calls = []

    def runner(cmd):
        calls.append(cmd[1:])
        if cmd[1] == "connect":
            return b"connected to 127.0.0.1:5555"
        if len(calls) == 1:
            raise DeviceError("adb failed (1): error: device '127.0.0.1:5555' not found")
        return b"ok"

    device = AdbDevice("127.0.0.1:5555", runner=runner)
    assert device.shell("echo", "ok") == "ok"
    assert [c[0] for c in calls] == ["-s", "connect", "-s"]


def test_an_offline_device_is_disconnected_before_reconnecting():
    """adb keeps a connection it thinks is offline ("already connected"):
    reconnecting without disconnecting never gets it back (MuMu, after boot)."""
    from farmbot.device import AdbDevice, DeviceError

    calls = []

    def runner(cmd):
        calls.append(cmd[1:])
        if cmd[1] == "connect":
            return b"already connected to 127.0.0.1:16384"
        if cmd[1] == "disconnect":
            return b"disconnected 127.0.0.1:16384"
        if len(calls) == 1:
            raise DeviceError("adb failed (1): adb.exe: device offline")
        return b"1"

    device = AdbDevice("127.0.0.1:16384", runner=runner)
    assert device.shell("getprop", "sys.boot_completed") == "1"
    assert [c[0] for c in calls] == ["-s", "disconnect", "connect", "-s"]


def test_start_app_uses_am_start_on_the_launcher_activity():
    calls = []

    def runner(cmd):
        line = " ".join(cmd)
        calls.append(line)
        if "resolve-activity" in line:
            return b"priority=0 preferredOrder=0\ncom.supercell.clashofclans/com.supercell.titan.GameApp\n"
        return b""

    AdbDevice("emulator-5554", "adb", runner).start_app("com.supercell.clashofclans")
    assert calls[-1].endswith("am start -n com.supercell.clashofclans/com.supercell.titan.GameApp")
    assert not any("monkey" in c for c in calls)  # LDPlayer's Android has no monkey


def test_cocfarm_uses_its_own_adb_server(monkeypatch):
    # Another emulator's adb (another version) restarts the shared server on
    # 5037 and drops every connection: COCFARM's server is on a port of its own.
    import farmbot.device
    from farmbot.device import AdbDevice

    monkeypatch.setattr(farmbot.device, "SERVER_PORT", 15037)
    calls = []

    def runner(cmd):
        calls.append(cmd)
        return b"connected to 127.0.0.1:5555"

    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device.connect()
    device.tap(1, 2)
    assert calls[0] == ["adb", "-P", "15037", "connect", "127.0.0.1:5555"]
    assert calls[1][:5] == ["adb", "-P", "15037", "-s", "127.0.0.1:5555"]


def test_an_emulator_serial_is_waited_for_after_a_drop(monkeypatch):
    # "emulator-5554" comes back by itself once the adb server finds the emulator again.
    import farmbot.device
    from farmbot.device import AdbDevice, DeviceError

    monkeypatch.setattr(farmbot.device.time, "sleep", lambda s: None)
    calls = []

    def runner(cmd):
        calls.append(cmd)
        if len(calls) == 1:
            raise DeviceError("adb failed (4294967295): error: device 'emulator-5554' not found")
        return b"ok"

    assert AdbDevice("emulator-5554", "adb", runner).shell("echo", "ok") == "ok"
    assert len(calls) == 2



def test_start_app_says_when_the_game_isnt_installed():
    # (Every emulator's Android, 9 to 15, answers an empty pm list with exit 0.)
    # An empty instance: no launcher activity and no package. monkey would only
    # fail with a Java stack trace (status=-4), so say it plainly instead.
    import pytest
    from farmbot.device import GameNotInstalled

    calls = []

    def runner(cmd):
        line = " ".join(cmd)
        calls.append(line)
        if "pm list packages" in line:
            return b"package:com.supercell.clashofclans.beta\n"  # a different package: not the game
        return b"No activity found\n" if "resolve-activity" in line else b""

    with pytest.raises(GameNotInstalled, match="isn't installed"):
        AdbDevice("emulator-5554", "adb", runner).start_app("com.supercell.clashofclans")
    assert not any("monkey" in c for c in calls)


def test_start_app_falls_back_to_monkey_when_the_game_is_there():
    calls = []

    def runner(cmd):
        line = " ".join(cmd)
        calls.append(line)
        if "pm list packages" in line:  # (a prefix match: another package's name may start the same)
            return b"package:com.supercell.clashofclans\npackage:com.supercell.clashofclans.beta\n"
        return b"No activity found\n" if "resolve-activity" in line else b""

    AdbDevice("emulator-5554", "adb", runner).start_app("com.supercell.clashofclans")
    assert "monkey -p com.supercell.clashofclans" in calls[-1]



def test_switching_off_fast_taps_keeps_the_pinch_and_curved_swipes():
    # A battle left zoomed in refuses every tap, which switches the fast taps
    # off; until 1.5.4 that switched the pinch off too, for the whole session,
    # so no view was ever zoomed out again.
    runner = FakeRunner()
    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device._size = (860, 672)
    device.tap_many([(10, 20)])
    assert device.stop_fast_taps() and not device.stop_fast_taps()  # (said once)
    device.tap_many([(10, 20), (30, 40)])
    assert runner.calls[-1] == ["shell", "input tap 10 20; input tap 30 40"]
    assert device.zoom_out() and "cat /data/local/tmp/farmbot_release > /dev/input/event4" in runner.calls[-1][1]
    assert device.drag([(100, 100), (200, 120), (300, 100)], 300)


def test_a_tap_burst_that_fails_to_write_keeps_the_pinch():
    # The other way the fast taps go off: writing the burst failed once (a
    # push refused). Taps go by input tap after; the pinch is still tried.
    runner = FakeRunner(fail_push=True)
    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device._size = (860, 672)
    device.tap_many([(10, 20)])
    assert runner.calls[-1] == ["shell", "input tap 10 20"]
    runner.fail_push = False
    device.tap_many([(30, 40)])
    assert runner.calls[-1] == ["shell", "input tap 30 40"]  # (no burst tried again)
    assert device.zoom_out() and "> /dev/input/event4" in runner.calls[-1][1]


def test_a_dropped_connection_falls_back_for_that_burst_only(monkeypatch):
    monkeypatch.setattr("farmbot.device.time.sleep", lambda _: None)
    restarts = []
    # 30 Nov: the connection dropped once in a battle's first wave; every
    # later deploy of the session went by input tap, three times slower.
    runner = FakeRunner()
    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    device._size = (860, 672)
    real = runner.__call__
    drops = {"left": 3}  # original upload, reconnect, server restart
    device._restart_adb_server = lambda: restarts.append(True)

    def dropping(cmd):
        if cmd[3] == "push" and drops["left"]:
            drops["left"] -= 1
            raise DeviceError("adb failed: closed by the adb server")
        return real(cmd)

    device._run = dropping
    device.connect = lambda afresh=False: None
    device.tap_many([(10, 20)])
    assert restarts == [True]
    assert runner.calls[-1] == ["shell", "input tap 10 20"]
    device.tap_many([(30, 40)])
    assert "while" in runner.calls[-1][1]  # (written to the touchscreen again)


def test_no_fast_taps_to_switch_off_without_a_touchscreen():
    device = AdbDevice("127.0.0.1:5555", "adb", FakeRunner(getevent=""))
    device._size = (860, 672)
    device.tap_many([(10, 20)])
    assert not device.stop_fast_taps() and not device.zoom_out()


def test_adb_timeout_reconnects_afresh_for_reads_only(monkeypatch):
    import struct
    import pytest
    monkeypatch.setattr("farmbot.device.time.sleep", lambda *_: None)
    calls = {"n": 0}
    raw = struct.pack("<III", 4, 2, 1) + bytes(4 * 2 * 4)

    def runner(cmd):
        calls["n"] += 1
        if calls["n"] == 1:
            raise DeviceError("adb timed out: exec:screencap")
        return raw

    device = AdbDevice("127.0.0.1:5555", "adb", runner)
    reconnected = []
    device.connect = lambda afresh=False: reconnected.append(afresh)
    img = device.screenshot()
    assert img.shape == (2, 4, 3)
    assert reconnected == [True]

    # Taps/commands with retry=False must never replay on timeout
    def failing_tap(cmd):
        raise DeviceError("adb timed out: shell:input tap 10 20")

    device2 = AdbDevice("127.0.0.1:5555", "adb", failing_tap)
    reconnected2 = []
    device2.connect = lambda afresh=False: reconnected2.append(afresh)
    with pytest.raises(DeviceError, match="timed out"):
        device2.shell("input", "tap", "10", "20", retry=False)
    assert reconnected2 == []


def test_a_touchscreen_that_isnt_an_input_event_node_is_never_written_to():
    # (the path comes from the device and lands in shell commands)
    odd = GETEVENT.replace("/dev/input/event4", "/dev/input/event4;reboot")
    assert parse_touchscreen(odd) is None
