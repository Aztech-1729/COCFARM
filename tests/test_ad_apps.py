"""The emulators' own ad apps are switched off on connect."""

import logging

from farmbot import ldplayer, mumu
from farmbot.config import Config
from farmbot.device import DeviceError, switch_off_ad_apps


class Shell:
    def __init__(self, off="", fail=None):
        self.off = off
        self.fail = fail
        self.calls = []

    def shell(self, *args):
        self.calls.append(args)
        if self.fail and args[:2] == self.fail:
            raise DeviceError("device offline")
        if args[:3] == ("pm", "list", "packages"):
            return self.off
        if args[:2] == ("pm", "disable-user"):
            return f"Package {args[-1]} new state: disabled-user\r\n"
        return ""


def test_an_ad_app_is_switched_off(caplog):
    device = Shell(off="package:com.android.bluetooth\r\n")
    with caplog.at_level(logging.INFO):
        switch_off_ad_apps(device, ("com.mumu.store",), "MuMu Player")
    assert ("pm", "disable-user", "--user", "0", "com.mumu.store") in device.calls
    assert "Switched off MuMu Player's com.mumu.store" in caplog.text


def test_one_already_off_is_left_alone():
    device = Shell(off="package:com.mumu.store\r\npackage:com.android.bluetooth\r\n")
    switch_off_ad_apps(device, ("com.mumu.store",), "MuMu Player")
    assert not any(c[:2] == ("pm", "disable-user") for c in device.calls)


def test_a_failure_never_stops_the_bot():
    switch_off_ad_apps(Shell(fail=("pm", "list")), ("com.mumu.store",), "MuMu Player")
    switch_off_ad_apps(Shell(fail=("pm", "disable-user")), ("com.mumu.store",), "MuMu Player")


def test_mumu_switches_off_its_store_on_connect():
    from test_mumu import FakeManager

    made = []

    class Device(Shell):
        def __init__(self, serial, adb):
            super().__init__()
            self.serial = serial
            made.append(self)

        def connect(self):
            pass

        def shell(self, *args):
            return "1" if args[-1] == "sys.boot_completed" else super().shell(*args)

        def foreground_package(self):
            return "com.android.launcher"

    mumu.open_device(Config().device, run=FakeManager(started=True), sleep=lambda s: None, clock=lambda: 0,
                     find=lambda: mumu.Install(mumu.Path("C:/MuMu/nx_main")), make=Device)
    assert ("pm", "disable-user", "--user", "0", "com.mumu.store") in made[-1].calls


def test_each_emulator_names_its_ad_app():
    assert mumu.AD_PACKAGES == ("com.mumu.store",)
    assert ldplayer.AD_PACKAGES == ("com.android.ld.appstore",)


# LDPlayer's ad windows (Windows windows of class "adframe", not Android's)

LD9 = ldplayer.Install(ldplayer.Path("C:/LDPlayer/LDPlayer9"), 9)
START_AD_WATCH = ldplayer.start_ad_watch  # the real one (conftest stubs it for every test)


def test_ldplayers_ad_window_is_closed(caplog):
    closed = []
    windows = lambda: [(11, ldplayer.Path("C:/LDPlayer/LDPlayer9/dnplayer.exe"))]
    with caplog.at_level(logging.INFO):
        assert ldplayer.close_ad_windows([LD9], windows=windows, close=closed.append) == 1
    assert closed == [11]
    assert "Closed LDPlayer's ad window" in caplog.text


def test_another_programs_window_of_that_class_is_left_alone():
    closed = []
    windows = lambda: [(12, ldplayer.Path("C:/Games/other.exe")), (13, None)]
    assert ldplayer.close_ad_windows([LD9], windows=windows, close=closed.append) == 0
    assert closed == []


def test_closing_ad_windows_never_stops_the_bot():
    def broken():
        raise OSError("access denied")

    assert ldplayer.close_ad_windows([LD9], windows=broken, close=lambda h: None) == 0


def test_ad_windows_are_watched_for_a_while():
    now = [0.0]
    looks = []
    ldplayer.watch_ad_windows([LD9], seconds=10, sleep=lambda s: now.__setitem__(0, now[0] + s),
                              clock=lambda: now[0], close=lambda installs: looks.append(now[0]) or 0)
    assert looks[0] == 0 and looks[-1] >= 10
    assert all(b - a == ldplayer.AD_WATCH_EVERY for a, b in zip(looks, looks[1:]))


def test_ldplayer_watches_for_its_ad_window_on_connect(tmp_path, monkeypatch):
    class Device(Shell):
        def __init__(self, serial, adb):
            super().__init__()
            self.serial = serial

        def connect(self):
            pass

        def shell(self, *args):
            if args == ("getprop",):
                return "[ro.product.model]: [NE2211]\n"
            return "1" if args[-1] == "sys.boot_completed" else super().shell(*args)

        def foreground_package(self):
            return "com.android.launcher"

    watched = []
    monkeypatch.setattr(ldplayer, "start_ad_watch", watched.append)
    install = ldplayer.Install(tmp_path, 9)
    running = lambda cmd: "0,LDPlayer,1,2,1,99,98,860,672,240\n" if cmd[1] == "list2" else ""
    cfg = Config().device
    cfg.mode, cfg.enable_adb = "ldplayer", False
    ldplayer.open_device(cfg, run=running, find=lambda: [install], make=Device, sleep=lambda s: None,
                         owner_of=lambda port: None)
    assert watched == [[install]]


def test_only_one_watch_runs_however_often_it_connects(monkeypatch):
    import threading

    monkeypatch.setattr(ldplayer.sys, "platform", "win32")
    go, runs = threading.Event(), []
    monkeypatch.setattr(ldplayer, "watch_ad_windows", lambda installs, seconds: (runs.append(1), go.wait(5)))
    monkeypatch.setattr(ldplayer, "_ad_watch", {"until": 0.0, "thread": None})
    START_AD_WATCH([LD9])
    START_AD_WATCH([LD9])
    thread = ldplayer._ad_watch["thread"]
    monkeypatch.setattr(ldplayer, "AD_WATCH", 0)
    ldplayer._ad_watch["until"] = 0.0
    go.set()
    thread.join(5)
    assert runs == [1] and not thread.is_alive()


# BlueStacks' "Allow BlueStacks to show Ads during gameplay" (on when installed)

def _bluestacks(tmp_path, ads: str):
    from farmbot import bluestacks

    (tmp_path / "bluestacks.conf").write_text(
        f'bst.enable_programmatic_ads="{ads}"\nbst.feature.programmatic_ads="1"\n'
        'bst.instance.Pie64.fb_width="860"\n', encoding="utf-8")
    inst = bluestacks.Instance("Pie64", "BlueStacks App Player", 5555)
    return bluestacks.Install(tmp_path, tmp_path, True, [inst]), inst


def test_bluestacks_gameplay_ads_are_switched_off(tmp_path):
    from farmbot import bluestacks

    install, inst = _bluestacks(tmp_path, "1")
    assert bluestacks.settings_to_change(install, inst, Config().device)["bst.enable_programmatic_ads"] == 0
    bluestacks.apply_settings(install, inst, {"bst.enable_programmatic_ads": 0}, sleep=lambda s: None,
                              running=lambda: False)
    text = (tmp_path / "bluestacks.conf").read_text(encoding="utf-8")
    assert 'bst.enable_programmatic_ads="0"' in text
    assert 'bst.feature.programmatic_ads="1"' in text  # BlueStacks' own flags are left alone
    assert "bst.enable_programmatic_ads" not in bluestacks.settings_to_change(install, inst, Config().device)


def test_bluestacks_ads_already_off_change_nothing(tmp_path):
    from farmbot import bluestacks

    install, inst = _bluestacks(tmp_path, "0")
    assert "bst.enable_programmatic_ads" not in bluestacks.settings_to_change(install, inst, Config().device)
    assert bluestacks.read_global(install)["bst.enable_programmatic_ads"] == "0"
