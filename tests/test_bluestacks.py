from types import SimpleNamespace

import pytest

from farmbot import bluestacks
from farmbot.config import DeviceConfig
from farmbot.device import DeviceError, GaveUp, NoAnswer

CONF = '''
bst.enable_adb_access="1"
bst.instance.Pie64.display_name="BlueStacks App Player"
bst.instance.Pie64.status.adb_port="5555"
bst.instance.Pie64_1.display_name="Farm 2"
bst.instance.Pie64_1.status.adb_port="5565"
bst.instance.Rvc64.display_name="Android 11"
bst.instance.Rvc64.adb_port="0"
bst.feature.rooting="0"
'''


def test_parse_conf_lists_instances_main_first():
    enabled, instances = bluestacks.parse_conf(CONF)
    assert enabled
    assert [(i.name, i.display_name, i.adb_port) for i in instances] == [
        ("Pie64", "BlueStacks App Player", 5555),
        ("Rvc64", "Android 11", None),
        ("Pie64_1", "Farm 2", 5565),
    ]
    assert instances[0].serial == "127.0.0.1:5555" and instances[1].serial is None


def test_parse_conf_adb_switched_off():
    enabled, _ = bluestacks.parse_conf('bst.enable_adb_access="0"\n')
    assert not enabled


@pytest.fixture
def scoped_player(monkeypatch, tmp_path):
    inst = bluestacks.Instance("TestInstance", "Example Farm", 5565)
    other = bluestacks.Instance("OtherInstance", "Other Farm", 5575)
    install = bluestacks.Install(tmp_path, tmp_path, True, [other, inst])
    monkeypatch.setattr(bluestacks.sys, "platform", "win32")
    monkeypatch.setattr(bluestacks, "_owned_players", {})
    monkeypatch.setattr(bluestacks, "find_install", lambda: install)
    return install, inst


def test_scoped_close_uses_the_launched_player_when_command_lines_are_hidden(monkeypatch, scoped_player):
    install, inst = scoped_player
    other = install.instances[0]
    live = {101, 102}
    targets = []

    def spawn(args, **kwargs):
        pid = 101 if args[-1] == inst.name else 102
        return SimpleNamespace(pid=pid, poll=lambda: None if pid in live else 0,
                               terminate=lambda: targets.append(pid))

    def run(args, **kwargs):
        assert args[0] == "powershell", "a scoped close must never guess a taskkill target"
        return SimpleNamespace(returncode=0, stdout="\n".join(f"{pid}\t" for pid in sorted(live)))

    def sleep(seconds):
        if seconds == 1:
            live.remove(101)

    monkeypatch.setattr(bluestacks.subprocess, "Popen", spawn)
    monkeypatch.setattr(bluestacks.subprocess, "run", run)
    bluestacks.launch(install, inst)
    bluestacks.launch(install, other)
    assert bluestacks.is_running(inst.name, other.name)
    bluestacks.close_emulator(DeviceConfig(bluestacks_instance=inst.name), sleep=sleep, only_instance=True)
    assert targets == [101]
    assert live == {102}


@pytest.mark.parametrize("output, returncode", [
    ("101\t", 0),
    ("101\tHD-Player.exe --instance TestInstance", 0),
    ("", 1),
])
def test_scoped_close_rejects_ambiguous_or_unavailable_inventory(monkeypatch, scoped_player, output, returncode):
    _, inst = scoped_player

    def run(args, **kwargs):
        assert args[0] == "powershell", "an unowned emulator must not be targeted"
        return SimpleNamespace(returncode=returncode, stdout=output)

    monkeypatch.setattr(bluestacks.subprocess, "run", run)
    with pytest.raises(DeviceError, match="confirm.*closed"):
        bluestacks.close_emulator(DeviceConfig(bluestacks_instance=inst.name), sleep=lambda _: None, only_instance=True)


def make_install(tmp_path, conf=CONF):
    install_dir, data_dir = tmp_path / "BlueStacks_nxt", tmp_path / "data"
    install_dir.mkdir()
    data_dir.mkdir()
    (data_dir / "bluestacks.conf").write_text(conf)
    (install_dir / "HD-Adb.exe").write_text("")
    return install_dir, data_dir


def test_find_install_from_registry(tmp_path):
    install_dir, data_dir = make_install(tmp_path)
    found = bluestacks.find_install(registry=lambda key: (install_dir, data_dir) if key.endswith("_nxt") else None, defaults=())
    assert found.install_dir == install_dir and len(found.instances) == 3
    assert found.instance("farm 2").name == "Pie64_1"
    assert found.instance("").name == "Pie64"
    assert found.instance("nope") is None
    assert bluestacks.find_install(registry=lambda key: None, defaults=()) is None


class FakeAdb:
    def __init__(self, serial, adb, accepting=lambda: True):
        self.serial, self.adb, self.accepting = serial, adb, accepting

    def connect(self):
        if not self.accepting():
            raise DeviceError("connection refused")

    def shell(self, *args):
        return "ok"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += s


def test_settings_wait_for_the_instance_after_the_owned_player_exits(monkeypatch, tmp_path):
    instance = bluestacks.Instance("Pie64", "Main", 5555)
    install = bluestacks.Install(tmp_path, tmp_path, True, [instance])
    owned = SimpleNamespace(code=None)
    owned.poll = lambda: owned.code
    owned.terminate = lambda: setattr(owned, "code", 0)
    monkeypatch.setitem(bluestacks._owned_players, instance.name.lower(), owned)
    writes = []
    monkeypatch.setattr(bluestacks, "_write_conf", lambda *args: writes.append(args))
    monkeypatch.setattr(bluestacks, "_not_kept", lambda *args: {})

    with pytest.raises(DeviceError, match="did not close"):
        bluestacks.apply_settings(install, instance, {"dpi": 240}, sleep=lambda _: None,
                                  running=lambda: True)  # a successor of the same instance remains

    assert owned.poll() == 0
    assert not writes


def test_auto_connects_with_bluestacks_adb(tmp_path):
    install = bluestacks.find_install(registry=lambda k: make_install(tmp_path) if k.endswith("_nxt") else None, defaults=())
    clock = Clock()
    device = bluestacks.open_device(DeviceConfig(bluestacks_instance="Farm 2"), sleep=clock.sleep, find=lambda: install,
                                    running=lambda: True, start=lambda *a: pytest.fail("should not launch"),
                                    make=FakeAdb, clock=clock)
    assert device.serial == "127.0.0.1:5565"
    assert device.adb.endswith("HD-Adb.exe")


def test_launches_and_waits_for_boot(tmp_path):
    install_dir, data_dir = make_install(tmp_path, conf='bst.instance.Pie64.display_name="Main"\n')
    clock = Clock()
    launched = []

    def find():
        if clock.now >= 9:  # BlueStacks writes the port once it has booted
            (data_dir / "bluestacks.conf").write_text('bst.instance.Pie64.display_name="Main"\nbst.instance.Pie64.status.adb_port="5555"\n')
        return bluestacks.find_install(registry=lambda k: (install_dir, data_dir), defaults=())

    device = bluestacks.open_device(DeviceConfig(), sleep=clock.sleep, find=find, running=lambda: False,
                                    start=lambda install, inst: launched.append(inst.name),
                                    make=lambda s, a: FakeAdb(s, a, accepting=lambda: clock.now >= 15), clock=clock)
    assert launched == ["Pie64"]
    assert device.serial == "127.0.0.1:5555"
    assert 15 <= clock.now < 30


def test_clear_errors(tmp_path):
    clock = Clock()
    kwargs = dict(sleep=clock.sleep, running=lambda: True, make=FakeAdb, clock=clock)
    with pytest.raises(DeviceError, match="not found"):
        bluestacks.open_device(DeviceConfig(), find=lambda: None, **kwargs)
    off = bluestacks.find_install(registry=lambda k: make_install(tmp_path, 'bst.enable_adb_access="0"\n') if k.endswith("_nxt") else None, defaults=())
    # With ADB off it drives the BlueStacks window instead, and waits for it to open.
    assert not off.adb_enabled
    off = bluestacks.Install(tmp_path, tmp_path, False, [bluestacks.Instance("Pie64", "Main", None)])
    with pytest.raises(DeviceError, match="window 'Main' did not open"):
        bluestacks.open_device(DeviceConfig(enable_adb=False), find=lambda: off, **kwargs)
    with pytest.raises(DeviceError, match="not running"):
        bluestacks.open_device(DeviceConfig(launch_emulator=False), find=lambda: bluestacks.Install(tmp_path, tmp_path, True, [bluestacks.Instance("Pie64", "Main", 5555)]),
                               sleep=clock.sleep, running=lambda: False, make=FakeAdb, clock=clock)
    never = bluestacks.Install(tmp_path, tmp_path, True, [bluestacks.Instance("Pie64", "Main", 5555)])
    with pytest.raises(DeviceError, match="within 120s"):
        bluestacks.open_device(DeviceConfig(), find=lambda: never, sleep=clock.sleep, running=lambda: True,
                               make=lambda s, a: FakeAdb(s, a, accepting=lambda: False), clock=clock)


def test_manual_mode_uses_the_address(tmp_path):
    device = bluestacks.open_device(DeviceConfig(mode="manual", serial="192.168.1.20:5555", adb_path="C:/tools/adb.exe"),
                                    find=lambda: None, make=FakeAdb)
    assert (device.serial, device.adb) == ("192.168.1.20:5555", "C:/tools/adb.exe")


def test_plain_adb_falls_back_to_another_emulators_adb(tmp_path):
    other = DeviceConfig(mode="manual", serial="127.0.0.1:16384")
    mumu_adb = tmp_path / "adb.exe"
    # No BlueStacks and no adb on PATH (MuMu with "Other"): MuMu's own adb
    assert bluestacks.adb_program(other, None, on_path=lambda n: None, others=lambda: [mumu_adb]) == str(mumu_adb)
    # adb on PATH is kept, and so is an adb the user typed
    assert bluestacks.adb_program(other, None, on_path=lambda n: "C:/pt/adb.exe", others=lambda: [mumu_adb]) == "adb"
    typed = DeviceConfig(mode="manual", adb_path="C:/tools/adb.exe")
    assert bluestacks.adb_program(typed, None, on_path=lambda n: None, others=lambda: [mumu_adb]) == "C:/tools/adb.exe"
    # Nothing anywhere: plain adb, for the "adb not found" message
    assert bluestacks.adb_program(other, None, on_path=lambda n: None, others=list) == "adb"


def test_adb_off_is_turned_on_and_bluestacks_restarted(tmp_path):
    conf = tmp_path / "bluestacks.conf"
    conf.write_bytes(b'bst.enable_adb_access="0"\r\nbst.instance.Pie64.status.adb_port="5555"\r\n')
    off = bluestacks.Install(tmp_path, tmp_path, False, [bluestacks.Instance("Pie64", "Main", 5555)])
    stopped = []
    bluestacks.turn_on_adb(off, sleep=lambda s: None, running=lambda: True, stop=lambda *a: stopped.append(1))
    assert conf.read_bytes() == b'bst.enable_adb_access="1"\r\nbst.instance.Pie64.status.adb_port="5555"\r\n'

    started, enabled = [], []
    device = bluestacks.open_device(DeviceConfig(), find=lambda: off, sleep=lambda s: None, running=lambda: False,
                                    start=lambda i, inst: started.append(inst.name), make=FakeAdb,
                                    enable=enabled.append, clock=Clock())
    assert enabled == [off] and started == ["Pie64"] and device.serial == "127.0.0.1:5555"




def test_display_is_set_to_the_wanted_resolution_and_dpi(tmp_path):
    conf = tmp_path / "bluestacks.conf"
    conf.write_bytes(b'bst.enable_adb_access="1"\r\nbst.instance.Pie64.dpi="160"\r\n'
                     b'bst.instance.Pie64.fb_height="720"\r\nbst.instance.Pie64.fb_width="1280"\r\n'
                     b'bst.instance.Pie64.status.adb_port="5555"\r\n')
    inst = bluestacks.Instance("Pie64", "Main", 5555)
    install = bluestacks.Install(tmp_path, tmp_path, True, [inst])
    assert bluestacks.read_display(install, inst) == (1280, 720, 160)

    calls = []
    bluestacks.open_device(DeviceConfig(), find=lambda: install, sleep=lambda s: None, running=lambda: True,
                           make=FakeAdb, clock=Clock(), apply=lambda *a: calls.append(a[2]))
    assert calls == [{"fb_width": 860, "fb_height": 672, "dpi": 240, "cpus": 2, "ram": 4096,
                      "max_fps": 60, "enable_high_fps": 0, "enable_vsync": 0,
                      "device_profile_code": "optp",  # the OnePlus 10 Pro (NE2211)
                      "bst.enable_programmatic_ads": 0}]  # (no ads beside the game)

    stopped = []
    bluestacks.apply_settings(install, inst, calls[0], sleep=lambda s: None,
                           running=lambda: True, stop=lambda *a: stopped.append(1))
    assert stopped == [1]  # it closed (a fake) BlueStacks before editing
    assert bluestacks.read_display(install, inst) == (860, 672, 240)
    text = conf.read_bytes()
    assert b'bst.instance.Pie64.device_profile_code="optp"' in text
    assert b'\r\nbst.enable_programmatic_ads="0"\r\n' in text and b"Pie64.bst." not in text
    assert b'custom_resolution_selected="1"\r\n' in text and b"\n\n" not in text and text.count(b"\r\n") == text.count(b"\n")

    calls.clear()  # already right: nothing to change
    bluestacks.open_device(DeviceConfig(), find=lambda: install, sleep=lambda s: None, running=lambda: True,
                           make=FakeAdb, clock=Clock(), apply=lambda *a: calls.append(a))
    assert calls == []


def test_ldplayer_instances_and_needed_setup(tmp_path):
    import json

    from farmbot import ldplayer

    found = ldplayer.parse_list2("0,LDPlayer,0,0,0,-1,-1,860,672,160\n1,Second,1,2,1,99,98,1280,720,240\n")
    assert [(i.index, i.running, i.width, i.dpi, i.serial) for i in found] == [
        (0, False, 860, 160, "127.0.0.1:5555"), (1, True, 1280, 240, "127.0.0.1:5557")]

    install = ldplayer.Install(tmp_path, 9)
    (tmp_path / "vms" / "config").mkdir(parents=True)
    install.config_file(0).write_text(json.dumps({
        "advancedSettings.cpuCount": 3, "advancedSettings.memorySize": 4096, "basicSettings.adbDebug": 0,
        "basicSettings.fps": 120, "basicSettings.verticalSync": False, "propertySettings.phoneModel": "23078RKD5C",
        "propertySettings.phoneManufacturer": "Redmi", "propertySettings.phoneIMEI": "010045025951743"}),
        encoding="utf-8")  # LDPlayer 14 as it was found, set by hand
    settings = ldplayer.read_settings(install, 0)
    changes = ldplayer.setup_needed(found[0], settings, DeviceConfig())
    assert changes == {"--resolution": "860,672,240", "--cpu": 2, "--manufacturer": "OnePlus",
                       "--model": "NE2211", "basicSettings.fps": 60, "basicSettings.adbDebug": 1}
    assert "cpu 3 -> 2" in ldplayer.describe_changes(found[0], settings, changes)

    calls = []
    ldplayer.set_up(install, found[0], changes, run=lambda cmd: calls.append(cmd[1:]) or "", sleep=lambda s: None)
    assert calls == [["modify", "--index", "0", "--resolution", "860,672,240", "--cpu", "2",
                      "--manufacturer", "OnePlus", "--model", "NE2211"], ["list2"]]  # (then read back)
    after = ldplayer.read_settings(install, 0)
    assert (after["basicSettings.fps"], after["basicSettings.adbDebug"]) == (60, 1)
    assert after["propertySettings.phoneIMEI"] == "010045025951743"  # its own identifiers are kept
    # Once modify has done its part (a fake here), nothing is left to change.
    after.update({"advancedSettings.cpuCount": 2, "propertySettings.phoneModel": "NE2211",
                  "propertySettings.phoneManufacturer": "OnePlus"})
    right = ldplayer.Instance(0, "LDPlayer", False, 860, 672, 240)
    assert ldplayer.setup_needed(right, after, DeviceConfig()) == {}


def test_ldplayer_refuses_to_play_on_bluestacks_holding_its_port(tmp_path):
    # BlueStacks listens on 127.0.0.1:5555, LDPlayer's first instance's port,
    # and wins: "LDPlayer" would answer as BlueStacks and the bot farm there.
    from farmbot import ldplayer
    from farmbot.friendly import explain

    class BlueStacksAnswers(FakeAdb):
        def shell(self, *args):
            if args == ("getprop",):
                return "[init.svc.bstsvcmgrtest]: [running]\n[ro.product.model]: [NE2211]\n"
            return "1" if args[-1] == "sys.boot_completed" else "ok"

        def foreground_package(self):
            return "com.supercell.clashofclans"

    install = ldplayer.Install(tmp_path, 9)
    running = lambda cmd: "0,LDPlayer,1,2,1,99,98,860,672,240\n" if cmd[1] == "list2" else ""
    cfg = DeviceConfig(mode="ldplayer", enable_adb=False)
    with pytest.raises(DeviceError, match="reached BlueStacks instead") as err:
        ldplayer.open_device(cfg, run=running, find=lambda: [install], make=BlueStacksAnswers, sleep=lambda s: None)
    assert explain(str(err.value)).title == "BlueStacks is in LDPlayer's way"
    assert not ldplayer.is_bluestacks("[ro.product.model]: [NE2211]\n[init.svc.adbd]: [running]\n")


def test_an_emulator_that_does_not_answer_is_closed_and_started_again():
    opened, closed = [], []

    def opener(cfg, sleep):
        opened.append(cfg.mode)
        if len(opened) < 3:
            raise NoAnswer("LDPlayer 9 did not answer over ADB within 120s")
        return "device"

    cfg = DeviceConfig(mode="ldplayer")
    assert bluestacks.open_device_retrying(cfg, sleep=lambda s: None, opener=opener,
                                           closer=lambda c, s: closed.append(c.mode)) == "device"
    assert len(opened) == 3 and len(closed) == 2


def test_three_starts_without_an_answer_give_up():
    closed = []

    def opener(cfg, sleep):
        raise NoAnswer("LDPlayer 9 did not answer over ADB within 120s")

    with pytest.raises(GaveUp, match="started 3 times"):
        bluestacks.open_device_retrying(DeviceConfig(mode="ldplayer"), sleep=lambda s: None, opener=opener,
                                        closer=lambda c, s: closed.append(c))
    assert len(closed) == 2  # started 3 times in all


def test_only_an_emulator_cocfarm_starts_is_restarted():
    def opener(cfg, sleep):
        raise NoAnswer("did not answer")

    def closer(cfg, sleep):
        raise AssertionError("closed")

    for cfg in (DeviceConfig(mode="ldplayer", launch_emulator=False), DeviceConfig(mode="manual")):
        with pytest.raises(NoAnswer):
            bluestacks.open_device_retrying(cfg, sleep=lambda s: None, opener=opener, closer=closer)


def test_other_problems_are_not_retried():
    def opener(cfg, sleep):
        raise DeviceError("LDPlayer was not found")

    with pytest.raises(DeviceError, match="not found"):
        bluestacks.open_device_retrying(DeviceConfig(mode="ldplayer"), sleep=lambda s: None, opener=opener,
                                        closer=lambda c, s: (_ for _ in ()).throw(AssertionError("closed")))


def test_an_ldplayer_start_that_did_not_take_is_given_up_on_early(tmp_path):
    from farmbot import ldplayer
    from farmbot.device import NoAnswer

    class Silent(FakeAdb):
        def connect(self, afresh=False):
            raise DeviceError("cannot connect to 127.0.0.1:5555")

    install = ldplayer.Install(tmp_path, 9)
    now = [0.0]
    lists = lambda cmd: "0,LDPlayer,0,0,0,-1,-1,860,672,240\n" if cmd[1] == "list2" else ""
    cfg = DeviceConfig(mode="ldplayer", enable_adb=False)

    def sleep(s):
        now[0] += s

    with pytest.raises(NoAnswer, match="isn't running"):
        ldplayer.open_device(cfg, run=lists, find=lambda: [install], make=Silent, sleep=sleep,
                             clock=lambda: now[0], owner_of=lambda port: None)
    assert ldplayer.LAUNCH_GONE <= now[0] < cfg.launch_timeout


def test_an_ldplayer_still_booting_is_waited_for():
    from farmbot import ldplayer
    found = ldplayer.parse_list2("0,LDPlayer,0,0,0,1234,5678,860,672,240\n")
    assert (found[0].pid, found[0].vm_pid) == (1234, 5678)


def test_the_emulator_is_muted_when_it_connects():
    from farmbot.device import AdbDevice

    class Quiet(AdbDevice):
        def __init__(self):
            self.lines = []

        def shell(self, *args):
            self.lines.append(" ".join(args))
            return ""

    for cfg, muted in ((DeviceConfig(mode="mumu"), True), (DeviceConfig(mode="ldplayer", mute=False), False),
                       (DeviceConfig(mode="manual"), False)):  # (a phone given by its address: left alone)
        device = Quiet()
        assert bluestacks.open_device_retrying(cfg, sleep=lambda s: None, opener=lambda c, sleep: device) is device
        assert bool(device.lines) == muted
        if muted:
            assert "--stream 3 --set 0" in device.lines[0]
            # MuMu (Android 15) ignores media_session's 0: "cmd audio set-volume" sets it, last.
            line = device.lines[0]
            assert line.index("cmd audio set-volume 3 0") > line.index("media_session volume --stream 3")


def test_the_volume_read_back_on_android_9(caplog):
    # LDPlayer 9 (Android 9) has no "cmd media_session": the media tool answers.
    from farmbot.device import AdbDevice

    class Android9(AdbDevice):
        def __init__(self):
            pass

        def shell(self, *args):
            return ("No shell command implementation.\n[v] Connecting to AudioService\n"
                    "[v] volume is 0 in range [0..15]\n[v] Disconnecting from AudioService\n")

    with caplog.at_level("INFO"):
        bluestacks.mute(Android9())
    assert "music volume: 0)" in caplog.text


def test_a_device_that_will_not_mute_is_still_used():
    from farmbot.device import AdbDevice

    class Stubborn(AdbDevice):
        def __init__(self):
            pass

        def shell(self, *args):
            raise DeviceError("closed")

    device = Stubborn()
    assert bluestacks.open_device_retrying(DeviceConfig(mode="mumu"), sleep=lambda s: None,
                                           opener=lambda c, sleep: device) is device


def test_bluestacks_settings_put_back_by_another_program_are_written_again(tmp_path, caplog):
    conf = tmp_path / "bluestacks.conf"
    old = b'bst.instance.Pie64.dpi="10"\r\nbst.instance.Pie64.fb_height="672"\r\nbst.instance.Pie64.fb_width="860"\r\n'
    conf.write_bytes(old)
    inst = bluestacks.Instance("Pie64", "Main", 5555)
    install = bluestacks.Install(tmp_path, tmp_path, True, [inst])
    overwrites = [1]

    def manager_writes_back(seconds):  # BlueStacks' manager saves its old copy, once
        if overwrites:
            overwrites.pop()
            conf.write_bytes(old)

    bluestacks.apply_settings(install, inst, {"dpi": 240}, sleep=manager_writes_back, running=lambda: False)
    assert bluestacks.read_display(install, inst) == (860, 672, 240)

    def always(seconds):
        conf.write_bytes(old)

    with caplog.at_level("WARNING"):
        bluestacks.apply_settings(install, inst, {"dpi": 240}, sleep=always, running=lambda: False)
    assert "BlueStacks kept its old dpi" in caplog.text


def test_ldplayer_settings_that_didnt_take_are_written_again_then_warned_about(tmp_path, caplog):
    import json

    from farmbot import ldplayer

    install = ldplayer.Install(tmp_path, 9)
    (tmp_path / "vms" / "config").mkdir(parents=True)
    install.config_file(0).write_text(json.dumps({}), encoding="utf-8")
    shown = {"dpi": 10, "takes": 1}

    def console(cmd):  # ldconsole: list2, and modify that takes only on its ``takes``-th try
        args = cmd[1:]
        if args[0] == "list2":
            return f"0,LDPlayer,0,0,0,-1,-1,860,672,{shown['dpi']}\n"
        if args[0] == "modify":
            shown["takes"] -= 1
            if shown["takes"] < 0:
                shown["dpi"] = 240
        return ""

    inst = ldplayer.instances(install, console)[0]
    ldplayer.set_up(install, inst, {"--resolution": "860,672,240"}, run=console, sleep=lambda s: None)
    assert shown["dpi"] == 240

    shown.update(dpi=10, takes=9)
    with caplog.at_level("WARNING"):
        ldplayer.set_up(install, inst, {"--resolution": "860,672,240"}, run=console, sleep=lambda s: None)
    assert "kept its old resolution" in caplog.text


def test_ldplayer_quit_instance_waits_for_vm_pid_to_release_disk(tmp_path):
    from farmbot import ldplayer

    install = ldplayer.Install(tmp_path, 14)
    # First list2 after quit shows running=0 but vm_pid still alive holding .vdi lock; third list2 shows both exited.
    states = iter([
        "0,LDPlayer,0,0,0,-1,20520,860,672,240\n",
        "0,LDPlayer,0,0,0,-1,20520,860,672,240\n",
        "0,LDPlayer,0,0,0,-1,-1,860,672,240\n",
    ])
    calls = []
    waited = []

    def console(cmd):
        args = cmd[1:]
        calls.append(args)
        if args[0] == "list2":
            return next(states)
        return ""

    ldplayer.quit_instance(
        DeviceConfig(mode="ldplayer"),
        run=console,
        sleep=waited.append,
        find=lambda: [install],
    )
    assert calls[0] == ["quit", "--index", "0"]
    assert len(waited) == 3
