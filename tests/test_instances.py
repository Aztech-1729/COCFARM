import logging
import threading
from pathlib import Path

import pytest

from farmbot import accounts, bluestacks, cli, device, instances, ldplayer, mumu, notify
from farmbot.config import Config, DeviceConfig, NotifyConfig, load_config, save_config


@pytest.fixture
def root(tmp_path, monkeypatch):
    config = Config()
    config.device.mode = "ldplayer"
    config.device.ldplayer_index = 0
    config.profiles.active = "Chief"
    config.attack.waves = 3
    save_config(config, tmp_path / "farmbot.toml")
    monkeypatch.setattr(instances, "ROOT", tmp_path)
    return tmp_path


def test_a_farm_is_added_for_another_instance_with_the_last_farms_settings(root):
    assert instances.numbers() == [1]
    n = instances.add("2")
    assert n == 2 and instances.numbers() == [1, 2]
    added = load_config(root / "instances" / "2" / "farmbot.toml")
    assert added.device.mode == "ldplayer" and added.device.ldplayer_index == 2
    assert added.profiles.active == ""  # its account is found in the game
    assert added.attack.waves == 3 and added.bot.templates == "templates"  # shared pictures
    assert instances.add("1", source=2) == 3
    assert load_config(instances.config_path(3)).device.ldplayer_index == 1


def test_two_farms_never_play_the_same_instance(root):
    with pytest.raises(ValueError, match="farm 1"):
        instances.add("0")
    instances.add("1")
    with pytest.raises(ValueError, match="farm 2"):
        instances.add("1")


def test_a_removed_farm_keeps_its_files_and_its_number_is_reused(root):
    instances.add("1")
    (root / "instances" / "2" / "attacks.csv").write_text("time\n")
    instances.remove(2)
    assert instances.numbers() == [1]
    assert (root / "instances" / "removed-2" / "attacks.csv").is_file()
    assert instances.add("3") == 2
    with pytest.raises(ValueError):
        instances.remove(1)


def test_bluestacks_instances_are_the_same_by_name_in_any_case():
    a = DeviceConfig(mode="bluestacks", bluestacks_instance="Pie64")
    assert instances.same_instance(a, DeviceConfig(mode="bluestacks", bluestacks_instance="pie64"))
    assert not instances.same_instance(a, DeviceConfig(mode="bluestacks", bluestacks_instance="Pie64_1"))
    assert not instances.same_instance(DeviceConfig(mode="mumu", mumu_index=0), DeviceConfig(mode="ldplayer"))


def test_a_farms_files_are_in_its_folder_and_the_profiles_are_shared(root):
    instances.add("1")
    config = load_config(instances.config_path(2))
    assert instances.resolve(config, "attacks.csv") == Path("attacks.csv")  # farm 1: COCFARM's folder
    config.home = instances.folder(2)
    assert instances.resolve(config, "attacks.csv") == root / "instances" / "2" / "attacks.csv"
    assert instances.resolve(config, root / "x.csv") == root / "x.csv"
    assert accounts.Profiles.beside(instances.config_path(2)).folder == root / "profiles"


def test_each_adb_gets_its_own_server(monkeypatch):
    monkeypatch.setattr(device, "_ports", {})
    monkeypatch.setattr(device, "SERVER_PORT", 15037)
    ld = "C:/LDPlayer/LDPlayer9/adb.exe"
    assert device.server_port_for(ld) == device.SERVER_PORT
    assert device.server_port_for("C:/Program Files/MuMu/shell/adb.exe") == device.SERVER_PORT + 1
    assert device.server_port_for(ld.replace("/", "\\")) == device.SERVER_PORT  # the same adb, however written
    assert device.AdbDevice("127.0.0.1:5557", ld)._server == ["-P", str(device.SERVER_PORT)]


def test_log_lines_say_which_farm():
    seen = []

    class Keep(logging.Handler):
        def emit(self, record):
            seen.append((record.farm, record.farm_tag))

    log = logging.getLogger("farmbot.test_farm_tag")
    log.addHandler(Keep())
    log.propagate = False

    def farm_three():
        instances.mark(3)
        log.warning("x")

    log.warning("x")
    thread = threading.Thread(target=farm_three)
    thread.start()
    thread.join()
    log.warning("x")  # the mark is the thread's own
    assert seen == [(0, ""), (3, "[farm 3] "), (0, "")]


LIST2 = ("0,LDPlayer,0,0,{0},1,1,860,672,240\n"
         "1,LDPlayer-1,0,0,0,-1,-1,860,672,240\n")


class FakeLD:
    """ldconsole: list2 and copy, quit."""

    def __init__(self, running="0"):
        self.listing = LIST2.format(running)
        self.calls = []

    def __call__(self, cmd):
        self.calls.append(cmd[1:])
        if cmd[1] == "list2":
            return self.listing
        if cmd[1] == "copy":
            self.listing += f"2,{cmd[3]},0,0,0,-1,-1,860,672,240\n"
        if cmd[1] == "quit":
            self.listing = LIST2.format("0")
        return ""


@pytest.fixture
def ld(monkeypatch, tmp_path):
    install = ldplayer.Install(tmp_path / "LDPlayer9", 9)
    monkeypatch.setattr(ldplayer, "find_installs", lambda extra=None: [install])
    return install


def test_a_new_ldplayer_instance_is_a_copy_of_the_last_farms(ld):
    run = FakeLD()
    cfg = DeviceConfig(mode="ldplayer", ldplayer_index=0)
    assert instances.create_instance(cfg, run=run) == "2"
    assert ["copy", "--name", "LDPlayer-2", "--from", "0"] in run.calls  # LDPlayer-1 is taken


def test_an_open_instance_is_closed_first_only_when_asked(ld):
    run = FakeLD(running="1")
    cfg = DeviceConfig(mode="ldplayer", ldplayer_index=0)
    with pytest.raises(instances.StillOpen, match="LDPlayer"):
        instances.create_instance(cfg, run=run)
    assert not any(c[0] == "copy" for c in run.calls)
    assert instances.create_instance(cfg, run=run, close=True, sleep=lambda s: None) == "2"
    assert ["quit", "--index", "0"] in run.calls


def test_a_new_mumu_instance_is_a_clone(monkeypatch, tmp_path):
    monkeypatch.setattr(mumu, "find_install", lambda extra=None: mumu.Install(tmp_path))
    state = {"n": 1}

    def run(cmd):
        if cmd[1] == "info":
            return "{" + ",".join(f'"{i}": {{"index": "{i}", "name": "MuMu-{i}", "is_android_started": false, '
                                  f'"is_process_started": false}}' for i in range(state["n"])) + "}"
        if cmd[1] == "clone":
            state["n"] += 1
        return ""

    assert instances.create_instance(DeviceConfig(mode="mumu", mumu_index=0), run=run) == "1"


def test_bluestacks_instances_are_made_in_bluestacks():
    assert not instances.can_create(DeviceConfig(mode="bluestacks"))
    with pytest.raises(device.DeviceError, match="Multi-Instance Manager"):
        instances.create_instance(DeviceConfig(mode="bluestacks"))


def test_the_command_line_runs_another_farm(root, monkeypatch):
    instances.add("1")
    ran = {}
    monkeypatch.setattr(cli, "_device", lambda args, cfg, retry=False: ran.setdefault("cfg", cfg))
    monkeypatch.setattr(cli, "Bot", lambda game, cfg, reopen_device=None: type("B", (), {"run": lambda s: None})())
    monkeypatch.setattr(cli, "Game", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_vision", lambda cfg: None)
    monkeypatch.setattr(cli.catalog, "missing", lambda *a, **k: [])
    monkeypatch.setattr(cli.catalog, "slow_exit", lambda *a, **k: False)
    assert cli.cmd_run(cli.build_parser().parse_args(["run", "--farm", "2"])) == 0
    assert ran["cfg"].device.ldplayer_index == 1 and ran["cfg"].home == root / "instances" / "2"
    instances.mark(0)
    assert cli.cmd_run(cli.build_parser().parse_args(["run", "--farm", "5"])) == 1


def test_bluestacks_windows_are_told_apart_by_instance():
    listing = ('120\t"C:\\Program Files\\BlueStacks_nxt\\HD-Player.exe" --instance Pie64_1 --cmd launchApp\n'
               '121\t"C:\\Program Files\\BlueStacks_nxt\\HD-Player.exe" --instance "Pie64"\n'
               '122\t"C:\\Program Files\\BlueStacks_nxt\\HD-Player.exe"\n')
    assert bluestacks.players(listing) == [(120, "Pie64_1"), (121, "Pie64"), (122, "")]
    assert bluestacks._shows("", "Pie64", "Pie64") and bluestacks._shows("Pie64", "", "Pie64")
    assert not bluestacks._shows("Pie64_1", "Pie64", "Pie64")


def test_alerts_say_which_account():
    assert notify.message("Storage full", "", who="Chief")["embeds"][0]["author"]["name"] == "COCFARM · Chief"
    assert notify.message("Storage full", "")["embeds"][0]["author"]["name"] == "COCFARM"
    sent = []
    n = notify.Notifier(NotifyConfig(discord_webhook="x"), post=lambda u, p, f: sent.append(p),
                        background=False)
    n.who = "Chief"
    n.send("Bot stopped")
    assert sent[0]["embeds"][0]["author"]["name"] == "COCFARM · Chief"


def test_a_farm_can_play_on_another_emulator(root):
    n = instances.add(DeviceConfig(mode="mumu", mumu_index=2, launch_timeout=30))
    farm = load_config(instances.config_path(n, root))
    assert farm.device.mode == "mumu" and farm.device.mumu_index == 2
    assert farm.device.launch_timeout == Config().device.launch_timeout  # start-up settings are the last farm's
    assert farm.attack.waves == 3 and farm.profiles.active == ""  # its settings too; its account is its own
    with pytest.raises(ValueError, match="plays MuMu instance 3 already"):
        instances.add(DeviceConfig(mode="mumu", mumu_index=2))
    choice = instances.Choice("Pie64_1", "Pie64_1", "bluestacks")
    made = choice.device(DeviceConfig(mode="ldplayer", adb_path="ld/adb.exe", serial="emulator-5554"))
    assert made.mode == "bluestacks" and made.bluestacks_instance == "Pie64_1" and made.adb_path == DeviceConfig().adb_path


def test_a_new_instance_copies_the_last_farm_on_that_emulator(monkeypatch):
    farms = {1: DeviceConfig(mode="ldplayer", ldplayer="LDPlayer 9", ldplayer_index=0),
             2: DeviceConfig(mode="mumu", mumu_index=0),
             3: DeviceConfig(mode="ldplayer", ldplayer="LDPlayer 9", ldplayer_index=2)}
    ld9, ld14 = instances.Emulator("ldplayer", "LDPlayer 9", "LDPlayer 9"), instances.Emulator(
        "ldplayer", "LDPlayer 14", "LDPlayer 14")
    assert instances.source_for(ld9, farms).ldplayer_index == 2
    assert instances.source_for(instances.Emulator("mumu", "MuMu Player"), farms).mumu_index == 0
    fresh = instances.source_for(ld14, farms)  # no farm on it yet: its first instance
    assert fresh.ldplayer == "LDPlayer 14" and fresh.ldplayer_index == 0


def test_two_instances_on_one_port_are_found():
    found = [instances.Choice("0", "0: LDPlayer", "ldplayer", port=5555),
             instances.Choice("1", "1: LDPlayer-1", "ldplayer", port=5557),
             instances.Choice("Pie64", "Pie64", "bluestacks", port=5555)]
    farms = {1: DeviceConfig(mode="ldplayer", ldplayer_index=0)}
    assert instances.port_clash(DeviceConfig(mode="bluestacks", bluestacks_instance="Pie64"), farms, found) == 1
    assert instances.port_clash(DeviceConfig(mode="ldplayer", ldplayer_index=1), farms, found) is None


def test_a_farm_knows_which_other_farms_play(monkeypatch):
    monkeypatch.setattr(instances, "active", {1: DeviceConfig(mode="ldplayer"), 2: DeviceConfig(mode="mumu")})
    assert instances.farm_playing("mumu") == 2 and instances.farm_playing("ldplayer") is None  # not its own
    instances.mark(2)
    try:
        assert instances.farm_playing("ldplayer") == 1 and instances.farm_playing("mumu") is None
    finally:
        instances.mark(0)


def test_instances_are_counted_from_one_where_people_see_them():
    from farmbot import form

    config = Config()
    config.device.ldplayer_index, config.device.mumu_index = 0, 2
    values = form.form_values(config)
    assert values["device.ldplayer_index"] == 1 and values["device.mumu_index"] == 3
    clean, errors = form.validate({**values, "device.ldplayer_index": "2"})
    assert not errors and clean["device.ldplayer_index"] == 1  # stored as the emulator counts: from 0
    _, errors = form.validate({**values, "device.mumu_index": "0"})
    assert errors["device.mumu_index"] == "use 1 to 100"
    assert instances.describe(DeviceConfig(mode="ldplayer", ldplayer="LDPlayer 9")) == "LDPlayer 9 instance 1"


def test_farms_are_picked_for_start_until_unpicked(root):
    assert instances.picked() == [1]
    n = instances.add("1")
    assert instances.picked() == [1, n]  # a new farm is picked
    instances.pick(1, False)
    assert instances.picked() == [n]
    instances.remove(n)
    assert instances.picked() == []
    assert instances.add("1") == n and instances.picked() == [n]  # its number reused: picked again


def test_an_instance_no_farm_plays_can_be_deleted_but_never_the_first(ld):
    run = FakeLD()
    run(["ldconsole", "copy", "--name", "LDPlayer-2", "--from", "0"])

    def remove(cmd):
        if cmd[1] == "remove":
            run.calls.append(cmd[1:])
            run.listing = "\n".join(line for line in run.listing.splitlines() if not line.startswith(cmd[3] + ","))
            return ""
        return run(cmd)

    instances.delete_instance(DeviceConfig(mode="ldplayer", ldplayer_index=2), run=remove)
    assert ["remove", "--index", "2"] in run.calls
    with pytest.raises(device.DeviceError, match="first instance is the emulator's own"):
        instances.delete_instance(DeviceConfig(mode="ldplayer", ldplayer_index=0), run=remove)
    assert instances.can_delete(instances.Choice("1", "1: LDPlayer-1", "ldplayer"))
    assert not instances.can_delete(instances.Choice("0", "0: LDPlayer", "ldplayer"))
    assert not instances.can_delete(instances.Choice("Pie64_1", "Pie64_1", "bluestacks"))


def test_an_open_mumu_instance_is_closed_before_it_is_deleted(monkeypatch, tmp_path):
    monkeypatch.setattr(mumu, "find_install", lambda extra=None: mumu.Install(tmp_path))
    state = {"there": [0, 1], "started": True}
    calls = []

    def run(cmd):
        calls.append(cmd[1:])
        if cmd[1] == "info":
            return "{" + ",".join(f'"{i}": {{"index": "{i}", "name": "MuMu-{i}", "is_android_started": '
                                  f'{str(state["started"] and i == 1).lower()}, "is_process_started": '
                                  f'{str(state["started"] and i == 1).lower()}}}' for i in state["there"]) + "}"
        if cmd[1] == "control":
            state["started"] = False
        if cmd[1] == "delete":
            state["there"].remove(int(cmd[3]))
        return ""

    with pytest.raises(instances.StillOpen):
        instances.delete_instance(DeviceConfig(mode="mumu", mumu_index=1), run=run)
    assert not any(c[0] == "delete" for c in calls)
    instances.delete_instance(DeviceConfig(mode="mumu", mumu_index=1), run=run, close=True, sleep=lambda s: None)
    assert ["control", "-v", "1", "shutdown"] in calls and ["delete", "-v", "1"] in calls
    assert state["there"] == [0]


def test_a_copy_of_a_farms_instance_plays_that_farms_account(root):
    assert load_config(instances.config_path(instances.add("1", account="Bob"))).profiles.active == "Bob"
    assert load_config(instances.config_path(instances.add("2"))).profiles.active == ""  # found when it plays


def test_emulator_version_numbers():
    installed = {"BlueStacks": "5.22.110.1028", "BlueStacks Services": "3.0.9", "MuMuPlayer": "6.8.9.0",
                 "LDPlayer 9": "9.5.25.0"}
    assert instances.major_version("ldplayer", "LDPlayer 14", installed) == "14"
    assert instances.major_version("ldplayer", "LDPlayer 9", installed) == "9"
    assert instances.major_version("bluestacks", "", installed) == "5"  # not BlueStacks Services' 3
    assert instances.major_version("mumu", "", installed) == "6"
    assert instances.major_version("mumu", "", {}) == ""


def test_the_command_line_keeps_the_village_data_beside_its_settings(tmp_path, monkeypatch):
    # 18 Nov: run from the command line, the bot had no farm folder, so the village data
    # (Settings -> Data Export) wasn't kept and was read again every run.
    settings = tmp_path / "farm.toml"
    settings.write_text("", encoding="utf-8")
    ran = {}
    monkeypatch.setattr(cli, "_device", lambda args, cfg, retry=False: ran.setdefault("cfg", cfg))
    monkeypatch.setattr(cli, "Bot", lambda game, cfg, reopen_device=None: type("B", (), {"run": lambda s: None})())
    monkeypatch.setattr(cli, "Game", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_vision", lambda cfg: None)
    monkeypatch.setattr(cli.catalog, "missing", lambda *a, **k: [])
    monkeypatch.setattr(cli.catalog, "slow_exit", lambda *a, **k: False)
    assert cli.cmd_run(cli.build_parser().parse_args(["-c", str(settings), "run"])) == 0
    assert ran["cfg"].home == tmp_path


def test_a_settings_save_that_fails_leaves_the_old_file_whole(tmp_path, monkeypatch):
    import os

    path = tmp_path / "farmbot.toml"
    save_config(Config(), path)
    before = path.read_bytes()
    changed = Config()
    changed.device.serial = "emulator-5556"
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        save_config(changed, path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".farmbot.toml.tmp*"))  # (and nothing left beside it)


def test_the_picked_farms_are_never_left_half_written(root, monkeypatch):
    instances.pick(1, True, root)
    before = (root / instances.FOLDER / instances.PICKED).read_text(encoding="utf-8")
    monkeypatch.setattr(instances.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("killed")))
    with pytest.raises(OSError):
        instances.pick(1, False, root)
    assert (root / instances.FOLDER / instances.PICKED).read_text(encoding="utf-8") == before
