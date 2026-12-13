"""Upgrades → Close COCFARM between upgrades (farmbot/wakeup.py), and the
order list's upgrading notes."""
from __future__ import annotations

import subprocess

import pytest
from datetime import datetime
from types import SimpleNamespace

from farmbot import gamedata, townhall, upgradable, wakeup
from farmbot.bot import Bot
from farmbot.config import Config

CANNON = next(i for i, n in gamedata.BUILDINGS.items() if n == "Cannon")
BARBARIAN = next(i for i, n in gamedata.TROOPS.items() if n == "Barbarian")
PET = next(iter(gamedata.PETS))
HERO = next(iter(gamedata.HEROES))
NOW = datetime(2026, 11, 12, 12).timestamp()


# -- what next, after the upgrades ----------------------------------------------

def test_a_free_slot_with_something_left_farms_for_the_loot():
    both = {"builders": True, "lab": True}
    ends = {"builders": [NOW + 3600], "lab": [NOW + 600]}
    assert wakeup.decide(both, {"builders": 1, "lab": 0}, {}, ends) == ("farm", None)
    assert wakeup.decide(both, {"builders": None, "lab": 0}, {}, ends) == ("farm", None)  # not read
    assert wakeup.decide(both, {"builders": 0, "lab": 0}, {}, ends) == ("leave", NOW + 600)


def test_a_free_slot_with_nothing_left_doesnt_hold_it_open():
    both = {"builders": True, "lab": True}
    ends = {"builders": [NOW + 3600], "lab": []}
    assert wakeup.decide(both, {"builders": 0, "lab": 1}, {"lab": True}, ends) == ("leave", NOW + 3600)
    assert wakeup.decide(both, {"builders": 2, "lab": 1}, {"builders": True, "lab": True}, {}) == ("stop", None)


def test_only_the_slots_upgraded_count():
    ends = {"builders": [NOW + 3600], "lab": [NOW + 60]}
    assert wakeup.decide({"builders": True, "lab": False}, {"builders": 0, "lab": 1}, {}, ends) == \
        ("leave", NOW + 3600)


def test_whats_under_way_ends_by_slot():
    village = townhall.Village(14, {}, finishing={CANNON: (int(NOW) + 100, int(NOW) - 5), HERO: (int(NOW) + 50,),
                                                  BARBARIAN: (int(NOW) + 70,), PET: (int(NOW) + 10,)})
    got = wakeup.ends(village, NOW)
    assert sorted(got["builders"]) == [NOW + 50, NOW + 100] and got["lab"] == [NOW + 70]  # (pets: no)
    assert wakeup.ends(None, NOW) == {"builders": [], "lab": [], "bb_builders": [], "bb_lab": []}


def test_left_to_start_drops_picks_with_every_copy_under_way(tmp_path):
    path = tmp_path / "x.upgradable.json"
    village = townhall.Village(14, {townhall.LABORATORY: (12, 1)}, finishing={CANNON: (int(NOW) + 99,)},
                               counts={CANNON: 1})
    assert upgradable.left_to_start(path, village, "buildings", ("Cannon",), NOW) is None  # never read
    upgradable.save(path, "buildings", village, {"Cannon", "Mortar"}, "2026-11-12")
    assert upgradable.left_to_start(path, village, "buildings", ("Cannon",), NOW) == set()
    assert upgradable.left_to_start(path, village, "buildings", None, NOW) == {"Mortar"}
    village.counts[CANNON] = 2  # one of two: the other can still go
    assert upgradable.left_to_start(path, village, "buildings", ("Cannon",), NOW) == {"Cannon"}


# -- the scheduled task ------------------------------------------------------------

def test_the_task_runs_once_at_the_time_from_cocfarms_folder():
    xml = wakeup.task_xml(datetime(2026, 11, 13, 7, 5), r"C:\Apps\CO & CO\COCFARM.exe", ["--start"], r"C:\Apps")
    assert "<StartBoundary>2026-11-13T07:05:00</StartBoundary>" in xml
    assert r"<Command>C:\Apps\CO &amp; CO\COCFARM.exe</Command>" in xml
    assert "<Arguments>--start</Arguments>" in xml and r"<WorkingDirectory>C:\Apps</WorkingDirectory>" in xml
    assert "<StartWhenAvailable>true</StartWhenAvailable>" in xml
    assert "<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>" in xml
    assert "<WakeToRun>false</WakeToRun>" in xml


def test_the_command_from_source_opens_the_window_to_start(monkeypatch):
    monkeypatch.delattr("sys.frozen", raising=False)
    program, args, folder = wakeup.command()
    assert args == ["-m", "farmbot", "gui", "--start"] and program.lower().endswith((".exe", "python"))
    monkeypatch.setattr("sys.frozen", True, raising=False)
    assert wakeup.command()[1] == ["gui", "--start"]  # (COCFARM.exe passes them to the CLI as they are)
    from farmbot.cli import build_parser

    assert build_parser().parse_args(wakeup.command()[1]).start


class _Schtasks:
    def __init__(self, create=0, held=None, there=0):
        self.calls, self.create, self.held, self.there = [], create, held, there
        self.xml = None

    def __call__(self, cmd, **kw):
        self.calls.append(cmd[1])
        if cmd[1] == "/Create":
            with open(cmd[cmd.index("/XML") + 1], encoding="utf-16") as fh:
                self.xml = fh.read()
            return subprocess.CompletedProcess(cmd, self.create, "", "denied" if self.create else "")
        if cmd[1] == "/Query":
            if "/XML" in cmd:
                return subprocess.CompletedProcess(cmd, 0, self.held if self.held is not None else self.xml, "")
            return subprocess.CompletedProcess(cmd, self.there, "", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")


def test_the_wake_up_is_relied_on_only_once_windows_holds_it():
    at = datetime(2026, 11, 13, 7, 5)
    run = _Schtasks()
    assert wakeup.schedule(at, run) and run.calls == ["/Create", "/Query"]
    assert "<StartBoundary>2026-11-13T07:05:00</StartBoundary>" in run.xml
    run = _Schtasks(held="<Task/>")  # not as set: deleted, not relied on
    assert not wakeup.schedule(at, run) and run.calls == ["/Create", "/Query", "/Query", "/Delete"]
    run = _Schtasks(create=1)
    assert not wakeup.schedule(at, run) and run.calls == ["/Create"]


def test_cancel_deletes_only_a_task_thats_there():
    run = _Schtasks(there=1)
    assert not wakeup.cancel(run) and run.calls == ["/Query"]
    run = _Schtasks()
    assert wakeup.cancel(run) and run.calls == ["/Query", "/Delete"]


# -- the bot ---------------------------------------------------------------------------

def _bot(tmp_path, scheduled=None, now=datetime(2026, 11, 12, 12)):
    cfg = Config()
    cfg.upgrade.enabled = cfg.upgrade.wake_up = True
    stopped, rests = [], []
    game = SimpleNamespace(habits=set(), device=SimpleNamespace(stop_app=stopped.append))
    path = tmp_path / "village.json"
    bot = Bot(game, cfg, now=lambda: now, village_path=lambda name: path,
              schedule_wake=None if scheduled is None else (lambda at: scheduled.append(at) or True))
    bot.locked = dict
    bot._rest = rests.append
    bot.checkpoint = lambda: None
    bot.notifier = SimpleNamespace(send=lambda *a, **k: None)
    return bot, stopped, rests


def _busy_village(builder_end, lab_end, made=None):
    return townhall.Village(14, {townhall.LABORATORY: (12, 1)}, finishing={CANNON: (int(builder_end),),
                                                                            BARBARIAN: (int(lab_end),)},
                            timestamp=int(made if made is not None else min(builder_end, lab_end) - 60))


def _reads(bot, monkeypatch, make):
    """The export, read by the bot's own throttle: ``make()`` -> the village read (None: it fails)."""
    from farmbot import bot as bot_module

    monkeypatch.setattr(bot_module.village, "clear_popups", lambda g: None)
    reads = []

    def know():
        reads.append(1)
        got = make()
        if got is not None:
            bot.village = got

    bot.know_village = know
    return reads


def test_the_bot_closes_until_the_first_upgrade_is_done(tmp_path, monkeypatch):
    now = datetime(2026, 11, 12, 12)
    scheduled = []
    bot, stopped, rests = _bot(tmp_path, scheduled, now)
    t = now.timestamp()
    reads = _reads(bot, monkeypatch, lambda: _busy_village(t + 7200, t + 3600, t))
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 1)
    assert bot._leave_for_upgrades()
    assert reads == [1]  # read once: something was started
    assert scheduled == [datetime(2026, 11, 12, 13, 1)] and bot.left_until == scheduled[0]
    assert stopped == [bot.config.device.package] and rests == []


def test_without_the_task_it_waits_with_cocfarm_open(tmp_path, monkeypatch):
    now = datetime(2026, 11, 12, 12)
    bot, stopped, rests = _bot(tmp_path, None, now)
    t = now.timestamp()
    _reads(bot, monkeypatch, lambda: _busy_village(t + 3600, t + 7200, t))
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 0)
    assert bot._leave_for_upgrades() and bot.left_until is None
    assert rests == [3660.0]


def test_soon_it_waits_rather_than_closing(tmp_path, monkeypatch):
    now = datetime(2026, 11, 12, 12)
    scheduled = []
    bot, stopped, rests = _bot(tmp_path, scheduled, now)
    t = now.timestamp()
    _reads(bot, monkeypatch, lambda: _busy_village(t + 300, t + 7200, t))
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 1)
    assert bot._leave_for_upgrades() and scheduled == [] and rests == [360.0]


def test_recent_village_data_isnt_read_again(tmp_path, monkeypatch):
    now = datetime(2026, 11, 12, 12)
    scheduled = []
    bot, stopped, rests = _bot(tmp_path, scheduled, now)
    t = now.timestamp()
    bot.village = _busy_village(t + 7200, t + 7200, t - 600)  # read 10 minutes ago
    reads = _reads(bot, monkeypatch, lambda: None)
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 0)
    assert bot._leave_for_upgrades() and reads == [] and len(scheduled) == 1


def test_a_free_builder_farms_on_without_reading_the_export(tmp_path, monkeypatch):
    bot, stopped, rests = _bot(tmp_path, [])
    bot.village = _busy_village(NOW + 3600, NOW + 3600, NOW - 86400)
    reads = _reads(bot, monkeypatch, lambda: None)
    bot._upgrade_report = ({"builders_left": 1, "lab_free": 0}, 0)
    assert not bot._leave_for_upgrades() and stopped == [] and reads == []


def test_no_export_no_closing_and_not_tried_each_round(tmp_path, monkeypatch):
    clock = [datetime(2026, 11, 12, 12)]
    bot, stopped, rests = _bot(tmp_path, [])
    bot._now = lambda: clock[0]
    reads = _reads(bot, monkeypatch, lambda: None)
    for minutes in (0, 10, 20, 31):
        clock[0] = datetime(2026, 11, 12, 12, minutes)
        bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 0)
        assert not bot._leave_for_upgrades()
    assert stopped == [] and rests == [] and reads == [1, 1]  # (every 30 minutes at most)


def test_builders_with_nothing_left_count_the_town_hall_and_heroes(tmp_path):
    bot, _, _ = _bot(tmp_path, [])
    u = bot.config.upgrade
    u.only = ["Cannon"]
    bot.village = townhall.Village(14, {townhall.LABORATORY: (12, 1)}, counts={CANNON: 1},
                                   finishing={CANNON: (int(NOW) + 999,)})
    path = upgradable.path_for(tmp_path / "village.json")
    upgradable.save(path, "buildings", bot.village, {"Cannon", "Town Hall", "Wall"}, "2026-11-12")
    both = {"builders": True, "lab": False}
    assert bot._slots_left(both)["builders"] is False  # the Town Hall's left
    u.town_hall = False
    assert bot._slots_left(both)["builders"] is True  # (the Cannon: upgrading)
    u.only = []
    upgradable.save(path, "buildings", bot.village, {"Cannon", "Wall"}, "2026-11-12")
    assert bot._slots_left(both)["builders"] is True  # (walls: their own settings)


def test_off_it_does_nothing(tmp_path):
    bot, stopped, rests = _bot(tmp_path, [])
    bot.config.upgrade.wake_up = False
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 1)
    assert not bot._leave_for_upgrades() and bot._upgrade_report is None


def test_pause_when_idle_rests_with_cocfarm_open_even_with_the_task_at_hand(tmp_path, monkeypatch):
    """Pause when there's nothing left to upgrade: no scheduled task, the
    game closed until the first upgrade is done (any emulator or phone)."""
    now = datetime(2026, 11, 12, 12)
    scheduled = []
    bot, stopped, rests = _bot(tmp_path, scheduled, now)
    bot.config.upgrade.wake_up, bot.config.upgrade.pause_when_idle = False, True
    t = now.timestamp()
    _reads(bot, monkeypatch, lambda: _busy_village(t + 3600, t + 7200, t))
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 0)
    assert bot._leave_for_upgrades() and bot.left_until is None
    assert scheduled == [] and stopped == [bot.config.device.package] and rests == [3660.0]


def test_pause_when_idle_farms_on_while_a_builder_is_free(tmp_path, monkeypatch):
    bot, stopped, rests = _bot(tmp_path, [])
    bot.config.upgrade.wake_up, bot.config.upgrade.pause_when_idle = False, True
    bot.village = _busy_village(NOW + 3600, NOW + 3600, NOW - 86400)
    _reads(bot, monkeypatch, lambda: None)
    bot._upgrade_report = ({"builders_left": 1, "lab_free": 0}, 0)
    assert not bot._leave_for_upgrades() and stopped == [] and rests == []


def test_pause_when_idle_round_trips_through_the_file(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farmbot.toml"
    path.write_text('[upgrade]\npause_when_idle = true\n', encoding="utf-8")
    assert load_config(path).upgrade.pause_when_idle is True
    assert Config().upgrade.pause_when_idle is False


# -- the window ------------------------------------------------------------------------

def test_an_open_cocfarm_is_told_to_start():
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtNetwork import QLocalServer
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from farmbot.gui_wake import hand_over_start

    name = "cocfarm-test-" + str(id(object()))
    assert not hand_over_start(name)  # none open
    server = QLocalServer()
    assert server.listen(name)
    came = []
    server.newConnection.connect(lambda: came.append(server.nextPendingConnection()))
    assert hand_over_start(name)
    for _ in range(50):
        QCoreApplication.processEvents()
        if came:
            break
    assert came
    server.close()


def test_opening_cocfarm_again_brings_up_the_open_one(tmp_path, monkeypatch):
    """Discord, 4 Dec: COCFARM could be opened twice on the same settings
    (two would play the same farms). The second shows the first and closes;
    another COCFARM folder still opens beside it."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtNetwork import QLocalServer
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from farmbot import cli
    from farmbot.gui_wake import bring_up_open, show_pipe

    here, other = tmp_path / "a", tmp_path / "b"
    assert show_pipe(here) == show_pipe(here / ".." / "a") != show_pipe(other)
    name = "cocfarm-test-show-" + str(id(object()))
    assert not bring_up_open(here, name)  # none open
    server = QLocalServer()
    assert server.listen(name)
    came = []
    server.newConnection.connect(lambda: came.append(server.nextPendingConnection()))
    assert bring_up_open(here, name)
    for _ in range(50):
        QCoreApplication.processEvents()
        if came:
            break
    assert came
    server.close()
    # Opened again: no window built, the open one brought up.
    monkeypatch.setattr("farmbot.gui_wake.bring_up_open", lambda folder: True)
    monkeypatch.setattr("farmbot.splash.show", lambda: (_ for _ in ()).throw(AssertionError("a second window")))
    assert cli.main(["-c", str(here / "farmbot.toml"), "gui"]) == 0


def test_the_order_shows_whats_upgrading(monkeypatch):
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from qfluentwidgets import ListWidget

    from farmbot import gui
    from farmbot.gui import Picks, toggle_button

    monkeypatch.setattr(gui.time, "time", lambda: NOW)
    village = townhall.Village(14, {}, finishing={CANNON: (int(NOW) + 3 * 86400 + 5 * 3600,)}, counts={CANNON: 8})
    notes = gui._busy_notes(village, "buildings", ("Cannon", "Mortar"))
    assert list(notes) == ["Cannon"] and notes["Cannon"][0] == "1/8, 3d 5h left"
    assert notes["Cannon"][1].startswith("1 of 8 upgrading: the first done ")
    village.finishing[CANNON] = (int(NOW) - 60,)
    assert gui._busy_notes(village, "buildings", ("Cannon",))["Cannon"][0] == "1/8, done by now"
    buttons = {n: toggle_button(n) for n in ("Cannon", "Mortar")}
    picks = Picks(buttons, ListWidget())
    picks.binding.set(["Cannon", "Mortar"])
    picks.set_busy({"Cannon": ("1/8 upgrading 3d 5h", "long")})
    assert picks.order.item(0).text() == "1.  Cannon  · 1/8 upgrading 3d 5h"
    assert picks.order.item(0).toolTip() == "long" and picks.order.item(1).text() == "2.  Mortar"


def test_time_left_reads_short():
    assert upgradable.time_left(3 * 86400 + 18 * 3600 + 59) == "3d 18h"
    assert upgradable.time_left(5 * 3600 + 20 * 60) == "5h 20m"
    assert upgradable.time_left(5) == "1m"


# -- the Builder's Apprentice and Lab Assistant -------------------------------------------

def test_a_helper_put_on_an_upgrade_brings_its_end_forward():
    h = 3600
    assert townhall.helped_end(0, 10 * h, 8, 0) == 2 * h  # ready: 1 hour does 9, then 1 more
    assert townhall.helped_end(0, 30 * h, 8, h) == 22 * h  # one hour of help, an hour from now
    assert townhall.helped_end(0, 5 * h, 8, 22 * h + h // 2) == h  # half an hour of help left now
    assert townhall.helped_end(0, 3 * h, 8, 5 * h) == 3 * h  # done before it's ready again
    assert townhall.helped_end(0, 90 * h, 8, 4 * h) == 66 * h  # three more hours of help: 24 saved


def test_the_export_ends_count_the_helper_on_them():
    import json

    data = {"timestamp": 1000, "buildings": [{"data": townhall.TOWN_HALL, "lvl": 14, "cnt": 1}],
            "helpers": [{"data": townhall.BUILDERS_APPRENTICE, "lvl": 8, "helper_cooldown": 0},
                        {"data": townhall.LAB_ASSISTANT, "lvl": 2, "helper_cooldown": 0}],
            "traps": [{"data": 12000002, "lvl": 11, "timer": 10 * 3600, "helper_recurrent": True},
                      {"data": 12000006, "lvl": 4, "timer": 10 * 3600}],
            "units": [{"data": BARBARIAN, "lvl": 9, "timer": 6 * 3600, "helper_recurrent": True}]}
    v = townhall.parse(json.dumps(data))
    assert v.finishing[12000002] == (1000 + 2 * 3600,)  # the apprentice's
    assert v.finishing[12000006] == (1000 + 10 * 3600,)  # no helper on it
    assert v.finishing[BARBARIAN] == (1000 + 4 * 3600,)  # the lab assistant's (level 2: 3 hours an hour)


# -- the builder base ----------------------------------------------------------------------

def test_the_builder_bases_ends_are_read_by_who_works_on_them():
    import json

    data = {"timestamp": 1000, "buildings": [{"data": townhall.TOWN_HALL, "lvl": 14, "cnt": 1}],
            "buildings2": [{"data": 1000034, "lvl": 9, "timer": 500}, {"data": 1000035, "lvl": 3, "cnt": 2}],
            "heroes2": [{"data": 28000003, "lvl": 20, "timer": 300}],
            "units2": [{"data": 4000031, "lvl": 10, "timer": 900}]}
    v = townhall.parse(json.dumps(data))
    assert v.builder_finishing == {"builders": (1300, 1500), "lab": (1900,)}
    assert v.finishing == {}  # (the home village's: apart)
    got = wakeup.ends(v, 1400)
    assert got["bb_builders"] == [1500] and got["bb_lab"] == [1900] and got["builders"] == []


def _bb_bot(tmp_path, mode, scheduled):
    bot, stopped, rests = _bot(tmp_path, scheduled)
    bot.config.bot.mode = mode
    bot.config.builder.upgrade = True
    return bot, stopped, rests


def _both_busy(t, home_end, bb_end, made):
    v = _busy_village(home_end, home_end, made)
    v.builder_finishing = {"builders": (int(bb_end),)} if bb_end else {}
    return v


def test_mode_home_leaves_the_builder_base_out(tmp_path, monkeypatch):
    scheduled = []
    bot, stopped, rests = _bb_bot(tmp_path, "home", scheduled)
    t = NOW
    _reads(bot, monkeypatch, lambda: _both_busy(t, t + 7200, None, t))
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 1)
    assert bot._leave_for_upgrades() and scheduled == [datetime(2026, 11, 12, 14, 1)]


def test_auto_looks_at_the_builder_base_before_closing(tmp_path, monkeypatch):
    scheduled = []
    bot, stopped, rests = _bb_bot(tmp_path, "auto", scheduled)
    t = NOW
    _reads(bot, monkeypatch, lambda: _both_busy(t, t + 7200, None, t))
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 1)
    # Its builders not looked at yet: off there (the round ends: no battle at home).
    assert bot._leave_for_upgrades() and scheduled == [] and stopped == []
    assert bot._wake_visit == "builder" and bot.playing() == "builder"


def test_auto_closes_until_the_first_end_in_either_village(tmp_path, monkeypatch):
    scheduled = []
    bot, stopped, rests = _bb_bot(tmp_path, "auto", scheduled)
    t = NOW
    _reads(bot, monkeypatch, lambda: _both_busy(t, t + 7200, t + 3600, t))
    bot._bb_report = ({"builders_left": 0, "lab_free": 0}, t - 60)
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 1)
    assert bot._leave_for_upgrades() and scheduled == [datetime(2026, 11, 12, 13, 1)]


def test_a_builder_base_upgrade_done_since_it_looked_sends_it_back_there(tmp_path, monkeypatch):
    scheduled = []
    bot, stopped, rests = _bb_bot(tmp_path, "auto", scheduled)
    t = NOW
    _reads(bot, monkeypatch, lambda: _both_busy(t, t + 7200, t - 10, t))
    bot._bb_report = ({"builders_left": 0, "lab_free": 0}, t - 600)  # looked before it was done
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 1)
    assert bot._leave_for_upgrades() and scheduled == [] and bot._wake_visit == "builder"


def test_a_free_home_builder_farms_at_home_in_auto(tmp_path, monkeypatch):
    bot, stopped, rests = _bb_bot(tmp_path, "auto", [])
    bot.village = _both_busy(NOW, NOW + 3600, NOW + 3600, NOW - 60)
    bot._upgrade_report = ({"builders_left": 1, "lab_free": 0}, 0)
    assert not bot._leave_for_upgrades() and bot._wake_visit == "home" and bot.playing() == "home"


def test_the_builder_base_sails_home_once_to_decide(tmp_path):
    bot, stopped, rests = _bb_bot(tmp_path, "builder", [])
    bot._bb_report = ({"builders_left": 0, "lab_free": 0}, NOW)
    assert bot._bb_go_home() and bot._wake_visit == "home" and bot.playing() == "home"
    assert not bot._bb_go_home()  # (decided at home since: farms on there)
    bot._bb_report = ({"builders_left": 1, "lab_free": 0}, NOW)
    bot._bb_sent_home = False
    assert not bot._bb_go_home()  # a builder free: farms there for the loot


def test_mode_builder_decides_at_home_with_the_builder_base_alone(tmp_path, monkeypatch):
    scheduled = []
    bot, stopped, rests = _bb_bot(tmp_path, "builder", scheduled)
    bot.config.upgrade.enabled = False  # (the home village's upgrades off: it still works)
    t = NOW
    reads = _reads(bot, monkeypatch, lambda: _both_busy(t, t + 600, t + 5400, t))
    bot._bb_report = ({"builders_left": 0, "lab_free": 0}, t)
    bot._bb_started = True
    bot._wake_visit = "home"
    assert bot._leave_for_upgrades() and reads == [1]  # read: what the builder base started
    assert scheduled == [datetime(2026, 11, 12, 13, 31)]  # (the home village's end: not counted)
    assert not bot._bb_started


def test_mode_builder_with_nothing_known_doesnt_battle_at_home(tmp_path, monkeypatch):
    bot, stopped, rests = _bb_bot(tmp_path, "builder", [])
    bot.config.builder.upgrade_lab = False
    bot.village = _both_busy(NOW, NOW + 600, None, NOW - 60)  # (no end there in the export)
    bot._bb_report = ({"builders_left": 0, "lab_free": None}, NOW)
    bot._wake_visit = "home"
    assert bot._leave_for_upgrades() and stopped == []  # "stop": back to the builder base, no battle here
    assert bot._wake_visit is None and bot.playing() == "builder"


def test_a_builder_base_with_nothing_left_doesnt_hold_auto_open(tmp_path, monkeypatch):
    scheduled = []
    bot, stopped, rests = _bb_bot(tmp_path, "auto", scheduled)
    t = NOW
    _reads(bot, monkeypatch, lambda: _both_busy(t, t + 7200, None, t))
    # Free there, but with full storages nothing started: maxed.
    bot._bb_report = ({"builders_left": 1, "lab_free": 1, "spent": {"bb_builders": True, "bb_lab": True}}, t - 60)
    bot._upgrade_report = ({"builders_left": 0, "lab_free": 0}, 1)
    assert bot._leave_for_upgrades() and scheduled == [datetime(2026, 11, 12, 14, 1)]
    assert bot._bb_go_home() and bot._wake_visit == "home"  # (there: nothing to farm for, so home to decide)


def test_what_the_builder_base_started_must_be_read_before_closing(tmp_path, monkeypatch):
    scheduled = []
    bot, stopped, rests = _bb_bot(tmp_path, "builder", scheduled)
    t = NOW
    bot.village = _both_busy(t, t + 7200, t + 3600, t - 60)  # recent, but from before the start
    reads = _reads(bot, monkeypatch, lambda: None)  # the read fails
    bot._bb_report = ({"builders_left": 0, "lab_free": 0}, t)
    bot._bb_started, bot._wake_visit = True, "home"
    assert bot._leave_for_upgrades() and reads == [1] and scheduled == [] and stopped == []
    assert bot._bb_started  # (read again next time)


def test_an_idle_apprentice_goes_on_the_upgrade_with_the_most_time_left():
    h = 3600
    v = townhall.Village(14, {}, finishing={CANNON: (int(NOW) + 5 * h,), HERO: (int(NOW) + 30 * h,),
                                            BARBARIAN: (int(NOW) + 50 * h,)},
                         helpers={townhall.BUILDERS_APPRENTICE: (8, 0)})
    assert townhall.apprentice_job(v, NOW) == HERO  # (research: not his)
    v.finishing = {CANNON: (int(NOW) + h // 2,)}
    assert townhall.apprentice_job(v, NOW) is None  # done within the hour: not worth it
    v.finishing, v.helping = {CANNON: (int(NOW) + 9 * h,)}, {townhall.BUILDERS_APPRENTICE: CANNON}
    assert townhall.apprentice_job(v, NOW) is None  # on one already
    v.helping, v.helpers = {}, {}
    assert townhall.apprentice_job(v, NOW) is None  # not unlocked


def test_a_helper_on_a_finished_upgrade_is_idle():
    import json

    data = {"timestamp": 1000, "buildings": [{"data": townhall.TOWN_HALL, "lvl": 14, "cnt": 1}],
            "helpers": [{"data": townhall.BUILDERS_APPRENTICE, "lvl": 8}, {"data": townhall.LAB_ASSISTANT, "lvl": 0}],
            "traps": [{"data": 12000002, "lvl": 11, "timer": 10 * 3600, "helper_recurrent": True}],
            "spells": [{"data": 26000010, "lvl": 5, "helper_recurrent": True}]}  # (done: no timer)
    v = townhall.parse(json.dumps(data))
    assert v.helping == {townhall.BUILDERS_APPRENTICE: 12000002}
    assert townhall.LAB_ASSISTANT not in v.helpers  # (level 0: not unlocked)


# -- putting the apprentice to work (real screens) ---------------------------------------------

def _apprentice_game(make_game_real, start="apprentice_idle", who="apprentice"):
    from tests.conftest import fixture

    state = [start]
    flow = {  # screen -> (tap area x0, y0, x1, y1, the screen it leads to)
        "idle": [(530, 280, 680, 335, "window")],
        "window": [(985, 370, 1110, 420, "confirm"), (1060, 100, 1150, 180, "idle")],
        "confirm": [(310, 545, 380, 610, "ticked")],
        "ticked": [(430, 635, 750, 740, "working")],
        "working": [(1060, 100, 1150, 180, "busy_list")],
    }
    flow = {f"{who}_{k}": [(*a[:4], f"{who}_{a[4]}") for a in v] for k, v in flow.items()}

    def on_tap(x, y):
        for x0, y0, x1, y1, nxt in flow.get(state[0], ()):
            if x0 <= x <= x1 and y0 <= y <= y1:
                state[0] = nxt
                return

    game, device = make_game_real(lambda d: fixture(state[0] + ".webp"), on_tap)
    return game, device, state


@pytest.fixture
def make_game_real(real_vision):
    import random

    from farmbot.game import Game
    from tests.conftest import FakeClock, FakeDevice

    def make(screens, on_tap=None):
        device, clock = FakeDevice(screens, on_tap), FakeClock()
        game = Game(device, real_vision, sleep=clock.sleep, clock=clock, ui_scale=1.0)
        game.rng = random.Random(0)
        return game, device
    return make


def test_an_idle_apprentice_is_put_on_the_top_row_and_kept_there(make_game_real):
    from farmbot.tasks import helpers

    game, device, state = _apprentice_game(make_game_real)
    assert helpers.assign_apprentice(game)
    assert state[0] == "apprentice_busy_list"  # assigned (box ticked), his window closed, the list open


def test_a_working_apprentice_is_left_alone(make_game_real):
    from farmbot.tasks import helpers

    game, device, state = _apprentice_game(make_game_real, "apprentice_busy_list")
    assert not helpers.assign_apprentice(game) and device.taps == []


def test_an_idle_lab_assistant_is_put_on_the_top_row_and_kept_there(make_game_real):
    from farmbot.tasks import helpers

    game, device, state = _apprentice_game(make_game_real, "lab_idle", "lab")
    assert helpers.assign_helper(game, helpers.LAB_ASSISTANT)
    assert state[0] == "lab_busy_list"  # assigned (box ticked), his window closed, the list open


def test_a_working_lab_assistant_is_left_alone(make_game_real):
    from farmbot.tasks import helpers

    game, device, state = _apprentice_game(make_game_real, "lab_busy_list", "lab")
    assert not helpers.assign_helper(game, helpers.LAB_ASSISTANT) and device.taps == []


def test_each_helper_is_known_only_by_his_own_face(make_game_real):
    from farmbot.tasks import helpers
    from tests.conftest import fixture

    for screen, helper, other in (("lab_idle", helpers.LAB_ASSISTANT, helpers.APPRENTICE),
                                  ("apprentice_idle", helpers.APPRENTICE, helpers.LAB_ASSISTANT)):
        game, _ = make_game_real(lambda d, s=screen: fixture(s + ".webp"))
        game.refresh()
        assert helpers.idle_bubble(game, helper) is not None, screen
        assert helpers.idle_bubble(game, other) is None, screen
