"""Emulators side by side: the port map, claims across COCFARM programs,
BlueStacks moved off the others' ports, and LDPlayer's leftover service."""

import os

import pytest

from farmbot import bluestacks, claims, portmap
from farmbot.config import DeviceConfig
from farmbot.instances import Choice
from farmbot.mumu import _end_rivals  # (the real one: conftest swaps it out for every test)

from tests.test_bluestacks import Clock, FakeAdb, make_install


def mumu(index):
    return DeviceConfig(mode="mumu", mumu_index=index)


def ld(index, which="LDPlayer 9"):
    return DeviceConfig(mode="ldplayer", ldplayer_index=index, ldplayer=which)


def blue(name="Pie64"):
    return DeviceConfig(mode="bluestacks", bluestacks_instance=name)


# --- the port map ---------------------------------------------------------

def test_mumus_first_instance_holds_5555_and_7555_too():
    assert portmap.ports_of(mumu(0)) == {16384, 5555, 7555}
    assert portmap.ports_of(mumu(1)) == {16416}


def test_mumu_uses_the_port_it_reports():
    found = [Choice("1", "1: MuMu", "mumu", port=16450)]
    assert portmap.ports_of(mumu(1), found) == {16450}


def test_ldplayer_9_and_14_are_one_numbering():
    assert portmap.ports_of(ld(2, "LDPlayer 9")) == portmap.ports_of(ld(2, "LDPlayer 14")) == {5559}
    assert portmap.clash(ld(2, "LDPlayer 14"), {3: ld(2, "LDPlayer 9")}) == 3
    assert portmap.clash(ld(1, "LDPlayer 14"), {3: ld(2, "LDPlayer 9")}) is None


def test_ldplayers_first_instance_clashes_with_mumus_first():
    assert portmap.clash(ld(0), {1: mumu(0)}) == 1
    assert portmap.clash(ld(0), {1: mumu(1)}) is None
    assert not portmap.movable(ld(0), mumu(0))


def test_bluestacks_clash_is_movable():
    found = [Choice("Pie64", "Pie64", "bluestacks", port=5555)]
    assert portmap.clash(blue(), {1: mumu(0)}, found) == 1
    assert portmap.movable(blue(), mumu(0))


def test_one_instance_never_clashes_with_itself():
    assert portmap.clash(ld(1), {2: ld(1)}) is None


def test_new_ldplayer_avoids_every_taken_port():
    others = [mumu(0), ld(3, "LDPlayer 9"), blue()]
    found = [Choice("2", "2: LDPlayer-2", "ldplayer", install="LDPlayer 14"),
             Choice("1", "1: LDPlayer-1", "ldplayer", install="LDPlayer 9")]
    avoid = portmap.ldplayer_avoid("LDPlayer 9", others, found)
    assert 0 in avoid  # MuMu's 5555
    assert 3 in avoid  # the other farm's
    assert 2 in avoid  # LDPlayer 14's instance: same numbering
    assert 1 not in avoid  # this LDPlayer's own (it can't make it again anyway)


def test_bluestacks_moves_off_the_others_ports():
    assert portmap.bluestacks_port(5555, {5555, 7555, 16384}) == 5705
    assert portmap.bluestacks_port(5705, {5555}, used=[5715]) is None  # already off them: kept
    assert portmap.bluestacks_port(5705, {5705}, used=[5715]) == 5725
    assert portmap.bluestacks_port(5561, set()) == 5705  # LDPlayer's range: moved before it clashes
    assert portmap.bluestacks_port(5565 + 1, set()) is None  # an odd port, outside LDPlayer's numbering
    assert portmap.bluestacks_port(None, set()) is None


def test_bluestacks_is_given_a_free_port_before_it_starts(tmp_path, monkeypatch):
    install = bluestacks.find_install(registry=lambda k: make_install(tmp_path) if k.endswith("_nxt") else None,
                                      defaults=())
    monkeypatch.setattr(bluestacks, "other_ports", lambda cfg: {5555, 7555, 16384})
    changed = []
    clock = Clock()
    bluestacks.open_device(DeviceConfig(), sleep=clock.sleep, find=lambda: install, running=lambda: True,
                           start=lambda *a: None, make=FakeAdb, clock=clock,
                           apply=lambda inst, instance, changes: changed.append(changes))
    assert changed and changed[0]["adb_port"] == changed[0]["status.adb_port"] == 5705


def test_bluestacks_keeps_its_port_without_other_emulators(tmp_path, monkeypatch):
    install = bluestacks.find_install(registry=lambda k: make_install(tmp_path) if k.endswith("_nxt") else None,
                                      defaults=())
    monkeypatch.setattr(bluestacks, "other_ports", None)
    changed = []
    clock = Clock()
    bluestacks.open_device(DeviceConfig(), sleep=clock.sleep, find=lambda: install, running=lambda: True,
                           start=lambda *a: None, make=FakeAdb, clock=clock,
                           apply=lambda inst, instance, changes: changed.append(changes))
    assert all("adb_port" not in c for c in changed)


# --- claims across COCFARM programs ---------------------------------------

@pytest.fixture
def folder(tmp_path):
    return tmp_path / "claims"


def test_a_claim_held_by_another_running_program_is_refused(folder, monkeypatch):
    monkeypatch.setattr(claims, "_alive", lambda pid: True)
    name = claims.instance_name(mumu(0))
    assert claims.claim(name, 1, folder, pid=100) is None
    assert claims.claim(name, 3, folder, pid=200) == 1
    assert claims.held_elsewhere(name, folder, pid=200)
    assert not claims.held_elsewhere(name, folder, pid=100)
    assert claims.played_elsewhere("mumu", folder, pid=200) == 1
    assert claims.played_elsewhere("ldplayer", folder, pid=200) is None


def test_a_claim_of_an_ended_program_is_taken_over(folder, monkeypatch):
    monkeypatch.setattr(claims, "_alive", lambda pid: pid == 200)
    name = claims.account_name("Chief")
    assert claims.claim(name, 1, folder, pid=100) is None
    assert claims.claim(name, 2, folder, pid=200) is None  # 100 has ended
    assert claims.held_elsewhere(name, folder, pid=300)


def test_a_claim_whose_process_id_was_given_to_another_program_is_taken_over(folder, monkeypatch):
    monkeypatch.setattr(claims, "_alive", lambda pid: True)
    started = {100: 1111}
    monkeypatch.setattr(claims, "_started", lambda pid: started.get(pid))
    name = claims.instance_name(mumu(0))
    assert claims.claim(name, 1, folder, pid=100) is None
    assert claims.claim(name, 2, folder, pid=200) == 1  # still that program
    started[100] = 2222  # COCFARM crashed; Windows gave its id to another program
    assert claims.claim(name, 2, folder, pid=200) is None


def test_only_the_holder_releases_a_claim(folder, monkeypatch):
    monkeypatch.setattr(claims, "_alive", lambda pid: True)
    name = claims.instance_name(ld(1))
    claims.claim(name, 1, folder, pid=100)
    claims.release(name, folder, pid=200)
    assert claims.held_elsewhere(name, folder, pid=200)
    claims.release(name, folder, pid=100)
    assert not claims.held_elsewhere(name, folder, pid=200)


def test_ldplayer_versions_are_claimed_apart():
    assert claims.instance_name(ld(1, "LDPlayer 9")) != claims.instance_name(ld(1, "LDPlayer 14"))


def test_this_program_is_alive():
    assert claims._alive(os.getpid())
    assert not claims._alive(0)
    assert claims._started(os.getpid()) == claims._started(os.getpid())


# --- LDPlayer's leftover service and MuMu ---------------------------------

def test_ldplayers_service_is_ended_only_when_no_ldplayer_instance_runs():
    ended = []
    assert _end_rivals(running=lambda: False, kill=lambda exe: ended.append(exe) or True)
    assert ended == ["Ld9BoxSVC.exe"]
    ended.clear()
    assert not _end_rivals(running=lambda: True, kill=lambda exe: ended.append(exe) or True)
    assert ended == []


def test_ldplayers_service_is_left_while_an_ldplayer_farm_starts(monkeypatch):
    from farmbot import instances, ldplayer

    monkeypatch.setattr(ldplayer, "find_installs", list)
    monkeypatch.setattr(instances, "active", {1: mumu(0), 2: ld(1)})
    monkeypatch.setattr(instances, "current", lambda: 1)
    ended = []
    assert not _end_rivals(kill=lambda exe: ended.append(exe) or True)  # farm 2 is starting LDPlayer
    monkeypatch.setattr(instances, "active", {1: mumu(0)})
    assert _end_rivals(kill=lambda exe: ended.append(exe) or True)
    assert ended == ["Ld9BoxSVC.exe"]


def test_nothing_ended_when_the_service_is_not_running():
    assert not _end_rivals(running=lambda: False, kill=lambda exe: False)


# --- a Windows in another language -----------------------------------------

def test_windows_commands_are_read_in_the_console_code_page(monkeypatch):
    # French netstat: "État" is 0x90 in cp850, which cp1252 can't read.
    import subprocess

    from farmbot import ports
    out = "  Proto  Adresse locale  Adresse distante  \x90tat\n  TCP  0.0.0.0:5555  0.0.0.0:0  LISTENING  42\n"
    seen = {}

    def run(cmd, **kw):
        seen.update(kw)
        raw = out.encode("latin-1")
        return subprocess.CompletedProcess(cmd, 0, raw.decode(kw["encoding"], kw["errors"]) if kw.get("text") else raw)

    monkeypatch.setattr(ports.subprocess, "run", run)
    monkeypatch.setattr(ports.sys, "platform", "win32")
    assert ports.listening_pid(5555) == 42
    assert seen["errors"] == "replace"


def test_ldconsole_output_in_the_ansi_code_page_is_read(monkeypatch):
    import subprocess

    from farmbot import ldplayer
    monkeypatch.setattr(ldplayer.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "0,Équipe\n".encode("cp1252"), b""))
    assert ldplayer._run(["ldconsole"]).startswith("0,")
    monkeypatch.setattr(ldplayer.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "0,Équipe\n".encode(), b""))
    assert ldplayer._run(["ldconsole"]) == "0,Équipe\n"


def test_a_listening_port_is_found_in_any_language():
    from farmbot import ports
    for state in ("LISTENING", "ABHÖREN", "ESCUCHANDO", "IN ASCOLTO", "NASŁUCHIWANIE"):
        netstat = ("  TCP  127.0.0.1:5555  127.0.0.1:61000  ESTABLISHED  7\n"  # a connection to it: not the owner
                   f"  TCP  0.0.0.0:5555  0.0.0.0:0  {state}  42\n"
                   f"  TCP  [::]:15555  [::]:0  {state}  9\n")
        assert ports.listening_pid(5555, netstat) == 42, state
        assert ports.listening_pid(15555, netstat) == 9
        assert ports.listening_pid(555, netstat) is None
