"""Which farms' emulator instances are open on this PC (farmbot/open_now.py), and the Farms page's mark."""

from pathlib import Path

import pytest

from farmbot import bluestacks, instances, ldplayer, mumu, open_now
from farmbot.config import DeviceConfig

REAL_OPEN_CHOICES = open_now.open_choices  # (conftest swaps it for one that finds none)


def device(mode, **values):
    cfg = DeviceConfig()
    cfg.mode = mode
    for key, value in values.items():
        setattr(cfg, key, value)
    return cfg


@pytest.fixture
def emulators(monkeypatch):
    """LDPlayer 9 (instances 0 and 1, 1 open), MuMu (0 open, 1 starting, 2 shut) and BlueStacks
    (the main instance's window open, from an old shortcut with no --instance)."""
    ld = ldplayer.Install(Path("C:/LDPlayer/LDPlayer9"), 9)
    monkeypatch.setattr(ldplayer, "find_installs", lambda extra=None: [ld])
    monkeypatch.setattr(ldplayer, "instances", lambda install, run=None: [
        ldplayer.Instance(0, "LDPlayer", False, 1280, 720, 240), ldplayer.Instance(1, "LDPlayer-1", True, 1280, 720, 240)])
    monkeypatch.setattr(mumu, "find_install", lambda extra=None: mumu.Install(Path("C:/MuMu/shell")))
    monkeypatch.setattr(mumu, "instances", lambda install, run=None: [
        mumu.Instance(0, "MuMu", True, True, 16384), mumu.Instance(1, "MuMu-1", False, True, 16416),
        mumu.Instance(2, "MuMu-2", False, False, 16448)])
    monkeypatch.setattr(bluestacks, "find_install", lambda: bluestacks.Install(
        Path("C:/BS"), Path("C:/BSData"), True,
        [bluestacks.Instance("Pie64", "BlueStacks App Player", 5555), bluestacks.Instance("Pie64_1", "Second", 5565)]))
    monkeypatch.setattr(bluestacks, "players", lambda listing=None: [(1234, "")])


def test_open_instances_of_each_emulator(emulators):
    found = REAL_OPEN_CHOICES()
    assert [(c.mode, c.key) for c in found] == [("ldplayer", "1"), ("mumu", "0"), ("mumu", "1"),
                                                ("bluestacks", "Pie64")]


def test_farms_whose_instance_is_open(emulators):
    found = REAL_OPEN_CHOICES()
    farms = {1: device("mumu", mumu_index=0), 2: device("mumu", mumu_index=2), 3: device("ldplayer", ldplayer_index=1),
             4: device("ldplayer", ldplayer_index=0), 5: device("bluestacks", bluestacks_instance=""),
             6: device("bluestacks", bluestacks_instance="Second"), 7: device("manual", serial="127.0.0.1:16416"),
             8: device("manual", serial="127.0.0.1:5037")}
    assert open_now.open_farms(farms, found) == {1, 3, 5, 7}
    assert open_now.open_farms(farms, []) == set()


def test_an_emulator_that_cant_be_asked_has_none_open(emulators, monkeypatch):
    def fails(install, run=None):
        raise instances.DeviceError("MuMuManager failed")

    monkeypatch.setattr(mumu, "instances", fails)
    assert [c.mode for c in REAL_OPEN_CHOICES()] == ["ldplayer", "bluestacks"]
