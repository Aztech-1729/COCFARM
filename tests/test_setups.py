"""Attack setups: saved under a name, loaded again."""

import json
import os

import pytest

from farmbot import setups
from farmbot.config import AttackConfig


def test_save_load_and_delete(tmp_path):
    path = setups.path_for(tmp_path / "farmbot.toml")
    assert path == tmp_path / "attack_setups.json" and setups.load_all(path) == {}
    dragons = AttackConfig(sides=["nw"], waves=3, spells="lightning")
    assert setups.save(path, "  Dragons   TH12 ", dragons) == "Dragons TH12"
    setups.save(path, "Goblins", AttackConfig(waves=2))
    assert list(setups.load_all(path)) == ["Dragons TH12", "Goblins"]
    loaded = setups.attack_of(setups.load_all(path)["Dragons TH12"])
    assert loaded == dragons
    setups.delete(path, "Dragons TH12")
    assert list(setups.load_all(path)) == ["Goblins"]


def test_a_name_is_needed(tmp_path):
    with pytest.raises(ValueError):
        setups.save(tmp_path / "s.json", "   ", AttackConfig())


def test_an_older_setup_loads_with_todays_defaults(tmp_path):
    path = tmp_path / "attack_setups.json"
    path.write_text(json.dumps({"Old": {"waves": 2, "a_setting_since_removed": 1}}), encoding="utf-8")
    attack = setups.attack_of(setups.load_all(path)["Old"])
    assert attack.waves == 2 and attack.sides == AttackConfig().sides


def test_a_broken_file_is_no_setups(tmp_path, caplog):
    path = tmp_path / "attack_setups.json"
    path.write_text("{nope", encoding="utf-8")
    assert setups.load_all(path) == {} and "not read" in caplog.text


def test_the_window_saves_and_loads_a_setup(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("qfluentwidgets")
    from farmbot import instances
    from farmbot.gui import FarmbotWindow, create_app

    app = create_app()
    instances_emulators, instances_choices = instances.emulators, instances.choices
    instances.emulators, instances.choices = (lambda: []), (lambda cfg=None: [])
    FarmbotWindow.LAZY_PAGES, lazy = False, FarmbotWindow.LAZY_PAGES
    try:
        window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
        window.bindings["attack.waves"].set(3)
        window.setup_name.setText("Three waves")
        window._save_setup()
        window.bindings["attack.waves"].set(1)
        assert window._autosave() and window.config.attack.waves == 1
        window.setup_name.setText("Three waves")
        import farmbot.gui as gui

        review, gui.ReviewDialog.exec = gui.ReviewDialog.exec, lambda self: True
        try:
            window._load_setup()
        finally:
            gui.ReviewDialog.exec = review
        assert window._autosave() and window.config.attack.waves == 3
        # Deleting it when the file can't be written: a warning, the window carries on, the setup stays.
        import farmbot.gui as gui

        def refused(*a):
            raise PermissionError("the file is in use")
        confirm, delete = gui.Confirm, setups.delete
        gui.Confirm = type("Yes", (), {"__init__": lambda self, *a: None, "exec": lambda self: True})
        setups.delete = refused
        try:
            window._delete_setup()
        finally:
            gui.Confirm, setups.delete = confirm, delete
        assert "Three waves" in setups.load_all(window._setups_file())
        window.close()
        window.deleteLater()
        app.processEvents()
    finally:
        instances.emulators, instances.choices = instances_emulators, instances_choices
        FarmbotWindow.LAZY_PAGES = lazy


@pytest.mark.parametrize("old", ["earthquake", "all"])
def test_a_setup_saved_with_a_spell_choice_since_dropped_loads_as_auto(old):
    assert setups.attack_of({"spells": old}).spells == "auto"
    assert setups.attack_of({"spells": "bat"}).spells == "bat"
