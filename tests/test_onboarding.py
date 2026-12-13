"""The onboarding: shown to a new install only, never after an update."""

from __future__ import annotations

import os
import time

import pytest

from farmbot import onboarding

INSTALLED_ELSEWHERE = onboarding.installed_elsewhere  # the real one (a stand-in is used below)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
pytest.importorskip("qfluentwidgets")


@pytest.fixture(scope="module")
def app():
    from farmbot.gui import create_app

    return create_app()


@pytest.fixture(autouse=True)
def _no_emulators(monkeypatch):
    """No emulator of the PC's is asked for its instances."""
    from farmbot import instances

    monkeypatch.setattr(instances, "emulators", list)
    monkeypatch.setattr(instances, "choices", lambda cfg=None: [])


@pytest.fixture(autouse=True)
def _not_installed_elsewhere(monkeypatch):
    """The PC running the tests may have a real COCFARM in Installed apps."""
    monkeypatch.setattr(onboarding, "installed_elsewhere", lambda folder: False)


@pytest.fixture(autouse=True)
def _every_page_built(monkeypatch):
    from farmbot.gui import FarmbotWindow

    monkeypatch.setattr(FarmbotWindow, "LAZY_PAGES", False)


@pytest.fixture(autouse=True)
def _free_windows(app):
    yield
    from PySide6.QtCore import QEvent

    for widget in app.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _pump(app, seconds=0.0):
    end = time.monotonic() + seconds
    while True:
        app.processEvents()
        if time.monotonic() >= end:
            break
        time.sleep(0.01)


# ---------------------------------------------------------------- who gets it
def test_an_empty_folder_is_a_new_install(tmp_path):
    path = tmp_path / "farmbot.toml"
    assert onboarding.new_install(path)
    assert onboarding.start_if_new(path) and onboarding.due(path)


@pytest.mark.parametrize("kept", ["farmbot.toml", "update.json", "attacks.csv"])
def test_anything_an_earlier_cocfarm_kept_means_an_update(tmp_path, kept):
    (tmp_path / kept).write_text("")
    path = tmp_path / "farmbot.toml"
    assert not onboarding.new_install(path)
    assert not onboarding.start_if_new(path)
    assert not (tmp_path / onboarding.STATE).exists()  # nothing written for an update


def test_the_start_menu_note_alone_is_still_a_new_install(tmp_path):
    # installed.ensure writes this as the exe starts, before the window opens.
    (tmp_path / "update.json").write_text('{"installed": {"exe": "C:/COCFARM/COCFARM.exe", "version": "1.6.0"}}')
    assert onboarding.new_install(tmp_path / "farmbot.toml")
    (tmp_path / "update.json").write_text('{"installed": {}, "seen": "1.5.3"}')  # a window has opened here
    assert not onboarding.new_install(tmp_path / "farmbot.toml")


def test_cocfarm_installed_in_another_folder_is_an_update(tmp_path, monkeypatch):
    monkeypatch.setattr(onboarding, "installed_elsewhere", lambda folder: True)  # unzipped somewhere new
    assert not onboarding.new_install(tmp_path / "farmbot.toml")
    assert not onboarding.start_if_new(tmp_path / "farmbot.toml")


def test_installed_elsewhere_reads_the_installed_apps_entry(tmp_path, monkeypatch):
    winreg = pytest.importorskip("winreg")

    class Key:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    where = {"InstallLocation": str(tmp_path)}
    monkeypatch.setattr(winreg, "OpenKey", lambda *_: Key())
    monkeypatch.setattr(winreg, "QueryValueEx", lambda key, name: (where[name], 1))
    assert not INSTALLED_ELSEWHERE(tmp_path)  # this folder's own entry
    assert INSTALLED_ELSEWHERE(tmp_path / "new")

    def missing(*_):
        raise FileNotFoundError

    monkeypatch.setattr(winreg, "OpenKey", missing)
    assert not INSTALLED_ELSEWHERE(tmp_path / "new")  # never installed: no entry


def test_unfinished_stays_due_and_finished_never_comes_back(tmp_path):
    path = tmp_path / "farmbot.toml"
    assert onboarding.start_if_new(path)
    path.write_text("")  # the settings file is written right after
    assert onboarding.start_if_new(path)  # quit halfway: due again next time
    onboarding.finish(path)
    assert not onboarding.start_if_new(path)
    assert not onboarding.due(path)


def test_an_unreadable_state_file_never_shows_it(tmp_path):
    path = tmp_path / "farmbot.toml"
    path.write_text("")
    (tmp_path / onboarding.STATE).write_text("not json")
    assert not onboarding.due(path)


def test_the_update_keeps_the_state_file():
    from farmbot.update import KEEP

    assert onboarding.STATE in KEEP and "farmbot.toml" in KEEP and "update.json" in KEEP


# ---------------------------------------------------------------- in the window
def test_a_new_install_gets_the_onboarding(app, tmp_path):
    from farmbot.gui import FarmbotWindow

    window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        assert window.onboarding_due
        _pump(app, 0.6)  # it opens just after the window
        dialog = window.onboarding_dialog
        assert dialog is not None and dialog.isVisibleTo(window)
        assert dialog.title.text() == "Choose your language"  # (the first step: the language)
        assert "Setup" not in window.pages
    finally:
        window.close()


def test_an_update_never_gets_the_onboarding(app, tmp_path):
    from farmbot.config import ensure_config
    from farmbot.gui import FarmbotWindow

    path = tmp_path / "farmbot.toml"
    ensure_config(path)  # the settings the update kept
    window = FarmbotWindow(str(path))
    try:
        _pump(app, 0.6)
        assert not window.onboarding_due and window.onboarding_dialog is None
        window.show_onboarding()  # even if asked
        assert window.onboarding_dialog is None
        assert not (tmp_path / onboarding.STATE).exists()
    finally:
        window.close()


def test_quitting_halfway_shows_it_again_and_finishing_never(app, tmp_path):
    from farmbot.gui import FarmbotWindow

    path = tmp_path / "farmbot.toml"
    window = FarmbotWindow(str(path))
    try:
        _pump(app, 0.6)
        window.onboarding_dialog.go(3)
    finally:
        window.close()  # closed without finishing
    assert path.exists()

    window = FarmbotWindow(str(path))
    try:
        assert window.onboarding_due
        _pump(app, 0.6)
        window.onboarding_dialog.finish()
        assert window.onboarding_dialog is None
        assert window.stackedWidget.currentWidget() is window.pages["Dashboard"]
    finally:
        window.close()

    window = FarmbotWindow(str(path))
    try:
        _pump(app, 0.6)
        assert not window.onboarding_due and window.onboarding_dialog is None
    finally:
        window.close()


def test_skip_is_for_good_and_esc_does_not_skip(app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from farmbot.gui import FarmbotWindow

    path = tmp_path / "farmbot.toml"
    window = FarmbotWindow(str(path))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        QTest.keyClick(dialog, Qt.Key_Escape)
        assert window.onboarding_dialog is dialog and onboarding.due(path)
        dialog.skip_button.click()
        assert window.onboarding_dialog is None and not onboarding.due(path)
    finally:
        window.close()


def test_the_choices_made_are_saved(app, tmp_path):
    from farmbot import instances
    from farmbot.config import load_config
    from farmbot.gui import FarmbotWindow

    path = tmp_path / "farmbot.toml"
    window = FarmbotWindow(str(path))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        window._found = {"bluestacks": True, "ldplayer": True, "mumu": False}
        window.found = [instances.Choice("0", "0: LDPlayer", "ldplayer", "LDPlayer 9"),
                        instances.Choice("1", "1: LDPlayer-1", "ldplayer", "LDPlayer 9"),
                        instances.Choice("Pie64", "Pie64", "bluestacks")]
        dialog.next_button.click()  # the language as it is, to the welcome
        dialog.next_button.click()  # to the emulator
        assert dialog.found_label.text() == "On this PC: LDPlayer, BlueStacks 5"
        shown = {k: b.isVisibleTo(dialog) for k, b in dialog.download_buttons.items()}
        assert shown == {"mumu": True, "ldplayer9": False, "ldplayer14": True, "bluestacks": False}  # installed: none
        assert dialog.download_status["ldplayer9"].text() == "✓ On this PC"
        dialog.mode_picker.items["ldplayer"].click()
        assert dialog.instance_picker.count() == 2
        dialog.instance_picker.setCurrentIndex(1)
        dialog.next_button.click()  # to the check
        dialog.next_button.click()  # to what to farm
        dialog.village_picker.items["auto"].click()
        assert dialog.suggested_switch.isChecked() and not dialog.loot_boxes["elixir"].isEnabled()
        dialog.suggested_switch.setChecked(False)  # your own amounts
        box = dialog.loot_boxes["elixir"]
        assert box.isEnabled()
        box.setText("1.2m")
        box.textEdited.emit("1.2m")
        dialog.next_button.click()  # Finish
        assert window.onboarding_dialog is None
        saved = load_config(path)
        assert saved.device.mode == "ldplayer" and saved.device.ldplayer_index == 1
        assert saved.device.launch_emulator
        assert saved.bot.mode == "auto" and saved.bot.stop_when_full  # Auto switch needs to know when to switch
        assert saved.search.min_elixir == 1_200_000 and saved.search.minimums_by_hand
    finally:
        window.close()


def test_suggested_amounts_grey_the_boxes_out_and_set_them(app, tmp_path):
    from farmbot.config import load_config
    from farmbot.gui import FarmbotWindow

    path = tmp_path / "farmbot.toml"
    window = FarmbotWindow(str(path))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        dialog.go(4)
        assert dialog.suggested_switch.isChecked()  # a new install: COCFARM's amounts
        assert not any(box.isEnabled() for box in dialog.loot_boxes.values())
        dialog.suggested_switch.setChecked(False)
        assert all(box.isEnabled() for box in dialog.loot_boxes.values())
        assert not window.suggested_switch.isChecked()  # the window's switch: the same setting
        box = dialog.loot_boxes["gold"]
        box.setText("2m")
        box.textEdited.emit("2m")
        dialog.suggested_switch.setChecked(True)  # back to the suggested ones
        assert box.text() == "300,000" and not box.isEnabled()
        dialog.skip_button.click()
        saved = load_config(path)
        assert saved.search.min_gold == 300_000 and not saved.search.minimums_by_hand
    finally:
        window.close()


def test_the_window_has_no_back_arrow_and_its_logo_is_leftmost(app, tmp_path):
    from farmbot.gui import FarmbotWindow

    window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        window.show()
        _pump(app, 0.6)
        window.onboarding_dialog.skip_button.click()
        _pump(app, 0.3)
        assert not window.navigationInterface.panel.returnButton.isVisibleTo(window)
        assert window.titleBar.x() == 0
        assert window.titleBar.iconLabel.mapTo(window, window.titleBar.iconLabel.rect().topLeft()).x() < 20
        menu = window.navigationInterface.panel.menuButton
        assert menu.mapTo(window, menu.rect().topLeft()).y() >= window.titleBar.height() - 8  # not under the bar
    finally:
        window.close()


def test_any_other_emulator_by_its_adb_address(app, tmp_path):
    from farmbot.config import load_config
    from farmbot.gui import FarmbotWindow

    path = tmp_path / "farmbot.toml"
    window = FarmbotWindow(str(path))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        window._found = {"bluestacks": False, "ldplayer": True, "mumu": False}
        dialog.go(2)
        assert dialog.instance_row.isVisibleTo(dialog) and not dialog.serial_row.isVisibleTo(dialog)
        dialog.mode_picker.items["manual"].click()
        assert dialog.serial_row.isVisibleTo(dialog) and dialog.adb_row.isVisibleTo(dialog)
        assert not dialog.instance_row.isVisibleTo(dialog)
        dialog.serial_box.setText("127.0.0.1:21503")
        dialog.adb_box.setText(r"C:\Emu\adb.exe")
        dialog.go(3)
        dialog.go(2)  # back again: Other stays picked, though LDPlayer is installed
        assert window._value("device.mode") == "manual" and dialog.serial_row.isVisibleTo(dialog)
        dialog.skip_button.click()
        saved = load_config(path)
        assert saved.device.mode == "manual" and saved.device.serial == "127.0.0.1:21503"
        assert saved.device.adb_path == r"C:\Emu\adb.exe"
    finally:
        window.close()


def test_the_emulator_step_fits_without_scrolling(app, tmp_path):
    from farmbot import instances, tour
    from farmbot.gui import FarmbotWindow

    window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        window.show()
        window.resize(tour.TOUR_SIZE)  # (the test screen is smaller than a real one)
        window._found = {"bluestacks": False, "ldplayer": True, "mumu": False}
        window.found = [instances.Choice("0", "0: LDPlayer", "ldplayer", "LDPlayer 9")]
        dialog.go(2)
        for mode in ("ldplayer", "manual"):
            dialog.mode_picker.items[mode].click()
            _pump(app, 0.3)
            assert dialog.stack.widget(1).verticalScrollBar().maximum() == 0, mode
    finally:
        window.close()


def test_a_step_on_the_rail_is_clicked_to_go_there(app, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from farmbot.gui import FarmbotWindow

    window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        steps = [dot.parentWidget() for dot, _, _ in dialog.rail_steps]
        QTest.mouseClick(steps[4], Qt.LeftButton)
        assert dialog.stack.currentIndex() == 4 and dialog.next_button.text() == "Finish"
        QTest.mouseClick(steps[2], Qt.LeftButton)
        assert dialog.stack.currentIndex() == 2
        assert dialog.rail_steps[4][0].text() == "✓" and dialog.rail_steps[3][0].text() == "4"  # seen, not seen
    finally:
        window.close()


def test_it_fills_the_window_and_farming_starts_from_the_window(app, tmp_path):
    from farmbot import tour
    from farmbot.gui import FarmbotWindow

    window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        before = window._before_tour[0]
        screen = window.screen().availableGeometry()
        assert window.size() == tour.TOUR_SIZE.boundedTo(screen.size()).expandedTo(window.minimumSize())  # a set size
        assert window.geometry().center().x() == screen.center().x() or window.width() > screen.width()  # centred
        assert dialog.width() == window.width()  # the whole window below the title bar
        assert "0.6" not in dialog.windowMask.styleSheet() and ", 255)" in dialog.windowMask.styleSheet()  # opaque
        assert not hasattr(dialog, "start_button")
        assert not window.titleBar.maxBtn.isVisibleTo(window)  # not resized or maximised during the tour
        assert not window.navigationInterface.isVisibleTo(window)  # no back arrow
        assert not window.start_button.isVisibleTo(window)  # the window's Start: back after the tour
        dialog.go(4)
        assert dialog.next_button.text() == "Finish" and dialog.skip_button.isVisibleTo(dialog)
        started = []
        window.start = lambda *a, **k: started.append(1)
        dialog.next_button.click()
        assert not started  # Finish only finishes: Start is the window's
        assert window.start_button.isVisibleTo(window)
        assert window.titleBar.maxBtn.isVisibleTo(window)  # and resizable again
        assert window.navigationInterface.isVisibleTo(window)  # and the back arrow
        assert window.geometry() == before and not hasattr(window, "_before_tour")  # back as it was
    finally:
        window.close()


def test_the_emulator_step_downloads_the_tested_versions(app, tmp_path, monkeypatch):
    from PySide6.QtGui import QDesktopServices

    from farmbot import tour
    from farmbot.gui import FarmbotWindow

    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()) or True)
    window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        window._found = {"bluestacks": False, "ldplayer": False, "mumu": False}
        dialog.go(2)
        assert list(dialog.download_buttons) == ["mumu", "ldplayer9", "ldplayer14", "bluestacks"]  # MuMu first
        assert all(b.isVisibleTo(dialog) for b in dialog.download_buttons.values())
        assert [d[3] for d in tour.DOWNLOADS] == [True, False, False, False]  # and the one starred
        dialog.download_buttons["ldplayer9"].click()
        assert opened == ["https://static.ldrescdn.com/download/package/LDPlayer_9.5.25.0.exe"
                          "?n=LDPlayer9.5.25.0_ens_1420_ld.exe"]
        dialog.download_buttons["mumu"].click()
        assert opened[-1].startswith("https://api.mumuplayer.com/api/dl/win")
        for _, _, _, _, url in tour.DOWNLOADS:
            assert (url.startswith("https://") and ".exe" in url) or "api/dl/win" in url
    finally:
        window.close()


def test_the_check_shows_in_the_onboarding_with_its_fix(app, tmp_path):
    from farmbot.gui import FarmbotWindow

    window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        dialog.go(3)
        window.events.put(("device", (False, "BlueStacks is not running. Start it, or turn on 'Open the "
                                             "emulator automatically' in Advanced → Emulator.")))
        window._poll()
        assert dialog.check_lines["device"].text() == "✗ BlueStacks isn't open"
        assert dialog.fix_button.isVisibleTo(dialog) and dialog.fix_button.text() == "Open it automatically"
        window.events.put(("device", (True, "✓ Connected to BlueStacks")))
        window.events.put(("game", (True, True)))
        window._poll()
        assert dialog.check_lines["signed_in"].text().startswith("✓")
        assert not dialog.fix_button.isVisibleTo(dialog) and window.check_passed
    finally:
        window.close()


def test_the_tour_points_to_discord_for_help(app, tmp_path, monkeypatch):
    from PySide6.QtGui import QDesktopServices
    from qfluentwidgets import PrimaryPushButton, TransparentPushButton

    from farmbot.gui import DISCORD_URL, FarmbotWindow

    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        _pump(app, 0.6)
        dialog = window.onboarding_dialog
        joins = [b for b in dialog.findChildren(PrimaryPushButton) if b.text() == "Join the Discord"]
        links = [b for b in dialog.findChildren(TransparentPushButton) if b.text() == "Help on Discord"]
        assert len(joins) == 1 and len(links) == 1  # on the Welcome step, and below the steps on every one
        joins[0].click()
        links[0].click()
        assert opened == [DISCORD_URL, DISCORD_URL]
    finally:
        window.close()
