"""When COCFARM can't start, its loading card offers to go back a version or
download COCFARM again (farmbot/recovery.py)."""

import json
import shutil
import subprocess
import time
import sys
from pathlib import Path

import pytest

from farmbot import config, recovery, update

from test_update import GitHub, fake_app, run_installer, windows_only
from test_update_parts import Files, sha, tree, release_dist

OLD = {"COCFARM.exe": "1.0.0", "_internal/lib.dll": "1.0.0"}
NEW = {"COCFARM.exe": "1.1.0 (crashes)", "_internal/lib.dll": "1.1.0"}


def listed(tag: str, dist: Path | None = None, **extra) -> dict:
    """A release as GitHub's /releases lists it, its assets those in ``dist``."""
    base = f"https://github.com/o/r/releases/download/{tag}/"
    assets = [{"name": p.name, "browser_download_url": base + p.name, "size": p.stat().st_size,
               "digest": "sha256:" + sha(p)} for p in sorted(dist.iterdir())] if dist else [
        {"name": "COCFARM-windows.zip", "browser_download_url": base + "COCFARM-windows.zip", "size": 10,
         "digest": "sha256:" + "ab" * 32}]
    return {"tag_name": tag, "html_url": f"https://github.com/o/r/releases/tag/{tag}", "assets": assets, **extra}


def answer(*releases) -> tuple:
    return 200, {}, json.dumps(list(releases)).encode()


def updated(root: Path) -> tuple[Path, Path]:
    """A COCFARM just updated from 1.0.0 to 1.1.0: the old version still kept."""
    app = fake_app(root / "COCFARM", {**NEW, "farmbot.toml": "mine"})
    fake_app(app / "_update" / "old", OLD)
    state = app / "update.json"
    state.write_text(json.dumps({"installing": {"from": "1.0.0", "to": "1.1.0"}}))
    return app, state


def test_a_start_that_never_reached_the_window_is_noticed_next_time(tmp_path):
    state = tmp_path / "update.json"
    assert not recovery.begin(state, "1.1.0")
    assert recovery.begin(state, "1.1.0")  # (it crashed, or hung and was closed)
    recovery.started(state)
    assert not recovery.begin(state, "1.1.0")
    assert not recovery.begin(state, "1.2.0")  # another version's unfinished start isn't this one's


def test_updates_come_from_the_settings_repository_read_on_its_own(tmp_path):
    settings = tmp_path / "farmbot.toml"
    assert recovery.repository(settings) == recovery.DEFAULT_REPO == config.BotConfig().update_repo
    settings.write_text('[bot]\nupdate_repo = "jdoe/fork"\n')
    assert recovery.repository(settings) == "jdoe/fork"
    settings.write_text('[bot]\nupdate_repo = ""\n')
    assert recovery.repository(settings) == ""  # (update checks off)
    settings.write_text('[bot]\nupdate_repo = "https://evil.example/x"\n')
    assert recovery.repository(settings) == recovery.DEFAULT_REPO
    settings.write_text("[bot\nnot toml")
    assert recovery.repository(settings) == recovery.DEFAULT_REPO  # (a broken settings file is no stop)


def test_only_cocfarm_releases_with_a_checked_zip_are_listed_newest_first():
    github = GitHub(answer(
        listed("v1.0.0"), listed("v1.2.0"), listed("v1.1.0", draft=True), listed("v0.9.0", prerelease=True),
        listed("opencv-5.1.0.95"), listed("v1.0.1-12"),
        {**listed("v0.8.0"), "assets": [{**listed("v0.8.0")["assets"][0], "digest": ""}]},
        {**listed("v0.7.0"), "assets": [{**listed("v0.7.0")["assets"][0],
                                          "browser_download_url": "https://evil.example/COCFARM-windows.zip"}]}))
    assert [r.version for r in recovery.releases("o/r", github)] == ["1.2.0", "1.0.0"]


def test_github_out_of_reach_says_so():
    def offline(url, headers):
        raise OSError("no network")

    with pytest.raises(update.UpdateError, match="internet"):
        recovery.releases("o/r", offline)
    with pytest.raises(update.UpdateError, match="403"):
        recovery.releases("o/r", GitHub((403, {}, b"")))


def test_the_card_offers_what_there_is():
    def words(offered):
        return [(what, answer[0] if isinstance(answer, tuple) else answer) for what, answer in offered]

    assert words(recovery.choices(False, "1.0.0", "o/r")) == [
        ("back", "Go back to 1.0.0"), ("again", "Download again"), ("close", "Close")]
    assert words(recovery.choices(True, None, "o/r"))[:2] == [("start", "Start anyway"), ("back", "Go back a version")]
    assert recovery.choices(False, None, "") == [("close", "Close")]  # (update checks off: nowhere to download from)
    assert all(isinstance(answer, tuple) and answer[1] for what, answer in recovery.choices(True, "1.0.0", "o/r")
               if what != "close")  # each choice says what it does


def test_going_back_reuses_the_version_the_update_replaced(tmp_path):
    app, state = updated(tmp_path)
    assert recovery.kept(app / "_update", state, "1.1.0") == "1.0.0"
    commands = []
    version = recovery.go_back("o/r", folder=app / "_update", app=app, state_path=state, current="1.1.0",
                               get=GitHub(), launch=commands.append)  # (no call to GitHub)
    assert version == "1.0.0" and tree(app / "_update" / "back") == OLD
    assert str(app / "_update" / "back") in commands[0][commands[0].index("-New") + 1]
    saved = json.loads(state.read_text())
    assert saved["installing"] == {"from": update.__version__, "to": "1.0.0"} and saved["skip"] == "1.1.0"


@windows_only
def test_going_back_puts_the_old_version_in_place_with_your_files(tmp_path):
    app, state = updated(tmp_path)
    commands = []
    recovery.go_back("o/r", folder=app / "_update", app=app, state_path=state, current="1.1.0",
                     launch=commands.append)
    run_installer(commands[0])
    assert {k: v for k, v in tree(app).items() if k in OLD or k == "farmbot.toml"} == {**OLD, "farmbot.toml": "mine"}
    assert tree(app / "_update" / "old") == NEW  # (the one that crashed, kept in turn)


def test_without_a_kept_version_the_older_release_is_downloaded(tmp_path):
    app = fake_app(tmp_path / "COCFARM", NEW)
    state = app / "update.json"
    dist = release_dist(tmp_path / "dist", OLD)
    files, commands = Files(dist), []
    github = GitHub(answer(listed("v1.1.0"), listed("v1.0.0", dist)))
    version = recovery.go_back("o/r", folder=app / "_update", app=app, state_path=state, current="1.1.0",
                               get=github, opener=files, launch=commands.append)
    assert version == "1.0.0"
    staged = Path(commands[0][commands[0].index("-New") + 1])
    assert tree(staged) == OLD


def test_there_is_nothing_to_go_back_to_without_an_older_release(tmp_path):
    app = fake_app(tmp_path / "COCFARM", NEW)
    with pytest.raises(update.UpdateError, match="no older"):
        recovery.go_back("o/r", folder=app / "_update", app=app, state_path=app / "update.json", current="1.1.0",
                         get=GitHub(answer(listed("v1.1.0"))), launch=lambda c: None)


def test_a_failed_install_keeps_the_old_version_for_another_try(tmp_path):
    app, state = updated(tmp_path)

    def broken(command):
        raise OSError("PowerShell is missing")

    with pytest.raises(OSError):
        recovery.go_back("o/r", folder=app / "_update", app=app, state_path=state, current="1.1.0", launch=broken)
    assert recovery.kept(app / "_update", state, "1.1.0") == "1.0.0"


def test_downloading_again_reinstalls_this_version_when_it_is_the_newest(tmp_path):
    app = fake_app(tmp_path / "COCFARM", {**NEW, "_internal/lib.dll": "damaged"})
    dist = release_dist(tmp_path / "dist", NEW)
    files, commands = Files(dist), []
    version = recovery.download_again("o/r", folder=app / "_update", app=app, state_path=app / "update.json",
                                      current="1.1.0", get=GitHub(answer(listed("v1.1.0", dist))), opener=files,
                                      launch=commands.append)
    assert version == "1.1.0"
    assert tree(Path(commands[0][commands[0].index("-New") + 1])) == NEW  # the damaged file replaced


def test_a_version_that_was_gone_back_from_is_not_offered_again(tmp_path):
    state = tmp_path / "update.json"
    state.write_text(json.dumps({"repo": "o/r", "skip": "1.1.0"}))
    github = GitHub((200, {"ETag": "x"}, json.dumps(listed("v1.1.0")).encode()))
    found = update.check("o/r", "1.0.0", state_path=state, get=github)
    assert found.release is None and "didn't start" in found.note
    state.write_text(json.dumps({"repo": "o/r", "skip": "1.1.0"}))
    github = GitHub((200, {"ETag": "x"}, json.dumps(listed("v1.2.0")).encode()))
    assert update.check("o/r", "1.0.0", state_path=state, get=github).release.version == "1.2.0"


class Card:
    """Answers the loading card's questions in turn, and notes them."""

    def __init__(self, *picks):
        self.picks, self.asked, self.said = list(picks), [], []

    def ask(self, text, buttons, detail):
        self.asked.append((text, buttons, detail))
        words = [b[0] if isinstance(b, tuple) else b for b in buttons]
        return words.index(self.picks.pop(0))

    def say(self, text):
        self.said.append(text)


def test_the_card_tries_again_after_a_failure_and_quits_once_installing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    card = Card("Go back a version", "Download again")
    tries = []

    def fails(repo, progress):
        tries.append("back")
        raise update.UpdateError("GitHub has no older COCFARM to go back to.")

    def works(repo, progress):
        tries.append("again")
        progress(5 << 20, 80 << 20)
        return "1.1.0"

    assert recovery.offer("COCFARM couldn't start: boom", installable=True, ask=card.ask, say=card.say,
                          act={"back": fails, "again": works}, look=lambda repo: None) == 0
    assert tries == ["back", "again"]
    assert card.asked[0][0] == "COCFARM couldn't start: boom" and "farmbot.log" in card.asked[0][2]
    assert card.asked[1][:1] == ("That didn't work.",) and "no older" in card.asked[1][2]
    assert "Downloading… 5 of 80 MB" in card.said and card.said[-1].startswith("Installing COCFARM 1.1.0")


def test_the_card_can_start_anyway_or_close(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nothing_newer = lambda repo: None  # noqa: E731
    assert recovery.offer("x", stale=True, installable=True, ask=Card("Start anyway").ask, say=print,
                          look=nothing_newer) is None
    assert recovery.offer("x", installable=True, ask=Card("Close").ask, say=print, look=nothing_newer) == 1
    assert recovery.offer("x", installable=True, ask=lambda *a: None, say=print,
                          look=nothing_newer) == 1  # (nothing to ask on: closes)


def test_from_source_nothing_is_asked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    never = Card()
    assert recovery.offer("x", stale=True, installable=False, ask=never.ask) is None
    assert recovery.offer("x", installable=False, ask=never.ask) == 1
    assert never.asked == []


def test_recovery_loads_nothing_that_might_be_what_broke():
    code = ("import sys; import farmbot.recovery; "
            "print(sorted(m for m in ('farmbot.config', 'farmbot.gui', 'cv2', 'numpy', 'PySide6') if m in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          cwd=Path(__file__).resolve().parent.parent)
    assert done.stdout.strip() == "[]", done.stderr


FIX = {"COCFARM.exe": "1.2.0 (the fix)", "_internal/lib.dll": "1.2.0"}


def test_a_newer_release_is_offered_first_as_the_likely_fix():
    offered = recovery.choices(True, "1.0.0", "o/r", newer="1.2.0")
    assert [(what, answer[0] if isinstance(answer, tuple) else answer) for what, answer in offered] == [
        ("again", "Update to 1.2.0"), ("start", "Start anyway"), ("back", "Go back to 1.0.0"), ("close", "Close")]
    assert recovery.newer("o/r", "1.1.0", GitHub(answer(listed("v1.1.0"), listed("v1.2.0")))) == "1.2.0"
    assert recovery.newer("o/r", "1.2.0", GitHub(answer(listed("v1.1.0"), listed("v1.2.0")))) is None
    assert recovery.newer("o/r", "1.1.0", GitHub((500, {}, b""))) is None  # (offline: just not offered)


def test_updating_from_a_broken_version_installs_the_fix(tmp_path):
    app = fake_app(tmp_path / "COCFARM", NEW)
    dist = release_dist(tmp_path / "dist", FIX)
    files, commands = Files(dist), []
    version = recovery.download_again("o/r", folder=app / "_update", app=app, state_path=app / "update.json",
                                      current="1.1.0", get=GitHub(answer(listed("v1.1.0"), listed("v1.2.0", dist))),
                                      opener=files, launch=commands.append)
    assert version == "1.2.0"
    assert tree(Path(commands[0][commands[0].index("-New") + 1])) == FIX


def test_the_card_puts_the_fix_first_and_installs_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    card, got = Card("Update to 1.2.0"), []
    assert recovery.offer("COCFARM couldn't start: boom", installable=True, ask=card.ask, say=card.say,
                          act={"again": lambda repo, progress: got.append(repo) or "1.2.0"},
                          look=lambda repo: "1.2.0") == 0
    assert card.asked[0][1][0] == ("Update to 1.2.0", "A newer COCFARM is out, which may fix this.")
    assert got == [recovery.DEFAULT_REPO] and card.said[0] == "Looking for a newer COCFARM…"


# -- The installer watches a new version start, and puts the old one back if it can't -------------

SYSTEM = Path("C:/Windows/System32")


def watched_install(tmp_path, new_exe: Path | None, state: dict | None = None) -> tuple[Path, dict]:
    """Install a "1.1.0" whose COCFARM.exe is ``new_exe`` (a text file if None)
    over a "1.0.0" (hostname.exe: opens and closes), watched; the app and its state."""
    app = fake_app(tmp_path / "COCFARM", {"_internal/lib.dll": "1.0.0", "farmbot.toml": "mine"})
    shutil.copyfile(SYSTEM / "hostname.exe", app / "COCFARM.exe")
    new = fake_app(tmp_path / "new" / "COCFARM", {"_internal/lib.dll": "1.1.0"})
    if new_exe:
        shutil.copyfile(new_exe, new / "COCFARM.exe")
    else:
        (new / "COCFARM.exe").write_text("not a program")
    (app / "update.json").write_text(json.dumps(state or {}))
    commands = []
    update.install(new, app, "1.1.0", app / "update.json", launch=commands.append, watch=20)
    command = commands[0]
    assert command[command.index("-Watch") + 1] == "20"
    run_installer(command, watch=True)
    return app, json.loads((app / "update.json").read_text(encoding="utf-8-sig"))


@windows_only
def test_a_new_version_that_closes_before_its_window_shows_is_rolled_back(tmp_path):
    app, state = watched_install(tmp_path, SYSTEM / "where.exe")  # (no arguments: says so and exits 2)
    assert (app / "_internal/lib.dll").read_text() == "1.0.0"
    assert (app / "COCFARM.exe").read_bytes() == (SYSTEM / "hostname.exe").read_bytes()
    assert (app / "farmbot.toml").read_text() == "mine"
    assert state["skip"] == "1.1.0" and state["rolled_back"] == "1.1.0"
    log = (app / "_update/install.log").read_text()
    assert "exit code 2" in log and "Back on the old version" in log
    note = update.finished_install(app / "update.json", app / "_update", current="1.0.0")
    assert note.startswith("COCFARM 1.1.0 couldn't start on this PC, so COCFARM 1.0.0 was put back.")


@windows_only
def test_a_new_version_that_cant_even_be_opened_is_rolled_back(tmp_path):
    app, state = watched_install(tmp_path, None)
    assert (app / "_internal/lib.dll").read_text() == "1.0.0" and state["skip"] == "1.1.0"
    assert "couldn't be opened" in (app / "_update/install.log").read_text()


@windows_only
@pytest.mark.parametrize("new_exe, state", [
    ("hostname.exe", None),  # closes on its own, all well (exit code 0: like handing over to an open COCFARM)
    ("where.exe", {"started": "1.1.0"}),  # its window showed (it noted so), then it closed
])
def test_a_new_version_that_starts_is_kept(tmp_path, new_exe, state):
    app, after = watched_install(tmp_path, SYSTEM / new_exe, state)
    assert (app / "_internal/lib.dll").read_text() == "1.1.0" and "skip" not in after
    assert "COCFARM 1.1.0 started" in (app / "_update/install.log").read_text()


def settings_folder(root: Path, **files: str) -> Path:
    """COCFARM's folder with these settings files ("profiles/Ava.toml" as profiles__Ava_toml)."""
    for key, text in files.items():
        path = root / key.replace("__", "/").replace("_toml", ".toml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


EVERY = {"farmbot_toml": "[bot]\n", "profiles__Ava_toml": "[bot]\nname = 'Ava'\n",
         "instances__2__farmbot_toml": "[device]\nserial = ''\n"}


def test_the_window_showing_notes_it_for_the_installer_and_keeps_every_settings_file(tmp_path):
    root = settings_folder(tmp_path, **EVERY, profiles__Ava_village_json="{}")
    state = tmp_path / "update.json"
    recovery.begin(state, "1.1.0")
    recovery.started(state, "1.1.0", root)
    assert json.loads(state.read_text()) == {"started": "1.1.0"}
    assert recovery.settings_files(root / "settings-backup") == [
        "farmbot.toml", "instances/2/farmbot.toml", "profiles/Ava.toml"]  # (settings only: no village data)
    assert not list((root / "settings-backup").rglob("*.part"))
    assert recovery.restorable(root) is None  # (the same as now: nothing to restore)
    (root / "profiles/Ava.toml").write_text("[bot\nbroken")
    assert recovery.restorable(root) == time.strftime("%d %b").lstrip("0") and recovery.settings_broken(root)
    (root / "profiles/Ava.toml").unlink()
    (root / "profiles/Max.toml").write_text("[bot]\n")
    recovery.started(state, "1.1.0", root)  # (a profile removed since: removed from the copy too)
    assert recovery.settings_files(root / "settings-backup") == [
        "farmbot.toml", "instances/2/farmbot.toml", "profiles/Max.toml"]
    assert {"settings-backup", "settings-broken"} <= update.KEEP  # (an update leaves them alone)


def test_restoring_puts_back_only_what_changed_and_keeps_the_ones_it_replaces(tmp_path):
    root = settings_folder(tmp_path, **EVERY)
    recovery.keep_settings(root)
    (root / "instances/2/farmbot.toml").write_text("[device\n")
    (root / "profiles/Ava.toml").unlink()
    (root / "profiles/Max.toml").write_text("[bot]\n")  # (made since: left alone)
    assert recovery.settings_broken(root)
    assert recovery.restore_settings(root) == ["instances/2/farmbot.toml", "profiles/Ava.toml"]
    assert (root / "instances/2/farmbot.toml").read_text() == EVERY["instances__2__farmbot_toml"]
    assert (root / "profiles/Ava.toml").read_text() == EVERY["profiles__Ava_toml"]
    assert (root / "profiles/Max.toml").exists()
    assert recovery.settings_files(root / "settings-broken") == ["instances/2/farmbot.toml"]
    assert (root / "settings-broken/instances/2/farmbot.toml").read_text() == "[device\n"
    assert not recovery.settings_broken(root) and recovery.restorable(root) is None


def test_settings_that_cant_be_read_put_restoring_them_first():
    offered = recovery.choices(False, "1.0.0", "o/r", newer="1.2.0", restore="13 Dec", broken=True)
    assert [what for what, _ in offered] == ["restore", "again", "back", "close"]
    assert offered[0][1] == ("Restore settings from 13 Dec", "Puts back the settings COCFARM last started with. "
                                                             "Yours now are kept in settings-broken.")
    offered = recovery.choices(False, "1.0.0", "o/r", restore="13 Dec")  # (they read, but changed)
    assert [what for what, _ in offered] == ["back", "restore", "again", "close"]
    assert "restore" not in [what for what, _ in recovery.choices(False, "1.0.0", "o/r")]


@pytest.mark.parametrize("stale, expected, reopened", [(True, None, []), (False, 0, ["again"])])
def test_the_card_restores_the_settings_and_carries_on(tmp_path, monkeypatch, stale, expected, reopened):
    root = settings_folder(tmp_path, farmbot_toml="[bot]\n")
    recovery.keep_settings(root)
    (root / "farmbot.toml").write_text("[bot\n")
    monkeypatch.setattr(recovery, "ROOT", root)
    card, opened = Card(f"Restore settings from {recovery.restorable()}"), []
    assert recovery.offer("COCFARM couldn't start: bad settings", stale, installable=True, ask=card.ask,
                          say=card.say, look=lambda repo: None, again=lambda: opened.append("again")) == expected
    assert (root / "farmbot.toml").read_text() == "[bot]\n" and opened == reopened
    assert card.asked[0][1][0][0].startswith("Restore settings from")  # (first: they don't read)


def test_a_start_the_installer_watches_closes_without_asking(monkeypatch):
    monkeypatch.setattr(recovery, "_watched", False)
    monkeypatch.setenv(recovery.WATCHED, str(time.time() + 60))
    asked = []
    assert recovery.offer("COCFARM couldn't start: boom", installable=True, ask=lambda *a: asked.append(a)) == 1
    assert not asked and recovery.WATCHED not in __import__("os").environ  # (nothing COCFARM opens has it)
    monkeypatch.setattr(recovery, "_watched", False)
    monkeypatch.setenv(recovery.WATCHED, str(time.time() - 1))  # (the watch is over: asks again)
    assert not recovery.watched()
