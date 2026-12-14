import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from farmbot import update
from farmbot.update import CHECK_EVERY, Release, UpdateError, check, download, finished_install, install, unpack


def latest(tag: str, size: int = 10, digest: str = "sha256:" + "ab" * 32) -> bytes:
    return json.dumps({"tag_name": tag, "html_url": f"https://github.com/o/r/releases/{tag}", "assets": [
        {"name": "COCFARM-windows.zip",
         "browser_download_url": f"https://github.com/o/r/releases/download/{tag}/COCFARM-windows.zip",
         "size": size, "digest": digest}]}).encode()


class GitHub:
    """Answers like api.github.com, and counts the calls."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list[dict] = []

    def __call__(self, url, headers):
        self.calls.append(headers)
        return self.answers.pop(0)


def test_versions_compare_by_number_and_ignore_build_suffixes():
    assert update.parse_version("v1.10.2") == (1, 10, 2) > update.parse_version("1.9.9")
    assert update.parse_version("v0.5.0-14") == (0, 5, 0)  # a build of main, same version


def test_check_finds_a_newer_release_and_remembers_it(tmp_path):
    state = tmp_path / "update.json"
    github = GitHub((200, {"ETag": '"one"'}, latest("v0.6.0", 123, "sha256:" + "CAFE" * 16)))
    result = check("o/r", "0.5.0", state_path=state, now=lambda: 1000, get=github)
    assert result.release.version == "0.6.0" and result.release.size == 123 and result.release.sha256 == "cafe" * 16
    assert result.release.download == "https://github.com/o/r/releases/download/v0.6.0/COCFARM-windows.zip"
    # Hours later the answer is remembered: GitHub isn't asked again.
    again = check("o/r", "0.5.0", state_path=state, now=lambda: 1000 + CHECK_EVERY - 1, get=github)
    assert again.release.version == "0.6.0" and len(github.calls) == 1
    assert check("o/r", "0.6.0", state_path=state, now=lambda: 2000, get=github).release is None


def test_check_asks_again_with_the_etag_and_a_304_keeps_the_answer(tmp_path):
    state = tmp_path / "update.json"
    github = GitHub((200, {"ETag": '"one"'}, latest("v0.6.0")), (304, {}, b""))
    check("o/r", "0.5.0", state_path=state, now=lambda: 0, get=github)
    result = check("o/r", "0.5.0", state_path=state, now=lambda: CHECK_EVERY + 1, get=github)
    assert github.calls[1]["If-None-Match"] == '"one"'
    assert result.release.version == "0.6.0"


def test_check_waits_as_long_as_the_rate_limit_says(tmp_path):
    state = tmp_path / "update.json"
    github = GitHub((403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "5000"}, b""),
                    (200, {}, latest("v0.6.0")))
    result = check("o/r", "0.5.0", state_path=state, now=lambda: 100, get=github)
    assert result.release is None and "wait" in result.note
    # Not even "Check now" asks before the reset time.
    check("o/r", "0.5.0", force=True, state_path=state, now=lambda: 4000, get=github)
    assert len(github.calls) == 1
    assert check("o/r", "0.5.0", force=True, state_path=state, now=lambda: 5100, get=github).release
    assert len(github.calls) == 2


def test_check_honours_retry_after_and_never_fails(tmp_path):
    state = tmp_path / "update.json"
    github = GitHub((429, {"Retry-After": "120"}, b""))
    check("o/r", "0.5.0", state_path=state, now=lambda: 0, get=github)
    assert json.loads(state.read_text())["wait_until"] == 120

    def offline(url, headers):
        raise OSError("offline")

    result = check("o/r", "0.5.0", state_path=tmp_path / "other.json", get=offline)
    assert result.release is None and "internet" in result.note
    assert check("", "0.5.0").release is None


def test_check_now_asks_at_most_once_a_minute(tmp_path):
    state = tmp_path / "update.json"
    github = GitHub((200, {}, latest("v0.5.0")), (200, {}, latest("v0.6.0")))
    check("o/r", "0.5.0", state_path=state, now=lambda: 0, get=github)
    assert check("o/r", "0.5.0", force=True, state_path=state, now=lambda: 30, get=github).release is None
    assert check("o/r", "0.5.0", force=True, state_path=state, now=lambda: 61, get=github).release.version == "0.6.0"


class Server:
    """A download that drops the connection once, then serves Range requests."""

    def __init__(self, data: bytes, drop_at: int | None = None):
        self.data, self.drop_at, self.ranges = data, drop_at, []

    def __call__(self, url, headers):
        start = int(headers["Range"][6:-1]) if "Range" in headers else 0
        self.ranges.append(start)
        body, drop, self.drop_at = self.data[start:], self.drop_at, None

        class Response(io.BytesIO):
            status = 206 if start else 200
            headers = {"Content-Length": str(len(body))}

            def read(self, n=-1):
                if drop is not None and self.tell() >= drop:
                    raise ConnectionResetError("dropped")
                return super().read(min(n, 1000))

        return Response(body)


def test_download_resumes_and_checks_the_sha256(tmp_path, monkeypatch):
    monkeypatch.setattr(update.time, "sleep", lambda s: None)
    data = bytes(range(256)) * 40
    release = Release("0.6.0", "page", "https://github.com/o/r/releases/download/v0.6.0/COCFARM-windows.zip",
                      len(data), hashlib.sha256(data).hexdigest())
    server = Server(data, drop_at=3000)
    seen = []
    path = download(release, tmp_path, progress=lambda done, total: seen.append((done, total)), opener=server)
    assert path.read_bytes() == data and server.ranges == [0, 3000]
    assert seen[-1] == (len(data), len(data))
    # A damaged download is thrown away.
    bad = Release("0.6.1", "page", "https://github.com/o/r/releases/download/v0.6.1/COCFARM-windows.zip",
                  len(data), "00" * 32)
    with pytest.raises(UpdateError, match="damaged"):
        download(bad, tmp_path, opener=Server(data))
    assert not list(tmp_path.glob("*0.6.1*"))


def test_a_release_without_a_checksum_or_from_outside_github_is_not_downloaded(tmp_path):
    # Fail closed: no listed SHA-256, or a download that isn't on GitHub, is
    # refused before anything is fetched.
    data = b"x" * 10
    no_checksum = Release("0.6.0", "page", "https://github.com/o/r/releases/download/v/x.zip", len(data))
    with pytest.raises(UpdateError, match="checksum"):
        download(no_checksum, tmp_path, opener=Server(data))
    elsewhere = Release("0.6.0", "page", "https://evil.example/x.zip", len(data),
                        hashlib.sha256(data).hexdigest())
    with pytest.raises(UpdateError, match="isn't from GitHub"):
        download(elsewhere, tmp_path, opener=Server(data))


def test_a_remembered_release_pointing_elsewhere_is_not_offered(tmp_path):
    state = tmp_path / "update.json"
    state.write_text(json.dumps({"repo": "o/r", "checked": 0, "latest": {
        "version": "9.9.9", "url": "https://github.com/o/r/releases",
        "download": "https://evil.example/x.zip", "size": 10, "sha256": "ab" * 32}}))
    result = check("o/r", "0.5.0", state_path=state, now=lambda: 1000, get=GitHub())
    assert result.release is None


def make_zip(path: Path, names: list[str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, name)
    return path


def test_unpack_only_accepts_a_cocfarm_folder(tmp_path):
    good = make_zip(tmp_path / "good.zip", ["COCFARM/COCFARM.exe", "COCFARM/_internal/x.dll"])
    assert (unpack(good, tmp_path) / "_internal" / "x.dll").exists()
    with pytest.raises(UpdateError, match="unexpected"):
        unpack(make_zip(tmp_path / "evil.zip", ["COCFARM/COCFARM.exe", "COCFARM/../../evil.txt"]), tmp_path)
    with pytest.raises(UpdateError, match="COCFARM.exe"):
        unpack(make_zip(tmp_path / "other.zip", ["COCFARM/readme.txt"]), tmp_path)


def test_install_starts_the_script_and_the_next_start_says_how_it_went(tmp_path):
    state = tmp_path / "update.json"
    commands = []
    install(tmp_path / "_update" / "new" / "COCFARM", tmp_path, "0.6.0", state, launch=commands.append)
    script = (tmp_path / "_update" / "install.ps1").read_text(encoding="utf-8-sig")
    assert '"farmbot.toml"' in script and '"attacks.csv"' in script and "@KEEP@" not in script
    assert "-ParentId" in commands[0] and str(tmp_path) in commands[0]
    assert finished_install(state, tmp_path / "_update", current="0.6.0") == "Updated to COCFARM 0.6.0."
    assert finished_install(state, tmp_path / "_update", current="0.6.0") is None  # said once
    install(tmp_path / "new", tmp_path, "0.6.0", state, launch=commands.append)
    assert "didn't install" in finished_install(state, tmp_path / "_update", current="0.5.0")


def run_installer(command: list[str], watch: bool = False) -> None:
    command[command.index("-ParentId") + 1] = "999999"  # COCFARM has already closed
    if not watch:  # (these "exes" are text files: opening one fails, which, watched, would put the old one back)
        command[command.index("-Watch") + 1] = "0"
    # Its last step, starting the new COCFARM.exe, fails here: these "exes" are text files.
    subprocess.run(command, timeout=120, capture_output=True, check=False)


def fake_app(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


windows_only = pytest.mark.skipif(sys.platform != "win32", reason="the installer is a PowerShell script")


@windows_only
def test_the_installer_swaps_the_program_and_keeps_your_files(tmp_path):
    app = fake_app(tmp_path / "COCFARM", {
        "COCFARM.exe": "old", "_internal/lib.dll": "old", "_internal/gone.dll": "old", "farmbot.toml": "mine",
        "attacks.csv": "mine", "templates/buttons/attack.png": "old", "templates/buttons/my_own.png": "mine"})
    new = fake_app(tmp_path / "new" / "COCFARM", {
        "COCFARM.exe": "new", "_internal/lib.dll": "new", "templates/buttons/attack.png": "new", "farmbot.toml": "new"})
    commands = []
    install(new, app, "0.6.0", tmp_path / "update.json", launch=commands.append)
    run_installer(commands[0])
    read = lambda name: (app / name).read_text()
    assert read("COCFARM.exe") == "new" and read("_internal/lib.dll") == "new"
    assert not (app / "_internal" / "gone.dll").exists()
    assert read("farmbot.toml") == "mine" and read("attacks.csv") == "mine"
    assert read("templates/buttons/attack.png") == "new" and read("templates/buttons/my_own.png") == "mine"
    assert "Updated" in (app / "_update" / "install.log").read_text()


@windows_only
def test_the_installer_puts_the_old_version_back_if_it_fails(tmp_path):
    app = fake_app(tmp_path / "COCFARM", {"COCFARM.exe": "old", "_internal/lib.dll": "old"})
    new = fake_app(tmp_path / "new" / "COCFARM", {"COCFARM.exe": "new", "_internal/lib.dll": "new"})
    commands = []
    install(new, app, "0.6.0", tmp_path / "update.json", launch=commands.append)
    with (app / "_internal" / "lib.dll").open():  # held open: the folder can't be moved
        run_installer(commands[0] + ["-Tries", "2"])
    assert (app / "COCFARM.exe").read_text() == "old" and (app / "_internal" / "lib.dll").read_text() == "old"
    assert "Putting the old version back" in (app / "_update" / "install.log").read_text()


def test_a_restart_waits_for_cocfarm_to_close_then_opens_it_as_it_was(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", r"C:\Games\COC FARM\COCFARM.exe")
    command = update.restart_command(pid=42, argv=[r"C:\Games\COC FARM\COCFARM.exe", "-c", "it's.toml", "gui"],
                                     cwd=r"C:\Games\COC FARM")
    script = command[-1]
    assert command[0] == "powershell.exe" and "Hidden" in command
    assert script.startswith("Wait-Process -Id 42 ")  # (opened sooner, it would hand over to this one and quit)
    assert r"-FilePath 'C:\Games\COC FARM\COCFARM.exe'" in script
    assert r"-WorkingDirectory 'C:\Games\COC FARM'" in script
    assert "-ArgumentList '-c it''s.toml gui'" in script
    monkeypatch.setattr(sys, "frozen", False)
    python = tmp_path / "python.exe"
    (tmp_path / "pythonw.exe").write_text("")
    monkeypatch.setattr(sys, "executable", str(python))
    script = update.restart_command(pid=42, argv=["packaging/farmbot_app.py", "gui"], cwd="x")[-1]
    assert "-ArgumentList 'packaging/farmbot_app.py gui'" in script  # (python, its script first)
    assert f"-FilePath '{tmp_path / 'pythonw.exe'}'" in script  # (no console window opening with it)
    commands = []
    update.restart(launch=commands.append)
    assert commands and commands[0][0] == "powershell.exe"
