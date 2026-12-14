"""Updates that download only what changed: a release lists its files
(COCFARM-files.json) and ships them in parts (COCFARM-part-*.zip) beside
the whole zip; COCFARM fetches only the parts holding files it doesn't
already have, and falls back to the whole zip if anything is off."""

import hashlib
import io
import json
import threading
import zipfile
from pathlib import Path

import pytest

from farmbot import update
from farmbot.update import Release, UpdateError, check, install, part_of, stage, write_parts

from test_update import GitHub, fake_app, run_installer, windows_only

BASE = "https://github.com/o/r/releases/download/v0.6.0/"

OLD = {
    "COCFARM.exe": "old program",
    "START HERE.txt": "hello",
    "_internal/cv2/cv2.pyd": "opencv " * 200,
    "_internal/python312.dll": "python",
    "_internal/gone.dll": "dropped in 0.6.0",
    "_internal/locales/en.json": "{}",
    "templates/buttons/attack.png": "picture",
}
NEW = {**{k: v for k, v in OLD.items() if k != "_internal/gone.dll"}, "COCFARM.exe": "new program"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(root: Path) -> dict[str, str]:
    """``root``'s files and their text (leaving out the update's own work folder)."""
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and p.relative_to(root).parts[0] != "_update"]
    return {p.relative_to(root).as_posix(): p.read_text() for p in files}


def release_dist(dist: Path, files: dict[str, str]) -> Path:
    """What the build publishes for ``files``: the whole zip, the listing and the parts."""
    app = fake_app(dist.parent / "built" / "COCFARM", files)
    dist.mkdir()
    with zipfile.ZipFile(dist / "COCFARM-windows.zip", "w") as archive:
        for name, text in files.items():
            archive.writestr(f"COCFARM/{name}", text)
    write_parts(app, dist)
    return dist


def release_of(dist: Path) -> Release:
    """The Release check() makes of GitHub's answer for these assets."""
    assets = [{"name": p.name, "browser_download_url": BASE + p.name, "size": p.stat().st_size,
               "digest": "sha256:" + sha(p)} for p in sorted(dist.iterdir())]
    return update._release({"tag_name": "v0.6.0", "html_url": "https://github.com/o/r/releases/tag/v0.6.0",
                            "assets": assets}, "o/r")


class Files:
    """Serves the release's assets from ``dist``, and notes which were fetched."""

    def __init__(self, dist: Path):
        self.dist, self.fetched = dist, []

    def __call__(self, url, headers):
        name = url.rsplit("/", 1)[1]
        self.fetched.append(name)
        body = (self.dist / name).read_bytes()
        start = int(headers["Range"][6:-1]) if "Range" in headers else 0  # resumes, as GitHub does
        body = body[start:]

        class Response(io.BytesIO):
            status = 206 if start else 200

        response = Response(body)
        response.headers = {"Content-Length": str(len(body))}
        return response


def test_parts_group_files_by_what_changes_together():
    assert part_of("COCFARM.exe") == part_of("START HERE.txt") == "app"
    assert part_of("_internal/farmbot/assets/cocfarm.png") == part_of("_internal/locales/en.json") == "app"
    assert part_of("templates/buttons/attack.png") == "templates"
    assert part_of("_internal/cv2/cv2.pyd") == "cv2"
    assert part_of("_internal/PySide6/Qt6Core.dll") == "pyside6"
    assert part_of("_internal/numpy.libs/openblas.dll") == "numpy.libs"
    assert part_of("_internal/numpy/_core/x.pyd") == "numpy"
    assert part_of("_internal/python312.dll") == part_of("_internal/shiboken6/x.dll") == "runtime"
    # remade by every build, so kept out of the parts that otherwise never change
    assert part_of("_internal/base_library.zip") == part_of("_internal/numpy-2.5.5.dist-info/RECORD") == "app"


def test_the_build_lists_every_file_once_with_its_part(tmp_path):
    dist = release_dist(tmp_path / "dist", NEW)
    listing = json.loads((dist / "COCFARM-files.json").read_text())
    assert sorted(entry[0] for entry in listing["files"]) == sorted(NEW)
    for path, size, digest, part in listing["files"]:
        with zipfile.ZipFile(dist / f"COCFARM-part-{part}.zip") as archive:
            data = archive.read(path)
        assert len(data) == size and hashlib.sha256(data).hexdigest() == digest
    release = release_of(dist)
    assert release.files == BASE + "COCFARM-files.json" and release.files_sha256 == sha(dist / "COCFARM-files.json")
    assert set(release.parts) == {"app", "cv2", "runtime", "templates"}
    assert release.parts["cv2"]["download"] == BASE + "COCFARM-part-cv2.zip"


def test_an_update_downloads_only_the_parts_that_changed(tmp_path):
    app = fake_app(tmp_path / "app", {**OLD, "farmbot.toml": "mine"})
    dist = release_dist(tmp_path / "dist", NEW)
    files, seen = Files(dist), []
    staged = stage(release_of(dist), app, tmp_path / "_update", progress=lambda d, t: seen.append((d, t)),
                   opener=files)
    assert files.fetched == ["COCFARM-files.json", "COCFARM-part-app.zip"]
    assert tree(staged) == NEW  # whole: the unchanged files copied from this COCFARM, gone.dll left out
    part = (dist / "COCFARM-part-app.zip").stat().st_size
    assert seen[-1] == (part, part)


def test_a_changed_library_file_is_downloaded_again(tmp_path):
    app = fake_app(tmp_path / "app", {**OLD, "_internal/cv2/cv2.pyd": "damaged"})
    dist = release_dist(tmp_path / "dist", NEW)
    files = Files(dist)
    staged = stage(release_of(dist), app, tmp_path / "_update", opener=files)
    assert "COCFARM-part-cv2.zip" in files.fetched and "COCFARM-windows.zip" not in files.fetched
    assert tree(staged) == NEW


@windows_only
def test_the_installer_puts_a_staged_update_in_place_whole(tmp_path):
    app = fake_app(tmp_path / "COCFARM", {**OLD, "farmbot.toml": "mine", "templates/buttons/my_own.png": "mine"})
    dist = release_dist(tmp_path / "dist", NEW)
    staged = stage(release_of(dist), app, app / "_update", opener=Files(dist))
    commands = []
    install(staged, app, "0.6.0", tmp_path / "update.json", launch=commands.append)
    run_installer(commands[0])
    assert tree(app) == {**NEW, "farmbot.toml": "mine", "templates/buttons/my_own.png": "mine"}


def test_a_release_without_a_listing_downloads_the_whole_zip(tmp_path):
    app = fake_app(tmp_path / "app", OLD)
    dist = release_dist(tmp_path / "dist", NEW)
    (dist / "COCFARM-files.json").unlink()
    files = Files(dist)
    staged = stage(release_of(dist), app, tmp_path / "_update", opener=files)
    assert files.fetched == ["COCFARM-windows.zip"] and tree(staged) == NEW


def test_a_listing_that_fails_its_checksum_falls_back_to_the_whole_zip(tmp_path):
    app = fake_app(tmp_path / "app", OLD)
    dist = release_dist(tmp_path / "dist", NEW)
    release = release_of(dist)
    release.files_sha256 = "00" * 32
    files = Files(dist)
    staged = stage(release, app, tmp_path / "_update", opener=files)
    assert files.fetched[-1] == "COCFARM-windows.zip" and tree(staged) == NEW


@pytest.mark.parametrize("bad", ["../evil.txt", "C:/evil.txt", "/evil.txt", "_internal\\evil.txt"])
def test_a_listing_with_a_path_outside_cocfarm_falls_back_to_the_whole_zip(tmp_path, bad):
    app = fake_app(tmp_path / "app", OLD)
    dist = release_dist(tmp_path / "dist", NEW)
    listing = json.loads((dist / "COCFARM-files.json").read_text())
    listing["files"].append([bad, 4, hashlib.sha256(b"evil").hexdigest(), "app"])
    (dist / "COCFARM-files.json").write_text(json.dumps(listing))
    files = Files(dist)
    staged = stage(release_of(dist), app, tmp_path / "_update", opener=files)
    assert files.fetched[-1] == "COCFARM-windows.zip" and tree(staged) == NEW
    assert not (tmp_path / "evil.txt").exists()


def test_a_part_whose_file_does_not_match_the_listing_falls_back_to_the_whole_zip(tmp_path):
    app = fake_app(tmp_path / "app", OLD)
    dist = release_dist(tmp_path / "dist", NEW)
    with zipfile.ZipFile(dist / "COCFARM-part-app.zip", "w") as archive:  # (GitHub's digest still matches it)
        for name in ("COCFARM.exe", "START HERE.txt", "_internal/locales/en.json"):
            archive.writestr(name, "tampered" if name == "COCFARM.exe" else NEW[name])
    files = Files(dist)
    staged = stage(release_of(dist), app, tmp_path / "_update", opener=files)
    assert files.fetched[-1] == "COCFARM-windows.zip" and tree(staged) == NEW


def test_a_part_cut_off_in_one_release_does_not_spoil_the_next(tmp_path, monkeypatch):
    monkeypatch.setattr(update.time, "sleep", lambda s: None)
    app = fake_app(tmp_path / "app", OLD)
    first = release_dist(tmp_path / "first", NEW)

    class Dropping(Files):
        def __call__(self, url, headers):
            response = super().__call__(url, headers)
            if "part-app" in url:  # the connection drops part-way, every time
                body = response.read()[:20]
                response = Files.__call__(self, url, headers)
                response.read = lambda n=-1, data=[body]: data.pop() if data else (_ for _ in ()).throw(
                    ConnectionResetError("dropped"))
            return response

    stage(release_of(first), app, tmp_path / "_update", opener=Dropping(first))  # (the whole zip, in the end)
    assert list((tmp_path / "_update" / "parts").glob("COCFARM-part-app-*.part"))  # left over
    second = release_dist(tmp_path / "second", {**NEW, "COCFARM.exe": "newer program"})
    files = Files(second)
    staged = stage(release_of(second), app, tmp_path / "_update", opener=files)
    assert files.fetched == ["COCFARM-files.json", "COCFARM-part-app.zip"]
    assert staged.joinpath("COCFARM.exe").read_text() == "newer program"


def test_a_cancelled_update_stops_instead_of_downloading_the_whole_zip(tmp_path):
    app = fake_app(tmp_path / "app", OLD)
    dist = release_dist(tmp_path / "dist", NEW)
    cancel = threading.Event()
    cancel.set()
    files = Files(dist)
    with pytest.raises(UpdateError, match="cancelled"):
        stage(release_of(dist), app, tmp_path / "_update", cancel=cancel, opener=files)
    assert "COCFARM-windows.zip" not in files.fetched


def test_a_remembered_listing_from_outside_github_is_dropped(tmp_path):
    state = tmp_path / "update.json"
    state.write_text(json.dumps({"repo": "o/r", "checked": 0, "latest": {
        "version": "9.9.9", "url": "https://github.com/o/r/releases",
        "download": BASE + "COCFARM-windows.zip", "size": 10, "sha256": "ab" * 32,
        "files": "https://evil.example/COCFARM-files.json", "files_size": 10, "files_sha256": "ab" * 32,
        "parts": {"app": {"download": "https://evil.example/p.zip", "size": 10, "sha256": "ab" * 32}}}}))
    release = check("o/r", "0.5.0", state_path=state, now=lambda: 1000, get=GitHub()).release
    assert release.download == BASE + "COCFARM-windows.zip"  # still offered, as a whole zip
    assert release.files == "" and release.parts == {}


def test_an_older_remembered_release_still_loads(tmp_path):
    state = tmp_path / "update.json"
    state.write_text(json.dumps({"repo": "o/r", "checked": 0, "latest": {
        "version": "9.9.9", "url": "https://github.com/o/r/releases",
        "download": BASE + "COCFARM-windows.zip", "size": 10, "sha256": "ab" * 32}}))
    release = check("o/r", "0.5.0", state_path=state, now=lambda: 1000, get=GitHub()).release
    assert release.version == "9.9.9" and release.files == "" and release.parts == {}
