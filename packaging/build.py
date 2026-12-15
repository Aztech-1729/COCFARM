"""Build COCFARM (farmbot) as a folder with COCFARM.exe in it, and zip it.

    pip install -e ".[vision,stream]" pyinstaller
    python packaging/build.py

Run it on Windows to get a Windows exe (PyInstaller can't cross-compile);
the GitHub Actions "windows-exe" workflow does that on every push, and
publishes the zip as a GitHub Release for every v* tag. The result is dist/COCFARM/,
dist/COCFARM-windows.zip, and the same files in parts for updates
(dist/COCFARM-part-*.zip, listed in dist/COCFARM-files.json).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
NAME = "COCFARM"
APP = DIST / NAME

UNUSED_QT = [f"PySide6.{m}" for m in (
    "QtWebEngineCore", "QtWebEngineWidgets", "QtWebEngineQuick", "QtWebChannel", "QtWebSockets",
    "QtMultimedia", "QtMultimediaWidgets", "QtSpatialAudio", "QtQuick", "QtQuickWidgets", "QtQuick3D",
    "QtQml", "QtQuickControls2", "QtPositioning", "QtLocation", "QtPdf", "QtPdfWidgets", "Qt3DCore",
    "Qt3DRender", "QtDataVisualization", "QtGraphs", "QtBluetooth", "QtNfc", "QtSensors",
    "QtSerialPort", "QtSql", "QtTest", "QtDesigner", "QtHelp", "QtUiTools", "QtTextToSpeech",
    "QtRemoteObjects", "QtScxml", "QtStateMachine", "QtHttpServer", "QtNetworkAuth", "QtOpenGLWidgets",
)] + ["qfluentwidgets.multimedia", "PIL", "tkinter"]

START_HERE = """COCFARM
=======

1. Install BlueStacks 5 or LDPlayer 9, and Clash of Clans in it. COCFARM
   sets the emulator up by itself: 860 x 672 display at 240 DPI, and ADB
   on. It restarts the emulator once the first time to do that.
2. Open Clash of Clans in the emulator.
3. Double-click COCFARM.exe (Windows may warn about an unknown publisher:
   More info > Run anyway).
4. The first time, COCFARM opens a short tour: pick your emulator,
   check the game, choose what to farm, Start.

Your settings (farmbot.toml), button pictures (templates), attack log
(attacks.csv) and error screenshots (screens) are kept in this folder.
If the window does not open, look in farmbot.log here.

Automating Clash of Clans breaks Supercell's Terms of Service.
"""


# Bundled files the app never loads (it reads screenshots, not video, and
# draws its window with Qt Widgets: no QML, PDF or translations). QtNetwork
# stays: one COCFARM open at a time talks over its local pipe (gui_wake.py);
# 1.9.0 left it out and wouldn't open (issue 19).
# About 90 MB unpacked; every update downloads the zip, so this matters.
UNUSED_FILES = [
    "cv2/opencv_videoio_ffmpeg*.dll",  # video codecs
    "PySide6/opengl32sw.dll",  # software OpenGL fallback
    "PySide6/QtOpenGL.pyd",
    "PySide6/Qt6Pdf.dll", "PySide6/Qt6Qml*.dll", "PySide6/Qt6Quick*.dll", "PySide6/Qt6VirtualKeyboard.dll",
    "PySide6/translations",
    "PySide6/plugins/tls", "PySide6/plugins/networkinformation", "PySide6/plugins/platforminputcontexts",
    "PySide6/plugins/generic", "PySide6/plugins/platforms/qdirect2d.dll",
    *(f"PySide6/plugins/imageformats/q{f}.dll" for f in ("pdf", "tiff", "webp", "tga", "wbmp", "icns")),
]


def prune(internal: Path) -> None:
    """Delete UNUSED_FILES, and any OpenSSL that Python's own ssl module
    doesn't load (PyInstaller can pick up a second copy from Qt)."""
    removed = 0
    for pattern in UNUSED_FILES:
        for path in internal.glob(pattern):
            removed += sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir()                 else path.stat().st_size
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    import pefile  # comes with PyInstaller

    used = set()
    for module in ("_ssl.pyd", "_hashlib.pyd"):
        pe = pefile.PE(str(internal / module), fast_load=True)
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        used |= {entry.dll.decode().lower() for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])}
        pe.close()
    for path in [*internal.glob("libssl-*.dll"), *internal.glob("libcrypto-*.dll")]:
        if path.name.lower() not in used:
            removed += path.stat().st_size
            path.unlink()
    print(f"pruned {removed / 2**20:.0f} MB of unused files")


def add_licenses(app: Path) -> None:
    """COCFARM's license, the third-party notices, and the license files of
    the libraries whose notices travel with their binaries."""
    from importlib.metadata import PackageNotFoundError, distribution

    shutil.copy(ROOT / "LICENSE", app / "LICENSE.txt")
    shutil.copy(ROOT / "THIRD_PARTY_NOTICES.md", app / "THIRD_PARTY_NOTICES.md")
    shutil.copytree(ROOT / "licenses", app / "licenses")
    for package, folder in (("opencv-python-headless", "opencv-python"), ("numpy", "numpy"),
                            ("av", "av"), ("onnxruntime", "onnxruntime")):
        target = app / "licenses" / folder
        target.mkdir()
        try:
            dist = distribution(package)
        except PackageNotFoundError:
            if package != "onnxruntime":
                raise
            dist = distribution("onnxruntime-directml")
        for file in dist.files or []:
            in_metadata = file.parent.name.endswith(".dist-info") or file.parent.name == "licenses"
            runtime_notice = package == "onnxruntime" and file.name in {"LICENSE", "ThirdPartyNotices.txt"}
            if runtime_notice or (in_metadata and "licen" in file.name.lower()):
                shutil.copy(file.locate(), target / file.name)


def make_zip(folder: Path, archive: Path) -> Path:
    """``folder`` zipped (with it as the top folder), deflated at its best:
    every update downloads this. Plain deflate, so Explorer still opens it."""
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(folder.rglob("*")):
            zf.write(path, path.relative_to(folder.parent).as_posix())
    return archive


def main() -> int:
    # dist/COCFARM is a working COCFARM once run (the Start menu may point to
    # it): its settings and accounts would go with it.
    kept = [name for name in ("farmbot.toml", "profiles", "instances", "attacks.csv") if (APP / name).exists()]
    if kept:
        print(f"error: {APP} holds a COCFARM's own data ({', '.join(kept)}); "
              "move them somewhere safe (or delete them) first", file=sys.stderr)
        return 1
    # Every language says what the English says: a text changed since it was translated stops the build.
    sys.path.insert(0, str(ROOT / "packaging"))
    import locales

    problems = locales.check()
    if problems:
        print("error: the language files need work first:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    shutil.rmtree(DIST, ignore_errors=True)
    shutil.rmtree(ROOT / "build", ignore_errors=True)
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
        "--name", NAME, "--windowed", "--onedir",
        "--icon", str(ROOT / "packaging" / "cocfarm.ico"),
        "--add-data", f"{ROOT / 'farmbot' / 'assets'}{os.pathsep}farmbot/assets",
        "--add-data", f"{ROOT / 'farmbot' / 'profiles'}{os.pathsep}farmbot/profiles",
        "--add-data", f"{ROOT / 'locales'}{os.pathsep}locales",  # the window's languages (farmbot/i18n.py)
        "--add-data", f"{ROOT / 'farmbot' / 'ocr.ps1'}{os.pathsep}farmbot",  # Windows' OCR: reads player names
        "--add-data", f"{ROOT / 'farmbot' / 'ocr_lines.ps1'}{os.pathsep}farmbot",  # and finds war maps' text
        # Their modules only: --collect-all also copied their source next to
        # the exe (4 MB, 3 MB of it Fluent's pictures), which runs from the
        # compiled copy anyway. They have no data files of their own.
        "--collect-submodules", "qfluentwidgets",
        "--collect-submodules", "qframelesswindow",
        "--collect-submodules", "farmbot",
        "--collect-submodules", "av",
        "--collect-binaries", "onnxruntime",
        # Qt add-ons the window never uses; Fluent Widgets' optional media
        # player would otherwise pull in half a gigabyte of Qt.
        *(arg for m in UNUSED_QT for arg in ("--exclude-module", m)),
        "--distpath", str(DIST), "--workpath", str(ROOT / "build"), "--specpath", str(ROOT / "build"),
        str(ROOT / "packaging" / "farmbot_app.py"),
    ], check=True, cwd=ROOT)
    prune(APP / "_internal")
    # Pictures stay as plain files next to the exe so new ones can be added.
    # (Not the builder's own pictures, kept out of git too: their Clan Castle, their air troop cards.)
    own = {ROOT / "templates": ["redact"]}
    shutil.copytree(ROOT / "templates", APP / "templates", ignore=lambda folder, names: own.get(Path(folder), []))
    shutil.copy(ROOT / "farmbot.example.toml", APP / "farmbot.example.toml")
    add_licenses(APP)
    (APP / "START HERE.txt").write_text(START_HERE, encoding="utf-8")
    # The tests are for developers (and their screenshots private): never in the download.
    # (COCFARM's own files only: the libraries in _internal may carry tests of their own.)
    ours = [APP / "tests", *APP.glob("*.py"), *(APP / "_internal" / "farmbot").rglob("*"), *(APP / "templates").rglob("*")]
    tests = [p for p in ours if p.exists() and (p.name in ("tests", "conftest.py") or p.name.startswith("test_"))]
    if tests:
        print(f"error: test files in the build: {', '.join(str(p.relative_to(APP)) for p in tests[:5])}",
              file=sys.stderr)
        return 1
    archive = make_zip(APP, DIST / f"{NAME}-windows.zip")
    # The same files in parts, with their list: an update downloads only the parts that changed.
    from farmbot.update import write_parts

    listing = write_parts(APP, DIST)
    print(f"built {APP}, {archive} and {listing} with its parts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
