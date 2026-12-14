"""Build a trimmed OpenCV for COCFARM's Windows release.

The stock opencv-python-headless wheel carries every OpenCV module (neural
networks, video, camera calibration, stitching...): its binary is ~80 MB,
about 29 MB of the ~80 MB download. COCFARM uses a subset of these modules, so this builds
the same package from the same source with only those, and only the image
formats it reads and writes (PNG, JPEG, WebP):

    python packaging/opencv_build.py [out folder]

It needs Visual Studio's C++ build tools (CMake comes from pip). It builds
the pinned version from PyPI's source, checked against its SHA-256. The
wheel keeps the package's name, so ``pip install`` of it satisfies
``opencv-python-headless`` and the build's licence step finds it, and is
built for Python's limited API (one wheel for any Python 3).

Build it once per OpenCV version and keep the wheel: every rebuild makes a
different binary, so every user would download it again in the next update.
It's kept as the asset of a pre-release of its own (tag ``opencv-<version>``,
never "latest", so COCFARM's update check never sees it), and the release
workflow installs it from there, checked against :data:`WHEEL_SHA256`:

    python packaging/opencv_build.py --install owner/name

The original build without video and dnn, measured on 5.1.0.95 against the stock wheel: 20.8 MB of the
download instead of 29.2 MB (58.8 MB on disk instead of 85.9 MB); on the saved
screenshots (tests/detection_baseline.py) every reading the same, to the last
digit; every test passing but those that fake pictures with OpenCV's
inpainting (a module COCFARM doesn't use). Leaving out Intel's IPP too would
save 11 MB more, but then near-ties it settled go the other way (the star
bonus icon read as another of its variants, raid drop points reordered).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VERSION = "5.1.0.95"  # what v1.14.0 shipped
SOURCE = ("https://files.pythonhosted.org/packages/6b/51/33b8c7255f3bdd920d6238aa478faf1e2136d5a51f17d826c13902ca7195/"
          f"opencv_python_headless-{VERSION}.tar.gz")
SOURCE_SHA256 = "9002add14b121b9a0d64dcaff48e5cac69a7987efcf2847f7db075c2d3b9633b"

# What COCFARM calls (tests/test_opencv_build.py checks the list against the code):
#   core, imgproc: everything but the below; imgcodecs: imdecode, imencode, imwrite;
#   features: ORB_create, BFMatcher; geometry: estimateAffinePartial2D (and flann, which it needs).
#   video: calcOpticalFlowPyrLK; dnn: NMSBoxes.
MODULES = ["core", "imgproc", "imgcodecs", "features", "geometry", "flann", "video", "dnn", "python3"]
CMAKE_ARGS = [
    "-DBUILD_LIST=" + ",".join(MODULES),
    # Image formats: PNG, JPEG and WebP stay; the rest go.
    "-DWITH_TIFF=OFF", "-DBUILD_TIFF=OFF", "-DWITH_OPENEXR=OFF", "-DBUILD_OPENEXR=OFF",
    "-DWITH_OPENJPEG=OFF", "-DBUILD_OPENJPEG=OFF", "-DWITH_JASPER=OFF", "-DWITH_AVIF=OFF", "-DWITH_JPEGXL=OFF",
    "-DWITH_GDAL=OFF", "-DWITH_GDCM=OFF", "-DWITH_IMGCODEC_HDR=OFF", "-DWITH_IMGCODEC_SUNRASTER=OFF",
    "-DWITH_IMGCODEC_PXM=OFF", "-DWITH_IMGCODEC_PFM=OFF",
    # Tracking uses video without FFmpeg. NMSBoxes requires dnn.
    "-DWITH_OPENCL=OFF", "-DWITH_FFMPEG=OFF",
    # Intel's IPP and the stock CPU dispatch stay: without IPP (11 MB less) a few near-tie
    # matches come out the other way, so the bot would read some screens differently.
]
WHEEL = f"opencv_python_headless-{VERSION}-cp37-abi3-win_amd64.whl"
WHEEL_SHA256 = ""  # filled in once the wheel is built and kept (see the docstring)


def download(folder: Path) -> Path:
    archive = folder / f"opencv_python_headless-{VERSION}.tar.gz"
    print(f"downloading OpenCV {VERSION}'s source from PyPI")
    with urllib.request.urlopen(SOURCE, timeout=60) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise SystemExit(f"error: the source's SHA-256 is {digest}, not {SOURCE_SHA256}")
    with tarfile.open(archive) as tar:
        # (Its SHA-256 is checked; the "data" filter too, where this Python has it.)
        tar.extractall(folder, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    source = folder / f"opencv_python_headless-{VERSION}"
    # Tagged for the limited API it's built with (it links python3.dll), as the stock wheel is.
    with (source / "setup.cfg").open("a", encoding="utf-8") as cfg:
        cfg.write("\n[bdist_wheel]\npy_limited_api = cp37\n")
    return source


def install(repo: str) -> int:
    """For the release workflow: the kept wheel, from its pre-release, checked, installed."""
    if not WHEEL_SHA256:  # (until one is kept: the stock wheel from PyPI, as before)
        print("no kept OpenCV wheel yet (WHEEL_SHA256 is empty): using the stock one")
        return 0
    url = f"https://github.com/{repo}/releases/download/opencv-{VERSION}/{WHEEL}"
    folder = Path(tempfile.mkdtemp(prefix="ocv"))
    wheel = folder / WHEEL
    with urllib.request.urlopen(url, timeout=60) as response, wheel.open("wb") as out:
        shutil.copyfileobj(response, out)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != WHEEL_SHA256:
        raise SystemExit(f"error: {url} has SHA-256 {digest}, not {WHEEL_SHA256}")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", str(wheel)], check=True)
    shutil.rmtree(folder, ignore_errors=True)
    return 0


def main() -> int:
    if sys.argv[1:2] == ["--install"]:
        return install(sys.argv[2])
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "dist/opencv").resolve()
    out.mkdir(parents=True, exist_ok=True)
    # A short path: OpenCV's build makes deep folders, past Windows' 260-character limit.
    work = Path(tempfile.mkdtemp(prefix="ocv", dir=os.environ.get("OPENCV_WORK") or None))
    try:
        source = download(work)
        env = {**os.environ, "ENABLE_HEADLESS": "1", "ENABLE_CONTRIB": "0", "CMAKE_ARGS": " ".join(CMAKE_ARGS)}
        subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--verbose", "-w", str(out)],
                       cwd=source, env=env, check=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for wheel in out.glob(f"opencv_python_headless-{VERSION}-*.whl"):
        print(f"built {wheel} ({wheel.stat().st_size / 2**20:.1f} MB), "
              f"SHA-256 {hashlib.sha256(wheel.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
