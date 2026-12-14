"""The release's trimmed OpenCV (packaging/opencv_build.py) must have all
COCFARM uses: farmbot/cvcheck.py lists it, and the exe's self-test checks it."""

import re
from pathlib import Path

from farmbot import cvcheck

ROOT = Path(__file__).resolve().parent.parent


def test_the_list_holds_every_opencv_name_the_code_uses():
    used = set()
    for path in [*(ROOT / "farmbot").rglob("*.py"), *(ROOT / "packaging").glob("*.py")]:
        if path.name != "cvcheck.py":
            used |= set(re.findall(r"\bcv2\.([A-Za-z_]\w*)", path.read_text(encoding="utf-8")))
    assert used - set(cvcheck.NAMES) == set(), "add these to cvcheck.NAMES (and their module to opencv_build.py)"
    assert set(cvcheck.NAMES) - used == set(), "no longer used: take these out of cvcheck.NAMES"


def test_this_opencv_has_everything():
    assert cvcheck.missing() == []
