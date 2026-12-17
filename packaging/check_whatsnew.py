"""Stop a release whose version has no What's new notes.

    python packaging/check_whatsnew.py v1.10.1

The "windows-exe" workflow runs it before building a release (a v* tag, or a
version given by hand), so the What's new panel never falls behind: add the
version's notes to ``NOTES`` in farmbot/whatsnew.py first. Exits 1 with the
reason if the version has none, or if COCFARM's own version doesn't match.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from farmbot import __version__, whatsnew
from farmbot.update import parse_version


def problems(tag: str, notes: dict = whatsnew.NOTES, version: str = __version__) -> list[str]:
    """Why ``tag`` can't be released yet; empty when it can."""
    want = parse_version(tag)
    found = []
    if parse_version(version) != want:
        found.append(f"farmbot/__init__.py says {version}, but the release is {tag}: set __version__ to match.")
    if not any(parse_version(v) == want and lines for v, lines in notes.items()):
        found.append(f"farmbot/whatsnew.py has no What's new notes for {tag}: add them to NOTES (newest first).")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    found = problems(argv[1])
    for line in found:
        print(f"::error::{line}")
    if not found:
        print(f"What's new has notes for {argv[1]}.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
