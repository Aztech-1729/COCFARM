"""A CSV log of every attack: the base's loot and what you actually gained.

Gains come from your own resource bar, read just before the search and
again when the bot is back home, so they include the star bonus and
anything the base had that the scouting numbers didn't show.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from collections.abc import Iterable

from farmbot.tasks.search import Loot

COLUMNS = ["time", "target_gold", "target_elixir", "target_dark",
           "gold_before", "elixir_before", "dark_before",
           "gained_gold", "gained_elixir", "gained_dark",
           "searches", "stars", "damage", "account"]  # (the last four added later: older lines leave them empty)


@dataclass
class AttackRecord:
    time: datetime
    target: Loot  # the "Available Loot" of the base attacked
    before: Loot | None  # your resources before the search
    after: Loot | None = None  # and once back home
    taken: float | None = None  # share of ``target`` taken, read during the battle
    searches: int | None = None  # bases looked at, the one attacked included
    stars: int | None = None  # off the result screen (None: not read)
    damage: int | None = None  # Total damage, %
    account: str = ""  # the profile playing ("": none yet)

    @property
    def gained(self) -> Loot | None:
        """The loot gained (after less before), or None if either is unknown."""
        if self.before is None or self.after is None:
            return None
        return Loot(self.after.gold - self.before.gold, self.after.elixir - self.before.elixir,
                    self.after.dark - self.before.dark)

    def row(self) -> list[str]:
        """The record as a row of the history CSV."""
        def triple(loot: Loot | None) -> list[str]:
            return [str(v) for v in (loot.gold, loot.elixir, loot.dark)] if loot else ["", "", ""]

        def num(value: int | None) -> str:
            return "" if value is None else str(value)

        return [self.time.isoformat(timespec="seconds"), *triple(self.target), *triple(self.before), *triple(self.gained),
                num(self.searches), num(self.stars), num(self.damage), self.account]


def append(path: str | Path, record: AttackRecord) -> None:
    """Appends ``record`` to the history CSV at ``path``, with a header if
    it's new (an older header is brought up to date first)."""
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    if not new:
        _upgrade_header(path)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(COLUMNS)
        writer.writerow(record.row())


def _upgrade_header(path: Path) -> None:
    """A file started by an older COCFARM has fewer columns: its header
    line is rewritten with today's, so the new columns get their names
    (its old lines just leave them empty)."""
    with path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), None)
    if header is None or header == COLUMNS or header != COLUMNS[:len(header)]:
        return  # (current, or not one of ours: left alone)
    with path.open(newline="", encoding="utf-8") as f:
        f.readline()  # (the old header)
        rest = f.read()
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(COLUMNS)
        f.write(rest)


def add(a: Loot, b: Loot) -> Loot:
    """``a`` and ``b`` added up."""
    return Loot(a.gold + b.gold, a.elixir + b.elixir, a.dark + b.dark)


def sum_loot(amounts: Iterable[Loot | None]) -> Loot:
    """``amounts`` added up (None ones left out)."""
    total = Loot(0, 0, 0)
    for a in amounts:
        if a is not None:
            total = add(total, a)
    return total


def totals_for(path: str | Path, day: date) -> tuple[int, Loot]:
    """Attacks logged on ``day`` and their summed gains (unknown gains count as 0)."""
    path = Path(path)
    count, total = 0, Loot(0, 0, 0)
    if not path.is_file():
        return count, total
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if datetime.fromisoformat(row["time"]).date() != day:
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            count += 1
            gained = [row.get(f"gained_{k}") or "0" for k in ("gold", "elixir", "dark")]
            if all(v.lstrip("-").isdigit() for v in gained):
                total = add(total, Loot(*(int(v) for v in gained)))
    return count, total


@dataclass
class Row:
    """One attack as read back from the CSV (gained is ``None`` when it
    couldn't be read)."""

    time: datetime
    target: Loot
    gained: Loot | None
    searches: int | None = None
    stars: int | None = None
    damage: int | None = None
    account: str = ""


def _loot(row: dict, prefix: str) -> Loot | None:
    values = [row.get(f"{prefix}{k}") or "" for k in ("gold", "elixir", "dark")]
    if not all(v.lstrip("-").isdigit() for v in values):
        return None
    return Loot(*(int(v) for v in values))


def _int(value: str | None) -> int | None:
    value = (value or "").strip()
    return int(value) if value.isdigit() else None


# Rows read, by file: (its size and time changed, its rows). The window and
# the dashboard read every account's history after each attack and on each
# refresh; a file unchanged since isn't read again.
_READ: dict[Path, tuple[tuple[int, int], list[Row]]] = {}


def read_all(path: str | Path) -> list[Row]:
    """Every attack in the history file, oldest first; bad lines skipped."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return []
    if not path.is_file():
        return []
    key = (stat.st_size, stat.st_mtime_ns)
    known = _READ.get(path)
    if known is not None and known[0] == key:
        return list(known[1])
    rows = _read(path)
    _READ[path] = (key, rows)
    return list(rows)


def _read(path: Path) -> list[Row]:
    rows: list[Row] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                when = datetime.fromisoformat(row["time"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(Row(when, _loot(row, "target_") or Loot(0, 0, 0), _loot(row, "gained_"),
                            _int(row.get("searches")), _int(row.get("stars")), _int(row.get("damage")),
                            (row.get("account") or "").strip()))
    return rows


def daily_totals(rows: list[Row]) -> dict[date, tuple[int, Loot]]:
    """Attacks and summed gains per day (unknown gains count as 0)."""
    days: dict[date, tuple[int, Loot]] = {}
    for row in rows:
        count, total = days.get(row.time.date(), (0, Loot(0, 0, 0)))
        days[row.time.date()] = (count + 1, add(total, row.gained) if row.gained else total)
    return days


SESSION_GAP = 30 * 60  # seconds between attacks that start a new session


def per_hour(rows: list[Row]) -> Loot | None:
    """Gains per hour of play: summed gains over the time spent in sessions
    (runs of attacks less than SESSION_GAP apart). ``None`` with too little
    to go on."""
    seconds, total = 0.0, Loot(0, 0, 0)
    for prev, row in zip(rows, rows[1:]):
        gap = (row.time - prev.time).total_seconds()
        if 0 < gap < SESSION_GAP:
            seconds += gap
            if row.gained:
                total = add(total, row.gained)
    if seconds < 600:
        return None
    k = 3600 / seconds
    return Loot(round(total.gold * k), round(total.elixir * k), round(total.dark * k))


@dataclass
class Summary:
    """Averages over some attacks; each one ``None`` while none of them
    recorded what it's made of."""

    attacks: int
    wins: int  # one star or more
    losses: int  # no star
    stars: float | None  # average stars
    damage: float | None  # average Total damage, %
    gained: Loot | None  # average gain per attack
    searches: float | None  # average bases looked at per attack
    total_searches: int

    @property
    def win_rate(self) -> float | None:
        """The share of the battles with a star known that won one; None: none known."""
        fought = self.wins + self.losses
        return self.wins / fought if fought else None


def summary(rows: list[Row]) -> Summary:
    """Wins, losses and averages over ``rows``. Attacks logged before
    stars and searches were recorded only count where they say something."""
    def mean(values: list) -> float | None:
        return sum(values) / len(values) if values else None

    stars = [r.stars for r in rows if r.stars is not None]
    gains = [r.gained for r in rows if r.gained is not None]
    searches = [r.searches for r in rows if r.searches is not None]
    gained = None
    if gains:
        total = sum_loot(gains)
        n = len(gains)
        gained = Loot(round(total.gold / n), round(total.elixir / n), round(total.dark / n))
    return Summary(len(rows), sum(1 for s in stars if s), sum(1 for s in stars if not s), mean(stars),
                   mean([r.damage for r in rows if r.damage is not None]), gained, mean(searches), sum(searches))


@dataclass
class Standing:
    """One account's attacks, summed up to set beside the others'."""

    account: str
    summary: Summary
    per_hour: Loot | None


def by_account(rows: list[Row]) -> list[Standing]:
    """Each account's standing over its rows, the most attacks first.
    Attacks logged before the account was (no account) are left out:
    which account made them isn't known."""
    grouped: dict[str, list[Row]] = {}
    for row in rows:
        if row.account:
            grouped.setdefault(row.account, []).append(row)
    standings = []
    for account, account_rows in grouped.items():
        account_rows.sort(key=lambda r: r.time)
        standings.append(Standing(account, summary(account_rows), per_hour(account_rows)))
    standings.sort(key=lambda s: (-s.summary.attacks, s.account.lower()))
    return standings
