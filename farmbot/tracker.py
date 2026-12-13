"""The upgrades under way, from the village data: what each is, when it
ends, which started since the last reading and which are done.

An upgrade's end can move between readings (a Clock Tower boost, a helper
put on it), so an upgrade is known by where it is, what it is and the
level it's going up from, never by its end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from farmbot import gamedata

from farmbot.townhall import Village

_RESEARCH = (gamedata.TROOPS, gamedata.SPELLS)


@dataclass(frozen=True)
class Job:
    where: str  # "home" or "builder" (the builder base)
    what: int | str  # the game's id; or, from a reading without ids, who works on it ("builders", "lab")
    level: int  # the level it's going up from (0: not known)
    ends: int  # when it ends (seconds since 1970)
    slot: str  # who works on it: "builders", "lab" or "pets"

    @property
    def plain(self) -> str:
        """Its name: the game's, with " research" for troops and spells."""
        if isinstance(self.what, str):
            if self.where == "builder":
                return "Star Laboratory research" if self.what == "lab" else "a builder base upgrade"
            return "an upgrade"
        for names in (gamedata.BUILDINGS, gamedata.TRAPS, gamedata.HEROES, *_RESEARCH, gamedata.PETS,
                      gamedata.EQUIPMENT):
            if self.what in names:
                return names[self.what] + (" research" if names in _RESEARCH else "")
        return "an upgrade"

    @property
    def short(self) -> str:
        """Its name alone, for the Builders card (its column says builder or laboratory)."""
        if isinstance(self.what, str):
            return "An upgrade"
        for names in (gamedata.BUILDINGS, gamedata.TRAPS, gamedata.HEROES, *_RESEARCH, gamedata.PETS,
                      gamedata.EQUIPMENT):
            if self.what in names:
                return names[self.what]
        return "An upgrade"

    @property
    def name(self) -> str:
        """Its name and the level it's going to, when known ("Archer Tower → 19")."""
        return f"{self.plain} → {self.level + 1}" if self.level else self.plain


def _slot(where: str, what: int) -> str:
    if what in gamedata.PETS:
        return "pets"
    research = what // 1_000_000 == 4 if where == "builder" else any(what in names for names in _RESEARCH)
    return "lab" if research else "builders"


def jobs(village: Village | None, now: float = 0) -> list[Job]:
    """Everything the village data shows under way and ending after ``now``, soonest first."""
    if village is None:
        return []
    found: list[Job] = []
    for what, rises in village.rising.items():
        found += [Job("home", what, level, end, _slot("home", what)) for level, end in rises]
    for what, ends in village.finishing.items():
        if what not in village.rising:
            found += [Job("home", what, village.levels.get(what, 0), end, _slot("home", what)) for end in ends]
    if village.bb_rising:
        for what, rises in village.bb_rising.items():
            found += [Job("builder", what, level, end, _slot("builder", what)) for level, end in rises]
    else:  # (a reading kept from before the builder base's ids were kept)
        for slot, ends in village.builder_finishing.items():
            found += [Job("builder", slot, 0, end, slot) for end in ends]
    found = [j for j in found if j.ends > now]
    return sorted(found, key=lambda j: (j.ends, j.where != "home", str(j.what)))  # (the same time: home first)


def keyed(found: list[Job]) -> dict[tuple, Job]:
    """``found`` by each one's key: where, what, the level it's going up from, and which of those
    alike it is (two Archer Towers going up from 18 are two)."""
    seen: dict[tuple, int] = {}
    out: dict[tuple, Job] = {}
    for j in sorted(found, key=lambda j: j.ends):
        base = (j.where, j.what, j.level)
        n = seen.get(base, 0)
        seen[base] = n + 1
        out[(*base, n)] = j
    return out


def started(before: Village | None, after: Village | None, now: float) -> list[Job]:
    """What ``after`` has under way that ``before`` didn't (of what ``before`` had, what had ended by
    ``after``'s reading is gone): none without an earlier reading."""
    if before is None or after is None:
        return []
    was = keyed(jobs(before, after.timestamp))
    return [j for key, j in keyed(jobs(after, now)).items() if key not in was]


def _base(job: Job) -> tuple:
    return job.where, job.what, job.level


def _grouped(found: list[Job]) -> dict[tuple, list[Job]]:
    out: dict[tuple, list[Job]] = {}
    for j in sorted(found, key=lambda j: j.ends):
        out.setdefault(_base(j), []).append(j)
    return out


@dataclass
class Watch:
    """Upgrades seen under way, for one account: :meth:`see` gives each once it's done.

    Alike upgrades (two Cannons going up from 5) are counted, not told apart: a newer reading
    with fewer of them than were held has the earliest ending done."""

    held: dict[tuple, list[Job]] = field(default_factory=dict)
    reading: int | None = None  # the village data's timestamp last seen
    # Of each kind, how many were announced by their end since the last reading: a newer
    # reading that still has them going (a helper's end guessed too soon) isn't news.
    told: dict[tuple, int] = field(default_factory=dict)

    def see(self, village: Village | None, now: float, new: list[Job] | tuple = ()) -> list[Job]:
        """The upgrades held that are done by ``now``: their end has passed, or a newer
        reading has fewer of them (done sooner). Those already done when first seen aren't.
        ``new``: of this reading, what the bot started since the last one."""
        if village is None:
            return []
        done: list[Job] = []
        for base, held in list(self.held.items()):  # (ended by now)
            ended = [j for j in held if j.ends <= now]
            if ended:
                done += ended
                self.told[base] = self.told.get(base, 0) + len(ended)
                self.held[base] = [j for j in held if j.ends > now]
        if self.reading is None or village.timestamp != self.reading:
            first = self.reading is None
            self.reading = village.timestamp
            fresh = _grouped([j for j in jobs(village) if j.ends > now])
            started_ = _grouped(list(new))
            for base in set(self.held) | set(fresh):
                going, held = fresh.get(base, []), self.held.get(base, [])
                if not first:
                    unexplained = len(going) - len(held) - len(started_.get(base, []))
                    going = going[min(max(unexplained, 0), self.told.get(base, 0)):]  # (told already)
                    if len(going) < len(held):
                        done += held[:len(held) - len(going)]  # (done sooner: the earliest ending)
                self.held[base] = going
            self.told = {}
        self.held = {base: held for base, held in self.held.items() if held}
        return sorted(done, key=lambda j: (j.ends, j.where != "home", str(j.what)))


def left(job: Job, now: float) -> str:
    """Time left, as the game shows it: "2d 4h", "9h 12m", "3m", "under a minute"."""
    minutes = int(max(job.ends - now, 0)) // 60
    days, rest = divmod(minutes, 24 * 60)
    hours, minutes = divmod(rest, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m" if minutes else "under a minute"


@dataclass(frozen=True)
class Group:
    """One village's builders, or one laboratory, with what it has under way."""
    title: str  # "Home village", "Laboratory", ...
    slot: str  # builders, lab or pets
    busy: tuple[int, int] | None  # (busy, of) for builders; None for a laboratory
    rows: tuple[tuple[str, str], ...]  # (upgrade, time left): by slot (as ``slots``), then soonest done first
    slots: tuple[str, ...] = ()  # who works in it, in order: ("lab", "pets") for the Laboratory & Pet House
    parts: tuple[str, ...] = ()  # those of ``slots`` with something under way


def groups(village: Village | None, now: float, idle: bool = False) -> list[Group]:
    """Each village's builders and each laboratory with something under way
    (``idle``: each village's builders even with nothing under way). The
    Laboratory and the Pet House share one (neither takes a builder)."""
    if village is None:
        return []
    under = jobs(village, now)
    found: list[Group] = []
    for where, slots, title, total in (("home", ("builders",), "Home village", village.builders),
                                       ("home", ("lab", "pets"), "Laboratory & Pet House", 0),
                                       ("builder", ("builders",), "Builder Base", village.builder_base_builders),
                                       ("builder", ("lab",), "Star Laboratory", 0)):
        mine = sorted((j for j in under if j.where == where and j.slot in slots),
                      key=lambda j: slots.index(j.slot))  # (stable: soonest first within each)
        rows = tuple((j.short, left(j, now)) for j in mine)
        if rows or (idle and total):
            parts = tuple(s for s in slots if any(j.slot == s for j in mine))
            found.append(Group(title, slots[0], (min(len(rows), total), total) if total else None, rows,
                               slots, parts))
    return found


def panel(village: Village | None, now: float) -> list[tuple[str, list[tuple[str, str]]]]:
    """The Builders panel: (heading, [(upgrade, time left), ...]) for each
    village's builders and each laboratory with something under way, then
    B.O.B's progress (a heading with no rows) while it's being worked toward."""
    from farmbot import bob

    sections = [(g.title + (f" {g.busy[0]}/{g.busy[1]} busy" if g.busy else ""), list(g.rows))
                for g in groups(village, now)]
    progress = bob.progress(village)
    if progress is not None:
        sections.append((progress.summary(), []))
    return sections
