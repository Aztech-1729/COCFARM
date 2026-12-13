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
    """What ``after`` has under way that ``before`` didn't: none without an earlier reading."""
    if before is None or after is None:
        return []
    was = keyed(jobs(before))
    return [j for key, j in keyed(jobs(after, now)).items() if key not in was]


@dataclass
class Watch:
    """Upgrades seen under way, for one account: :meth:`see` gives each once it's done."""

    held: dict[tuple, Job] = field(default_factory=dict)
    reading: int | None = None  # the village data's timestamp last seen

    def see(self, village: Village | None, now: float) -> list[Job]:
        """The upgrades held that are done by ``now``: their end has passed, or a newer
        reading no longer has them (done sooner). Those already done when first seen aren't."""
        if village is None:
            return []
        fresh = keyed(jobs(village))
        newer = self.reading is not None and village.timestamp != self.reading
        self.reading = village.timestamp
        done = [j for key, j in self.held.items() if j.ends <= now or (newer and key not in fresh)]
        self.held = {key: j for key, j in self.held.items() if j.ends > now and not (newer and key not in fresh)}
        for key, j in fresh.items():
            if j.ends > now:
                self.held[key] = j  # (its end as this reading has it)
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


def panel(village: Village | None, now: float) -> list[tuple[str, list[tuple[str, str]]]]:
    """The Builders panel: (heading, [(upgrade, time left), ...]) for each
    village's builders and each laboratory with something under way, then
    B.O.B's progress (a heading with no rows) while it's being worked toward."""
    from farmbot import bob

    if village is None:
        return []
    under = jobs(village, now)
    sections: list[tuple[str, list[tuple[str, str]]]] = []
    for where, slot, title, total in (("home", "builders", "Home village", village.builders),
                                      ("builder", "builders", "Builder Base", village.builder_base_builders),
                                      ("home", "lab", "Laboratory", 0), ("home", "pets", "Pet House", 0),
                                      ("builder", "lab", "Star Laboratory", 0)):
        rows = [(j.name, left(j, now)) for j in under if j.where == where and j.slot == slot]
        if not rows:
            continue
        if total:
            title += f" {min(len(rows), total)}/{total} busy"
        sections.append((title, rows))
    progress = bob.progress(village)
    if progress is not None:
        sections.append((progress.summary(), []))
    return sections
