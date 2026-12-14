"""Upgrade plans by Town Hall level: what to upgrade, first to last, at each.

A plan is the buildings and research picked for a Town Hall level
(``upgrade.plans``: ``{"13": {"only": [...], "research_only": [...]}}``).
While the village is at a level with a plan, its picks are the ones the
bot upgrades, in place of ``upgrade.only`` and ``upgrade.research_only``;
at a level without one, those as set. The level is the village's
(``townhall.Village``, read once a day and when the Town Hall's upgrade
ends), so a plan takes over by itself once the new level is reached.

Only an in-memory copy of the settings changes: the profile keeps what was
set, and saving the settings never writes a plan's picks into it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from collections.abc import Iterable

if TYPE_CHECKING:
    from farmbot.config import UpgradeConfig

from farmbot.coc_caps import MAX_TOWN_HALL

KEYS = ("only", "research_only")
LEVELS = range(1, MAX_TOWN_HALL + 1)  # Town Hall levels a plan can be made for


def clean(plans: object) -> dict[str, dict[str, list[str]]]:
    """Plans as kept: by level, each with its two lists of
    names; anything else (a level out of range, a list of other things)
    left out, so a hand-edited file can't break a round."""
    if not isinstance(plans, dict):
        return {}
    out = {}
    for level, plan in plans.items():
        try:
            n = int(level)
        except (TypeError, ValueError):
            continue
        if n not in LEVELS or not isinstance(plan, dict):
            continue
        kept = {k: [str(x) for x in plan.get(k) or () if isinstance(x, str) and x]
                for k in KEYS if isinstance(plan.get(k) or [], list)}
        if any(kept.values()):
            out[str(n)] = {k: kept.get(k, []) for k in KEYS}
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def plan_for(plans: object, town_hall: int | None) -> dict[str, list[str]] | None:
    """The plan for this Town Hall level; None without one (or the level
    not known)."""
    if not town_hall:
        return None
    return clean(plans).get(str(town_hall))


def applied(upgrade: UpgradeConfig, town_hall: int | None) -> UpgradeConfig:
    """``upgrade`` (an UpgradeConfig) with the plan for ``town_hall`` in
    place of its picks; itself without a plan for that level."""
    plan = plan_for(getattr(upgrade, "plans", None), town_hall)
    if plan is None:
        return upgrade
    return replace(upgrade, only=list(plan["only"]), research_only=list(plan["research_only"]))


def with_plan(plans: object, town_hall: int, only: Iterable[str], research_only: Iterable[str]) -> dict[str, dict[str, list[str]]]:
    """``plans`` with the one for ``town_hall`` set to these picks (taken
    away when both are empty)."""
    out = clean(plans)
    plan = {"only": [str(x) for x in only], "research_only": [str(x) for x in research_only]}
    if any(plan.values()):
        out[str(int(town_hall))] = plan
    else:
        out.pop(str(int(town_hall)), None)
    return clean(out)


def describe(plan: dict[str, list[str]]) -> str:
    """A plan in a line, for the log and the settings page."""
    parts = []
    if plan.get("only"):
        parts.append(", ".join(plan["only"]))
    if plan.get("research_only"):
        parts.append("research: " + ", ".join(plan["research_only"]))
    return "; ".join(parts) or "nothing picked"
