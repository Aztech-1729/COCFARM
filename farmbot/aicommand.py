"""Settings changed by a sentence: the local AI model (Ollama, ``farmbot/ai.py``)
turns "only bases with 600k gold, a break every hour" into changes to
settings, which are checked here and shown for the player to approve.

Nothing is applied or saved here: the window shows what would change and
sets it only once approved, and the settings are saved by Save as always.
The model sees the settings' names, kinds, ranges, choices and current
values, never personal ones: alerts (webhook, Telegram), the device, the
AI's own settings and file paths are left out, and changes to them refused.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from typing import Any

from farmbot import ai
from farmbot.form import BY_PATH, _parse

log = logging.getLogger(__name__)

# Settings never offered nor changed (personal, or where files and the device are).
BLOCKED = ("notify.", "device.", "ai.", "web.", "profiles.", "bot.templates", "bot.history", "bot.error_screens",
           "bot.theme", "bot.check_updates")
# The kinds a sentence can set (lists of names, armies and plans are picked on their pages).
KINDS = ("amount", "int", "float", "percent", "bool", "text", "hours", "sides", "resources",
         "buildings", "research", "equipment", "pets", "builder_buildings", "builder_research")
ANSWER_TIMEOUT = 180
MAX_CHANGES = 12
COMMAND_CONTEXT = 16384  # tokens: every setting fits, with room for the answer

SYSTEM = (
    "You change the settings of COCFARM, a bot that farms Clash of Clans, as the player asks. You are given "
    "every setting you may change: its id, what it is, its kind, its range or choices, and its value now. "
    "Answer with JSON only: {\"changes\": [{\"setting\": id, \"value\": new value}], \"note\": one short "
    "sentence}. Change only what the player asks for, nothing else. Values: amount: a whole number (600k = "
    "600000, 1.2m = 1200000); percent: 0-100; bool: true or false; text: one of its choices (the part "
    "before =); hours: a list of hours 0-23; sides and resources: a list of its choices. If the player asks "
    "for something no setting does, change nothing and say so in the note. A setting \"only with X on\" does "
    "nothing while switch X is off: turn X on too (true). A lowest/highest pair is a range picked from at "
    "random: for one number, set both to it. Example: \"a break every hour for 10 minutes\" is breaks on, "
    "break after minutes of play, play 60 and 60, break 10 and 10 (an hour is time, not attacks).")


@dataclass
class Setting:
    path: str
    title: str
    kind: str
    current: Any = None
    low: float | None = None
    high: float | None = None
    choices: dict[str, str] | None = None  # (text: value -> what it's called)
    help: str = ""  # what it does, in a sentence
    needs: str = ""  # the switch it does nothing without (its path)


@dataclass
class Proposal:
    changes: dict[str, Any] = field(default_factory=dict)  # path -> the value as the window shows it
    note: str = ""
    refused: list[str] = field(default_factory=list)  # what was asked but can't be set, and why


HELP_LENGTH = 110


def first_sentence(text: str) -> str:
    """A setting's explanation cut to its first sentence (and HELP_LENGTH):
    enough to tell settings apart, short enough for a small model."""
    text = " ".join(text.split())
    for end in (". ", ": ", "; "):
        if end in text:
            text = text.split(end, 1)[0]
            break
    text = text.rstrip(".")
    return text if len(text) <= HELP_LENGTH else text[:HELP_LENGTH - 1].rsplit(" ", 1)[0] + "…"


def allowed(path: str) -> bool:
    """Whether the AI may change the setting at ``path``: a known one of a
    plain kind, outside the blocked sections."""
    return not path.startswith(BLOCKED) and path in BY_PATH and BY_PATH[path].kind in KINDS


def _titled(s: Setting) -> str:
    """Its title, and which of a lowest/highest pair it is."""
    return s.title + {"_min": " (lowest)", "_max": " (highest)"}.get(s.path[-4:], "")


def line(s: Setting) -> str:
    """A setting in a line for the model."""
    what = s.kind
    if s.choices:
        what += ", choices: " + "; ".join(f"{k}={v}" for k, v in s.choices.items())
    elif s.low is not None:
        what += f", {s.low:g} to {s.high:g}"
    title = _titled(s)
    about = f" - {s.help}" if s.help else ""
    needs = f"; only with {s.needs} on" if s.needs else ""
    return f"{s.path}: {title}{about} ({what}) now {json.dumps(s.current, default=str)}{needs}"


def prompt(settings: list[Setting]) -> str:
    """The settings for the model, one a line. A setting's explanation only
    where its title alone doesn't tell it apart (two "Every"s): the list is
    read whole each time it changes, a few seconds per thousand words."""
    offered = [s for s in settings if allowed(s.path)]
    seen: dict[str, int] = {}
    for s in offered:
        seen[s.title] = seen.get(s.title, 0) + 1
    return "Settings:\n" + "\n".join(line(s if seen[s.title] > 1 else replace(s, help=""))
                                     for s in offered)


def label(s: Setting, settings: list[Setting]) -> str:
    """A setting's name for the player: its title, which of a pair it is,
    and its explanation where the title is shared ("Every (lowest): Minutes
    of play")."""
    name = _titled(s)
    if s.help and sum(o.title == s.title for o in settings) > 1:
        name += f" - {s.help}"
    return name


def _value(s: Setting, value: Any) -> Any:
    """The model's value as the window shows it, checked; ValueError if
    it can't be one."""
    if s.kind == "text":
        if not s.choices or str(value) not in s.choices:
            raise ValueError(f"not one of its choices ({', '.join(s.choices or ())})")
        return str(value)
    if s.kind == "bool":
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "on", "off"):
            value = value.strip().lower() in ("true", "on")
        if not isinstance(value, bool):
            raise ValueError("not on or off")
        return value
    if s.kind in ("hours", "sides", "resources", "buildings", "research", "equipment",
                  "pets", "builder_buildings", "builder_research"):
        if not isinstance(value, list):
            raise ValueError("not a list")
        if s.choices and any(str(v) not in s.choices for v in value):
            raise ValueError(f"only {', '.join(s.choices)}")
        parsed = _parse(BY_PATH[s.path], value)
        return parsed
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("not a number")
    parsed = _parse(BY_PATH[s.path], value if s.kind == "amount" else str(value))  # (its range)
    return f"{parsed:,}" if s.kind == "amount" else str(value)


def read_answer(text: str, settings: list[Setting]) -> Proposal:
    """The model's answer, checked against the settings offered."""
    data = ai.json_object(text)
    if data is None:
        raise ai.AIError("The model's answer wasn't understood: try saying it another way")
    by_path = {s.path: s for s in settings if allowed(s.path)}
    out = Proposal(note=str(data.get("note") or "").strip())
    changes = data.get("changes") or []
    if isinstance(changes, dict):  # ({"search.min_gold": 600000}: taken too)
        changes = [{"setting": k, "value": v} for k, v in changes.items()]
    for change in changes[:MAX_CHANGES] if isinstance(changes, list) else []:
        if not isinstance(change, dict):
            continue
        path, value = str(change.get("setting", "")), change.get("value")
        s = by_path.get(path)
        if s is None:
            out.refused.append(f"{path}: not a setting that can be changed this way")
            continue
        try:
            shown = _value(s, value)
        except (ValueError, TypeError) as exc:
            out.refused.append(f"{s.title}: {value!r} {exc}")
            continue
        if shown != _same(s):
            out.changes[path] = shown
    return out


def _same(s: Setting) -> Any:
    """The current value as :func:`_value` gives a new one (an unchanged one isn't proposed)."""
    try:
        return _value(s, s.current)
    except (ValueError, TypeError):
        return object()


def ask(base: str, model: str, sentence: str, settings: list[Setting]) -> Proposal:
    """What the model would change for ``sentence`` (checked, not applied)."""
    model = ai.pick_model(base, model)
    log.info("Asking %s (Ollama) to change the settings: %s", model, sentence)
    answer = ai.chat(base, model, [{"role": "system", "content": SYSTEM + "\n\n" + prompt(settings)},
                                   {"role": "user", "content": sentence}],
                     ANSWER_TIMEOUT, json_answer=True, context=COMMAND_CONTEXT)
    return read_answer(answer, settings)
