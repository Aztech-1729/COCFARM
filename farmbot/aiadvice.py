"""What to do next, suggested by the local AI model (Ollama, ``farmbot/ai.py``).

Every ``ai.suggest_every`` attacks the bot writes down how things stand
(its loot and storages, the builders, the last attacks, today's count, the
breaks) and the model picks one of a few next steps, with why. Suggestions
only: the bot does nothing with them, and never waits for one (asked on a
thread of its own; one at a time). Said in the log and shown in COCFARM.

No pictures and nothing personal is sent: numbers and settings only.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING
from collections.abc import Callable

from farmbot import ai

if TYPE_CHECKING:
    from farmbot.tasks.search import Loot

log = logging.getLogger(__name__)

ANSWER_TIMEOUT = 120
RECENT = 8  # attacks described
WHY_LENGTH = 160

ACTIONS = {
    "keep_farming": "Keep farming as now",
    "raise_minimums": "Ask for more loot per base (raise the search minimums)",
    "lower_minimums": "Ask for less loot per base (lower the search minimums): searches take too long",
    "spend": "Spend: storages are full or nearly, start upgrades or walls",
    "take_break": "Take a break now",
    "stop_today": "Stop for today",
}

SYSTEM = (
    "You advise someone farming Clash of Clans with a bot, COCFARM. You are given how things stand: "
    "resources and storage sizes, builders, the last attacks (loot gained, searches, stars), today's attack "
    "count and the bot's settings. Pick the one next step that helps most. Answer with JSON only: "
    "{\"action\": one of " + ", ".join(ACTIONS) + ", \"why\": one short sentence with the numbers that "
    "matter}. Farming is for loot, not trophies or stars. Full storages waste loot. Many searches per "
    "attack waste time. Long runs without breaks look less like a person.")


@dataclass
class Suggestion:
    action: str
    why: str

    def text(self) -> str:
        """The suggestion as a line for the log: the step, then why."""
        return f"{ACTIONS[self.action]}. {self.why}".strip()


def describe(now: datetime, resources: Loot | None, storage: dict[str, int], builders: tuple[int, int] | None,
             free_in: float | None, recent: list, attacks: int, today: int, limit: int | None,
             since_break: int, settings: dict[str, object]) -> str:
    """How things stand, for the model (numbers only)."""
    lines = [f"Now: {now:%A %H:%M}. Attacks this run: {attacks}; today: {today}"
             + (f" of at most {limit}" if limit else "") + f"; since the last break: {since_break}."]
    if resources is not None:
        parts = []
        for kind in ("gold", "elixir", "dark"):
            have, room = getattr(resources, kind), storage.get(kind)
            if room:
                parts.append(f"{kind} {have:,} of {room:,} ({min(100, round(have * 100 / room))}% full)")
            elif have:
                parts.append(f"{kind} {have:,}")
        lines.append("Resources: " + "; ".join(parts) + ".")
    if builders is not None:
        busy, total = builders
        lines.append(f"Builders busy: {busy} of {total}"
                     + (f"; the next free in {max(1, round(free_in / 60))} min." if free_in is not None else "."))
    if recent:
        lines.append("Last attacks (newest last):")
        for r in recent[-RECENT:]:
            got = r.gained
            lines.append(f"- {r.time:%H:%M}: gained "
                         + (f"gold {got.gold:,}, elixir {got.elixir:,}, dark {got.dark:,}" if got else "not read")
                         + (f"; {r.searches} searches" if r.searches else "")
                         + (f"; {r.stars} stars" if r.stars is not None else ""))
    lines.append("Settings: " + "; ".join(f"{k}: {v}" for k, v in settings.items()) + ".")
    return "\n".join(lines)


def read_answer(text: str) -> Suggestion:
    """The model's ``text`` as a Suggestion. Raises AIError if its action
    isn't one of the steps it could pick."""
    data = ai.json_object(text)
    if data is None or data.get("action") not in ACTIONS:
        raise ai.AIError("The model's suggestion wasn't one of the steps it could pick")
    why = " ".join(str(data.get("why") or "").split())
    return Suggestion(str(data["action"]), why[:WHY_LENGTH])


def ask(base: str, model: str, state: str) -> Suggestion:
    """Asks the model at ``base`` what to do next, given ``state``."""
    model = ai.pick_model(base, model)
    answer = ai.chat(base, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": state}],
                     ANSWER_TIMEOUT, json_answer=True)
    return read_answer(answer)


class Adviser:
    """Asks now and then, on a thread of its own (one at a time); the
    answer goes to the log and ``on_suggestion``."""

    def __init__(self, on_suggestion: Callable[[Suggestion], None] | None = None,
                 asker: Callable[[str, str, str], Suggestion] = ask, start=None):
        self.on_suggestion = on_suggestion
        self.asker = asker
        self.start = start or (lambda work: threading.Thread(target=work, name="ai-suggest", daemon=True).start())
        self.busy = False
        self.asked_at = 0  # attacks then

    def due(self, every: int, attacks: int) -> bool:
        """Whether to ask again: every ``every`` attacks, never while a question
        is still out (``every`` 0: never)."""
        return bool(every) and not self.busy and attacks - self.asked_at >= every

    def ask_now(self, base: str, model: str, state: str, attacks: int) -> None:
        """Asks off the bot's thread; the answer is logged and handed to
        ``on_suggestion``. A failure is only logged."""
        self.busy, self.asked_at = True, attacks

        def work() -> None:
            try:
                found = self.asker(base, model, state)
            except Exception as exc:
                log.info("No suggestion from the AI: %s", exc)
                return
            finally:
                self.busy = False
            log.info("AI suggests: %s", found.text())
            if self.on_suggestion is not None:
                self.on_suggestion(found)

        self.start(work)
