"""Battles beside farming: Raid Weekend, ranked attacks and clan war."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import timedelta

from farmbot import diag, strategies
from farmbot.config import Config
from farmbot.tasks import capital, ranked, recipes, war

log = logging.getLogger("farmbot.bot")  # (its lines keep the name they had in bot.py)

WAR_LOOK = timedelta(minutes=30)  # between looks at the clan war (battle day may have started)
RANKED_LOOK = timedelta(hours=1)  # between looks for ranked attacks, once there are none to make


def raid_report(results: list[tuple[str, int | None, int | None]]) -> str:
    """One line a raid: "Wizard Valley: 27% → 81% (+54)", "?" where unread."""
    pct = lambda v: "?" if v is None else f"{v}%"
    return "\n".join(f"{name}: {pct(before)} → {pct(after)}"
                     + ("" if before is None or after is None else f" (+{after - before})")
                     for name, before, after in results)


class WarsMixin:
    """Raid Weekend, ranked attacks and clan war (a part of :class:`farmbot.bot.Bot`)."""

    def raid_capital(self) -> None:
        """Clan Capital raids, with every raid attack left, on Raid Weekends
        (looked for again an hour later)."""
        now = self._now()
        if not capital.raid_weekend(now) or (self._capital_after and now < self._capital_after):
            return
        self.checkpoint()
        self._centred()
        self.status("Raiding the Clan Capital")
        self._capital_after = now + timedelta(hours=1)
        try:
            raids = capital.raid_capital(self.game, self.config.capital)
        except capital.NotAllowed:
            log.info("Clan Capital: you joined the clan after this Raid Weekend began, so the game allows no "
                     "raids until the next one")
            end = capital.weekend_end(now)
            if end is not None:
                self._capital_after = end.astimezone(now.tzinfo) if now.tzinfo else end.astimezone().replace(tzinfo=None)
            raids = 0
        self.session["raids"] += raids
        if raids:
            log.info("Clan Capital: %d raid(s) made", raids)
            self.notifier.send(f"Clan Capital · {raids} raid{'s' if raids > 1 else ''}", raid_report(capital.results),
                               event="on_raids")
        # Back home the village is shown at its default zoom.
        self.game.zoom_out()

    def ranked_attacks(self) -> None:
        """"Make the day's ranked attacks": every one left, before farming,
        fought for stars. Once there are none (or the account isn't signed
        up), looked for again an hour later. A failure doesn't fail the
        round: the farming goes on."""
        now = self._now()
        if not self.config.ranked.enabled or (self._ranked_after and now < self._ranked_after):
            return
        self.checkpoint()
        self.status("Ranked battles")
        self._ranked_after = now + RANKED_LOOK
        recipe = " ".join(getattr(self.config.ranked, "recipe", "").split())
        if recipe and recipe != self._recipe_done:
            if recipes.use_recipe(self.game, recipe):
                self._recipe_done = recipe
        self.game.ledger.begin("home", "battle")
        made = ranked.attacks(self.game, self.config)
        self.session["ranked"] += made
        if made:
            log.info("Ranked: %d attack(s) made", made)
            if recipe:
                self._recipe_done = ""  # restore farming recipe on next cycle
            # Back home the village is shown at its default zoom, and the army is spent.
            self.game.zoom_out()

    def _war_config(self) -> Config:
        """The settings war battles are fought with: with ``war.strategy``
        "auto", the built-in war strategy for the village's Town Hall over
        the Attack tab's; else (or without one for this level) those alone."""
        if self.config.war.strategy != "auto":
            return self.config
        level = self.village.town_hall if self.village is not None else None
        chosen = strategies.for_level(level, strategies.WAR)
        if chosen is None:
            log.info("War: no built-in strategy for Town Hall %s: fought with the Home village → Attacking settings",
                     level if level is not None else "(not read yet)",
                     extra=diag.links(("Home village → Attacking", diag.page("Home village", "attacking"))))
            return self.config
        log.info("War: fought with \"%s\" (train: %s)", chosen.name, chosen.army)
        return replace(self.config, attack=strategies.applied(self.config.attack, chosen))

    def war_attacks(self) -> None:
        """"Make your war attacks": each one left, as soon as battle day has
        started, fought for stars. The war is looked at every half hour. A
        failure doesn't fail the round: the farming goes on."""
        now = self._now()
        if not self.config.war.enabled or (self._war_after and now < self._war_after):
            return
        self.checkpoint()
        self.status("Clan war")
        self._war_after = now + WAR_LOOK
        recipe = " ".join(getattr(self.config.war, "recipe", "").split())
        if recipe and recipe != self._recipe_done:
            if recipes.use_recipe(self.game, recipe):
                self._recipe_done = recipe
        self.game.ledger.begin("home", "battle")
        made = war.attacks(self.game, self._war_config())
        self.session["war"] += made
        if made:
            log.info("War: %d attack(s) made", made)
            if recipe:
                self._recipe_done = ""  # restore farming recipe on next cycle
        # Back home the village is shown at its default zoom.
        self.game.zoom_out()
