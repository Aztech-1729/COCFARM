"""Clan Games: whether a challenge is being fought for, the board, and the
note after each battle."""

from __future__ import annotations

import logging
from datetime import timedelta, UTC

from farmbot.game import T
from farmbot.tasks import clan_games

log = logging.getLogger("farmbot.bot")  # (its lines keep the name they had in bot.py)

GAMES_QUIET = 5  # battles fought on for a challenge with no note after them: the board is looked at


class ClanGamesMixin:
    """Clan Games (a part of :class:`farmbot.bot.Bot`)."""

    def _games_fighting(self) -> bool:
        """A Clan Games challenge going that home battles are fought to their end for."""
        cfg = self.config.clan_games
        if not (cfg.enabled and cfg.fight_on and self._games_going) or self._games_going[1] not in clan_games.FIGHT_FOR:
            return False
        return clan_games.phase(self._now().astimezone(UTC))[0] == "games"

    def _games_building(self) -> bool:
        """A Clan Games Builder Base challenge going: builder base battles
        are fought for it (whatever the mode), until the board is due a look."""
        cfg = self.config.clan_games
        if not (cfg.enabled and self._games_going and self._games_going[1] == "builder"):
            return False
        if self._no_boat or "builder_base" in self.locked():
            return False
        if (self._games_after is None or self._now() >= self._games_after or self._games_quiet >= GAMES_QUIET
                or self._games_stuck()):
            return False  # (the look is made at home)
        return clan_games.phase(self._now().astimezone(UTC))[0] == "games"

    def _loot_per_battle(self) -> dict[str, float]:
        """The loot this session's home battles brought each, on average
        (a few in at least): how fast a loot challenge goes."""
        home = self.attacks - self._builder_attacks
        if home < 3:
            return {}
        g = self.gained
        return {k: v / home for k, v in (("gold", g.gold), ("elixir", g.elixir), ("dark", g.dark)) if v > 0}

    def _games_stuck(self) -> bool:
        """The challenge going made no progress in its last few battles: the
        board is looked at, to trade it in ("Trash a stuck challenge after")."""
        cfg = self.config.clan_games
        stuck = clan_games.stuck_after(cfg)
        return bool(cfg.enabled and cfg.trade_in and stuck and self._games_going
                    and self._games_memory.idle >= stuck)

    def _fight_for_games(self) -> bool:
        """This home battle is fought to its end for the Clan Games challenge going."""
        if not self._games_fighting():
            return False
        log.info("Clan Games: this battle is fought to its end for %r (%s)", self._games_going[0] or "the challenge",
                 self._games_going[1])
        return True

    def _clan_games(self) -> None:
        """Clan Games (beta): a challenge the farm can do while the games
        run (looked at again once it may be over, or sooner when the caravan
        says "Choose"), then the rewards once they're over."""
        cfg = self.config.clan_games
        if not cfg.enabled or self._not_yet("clan", "the Clan Games"):
            return
        now = self._now()
        stage, ends = clan_games.phase(now.astimezone(UTC))
        if stage != "games":
            self._games_going = None
        if stage is None or (stage == "rewards" and not cfg.rewards):
            return
        ends = ends.astimezone(now.tzinfo) if now.tzinfo else ends.astimezone().replace(tzinfo=None)
        # After a battle the village notes how far the challenge is ("Completed!": the board is looked at
        # then, for its points). Fighting on with no note for a few battles, it's looked at anyway.
        if self._games_after and now < self._games_after and not (
                (self._games_fighting() or (self._games_going and self._games_going[1] == "builder"))
                and self._games_quiet >= GAMES_QUIET) and not self._games_stuck():
            # A challenge done (or run out) shows "Choose" over the caravan: the next one is taken now.
            # (Not after a trade-in or a board with nothing to do: "Choose" shows then too.)
            if stage != "games" or not self._games_choose or not (
                    self.game.has(T.CG_CHOOSE) and self.game.find(T.CG_CHOOSE)):
                return
        self.status("Clan Games")
        if stage == "games":
            # (Builder Base challenges: sailed over for, in any mode)
            builder_too = "builder_base" not in self.locked() and not self._no_boat
            kept = clan_games.memory_path(self._village_path(self._account))
            if not self._games_kept:  # (a restart: the challenges told before aren't opened again)
                self._games_kept = True
                self._games_memory = clan_games.Memory.load(kept, ends)
            self._games_save = lambda: self._games_memory.save(kept, ends)  # (after each battle too)
            try:
                visit = clan_games.play(self.game, cfg, builder_too, self._games_memory, self._nearly_full(),
                                        self._loot_per_battle())
            finally:  # (kept even when stopped during the look)
                self._games_memory.save(kept, ends)
            self._games_after = min(now + timedelta(seconds=visit.wait), ends)
            self._games_choose = visit.going or bool(visit.started)
            if visit.capped and not self._games_goal_said:
                self._games_goal_said = True
                self.notifier.send("Clan Games", "Your Clan Games score reached its goal: no more challenges are "
                                   "taken.", "", "good")
            self._games_quiet = 0
            self._games_going = (visit.name, visit.kind) if visit.going or visit.started else None
            return
        done = clan_games.collect_rewards(self.game)
        self._games_after = ends if done is not None else now + timedelta(hours=3)
        if done:
            self.notifier.send("Clan Games", "Picked the Clan Games rewards: check them in the game.", "", "good")

    def _games_note(self, village: str = "home") -> None:
        """After a battle (in ``village``), the challenge going's note
        (caught right after Return Home: it shows a few seconds): how far
        it is, or "Completed!" (the board is looked at next round then: its
        points only go in then). Its battles with no progress are counted
        (a stuck challenge is traded in)."""
        if not (self.config.clan_games.enabled and self._games_going):
            return
        name = self._games_going[0] or "the challenge"
        part, self.game.games_note = getattr(self.game, "games_note", None), None
        note = None if part is None else clan_games.note_says(part)
        memory = self._games_memory
        try:
            self._note_battle(note, memory, name, village)
        finally:  # (a restart keeps the count)
            if getattr(self, "_games_save", None):
                self._games_save()

    def _note_battle(self, note, memory, name: str, village: str) -> None:
        # (Its battles only: a home battle doesn't go on with a Builder Base challenge, nor the other way.)
        its = (self._games_going[1] == "builder") == (village == "builder")
        if note is None:
            self._games_quiet += 1
            if its:
                memory.idle += 1
                if self._games_stuck():
                    log.info("Clan Games: %r made no progress in %d of its battles: the board is looked at",
                             name, memory.idle)
            return
        self._games_quiet = 0
        if isinstance(note, tuple) and memory.progress is not None and note[0] <= memory.progress:
            memory.idle += its  # (a note, but no further)
        else:
            memory.idle = 0
        if isinstance(note, tuple):
            memory.progress = note[0]
        if note == "done":
            log.info("Clan Games: %r is completed: the board is opened for its points", name)
            self._games_after = None
        elif note:
            log.info("Clan Games: %r: %d/%d done", name, *note)
        else:
            log.info("Clan Games: %r went on (its note didn't read)", name)
