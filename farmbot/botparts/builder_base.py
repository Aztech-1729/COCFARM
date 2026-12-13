"""The builder base's round: its collectors, Clock Tower and elixir cart,
upgrades and walls, and its battle."""

from __future__ import annotations

import logging

from farmbot import bob, human, screens
from farmbot.tasks import builder, builder_obstacles, upgrade, village
from farmbot.tasks.search import Loot

log = logging.getLogger("farmbot.bot")  # (its lines keep the name they had in bot.py)


class BuilderBaseMixin:
    """The builder base's round (a part of :class:`farmbot.bot.Bot`)."""

    def _village_full(self, village: str) -> bool:
        """Mode "auto": this village's storages are full. Moves on to the
        other village, or, once both are full, stops. Returns True if this
        round should end here."""
        self.full_villages.add(village)
        self._wake_visit = None  # (full: no more loot to farm here)
        other = "builder" if village == "home" else "home"
        names = {"home": "home village", "builder": "builder base"}
        if other in self.full_villages and self._switch_when_full():
            return True  # (another account now: its own villages)
        if other in self.full_villages and self.config.bot.keep_on_when_full:
            self.auto_village = "home"  # (resting there: donating, collecting, upgrades)
            self.rest_full("both villages")
            return True
        if other in self.full_villages:
            self.storage_full = True
            log.info("Storage full in both villages: stopping")
            self.notifier.send("Both villages are full", "Storage is full in the home village and the builder "
                               "base, so the bot stopped.", "on_storage_full", "good",
                               attacks=self.attacks, loot=self.gained, fields=self.session_fields())
            self.status("Stopped: storage full in both villages")
            return True
        self.auto_village = other
        log.info("Storage full in the %s: switching to the %s", names[village], names[other])
        self.notifier.send("Switching villages", f"Storage is full in the {names[village]}. Now farming the "
                           f"{names[other]}.", "on_storage_full", "info", attacks=self.attacks, loot=self.gained)
        self.status(f"Storage full: switching to the {names[other]}")
        return True

    def _clock_tower(self) -> None:
        bcfg = self.config.builder
        if bcfg.clock_tower and not self._clock_off:
            if not builder.clock_ready(self.game):
                return  # (most rounds: no need to read the gems first)
            gems = self.read_resources()
            if builder.boost_clock_tower(self.game):
                after = self.read_resources()
                if gems is not None and after is not None and after.dark < gems.dark:
                    log.error("Clock Tower boost: gems went from %d to %d; not boosting again this session",
                              gems.dark, after.dark)
                    self._clock_off = True

    def _elixir_cart(self) -> bool:
        bcfg = self.config.builder
        if not bcfg.collect_cart:  # (looked for at a fixed spot: before upgrades move the camera)
            return False
        if self._cart_due is None:
            self._cart_due = self.game.rng.randint(bcfg.cart_every_min, bcfg.cart_every_max)
        due = self._since_cart >= self._cart_due
        if "elixir" in self.full_storages("builder"):
            # Nowhere for it to go: left for when the storage has room (still due).
            log.info("Elixir cart: left for later (the elixir storage is full)")
            return False
        # Between visits, only a full cart (its tag on red) is collected: it's filling no more.
        cart = builder.collect_elixir_cart(self.game, full_only=not due)
        if not due and not cart:
            return False
        self._since_cart = 0
        self._cart_due = self.game.rng.randint(bcfg.cart_every_min, bcfg.cart_every_max)
        return cart

    def builder_cycle(self) -> bool:
        """One builder base battle (sailing over first if needed)."""
        where = screens.settle(self.game)
        if where is not screens.Screen.BUILDER:
            if self.village is None and self.config.bot.read_village:
                # Not known yet whether this account has the builder base (it opens at Town Hall 6):
                # the village data says, before looking for a boat that may not be repaired yet.
                self.know_village()
                if self.playing() != "builder":
                    return self.cycle()
            self.status("Sailing to the builder base")
            if where is screens.Screen.HOME:
                self._centre_due = True  # (the boat: wherever the village was left)
                self._centred(zoom=True)
            try:
                builder.go_to_builder_base(self.game)
            except builder.BuilderError as exc:
                if self.config.bot.mode != "auto" or "not visible" not in str(exc):
                    raise
                # Auto: the home village is farmed too, so farm it rather than stop.
                log.warning("No boat to the builder base (%s): farming the home village only", exc)
                self._no_boat = True
                return self.cycle()
            self.game.refresh()
        if self.check_account():
            return self.cycle()
        if self.village is None:
            self.know_village()  # also load the cached export when the game opened in Builder Base
        self.game.ledger.begin("builder", "village")
        village.clear_popups(self.game)
        if self._left_selected:  # the last round's upgrades, if its battle didn't happen
            village.deselect(self.game)
            self._left_selected = False
        bcfg = self.config.builder
        self.read_storage_max("builder")
        self.checkpoint()
        # The Clock Tower and the elixir cart are looked for on the first base,
        # where the boat lands: before collecting takes the view to the second
        # base. Collecting comes back to the first base by the same drags
        # (an upgrade tapped in the list would send the camera across the
        # map); nothing after drags the view back to a picture of it (walls
        # and upgrades go by the Build list, the battle by its button, the
        # boat home finds its way to the first base).
        # Both on the first base ("Village jobs in a new order": either first).
        builder.back_to_first_base(self.game)
        carted: list[bool] = []
        for job in human.order(self.game.rng, [self._clock_tower, lambda: carted.append(self._elixir_cart())],
                               self.game.uses("chore_order")):
            job()
        cart = bool(carted and carted[0])
        self.checkpoint()
        if bcfg.collect_resources:
            self._bb_collect(bcfg)
        self.checkpoint()
        if bcfg.remove_obstacles and self._obstacles_due("builder"):
            self._bb_obstacles_guarded(bcfg)
        self.checkpoint()
        self.game.ledger.begin("builder", "upgrades")
        # Upgrades last, just before the battle: they leave the camera zoomed
        # in on what they upgraded, and the battle zooms out by itself, so
        # it isn't put back. Unless mode "auto" may sail home first.
        wanted = [k for k in self.config.bot.stop_when_full if k in ("gold", "elixir")]  # (no dark elixir here)
        may_leave = self.config.bot.mode == "auto" and bool(wanted)
        wake = self._wake_on() and any(self._bb_slots_wanted().values())
        # The upgrades before the walls' place in the order, and after it (none: walls last, as by default).
        toward = bob.picks(self.village) if bcfg.toward_bob else None  # (None: not on, or B.O.B unlocked)
        if toward is not None:
            log.info("Upgrades: %s (Gear Ups are yours to do)", bob.progress(self.village).summary())
        before_walls, after_walls = (upgrade.around_walls(bcfg.upgrade_order, upgrade.builder_kinds(bcfg, toward),
                                                          bcfg.walls)
                                     if bcfg.upgrade else ([], []))
        bb_full: set[str] = set()
        round_report: dict = {}  # both runs' findings (around the walls), the later one's over the earlier's
        round_started = 0

        def bb_upgrades(kinds: list[str], walls_after: bool) -> None:
            nonlocal round_started
            self.status("Upgrading (builder base)")
            last = not walls_after and not may_leave and not wake
            report: dict = {}
            started = upgrade.upgrade_builder_base(self.game, bcfg, self.read_resources, bb_full, last=last,
                                                   total=self.village.builder_base_builders if self.village else 0,
                                                   report=report, kinds=kinds, walls_after=walls_after,
                                                   toward=toward)
            self._count_started(started)
            self._left_selected = last
            round_started += started
            round_report.update({k: v for k, v in report.items() if v is not None or k not in round_report})

        def bb_reported() -> None:
            """With "Close COCFARM between upgrades": what this round's upgrades found."""
            if not wake or not bb_full:
                return
            if not round_started and {"gold", "elixir"} <= self.full_storages("builder"):
                # Full storages, and nothing started: nothing's left there that loot would start.
                round_report["spent"] = {"bb_builders": bool(round_report.get("builders_left")),
                                         "bb_lab": bool(round_report.get("lab_free"))}
            self._bb_report = (round_report, self._now().timestamp())
            if round_started:
                self._bb_started, self._bb_sent_home = True, False

        if bcfg.upgrade:
            # Before walls (one builder is kept for them), and before mode
            # "auto" moves on: spending a full storage keeps this village going.
            bb_full = self.full_storages("builder")
            if wake:
                bb_full = {"gold", "elixir"}  # tried with the loot held: what it covers starts
            if not bb_full & {"gold", "elixir"}:
                bb_full = set()
            elif before_walls or not after_walls:
                bb_upgrades(before_walls, walls_after=bcfg.walls)
        bb_runs_after = bool(bb_full and after_walls)  # (upgrades after the walls, this round)
        if not bb_runs_after:
            bb_reported()
            if wake and self._bb_go_home():
                self._no_battle()
                return False
        walls = 0
        if bcfg.walls:
            # Before mode "auto" moves on, as the upgrades: walls spend a full
            # storage too (left full, this village would never be farmed).
            self.status("Upgrading builder base walls")
            keep = self.config.storage.keep("builder", {"gold": bcfg.walls_keep_gold,
                                                         "elixir": bcfg.walls_keep_elixir})
            walls = builder.upgrade_walls(self.game, bcfg, self.read_resources, keep, self._builder_walls_known,
                                          last=not may_leave and not bb_runs_after)
            self.session["walls"] += walls
            self._left_selected = not may_leave and not bb_runs_after
        if bb_runs_after:
            bb_upgrades(after_walls, walls_after=False)
            bb_reported()
            if wake and self._bb_go_home():
                self._no_battle()
                return False
        # (A Clan Games Builder Base challenge going: its battles are fought, full or not.)
        if may_leave and not self._games_building() and set(wanted) <= self.full_storages("builder"):
            self._village_full("builder")
            return False
        self.checkpoint()
        if not self._left_selected:  # (a pinch finger on what's selected would move it)
            self.game.zoom_out()
        return self._builder_battle(bcfg, walls, cart)

    def _bb_obstacles_guarded(self, bcfg) -> None:
        """:meth:`_bb_obstacles` as an extra: its failure doesn't fail the
        round, and isn't tried again till tomorrow."""
        from farmbot.bot import EXTRA_HARD  # (the failures that end the round, whatever runs)

        name = "_bb_obstacles"
        if self._extra_off(name):
            return
        try:
            self._bb_obstacles(bcfg)
        except EXTRA_HARD:
            raise
        except Exception as exc:  # noqa: BLE001 - extras are extras
            self._extra_failed(name, exc)
            self._obstacles_done("builder")
            self._left_selected = True  # (whatever it left selected)
            if screens.settle(self.game) is not screens.Screen.BUILDER:  # (raises StuckError if it can't)
                raise
            self.game.zoom_out()
        else:
            self._extra_fails[name] = 0

    def _bb_obstacles(self, bcfg) -> None:
        """Both bases' obstacles, once a day: as many as what's above the
        walls' reserves pays for; then the collectors again (their bubbles
        hid what's under them, and removing takes a while)."""
        if not callable(getattr(self.game.device, "tap_once", None)) or not builder_obstacles.pictures(self.game):
            return
        keep = self.config.storage.keep("builder", {"gold": bcfg.walls_keep_gold, "elixir": bcfg.walls_keep_elixir})
        if not {"gold", "elixir"} <= keep.keys():
            log.info("Builder base obstacles: left until its storages' sizes are known")
            return
        self.status("Removing obstacles (builder base)")
        removed = builder_obstacles.remove_obstacles(self.game, self.read_resources, keep, self.checkpoint)
        self._obstacles_done("builder")
        if removed and bcfg.collect_resources:
            self._bb_collected_at = None
            self._bb_collect(bcfg)

    def _bb_collect(self, bcfg) -> None:
        """Empties the builder base's collectors, if it's been long enough (by time, not
        battles: the collectors fill by the hour). The first battle of a session always collects."""
        waited = None if self._bb_collected_at is None else self.game.clock() - self._bb_collected_at
        if waited is None or waited >= bcfg.collect_minutes * 60:
            # A full storage's collectors can't be emptied (tapping them selects them instead).
            full = self.full_storages("builder")
            kinds = tuple(k for k in ("gold", "elixir", "gems") if k not in full)
            if {"gold", "elixir"} & set(kinds):
                builder.collect_resources(self.game, kinds=kinds, restore=False)
            else:
                log.info("Builder storages full: not collecting")
            self._bb_collected_at = self.game.clock()
        else:
            log.info("Builder collectors: next in %d min", -(-(bcfg.collect_minutes * 60 - waited) // 60))

    def _builder_battle(self, bcfg, walls: int, cart: bool) -> bool:
        """The builder base battle itself, and what it gained. ``walls``, ``cart``: this round's
        walls upgraded and whether the elixir cart was emptied, for the window. True."""
        self.game.ledger.begin("builder", "battle")
        before = self.read_resources()
        started = self.game.clock()
        self.status("Attacking (builder base)")
        if self._not_yet("builder_heroes", "the builder base hero"):
            bcfg = builder.without_hero(bcfg)
        # (A Clan Games challenge's note: caught right after Return Home, and read once home.)
        self.game.note_wanted, self.game.games_note = bool(self.config.clan_games.enabled and self._games_going), None
        result = builder.attack(self.game, bcfg,
                                on_stage=lambda n: self.status(f"Attacking (builder base): base {n}"),
                                on_deployment_error=self._save_error_screen)
        self._games_note("builder")
        seconds = self.game.clock() - started
        self._left_selected = False  # the battle dropped it
        self._since_cart += 1
        self._builder_attacks += 1
        self.attacks += 1
        self.attacks_today += 1
        self._since_break += 1
        log.info("Builder attack #%d done (%d stage(s))", self.attacks, result.stages)
        village.clear_popups(self.game)  # the Star Bonus window
        self.game.zoom_out(quick=True)  # back at the first base, at the game's default zoom
        after = self.read_resources()
        gained = None
        if before and after:
            gained = Loot(after.gold - before.gold, after.elixir - before.elixir, 0)
            log.info("Builder gained gold %s, elixir %s", f"{gained.gold:+,}", f"{gained.elixir:+,}")
        if self._on_builder:
            self._on_builder({
                "stages": result.stages, "seconds": seconds, "gained": gained, "screen": result.screen,
                "walls": walls, "cart": cart,
                "cart_in": (self._cart_due - self._since_cart) if bcfg.collect_cart and self._cart_due else None,
            })
        self.status(f"Attack {self.attacks} done")
        return True

    def _no_battle(self) -> None:
        """No battle follows the upgrades and walls, which left the view
        zoomed in on them (a battle would zoom out by itself): drop what's
        selected and zoom out."""
        if self._left_selected or self._left_zoomed_in:
            village.deselect(self.game)
            self.game.zoom_out()
        self._left_selected = self._left_zoomed_in = False
