"""Main farming loop."""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone  # noqa: F401 (re-exported: see below)
from pathlib import Path
from collections.abc import Callable

from farmbot import (accounts, army, armydata, diag, display, gamedata, history, human, imagefile, instances, language, screens,
                     starbonus, strategies, townhall, tracker, upgradable, wakeup)  # noqa: F401
from farmbot.timings import Timings
from farmbot.notify import Notifier
from farmbot.config import BotConfig, Config, search_minimums_for, unreachable_minimums, unreachable_note
from farmbot.device import Device, DeviceError, GameNotInstalled, GaveUp
from farmbot.game import PLAY_STORE, Game, Stopped, T, off_centre, view_shift
from farmbot.history import AttackRecord
# (capital, clan, ranked, strategies, timezone and war are used in farmbot/botparts now: kept, as
# farmbot.bot.<name> is how tests and older code reach them)
from farmbot.tasks import army_build as army_task, attack, browse, builder, capital, clan, clan_games, craft, export, ranked, recipes, search, season_pass, snacks, super_troops, switch_account, upgrade, village, war  # noqa: F401
from farmbot.tasks import army as army_reading
from farmbot.tasks.search import Loot
from farmbot.botparts.builder_base import BuilderBaseMixin
from farmbot.botparts.clan import ClanMixin
from farmbot.botparts.clan_games import GAMES_QUIET, ClanGamesMixin  # noqa: F401
from farmbot.botparts.schedule import ScheduleMixin
from farmbot.botparts.wars import RANKED_LOOK, WAR_LOOK, WarsMixin, raid_report  # noqa: F401

log = logging.getLogger(__name__)

MAX_CONSECUTIVE_ERRORS = 3  # failed rounds in a row, the game restarted after each, before the bot stops
# Extras (collecting, the clan, the Clan Capital, upgrades; the builder base
# in mode "auto") failing this many rounds in a row are left alone a while,
# and the farm goes on attacking: only the battles are the farm.
EXTRA_TRIES = 2
MAINTENANCE_LOOK = 5 * 60  # seconds between looks while the game's on its maintenance break
MAINTENANCE_MOST = timedelta(hours=6)  # waited out at most: longer, and something else is wrong
EXTRA_PAUSE = timedelta(hours=2)
TOWN_HALL_ROUNDS = 3  # rounds in a row with full storages and nothing to upgrade, before resting for the Town Hall
SNACKS_LOOK = timedelta(hours=3)  # the snack box with nothing to use, its number unchanged: opened again after this
TOWN_HALL_LOOK = timedelta(hours=2)  # the rest is cut into these: a potion or a book ends the upgrade sooner
EXTRA_NAMES = {"_collect": "collecting", "_loot_cart": "the loot cart", "_gravestones": "gravestones",
               "_snacks": "snacks and potions",
               "_season_pass": "Season Pass rewards",
               "_craft_orders": "Craft Event orders",
               "_treasury": "the Clan Castle treasury",
               "_clan_visit": "the clan (donations, requests)", "_capital": "Clan Capital raids",
               "_clan_games": "the Clan Games",
               "_request_troops": "troop requests", "_donate": "donations",
               "_clan_check": "the clan check", "_close_chat": "closing the clan chat",
               "_remove_home_obstacles": "removing obstacles",
               "_bb_obstacles": "removing builder base obstacles",
               "_upgrades": "upgrades", "builder": "the Builder Base", "_browse": "looking around the game",
               "ranked_attacks": "ranked battles", "war_attacks": "clan war attacks",
               "_army": "the army", "_army_recipe": "the army recipe"}
ERROR_SCREENS_KEPT = 200  # newest failed-round screens kept; older ones are deleted
STORAGE_MAX_TRIES = 3  # readings a day of what a village's storages hold, until one works
# Obstacles grow back a few at a time while the account is away: each
# village's are removed once a day (kept beside the village data, so a
# restart doesn't bring the run forward).
OBSTACLES_EVERY = timedelta(days=1)
TREASURY_EVERY = timedelta(hours=6)  # between looks at the Clan Castle's treasury (it fills from wars and Star Bonuses)
TREASURY_FULL_RETRY = timedelta(hours=1)  # with the storages full, or nothing collected: looked at again after this
STORAGE_RECHECK = 3600.0  # seconds: a storage that looks full is measured again before spending, at most this often
IDLE_WAIT = 60.0  # seconds between village rounds when not attacking
IDLE_MOST = 600.0  # attacking off: a wait for the next chat check or collecting is at most this long (s)
IDLE_LOOK = (40.0, 120.0)  # s between idle looks around while waiting (clan.idle_actions)
IDLE_CHECK = 15.0  # s between looks at the schedule (a play period ending) while waiting
WAKE_REREAD = timedelta(minutes=30)  # Close between upgrades: village data this old is read again (at most this often)
STAR_BONUS_WAIT = 4.0  # seconds, after an attack, for the Star Bonus window to open over the village
STARTUP_TIMEOUT = 90  # seconds to wait for the home village after starting the game
UPDATE_LOOK = 10.0  # seconds of an unknown screen while loading before its words are read (the update window)
# An emulator answers ADB before Android has finished starting up, and a game
# started then is closed again: start it once Android has been up this long.
BOOT_SETTLE = 20.0
START_TRIES = 3  # starts of the game, if it closes while loading
RECENTRE = True  # TEMPORARY: put the village back in the middle before map jobs (see Bot._centred)
RECENTRE_RETIRE = 10  # rounds in a row the village came back centred by itself: then no longer looked at
SETTLED_READ_WAIT = 10.0  # s at most for the resources to settle after the Star Bonus is claimed
SETTLED_READ_GAP = 1.5  # s between those readings
REFOCUS_SETTLE = 3.0  # s for the game to come back from the background
PINCH_REOPENS = 3  # reopenings of the game for a pinch that moved the view, at most this many...
PINCH_REOPEN_WINDOW = 3600.0  # ...in this many seconds: the emulator itself then needs a restart
BLOCKED_WAIT = 180  # seconds the game stays closed after "Unable to attack Village!", at least...
BLOCKED_WAIT_MAX = 300  # ...and at most (a different wait each time)

# Waits in seconds, for the steps below.
NAME_REREAD_WAIT = 1  # before reading the account's name again
SWITCH_LOAD_WAIT = 6  # after picking another account: the game loading it
SWITCH_TRIES = 4  # accounts tried in a row when switching (one may lead back to a full one)
# Every account full (resting, with bot.keep_on_when_full): the list is looked at again after this
# long (seconds), the full marks forgotten (upgrades may have spent the loot since).
SWITCH_AGAIN = 3600
ARMY_TRIES = 3  # visits home attack.army is tried at when My Army couldn't be used
RECIPE_TRIES = 3  # visits home attack.recipe's saved recipes are tried at that couldn't be looked at
PAUSE_POLL = 0.5  # between looks while paused
APP_START_WAIT = 5  # after starting the game, before the first look
LOAD_POLL = 1  # between looks while the game loads
BOOT_POLL = 2  # between looks while Android boots
STOP_APP_WAIT = 3  # after closing the game, before opening it again
STAR_BONUS_POLL = 1  # between looks for the Star Bonus window
HOME_POLL = 1  # between looks for the village after a battle
HOME_CHESTS = 3  # chest rooms opened at most on the way home after a battle (each opens up to 3 chests)


class RoundsFailed(RuntimeError):
    """Rounds kept failing though the game was restarted after each: the bot stops."""


class AccountPending(RuntimeError):
    """Wait for a stable account identity before doing village work."""


class SameAccount(RuntimeError):
    """Another farm already plays the account this emulator's game opened:
    two farms on one account log each other out, so this one stops."""


VILLAGE_TRIES = 2  # a day, for the village export (failed reads in a row)
YOUNG_REREAD = timedelta(hours=2)  # a village still unlocking things is read again this often
YOUNG_LOCKS = {"research", "heroes", "pets", "clan"}  # what a new building or Town Hall level unlocks


def targets_reached(cfg: BotConfig, held: Loot | None) -> list[str]:
    """bot.stop_at_*: the resources with a target, once every one of them
    is reached (else, or with none set or nothing read, empty)."""
    targets = {k: getattr(cfg, f"stop_at_{k}") for k in ("gold", "elixir", "dark")}
    targets = {k: v for k, v in targets.items() if v > 0}
    if not targets or held is None or any(getattr(held, k) < v for k, v in targets.items()):
        return []
    return list(targets)


def _army_file(village: object) -> Path:
    """Kept beside the village export: ``x.village.json`` -> ``x.army.json``."""
    p = Path(village)
    return p.with_name(p.name[:-len("village.json")] + "army.json" if p.name.endswith("village.json")
                       else p.stem + ".army.json")


# What an extra failing with ends the round, not only the extra.
EXTRA_HARD = (Stopped, screens.NotLoggedIn, screens.MaintenanceBreak, SameAccount, AccountPending, DeviceError, GameNotInstalled)


def _obstacles_file(village: object) -> Path:
    """Kept beside the village export: ``x.village.json`` -> ``x.obstacles.json``."""
    p = Path(village)
    return p.with_name(p.name[:-len("village.json")] + "obstacles.json" if p.name.endswith("village.json")
                       else p.stem + ".obstacles.json")


def upgrade_name(where: str, what: int | str) -> str:
    """What an upgrade under way is, for its message: the game's id's name
    in the home village; the builder base's are known by who works on them."""
    if where == "builder":
        return "Star Laboratory research" if what == "lab" else "a builder base upgrade"
    for names in (gamedata.BUILDINGS, gamedata.TRAPS, gamedata.HEROES, gamedata.TROOPS, gamedata.SPELLS,
                  gamedata.PETS, gamedata.EQUIPMENT):
        if what in names:
            return names[what] + (" research" if names is gamedata.TROOPS or names is gamedata.SPELLS else "")
    return "an upgrade"

class Bot(ScheduleMixin, ClanMixin, ClanGamesMixin, WarsMixin, BuilderBaseMixin):
    _was_paused = False  # the schedule paused the last round (set again in __init__)
    _bonus_before: starbonus.Stars | None = None  # the Star Bonus strip before the last home battle (None: unread)

    def __init__(
        self,
        game: Game,
        config: Config,
        on_status: Callable[[str], None] | None = None,
        on_base: Callable[[Loot, bool], None] | None = None,
        now: Callable[[], datetime] = datetime.now,
        on_resources: Callable[[Loot], None] | None = None,
        on_attack: Callable[[AttackRecord], None] | None = None,
        on_builder: Callable[[dict], None] | None = None,
        pause_event: threading.Event | None = None,
        reopen_device: Callable[[], object] | None = None,
        notifier: Notifier | None = None,
        on_storage_max: Callable[[str, dict[str, int]], None] | None = None,
        on_account: Callable[[object, object], str | None] | None = None,
        on_switch_list: Callable[[list[str], bool, set[str]], None] | None = None,
        reread_switch_list: threading.Event | None = None,
        read_army: set[str] | None = None,
        on_village: Callable[[str | None, townhall.Village], None] | None = None,
        village_path: Callable[[str | None], object] | None = None,
        supercell_ids: object | None = None,
        schedule_wake: Callable[[datetime], bool] | None = None,
        hand_off: Callable[[float], bool] | None = None,
        on_suggestion: Callable[[object], None] | None = None,
    ):
        self.game = game
        game.habits = config.human.active()
        self.config = config
        # A capped farm's turn (gui._run_bot): hand_off(0) after a round, hand_off(seconds) for a long wait.
        # True: it closed the emulator, waited, and is back with a fresh device.
        self._hand_off = hand_off
        self.timings = Timings()  # what the human-like habits add to a round: typical numbers
        home = getattr(config, "home", None)
        # The game's village export (what the account has unlocked), kept
        # beside the profile: ``village_path(profile)`` says where.
        self._on_village = on_village
        self._village_path = village_path or (
            (lambda name: instances.resolve(config, townhall.VILLAGE_FILE)) if home else (lambda name: None))
        self.village: townhall.Village | None = None
        self._village_tries: dict[str | None, tuple[str, int]] = {}
        self._reread_due: set[str | None] = set()  # accounts whose village data is read again next round
        self._village_read_at: dict[str | None, datetime] = {}  # this session's last reading, per account
        self._said_locked: set[str] = set()
        self._edges: tuple[date, int, int] | None = None  # today's playing-hours edges (odd_hours)
        game.package = config.device.package  # taps stop if the game crashes to the emulator's home screen
        self.attacks = 0
        self.searched = 0
        self.errors = 0
        self._on_status = on_status
        self._on_base = on_base
        self._now = now
        self._today: date | None = None
        self.attacks_today = 0
        self._daily_limit: int | None = None  # today's attack limit, picked at random in the range
        self._next_request: float | None = None  # clock time the next troop request is due
        self._in_clan: bool | None = None  # checked once per run, in the chat
        self._on_resources = on_resources
        from farmbot.aiadvice import Adviser

        self._adviser = Adviser(on_suggestion)  # (ai.suggest_every: what to do next, from the AI)
        self._helpers_checked_at: float = 0.0
        self._scout_cache: tuple[object, list] | None = None
        # Profiles: given the player name's picture, puts that account's
        # settings in place and returns its profile (None: not sure).
        self._on_account = on_account
        # The accounts the game's Switch ID list showed (their villages; whether that was all of it), and
        # the accounts found full this run.
        self._on_switch_list = on_switch_list
        # The profile each Supercell ID (a card's first line) loaded before: accounts.SupercellIds, or None.
        self._supercell_ids = supercell_ids
        self.reread_switch_list = reread_switch_list or threading.Event()  # set: read the list again (Farms page)
        # Read my army from the game (Army tab): the profiles that asked ("": no profile, the main settings),
        # shared with the window. A profile's next visit home reads My Army into its army file, building
        # nothing that visit, and takes its name out (read, or given up on); other accounts leave it.
        self.read_army: set[str] = read_army if read_army is not None else set()
        self._army_read_tries: dict[str, int] = {}  # each account's visits home the army window didn't open at
        self._account: str | None = None
        self._account_mask = None  # the name seen when the profile was last picked
        # Switch accounts when full (instances.switching()): whether this run read the emulator's
        # Switch ID list yet; the accounts found full this run, where each card of the
        # Switch ID list led (its key -> profile), and the cards that led nowhere new.
        self._full_accounts: set[str] = set()
        # Close/pause between upgrades with switching on: the accounts left with every builder
        # busy -> when (seconds since 1970) the first is free again; till then not switched to.
        self._busy_until: dict[str, float] = {}
        self._switch_led: dict[str, str | None] = {}
        self._switch_dead: set[str] = set()
        self._switch_none_at: float | None = None  # (game clock) when no account was left to switch to
        self._switch_list_read = False
        self._switch_list_tries = 0  # (the list not opening: tried once more, then left)
        self._switch_accounts: int | None = None  # how many accounts the list held (None: not read)
        self._on_attack = on_attack
        self._on_builder = on_builder
        self._on_storage_max = on_storage_max
        self.pause_event = pause_event or threading.Event()  # set: wait at the next safe point
        self.resources: Loot | None = None  # last reading of your resource bar
        self.gained = Loot(0, 0, 0)
        # This run's work besides battles, for the summary sent when it stops.
        self.session: Counter[str] = Counter()
        self._session_start: datetime | None = None
        self._progress_at = 0  # attacks at the last progress update (notify.progress_every)
        self._pending: AttackRecord | None = None  # attack waiting for its "after" reading
        # attack.recipe: the recipe made the army last (or looked for and not
        # there: not looked for again until it changes), and tries that couldn't look.
        self._recipe_done: str | None = None
        self._recipe_tries = 0
        self._army_done: tuple | None = None  # attack.army as last built (or given up on)
        self._army_tries = 0
        self.storage_full = False  # set when the storages in bot.stop_when_full are all full
        self.resting_full = False  # bot.keep_on_when_full: full, so not attacking (the rest goes on)
        # Mode "auto": the village being farmed now, and the ones whose storages are already full.
        self.auto_village: str | None = None
        self.full_villages: set[str] = set()
        # Mode "auto": no boat to sail to the builder base (it isn't repaired yet), so home only.
        self._no_boat = False
        self._maintenance_since: datetime | None = None  # when this maintenance break was first seen
        # Resting while the Town Hall upgrades: what this round's upgrades found, how many walls went up,
        # the rounds in a row with nothing to spend on, and whether a rest was taken.
        self._upgrade_idle = False
        self._round_walls = 0
        self._idle_rounds = 0
        self._town_hall_rested = False
        self._town_hall_asked: datetime | None = None  # when the village data was last asked for, for its timer
        # Upgrades → "Close COCFARM between upgrades": sets Windows to open COCFARM at a time (True: set).
        self._schedule_wake = schedule_wake
        self._upgrade_report: tuple[dict, int] | None = None  # this round's upgrades: what they found, started
        self.left_until: datetime | None = None  # closed until then (Windows opens COCFARM again)
        self._wake_said: str | None = None  # why it doesn't close, once said
        self._wake_read_at: datetime | None = None  # when it last read the village data for that
        # The builder base's last upgrades: what they found, and when (seconds since 1970).
        self._bb_report: tuple[dict, float] | None = None
        self._bb_started = False  # the builder base started something the village data doesn't have yet
        self._bb_sent_home = False  # it sailed home to decide since the builder base last started something
        self._wake_visit: str | None = None  # the village it goes to next for that ("home", "builder")
        self._extra_fails: Counter = Counter()  # extras' failed rounds in a row, by name
        self._extra_paused: dict[str, datetime] = {}  # extras left alone until then
        self._since_cart = 0  # builder battles since the elixir cart was last emptied
        self._builder_attacks = 0  # builder battles this session (of ``attacks``)
        self._bb_collected_at: float | None = None  # when the builder collectors were last emptied (game.clock)
        self._since_home_collect: int | None = None  # home village rounds since the collectors were emptied
        self._cart_due: int | None = None  # battles between cart visits, picked at random
        self._clock_off = False  # set if a Clock Tower boost ever cost gems
        # Watchdog: restarting the game is tried first; if the errors carry on
        # (or ADB itself fails), the emulator is closed and opened again.
        self._reopen_device = reopen_device
        self.notifier = notifier or Notifier(config.notify)
        if not self.notifier.who and config.profiles.active:
            self.notifier.who = config.profiles.active
        self._since_break = 0  # attacks since the last break
        self._upgrade_watch: dict[str | None, tracker.Watch] = {}  # per account: seen under way, announced when done
        # Per account: how many upgrades the bot started that the village data hasn't been read
        # since (it's read again for them), and what the reading after showed of them.
        self._started_since_read: dict[str | None, int] = {}
        self._just_started: dict[str | None, list] = {}
        self._walls_known: dict = {}  # what the wall upgrades learnt (the price), per account
        self._builder_walls_known: dict = {}
        self._treasury_after: datetime | None = None  # when to look at the Clan Castle's treasury again
        self._craft_after: datetime | None = None  # when to look at the Craft Event's board again
        self._pass_after: datetime | None = None  # when to look at the Season Pass rewards again
        self._capital_after: datetime | None = None  # when to look for Clan Capital raids again
        self._games_after: datetime | None = None  # when to look at the Clan Games board again
        self._games_memory = clan_games.Memory()  # challenges told apart, and the army's units
        self._games_choose = False  # a challenge was going at the last look: "Choose" means it's over
        self._games_going: tuple[str, str | None] | None = None  # the challenge going: its name and kind
        self._games_save = None  # keeps the Clan Games memory (set at a look: its file and the games' end)
        self._games_goal_said = False  # told the score reached its goal
        self._games_kept = False  # what's known of the games was loaded from beside the profile
        self._games_quiet = 0  # battles fought on since the last look, with no note of the challenge after them
        self._ranked_after: datetime | None = None  # ...and for ranked attacks
        self._war_after: datetime | None = None  # ...and at the clan war
        # Upgrades, last before a battle, leave what they upgraded selected
        # (the battle drops it); if no battle came, it's dropped next round.
        self._left_selected = False
        self._left_zoomed_in = False  # the same: the battle's view needs zooming out
        # The home village as the game centres it when it loads (zoomed out):
        # a view moved off it since (the game pans to a Hero Journey challenge
        # after a battle, or an emulator's pinch slid it) is dragged back.
        self._home_view = None
        self._home_fresh = False  # the game just loaded: the next zoomed-out village is the centred one
        self._centre_due = False  # this round's village not looked at yet (looked at once, by the first job needing it)
        self._zoom_due = False  # back from a battle the village isn't zoomed out: done by the first job needing it
        self._centred_in_a_row = 0  # rounds the village came back centred by itself (RECENTRE_RETIRE: no more looks)
        self._warned_minimums: dict[str, int] = {}  # loot minimums no base meets, once logged
        self._break_due: int | None = None  # attacks between breaks, picked at random
        self._break_at: float | None = None  # breaks by minutes of play: the clock when the next is due
        self._played_from: float | None = None  # ...and when this stretch of play began
        self._donate_at: float | None = None  # the clock when the clan chat is next looked at for requests
        self._collect_at: float | None = None  # the clock when the collectors are next emptied by time
        self._collect_back = False  # back from a break or a pause: the next round collects (collect_after_break)
        self._was_paused = False  # the schedule paused the last round
        self._look_at: float | None = None  # when idle, the next look round the village
        self._updated_from: tuple[str, str] | None = None  # the game's update (old, new) not yet checked
        self._version_folder = None  # where the game's version is kept (farmbot/compat.py)
        self._plan_said = None  # the Town Hall plan last said in the log
        self._said_no_stops = False  # "stops don't apply while not attacking" said once
        self._look_at: float | None = None  # the clock when the next idle look is due (kept across waits)
        # The human-like habits that span rounds (farmbot/human.py):
        self._closed_for: str | None = None  # the pause the game was closed for ("Close the game when not playing")
        self._fresh_at: float | None = None  # the clock when it last was fresh: the start, or a break's end
        self._collect_due: int | None = None  # rounds until the collectors are emptied again
        self._since_browse = 0  # rounds since it last looked around the game
        self._browse_due: int | None = None
        # What each village's storages hold (config.storage) is read the first
        # time the bot is in that village each day (upgraded storages hold
        # more); a failed reading is tried again the next rounds, a few times.
        self._storage_max_reads: dict[str, tuple[date, int, bool]] = {}  # village -> (day, tries, read)
        self._storages_checked: dict[str, float] = {}  # village -> clock: measured last

    def check_account(self) -> bool:
        """With profiles on, after ``screens.settle``: if another account
        is in the game, switch to its profile. True if the settings changed."""
        if self._on_account is None:
            return False
        mask = accounts.name_mask(self.game.screen)
        if mask is None:
            raise AccountPending
        if self._account_mask is not None and accounts.likeness(mask, self._account_mask) >= accounts.SAME:
            return False  # the same account as before
        self.game.wait(NAME_REREAD_WAIT)  # a name half drawn, or a window opening over it, reads differently a second later
        again = accounts.name_mask(self.game.refresh())
        if again is None or accounts.likeness(mask, again) < accounts.SAME:
            raise AccountPending
        name = self._on_account(mask, accounts.name_picture(self.game.screen))
        if name is None:
            raise AccountPending
        self._account_mask = mask
        self._claim(name)
        if name == self._account:
            return False
        first, self._account = self._account is None, name
        log.info("Account: profile %s", name)
        self.notifier.who = name
        self.status(f"Playing with profile {name}")
        if not first:  # what the bot learnt about the last account
            self.resources = None
            self.storage_full = self.resting_full = False
            self.auto_village = None
            self.full_villages = set()
            self._no_boat = False
            self._idle_rounds, self._town_hall_rested, self._town_hall_asked = 0, False, None
            self._storage_max_reads = {}
            self._storages_checked = {}
            self._bb_collected_at = self._since_home_collect = None
            self._collect_at = self._donate_at = None
            self._in_clan = self._next_request = self._treasury_after = self._capital_after = self._ranked_after = self._war_after = None
            self._games_after, self._games_memory, self._games_choose = None, clan_games.Memory(), False
            self._games_going, self._games_quiet, self._games_kept = None, 0, False
            self._games_save = None  # (the other account's file)
            self._walls_known, self._builder_walls_known = {}, {}
            self.village, self._said_locked = None, set()
            self._bb_report, self._bb_started, self._bb_sent_home, self._wake_visit = None, False, False, None
            self._recipe_done, self._recipe_tries = None, 0  # (that account's recipes)
            self._army_done, self._army_tries = None, 0  # (and army)
        return True

    def _claim(self, name: str) -> None:
        """This farm plays account ``name`` (read in the game): unless another
        farm already does. Then this one closes the game, which hands the
        account back to that farm, and stops."""
        from farmbot import instances

        other = instances.claim_account(name)
        if other is None:
            return
        log.error("Farm %d is already playing %s: closing the game here so it keeps the account", other, name)
        try:
            self.game.device.stop_app(self.config.device.package)
        except Exception as exc:
            log.info("Couldn't close the game: %s", exc)
        raise SameAccount(f"farm {other} (in this or another COCFARM window) is already playing the account {name}, "
                          "and this emulator opened it too "
                          "(two farms on one account log each other out). Sign this emulator's game in to another "
                          "account, or farm it from one farm only.")

    def _check_account_first(self) -> bool:
        """Before the round: whose account the game opened, so another farm's
        is found straight away. True if the settings changed."""
        if self._on_account is None or self._account is not None:
            return False
        where = screens.settle(self.game)
        return where in (screens.Screen.HOME, screens.Screen.BUILDER) and self.check_account()

    def status(self, text: str) -> None:
        """Shows ``text`` as what the bot is doing (and keeps it for a failure's
        log line)."""
        log.debug("Status: %s", text)
        self._doing = text  # (for a failure's log line: what the bot was at)
        if self._on_status:
            self._on_status(text)

    def _base_seen(self, loot: Loot, accepted: bool) -> None:
        self.searched += 1
        if self._on_base:
            self._on_base(loot, accepted)

    def _scout_outline(self) -> list:
        """Cached building-ring outline for the current scouted screen."""
        from farmbot import basescore

        screen = self.game.screen
        if screen is None:
            return []
        if self._scout_cache is not None and self._scout_cache[0] is screen:
            return self._scout_cache[1]
        outline = basescore.edge(screen, self.config.zone)
        self._scout_cache = (screen, outline)
        return outline

    def _loot_reach(self, loot: Loot) -> float | None:
        """How far out the scouted base's loot sits (``farmbot/basescore.py``)."""
        from farmbot import basescore, buildings

        screen = self.game.screen
        if screen is None:
            return None
        outline = self._scout_outline()
        found = basescore.reach(screen, self.config.zone,
                                lambda: buildings.find(self.game.vision, screen, T.LOOT_BUILDINGS),
                                loot, outline=outline)
        if found is None:
            log.info("Loot reach: the base's edge or its loot wasn't seen plainly; the minimums decide")
            return None
        log.info("Loot reach: %d heap(s) of loot seen, %.0f%% of the way out on average", found.spots,
                 found.share * 100)
        return found.share

    def _is_dead_base(self, loot: Loot) -> bool | None:
        """Whether the scouted base looks like a dead base (outer collectors)."""
        from farmbot import basescore

        screen = self.game.screen
        if screen is None:
            return None
        info = basescore.dead_base(screen, self.config.zone, loot, outline=self._scout_outline())
        if info is None:
            return None
        log.debug("Dead-base check: %s (%s)", info.is_dead, info.reason)
        return info.is_dead

    def checkpoint(self) -> None:
        """A safe point between actions (never mid-battle): while paused,
        wait here. Stop still works, since ``game.wait`` raises it."""
        if not self.pause_event.is_set():
            return
        log.info("Paused")
        self.status("Paused by you: press Resume to carry on")
        while self.pause_event.is_set():
            self.game.wait(PAUSE_POLL)
        log.info("Resumed")
        self.status("Resuming")

    def _rest(self, seconds: float) -> None:
        """Wait between rounds, cut short when Pause is pressed."""
        end = self.game.clock() + seconds
        while not self.pause_event.is_set() and self.game.clock() < end:
            self.game.wait(min(1.0, end - self.game.clock()), exact=True)

    def _wait_offline(self, seconds: float) -> None:
        """A long wait with the game closed: a capped farm closes its emulator
        meanwhile, so another farm gets a turn."""
        if self._hand_off is None or not self._hand_off(seconds):
            self._rest(seconds)

    def _rest_after_round(self, seconds: float) -> None:
        """The rest between rounds: a little longer some times than others
        ("Waits run a touch longer"), never shorter than set."""
        varied = human.pause(self.game.rng, seconds, self.game.uses("waits"), shortest=1.0)
        ledger = self.game.ledger
        ledger.begin(ledger.village, "rest")
        self.game.note("waits", human.pause_extra(seconds, shortest=1.0), varied - seconds)
        away = human.distraction(self.game.rng) if self.game.uses("distracted") else 0.0
        self.game.note("distracted", human.DISTRACTED_EXTRA, away)
        if away:
            log.info("Distracted: the next round starts %d s later", away)
        if self._waiting_only():
            self._idle_rest(varied + away)
        else:
            self._rest(varied + away)
        ledger.end()

    def _waiting_only(self) -> bool:
        """Attacking off in the home village: the rounds are only waits."""
        return self.config.search.maintain_only and self.playing() != "builder"

    def _idle_wait(self, rest: float) -> float:
        """Attacking off: the rest until the next thing due (a look at the
        chat, collecting, a troop request), at most IDLE_MOST, at least ``rest``."""
        if not self._waiting_only():
            return rest
        clan_cfg = self.config.clan
        due = [t for t in (self._donate_at if clan_cfg.donate and clan_cfg.donate_every_max else None,
                           self._collect_at if self.config.bot.collect_resources else None,
                           self._next_request if clan_cfg.request_troops else None) if t is not None]
        if not due:
            return rest
        return min(IDLE_MOST, max(rest, min(due) - self.game.clock()))

    def _idle_rest(self, seconds: float) -> None:
        """A wait with attacking off: cut short by Pause, a break by minutes
        coming due (taken here) or the schedule's playing hours ending;
        with clan.idle_actions (and donating on), a light look around now
        and then (farmbot/tasks/browse.py: ``idle``)."""
        game = self.game
        acts = self.config.clan.idle_actions and self.config.clan.donate
        end = game.clock() + seconds
        if self._look_at is None:
            self._look_at = game.clock() + game.rng.uniform(*IDLE_LOOK)
        check_at = game.clock() + IDLE_CHECK
        while not self.pause_event.is_set() and game.clock() < end:
            if self._break_now():
                self.take_break()
                return
            if game.clock() >= check_at:
                check_at = game.clock() + IDLE_CHECK
                if self.pause_reason():
                    return  # (the round loop says why)
            if acts and game.clock() >= self._look_at and end - game.clock() > 5:
                self._look_at = game.clock() + game.rng.uniform(*IDLE_LOOK)
                if not self._idle_look():
                    acts = False  # (not on the village, or it failed: the next round sorts it out)
                continue
            step = min(1.0, end - game.clock(), self._look_at - game.clock() if acts else 1.0)
            game.wait(max(0.05, step), exact=True)

    def _idle_look(self) -> bool:
        """One idle look around, from the village only. False if it isn't
        on screen, or the look failed."""
        game = self.game
        try:
            game.refresh()
            if not game.find(T.BATTLE):
                log.info("Idle looks: the village isn't on screen; none until the next round")
                return False
            self.status("Looking around while waiting")
            what = browse.idle(game)
            if what:
                log.info("While waiting: looked at %s", what)
            self.status("Waiting")
            return True
        except Stopped:
            raise
        except Exception as exc:
            log.warning("An idle look failed (%s); none until the next round", diag.failure(exc))
            return False

    def _round_over(self, attacked: bool) -> None:
        """The round's ledger is dropped: the "Like a person" page shows
        typical times, not ones measured here (nothing is kept in a file)."""
        self.game.ledger.take()

    # -- game -----------------------------------------------------------
    def ensure_game_running(self) -> None:
        """Starts the game if it isn't in front, and waits until it shows
        something known (or gives up waiting and carries on). Starts it
        again if it closes while loading."""
        device, package = self.game.device, self.config.device.package
        if device.foreground_package() == package:
            return
        self._wait_for_android()
        for _ in range(START_TRIES):
            log.info("Starting %s", package)
            device.start_app(package)
            self.game.wait(APP_START_WAIT)
            # Loading takes 10-60 s depending on the PC: wait until the game
            # shows something known (a village, wherever it was left, or a
            # chest room or popup, which the round deals with next).
            deadline = self.game.clock() + STARTUP_TIMEOUT
            words_at = self.game.clock() + UPDATE_LOOK
            while (screen := screens.identify(self.game)) is screens.Screen.UNKNOWN:
                if self.game.clock() >= words_at:  # still loading, or the game's update window (its words)
                    words_at = self.game.clock() + UPDATE_LOOK
                    if self._update_game(package):
                        deadline = self.game.clock() + STARTUP_TIMEOUT
                        continue
                    front = device.foreground_package()
                    if (not front or front == package) and screens._tap_tutorial_overlay(self.game, allow_dialogue=False):
                        self.game.wait(2.0)
                        continue
                if self.game.clock() >= deadline:
                    log.info("Nothing known on screen after %ds; carrying on", STARTUP_TIMEOUT)
                    return
                if device.foreground_package() != package and not self._game_alive(package):
                    break  # it closed while loading
                self.game.wait(LOAD_POLL)  # a look takes ~0.3 s: the village is seen soon after it shows
            else:
                log.info("Game loaded: %s", screen.value)
                self._home_view, self._home_fresh = None, True
                # Its "Update Available!" window can also open over the loaded village, which then
                # reads as home round it: its words are looked for once each start.
                self._update_game(package)
                return
            log.info("The game closed while loading; starting it again")

    def _update_game(self, package: str) -> bool:
        """The game's "new version" window over its loading screen: Update
        pressed and installed from the Play Store (``gameupdate``). True if
        the window showed."""
        from farmbot import gameupdate, wordbuttons

        device = self.game.device
        if device is None:
            return False
        try:
            if device.foreground_package() == gameupdate.STORE:
                return False
        except DeviceError:
            # The recovery path may already be handling a disconnected emulator.
            return False
        try:
            button = gameupdate.find_button(wordbuttons.read(self.game.refresh()))
        except Exception as exc:  # (no OCR on this Windows)
            log.debug("Couldn't read the screen's words: %s", exc)
            return False
        if button is None:
            return False
        self.status("Updating Clash of Clans")
        gameupdate.update(self.game, button, package)
        return True

    def _game_alive(self, package: str) -> bool:
        """Whether the game's process still runs: another window (a system
        dialog) can have focus for a moment while it loads."""
        shell = getattr(self.game.device, "shell", None)
        if shell is None:
            return False
        try:
            return bool(shell("pidof", package, "||", "true").strip())
        except DeviceError:
            return False

    def _wait_for_android(self) -> None:
        """Wait for Android to finish booting and settle before launching."""
        shell = getattr(self.game.device, "shell", None)
        if shell is None:
            return
        deadline = self.game.clock() + STARTUP_TIMEOUT
        while self.game.clock() < deadline:
            up = None
            try:
                if shell("getprop", "sys.boot_completed").strip() == "1" and self.game.clock() < deadline:
                    up = float(shell("cat", "/proc/uptime").split()[0])
            except (DeviceError, ValueError, IndexError):
                pass  # ADB can come and go while Android is starting.

            remaining = deadline - self.game.clock()
            if remaining <= 0:
                break
            if up is None:
                self.game.wait(min(BOOT_POLL, remaining), exact=True)
                continue
            settle = max(0.0, BOOT_SETTLE - up)
            if settle > remaining:
                self.game.wait(remaining, exact=True)
                break
            if settle:
                log.info("Android started %ds ago: waiting %ds before starting the game", up, settle)
                self.status("Waiting for the emulator to finish starting up")
                self.game.wait(settle, exact=True)
            return
        raise DeviceError(f"Android wasn't ready after {STARTUP_TIMEOUT}s")

    def session_fields(self) -> list[tuple[str, str]]:
        """This run, beside its attacks and loot, for the message sent when
        it stops: how long it ran, and what it upgraded and boosted."""
        fields = []
        if self._session_start is not None:
            minutes = int((self._now() - self._session_start).total_seconds() // 60)
            fields.append(("⏱️ Ran for", f"{minutes // 60}h {minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"))
        for key, label in (("walls", "🧱 Walls upgraded"), ("upgrades", "🔨 Upgrades started"),
                           ("super troops", "⭐ Super troops boosted"), ("raids", "🏰 Capital raids"),
                           ("ranked", "🏆 Ranked attacks"), ("war", "⚔️ War attacks")):
            if self.session[key]:
                fields.append((label, f"{self.session[key]:,}"))
        return fields

    def _progress_update(self) -> None:
        """Every notify.progress_every attacks: the run so far, as the stop
        message has it."""
        every = self.config.notify.progress_every
        if every <= 0 or self.attacks - self._progress_at < every:
            return
        self._progress_at = self.attacks - self.attacks % every
        self.notifier.send(f"Progress · {self.attacks:,} attacks", "Still farming: the run so far.", kind="summary",
                           attacks=self.attacks, loot=self.gained, fields=self.session_fields())

    def _deploy_alert(self) -> None:
        """The last battle's army wouldn't go down (attack.attack set why)."""
        why, self.game.deploy_failed = getattr(self.game, "deploy_failed", None), None
        if why:
            self.notifier.alert("deploy_failed", "Troops won't deploy", f"{why}. If this keeps happening, "
                                "look at the emulator.", "on_deploy_failed", "warn",
                                attacks=self.attacks)

    def _upgrades_done(self, now: datetime) -> None:
        """notify.on_upgrade_done: a message once upgrades the village data
        showed under way are done (one message for all that finished since
        the last look). Those already done when first seen aren't announced."""
        village = self.village
        if village is None or not self.config.notify.on_upgrade_done:
            return
        done = self._upgrade_watch.setdefault(self._account, tracker.Watch()).see(
            village, now.timestamp(), self._just_started.pop(self._account, ()))
        if not done:
            return
        names = [job.name for job in done]  # (the done post)
        title = "Upgrade done" if len(names) == 1 else f"{len(names)} upgrades done"
        self.notifier.send(title, "Finished: " + ", ".join(names) + ".", "on_upgrade_done", "good")
        if self.config.bot.read_village:
            self._read_village_again()

    def _count_started(self, started: int) -> None:
        """Upgrades the bot just started: counted, and the village data is read
        again (next time at home) for what they are and when they end."""
        self.session["upgrades"] += started
        if started:
            self._started_since_read[self._account] = self._started_since_read.get(self._account, 0) + started
            self._read_village_again()

    def _upgrade_started(self, before: townhall.Village | None, after: townhall.Village) -> None:
        """notify.on_upgrade_started: what a reading made after the bot started
        upgrades has under way that the one before didn't."""
        count = self._started_since_read.pop(self._account, 0)
        if not count:
            return
        now = self._now()
        # Of what's new since, as many as the bot started: the last to end (one started by
        # hand since the reading before most likely ends sooner).
        new = sorted(tracker.started(before, after, now.timestamp()), key=lambda j: j.ends)[-count:]
        self._just_started[self._account] = new
        if not new or not self.config.notify.on_upgrade_started:
            return
        new.sort(key=lambda j: (j.ends, j.where != "home", str(j.what)))
        lines = [f"{job.name}, done {datetime.fromtimestamp(job.ends, now.tzinfo):%a %H:%M}" for job in new]
        title = "Upgrade started" if len(new) == 1 else f"{len(new)} upgrades started"
        self.notifier.send(title, "; ".join(lines) + ".", "on_upgrade_started", "good")

    def _daily_summary(self, day: date) -> None:
        if not self.config.bot.history:
            return
        count, gained = history.totals_for(instances.resolve(self.config, self.config.bot.history), day)
        text = "What COCFARM farmed yesterday." if count else "No attacks yesterday."
        self.notifier.send(f"Daily summary · {day:%a %d %b}", text, "daily_summary", "summary",
                           attacks=count, loot=gained)

    def _break_by_time(self) -> bool:
        sched = self.config.schedule
        return sched.breaks and sched.break_by == "minutes"

    def _break_now(self) -> bool:
        """Breaks by minutes of play: the next one is due (its time picked
        at random the first time it's asked)."""
        if not self._break_by_time():
            return False
        now = self.game.clock()
        if self._break_at is None:
            sched = self.config.schedule
            # ("Uneven days": further apart on a day it plays more.)
            minutes = self.game.rng.randint(sched.break_play_min, sched.break_play_max) * self._day_factor()
            self._played_from, self._break_at = now, now + max(1.0, minutes) * 60
            log.info("Next break in about %d min of play", round(minutes))
        return now >= self._break_at

    def take_break(self) -> None:
        """After a random number of attacks, or minutes of play, rest a
        random number of minutes (schedule.breaks), as a person would."""
        sched = self.config.schedule
        if not sched.breaks:
            return
        rng = self.game.rng
        if self._break_by_time():
            if not self._break_now():
                return
            after = f"{round((self.game.clock() - (self._played_from or self.game.clock())) / 60)} minutes of play"
        else:
            if self._break_due is None:
                # ("Uneven days": further apart on a day it plays more.)
                self._break_due = max(1, round(rng.randint(sched.break_every_min, sched.break_every_max)
                                               * self._day_factor()))
            if self._since_break < self._break_due:
                return
            after = f"{self._since_break} attacks"
        minutes = rng.randint(sched.break_minutes_min, sched.break_minutes_max)
        log.info("Taking a %d-minute break after %s", minutes, after)
        self.status(f"Taking a break: {minutes} min")
        self._since_break, self._break_due, self._break_at = 0, None, None
        self._go_offline("a break")
        self._wait_offline(minutes * 60)
        self._closed_for = None
        self._fresh_at = self.game.clock()  # rested
        self._collect_back = self.config.bot.collect_after_break

    def _mend_pinch(self) -> None:
        """A zoom-out moved the map over instead of zooming (the emulator's
        pinch stopped getting through: LDPlayer's two-finger touch, which
        its ctrl+scroll zoom uses too). Reopening the game brings it back."""
        if not self.game.pinch_pans:
            return
        self.game.pinch_pans = False
        if self._refocus_mends_pinch():
            return
        now = self.game.clock()
        recent = [t for t in getattr(self, "_pinch_reopens", []) if now - t < PINCH_REOPEN_WINDOW]
        if len(recent) >= PINCH_REOPENS:
            log.warning("Zooming out still moves the view after reopening the game %d times: restart the emulator "
                        "to bring its two-finger touch back (the view is dragged back after each zoom-out meanwhile)",
                        len(recent))
            self._pinch_reopens = recent
            return
        self._pinch_reopens = [*recent, now]
        log.warning("Zooming out stopped working (the view moved instead): reopening the game")
        self.status("Reopening the game (zooming out stopped working)")
        self.game.device.stop_app(self.config.device.package)
        self.game.wait(STOP_APP_WAIT)
        self.ensure_game_running()
        self._left_selected = self._left_zoomed_in = False  # (the game opens afresh)
        screens.settle(self.game)

    def _refocus_mends_pinch(self) -> bool:
        """The quick mend first: the game sent to the background and brought
        back (it forgets the touch it thought was held), then one zoom-out to
        see that it zooms again. False if the device can't, or the pinch still
        only drags the map (the game is reopened then)."""
        refocus = getattr(self.game.device, "refocus_app", None)
        if refocus is None:
            return False
        log.info("Zooming out isn't working: putting the game in the background and back")
        self.status("Bringing the game back (zooming out stopped working)")
        try:
            refocus(self.config.device.package)
        except Exception as exc:
            log.info("Couldn't put the game in the background and back (%s)", exc)
            return False
        self.game.wait(REFOCUS_SETTLE)
        if screens.settle(self.game) is not screens.Screen.HOME:
            return False
        self.game.zoom_out(force=True)
        if self.game.pinch_pans:
            self.game.pinch_pans = False
            log.info("Zooming out still moves the view: reopening the game")
            return False
        log.info("Zooming out works again")
        return True

    def _centred(self, zoom: bool = False) -> None:
        """TEMPORARY (the game's November 2026 update): back from a battle,
        the village no longer comes back centred. Before a job that taps
        the map (collecting, the loot cart, the treasury, gravestones, the
        boat), put the zoomed-out village back where the game showed it
        when it loaded: once a round, and only in a round that has such a
        job. The first zoomed-out village after a load is kept as the
        centred one (with the game already open when the bot started, the
        first one seen is all there is). Once the game has come back
        centred RECENTRE_RETIRE rounds in a row (fixed in an update), it
        isn't looked at again; RECENTRE off: never. The village is zoomed
        out first, once a round (back from a battle it's zoomed in a
        little); ``zoom``: zoomed out again (the boat: the view may be as
        the last job left it)."""
        if zoom or self._zoom_due:
            self._zoom_due = False
            self.game.zoom_out()
            self._left_zoomed_in = False
            self._mend_pinch()  # (the pinch only dragged the map: mended before the job taps it)
            if self._home_fresh or self.game.zoom_reference is None:
                # The village all the way out, as the game loaded it: a later
                # zoom-out leaving it well bigger didn't zoom (see Game._pinch_ignored).
                self.game.zoom_reference = self.game.refresh().copy()
        if not (RECENTRE and self._centre_due) or self._centred_in_a_row >= RECENTRE_RETIRE:
            return
        self._centre_due = False
        screen = self.game.refresh()
        if self._home_view is None or self._home_fresh:
            self._home_view, self._home_fresh = screen.copy(), False
            return
        if self.game.recentre(self._home_view) is not None:
            self._centred_in_a_row = 0
            return
        self._centred_in_a_row += 1
        if self._centred_in_a_row >= RECENTRE_RETIRE:
            log.info("The village has come back centred %d rounds in a row: no longer checked", RECENTRE_RETIRE)

    def use_device(self, device: Device) -> None:
        """Drive ``device`` from now on: the emulator was closed and opened
        again (another farm had a turn), so the game opens afresh, rested,
        and the display is checked again."""
        self.game.device = device
        self.game.screen = None
        self._left_selected = self._left_zoomed_in = False  # (the game opens afresh)
        self._fresh_at = None
        self._check_display()

    def restart_game(self) -> None:
        """Closes the game and starts it again (after a failed round)."""
        log.warning("Restarting the game after a failed round")
        dev = self.game.device
        if callable(getattr(dev, "stop_stream", None)):
            dev.stop_stream()
        # Dismiss any lingering Play Store popup before reopening Clash of Clans.
        fg = getattr(dev, "foreground_package", None)
        if callable(fg):
            try:
                if fg() == PLAY_STORE:
                    dev.stop_app(PLAY_STORE)
            except DeviceError:
                pass
        dev.stop_app(self.config.device.package)
        self.game.wait(STOP_APP_WAIT)
        self.ensure_game_running()

    def _wait_out_blocked(self, exc: Exception) -> None:
        """"Unable to attack Village! Try again later.": a battle left without
        surrendering still runs, and the game won't start another until it's
        over. Close the game, wait 3 to 5 minutes, start it again: the next
        round searches again from the village."""
        seconds = self.game.rng.uniform(BLOCKED_WAIT, BLOCKED_WAIT_MAX)
        log.warning("%s: closing the game for %.1f minutes [%s]", exc, seconds / 60, self._diagnostics())
        self._save_error_screen()
        self.status(f"Can't attack yet: the game is closed for {round(seconds / 60)} minutes")
        self.game.device.stop_app(self.config.device.package)
        self._rest(seconds)
        self.checkpoint()
        self.ensure_game_running()
        log.info("The game is back after the lockout: searching again")

    def _wait_out_maintenance(self, exc: Exception) -> None:
        """Supercell's maintenance break: the game is closed and looked at
        again every few minutes, until it opens (said once, not every look).
        Stops only after MAINTENANCE_MOST."""
        now = self._now()
        if self._maintenance_since is None:
            self._maintenance_since = now
            log.warning("%s: waiting it out, looking again every %d minutes", exc, MAINTENANCE_LOOK // 60)
            self._save_error_screen()
            self.notifier.send("Maintenance break", "Clash of Clans is on a maintenance break: the farm waits and "
                               "carries on when it's over.", "on_stopped", "info")
        elif now - self._maintenance_since >= MAINTENANCE_MOST:
            hours = MAINTENANCE_MOST.total_seconds() / 3600
            raise screens.MaintenanceBreak() from RuntimeError(f"still on it after {hours:g} hours")
        self.status(f"Maintenance break: looking again in {MAINTENANCE_LOOK // 60} min")
        try:
            self.game.device.stop_app(self.config.device.package)
        except DeviceError as stop:
            log.info("Couldn't close the game: %s", stop)
        self._rest(MAINTENANCE_LOOK)
        self.checkpoint()

    def _check_display(self) -> None:
        """The display Android uses put back to the standard (an emulator
        the bot sets up), or warned about (manual): another size or density
        draws the game's windows at sizes its pictures don't match. The
        game, if running, is closed to start again at the right one."""
        from farmbot.config import EMULATORS

        emulator = self.config.device.mode in EMULATORS
        try:
            wrong = display.check(self.game.device, fix=emulator)
        except Exception as exc:
            log.warning("Couldn't check the display: %s", diag.failure(exc))
            return
        if not wrong:
            return
        if emulator:
            log.warning("The emulator's display was off: %s. Closing the game to start it at the right one",
                        "; ".join(wrong))
            self.game.device.stop_app(self.config.device.package)
            self.game.screen = None
        else:
            std = display.standard
            log.warning("This device's display isn't the one COCFARM's pictures were made on: %s. "
                        "Buttons may be missed; set it to %dx%d at %d DPI", "; ".join(wrong),
                        std.WIDTH, std.HEIGHT, std.DPI)

    def _log_device(self) -> None:
        """The game's version and the device's display, once a run: what a
        failure later on may come down to (a game update, a changed display)."""
        found = diag.device_facts(self.game.device, self.config.device.package)
        if found:
            log.info("Playing on %s", diag.describe_facts(found))
        from farmbot import compat

        folder = instances.resolve(self.config, ".")
        try:
            old = compat.changed(folder, found.get("game"))
        except Exception as exc:
            log.info("Couldn't compare the game's version: %s", exc)
            old = None
        if old:
            log.info("The game updated from %s to %s: the home screen gets a look first", old, found["game"])
            self._updated_from = (old, found["game"])
            self._version_folder = folder

    def _look_after_update(self, home: bool = True) -> None:
        """The first home screen after a game update: the buttons and the
        resource bars still seen as before? (``farmbot/compat.py``). Not on
        a screen that isn't the home one for sure (a news window the update
        brought, not closed yet): looked at next round instead."""
        update = self._updated_from
        if update is None or not home:
            return
        self._updated_from = None
        from farmbot import compat

        problems = compat.check_home(self.game, self.config.regions)
        folder = self._version_folder
        if folder is not None:
            compat.keep(folder, update[1])  # (looked at: not again)
        if not problems:
            log.info("After the game's update to %s: the home screen looks as before", update[1])
            return
        text = compat.advice(*update, problems)
        log.warning(text)
        self.notifier.send("The game updated: check COCFARM", text, "on_critical_error", "error")

    def _diagnostics(self) -> str:
        """The emulator and the scales the bot is using, the screen's size and
        what it last made of it, and what it was at: for a failure's log line."""
        g = self.game
        said = [f"emulator {self.config.device.mode}", f"UI scale {g.ui_scale or 1.0:.2f}",
                f"window scale {g.window_scale or g.vision.window_scale:.2f}"]
        screen = getattr(g, "screen", None)
        if screen is not None and hasattr(screen, "shape"):
            said.append(f"screen {screen.shape[1]}x{screen.shape[0]}")
        seen = getattr(g, "last_seen", None)
        if seen is not None:
            said.append(f"last seen {getattr(seen, 'value', seen)}")
        doing = getattr(self, "_doing", "")
        if doing:
            said.append(f"while: {doing}")
        return ", ".join(said)

    def recover(self) -> None:
        """After a failed round: close the game and start it again, or, if
        that can't be done (the device doesn't answer) or failures repeat,
        restart the emulator."""
        dev = getattr(getattr(self, "game", None), "device", None)
        if callable(getattr(dev, "stop_stream", None)):
            dev.stop_stream()
        if getattr(self, "errors", 0) < 2 or self._reopen_device is None:
            try:
                self.restart_game()
                return
            except (Stopped, GameNotInstalled):  # a new emulator won't install the game
                raise
            except Exception as exc:  # ADB gone, say: the emulator needs restarting
                log.error("Couldn't restart the game: %s", diag.failure(exc))
        else:
            log.warning("Consecutive failure #%d: restarting the emulator for a clean session", self.errors)
        if self._reopen_device is None:
            log.error("The game couldn't be restarted, and the emulator can't be restarted from here")
            return
        log.warning("Restarting the emulator")
        self.status("Restarting the emulator")
        self.notifier.send("Restarting the emulator", "The game kept failing, so COCFARM is restarting the "
                           "emulator. It carries on by itself once the game is back.", "on_emulator_restart", "warn")
        self.game.device = self._reopen_device()
        self.game.screen = None
        self._check_display()
        self.ensure_game_running()

    def read_resources(self, shift: int = 0) -> Loot | None:
        """Your resources; ``shift``: the bar is that many pixels further
        left (pushed over by a window open on the right)."""
        self.game.refresh()
        loot = search.own_resources(self.game, self.config.regions, shift)
        if loot is not None:
            self.resources = loot
            if self._on_resources:
                self._on_resources(loot)
        return loot

    def _settled_resources(self) -> Loot | None:
        """The resources once the Star Bonus claimed has flown into the
        storages: claiming it slides the Treasury's own bars over the
        resource bars for a few seconds (read then, a battle "gained"
        millions less than nothing). Read until two readings agree."""
        last = None
        deadline = self.game.clock() + SETTLED_READ_WAIT
        while True:
            self.game.wait(SETTLED_READ_GAP, exact=True)
            loot = self.read_resources()
            if loot is not None and loot == last:
                return loot
            if self.game.clock() >= deadline:
                return None  # (the next round's reading settles the attack)
            last = loot

    def read_storage_max(self, village: str = "home", again: bool = False) -> None:
        """What the ``village``'s storages hold, if not read yet today or one
        of the amounts is missing (cleared after switching accounts, say),
        and not set by hand: storage.read / storage.builder_read off.
        ``again``: read even if read today (a storage looks full: a new or
        upgraded storage holds more)."""
        storage = self.config.storage
        if not (storage.read if village == "home" else storage.builder_read):
            return
        today = self._now().date()
        read_on = "read_on" if village == "home" else "builder_read_on"
        if (not again and getattr(storage, read_on) == today.isoformat()
                and {"gold", "elixir"} <= set(storage.of(village))):
            return  # read today (kept in the settings, so a new start doesn't read it again)
        day, tries, read = self._storage_max_reads.get(village, (None, 0, False))
        if day != today:
            tries, read = 0, False
        if tries >= STORAGE_MAX_TRIES and not (again and read):  # (a check again after a good read: allowed)
            return
        # Only in that village: the home village's third bar is dark elixir, the builder base's is gems,
        # and tapping the gem bar opens the Shop.
        wanted = screens.Screen.HOME if village == "home" else screens.Screen.BUILDER
        if screens.identify(self.game) is not wanted:
            log.info("Not reading what the storages hold: not in the %s", wanted.value)
            return
        kinds =("gold", "elixir", "dark") if village == "home" else ("gold", "elixir")  # then gems
        maxes = search.storage_maxes(self.game, self.config.regions, kinds)
        read = {"gold", "elixir"} <= set(maxes)  # dark elixir only from town hall 7
        self._storage_max_reads[village] = (today, tries + 1, read)
        if read:
            setattr(storage, read_on, today.isoformat())
            self._storages_checked[village] = self.game.clock()
        if maxes:
            storage.set(village, maxes)
            if self._on_storage_max:
                self._on_storage_max(village, maxes)
        if village == "home" and read:
            self._fit_search_minimums()
        where = "Storages" if village == "home" else "Builder storages"
        if maxes:
            log.info("%s hold %s", where, ", ".join(f"{v:,} {k}" for k, v in maxes.items()))
        if not read:
            log.info("Couldn't read what all the %s hold; %s", where.lower(),
                     "trying again next round" if tries + 1 < STORAGE_MAX_TRIES else
                     "trying again tomorrow")

    def _recheck_storages(self, village: str) -> bool:
        """Before a full storage is spent: measure the storages again, if
        not in the last STORAGE_RECHECK seconds. A size read before a
        storage was built or upgraded makes it look full early, and each
        round would spend it before it holds enough for a big upgrade
        (the Town Hall's). Whether the sizes changed."""
        last = self._storages_checked.get(village)
        if last is not None and self.game.clock() - last < STORAGE_RECHECK:
            return False
        self._storages_checked[village] = self.game.clock()
        before = dict(self.config.storage.of(village))
        self.read_storage_max(village, again=True)
        after = dict(self.config.storage.of(village))
        if after != before:
            log.info("The storages hold more now: %s", ", ".join(f"{v:,} {k}" for k, v in after.items()))
        return after != before

    def full_storages(self, village: str = "home", loot: Loot | None = None) -> set[str]:
        """Which of the ``village``'s storages are full: what's in them
        (``loot`` if just read, else read now) against what they hold (a
        storage whose size isn't known never is)."""
        maxes = self._storage_sizes(village)
        if not maxes:
            return set()
        loot = loot or self.read_resources()
        return set() if loot is None else search.full_by_amount(loot, maxes)

    def _nearly_full(self) -> set[str]:
        """The home storages full or close to it (for the Clan Games' loot
        challenges): read now; none if their sizes aren't known."""
        maxes = self._storage_sizes("home")
        loot = self.read_resources() if maxes else None
        return set() if loot is None else clan_games.nearly_full(loot, maxes)

    def _storage_sizes(self, village: str = "home") -> dict[str, int]:
        """The storage sizes known, less a dark elixir storage the account
        can't have yet (a size copied over with another farm's settings)."""
        maxes = self.config.storage.of(village)
        if village == "home" and "dark" in self.locked():
            maxes.pop("dark", None)
        return maxes

    def _star_bonus_due(self) -> starbonus.Stars | None:
        """The day's Star Bonus stars, when some are still to earn and the
        bot is set to earn them: the next battle is then fought for stars."""
        self.game.refresh()
        stars = self._bonus_before = starbonus.read(self.game)  # (also: whether a window can follow the battle)
        if not self.config.attack.star_bonus or stars is None or stars.done:
            return None
        log.info("Star Bonus: %d of %d stars earned today; this battle is fought for stars", stars.earned, stars.total)
        return stars

    def _room(self, before: Loot | None, wanted: list[str]) -> dict[str, int] | None:
        """What the home storages that count (``wanted``, or all whose size
        is known) can still take: the battle ends once that's taken."""
        maxes = self._storage_sizes("home")
        if not self.config.attack.end_when_full or before is None or not maxes:
            return None
        kinds = [k for k in (wanted or maxes) if k in maxes]
        return {k: max(round(maxes[k] * search.FULL_AMOUNT) - getattr(before, k), 0) for k in kinds} or None

    def _army(self) -> None:
        """attack.army: My Army made it, once each time the setting changes
        (fitted to what this account has unlocked and its army space). With
        none set the recipe (attack.recipe) is used, as before."""
        if (self._account or "") in self.read_army:
            self._read_my_army()
            return  # (the army read goes to the setting through the window: nothing built this visit)
        wanted = self.config.attack.army if army.ENABLED else []
        if not wanted:
            self._army_recipe()
            return
        key = tuple((e["id"], e["count"]) for e in wanted)
        if key == self._army_done:
            return
        links = diag.links(("Army recipe", "attack.recipe"))
        village = self._village_path(self._account)
        kept_file = None if village is None else _army_file(village)
        given_up = [list(pair) for pair in key]  # (as the army file keeps it)
        if kept_file is not None and armydata.load(kept_file).get("given_up") == given_up:
            log.info("Army: the shared army was given up on before on this account: not tried again until it "
                     "changes", extra=links)
            self._army_done, self._army_tries = key, 0
            return
        have = armydata.have(village, kept_file) if village is not None else army.Have(None, None)
        root = army_reading.library_root(self.game)

        def pictured(unit: int) -> bool:
            return army_reading.has_picture(unit, root)

        kept, problems = army.fit(wanted, have, pictured)
        if problems:
            log.warning("Army: the shared army was changed to fit this account: %s", "; ".join(problems), extra=links)
        if not kept:
            log.warning("Army: nothing of the shared army can be built on this account: My Army is left as it is",
                        extra=links)
            self._army_done, self._army_tries = key, 0
            return

        def refit(space: dict) -> list:
            """The shared army fitted to the space My Army shows (none may have been seen before)."""
            again, more = army.fit(wanted, replace(have, space=space), pictured)
            new = [line for line in more if line not in problems]
            if new:
                log.warning("Army: the shared army was changed to fit My Army's space: %s", "; ".join(new),
                            extra=links)
            return again

        def give_up(why: str, *args, kept_over_restarts: bool = False) -> None:
            log.warning("Army: " + why + ": the shared army isn't tried again until it changes", *args, extra=links)
            if kept_over_restarts and kept_file is not None:  # (a build that failed: a restart or an account switch
                # doesn't try it again. A window that wouldn't open or a read that broke may pass later: tried after a restart)
                armydata.save(kept_file, given_up=given_up, today=self._now().date())

        try:
            result, space = army_task.build_army(self.game, kept, fit=refit)
        except EXTRA_HARD:
            raise
        except Exception:  # (said by _extra, which puts the village back on screen)
            self._army_tries += 1
            if self._army_tries >= ARMY_TRIES:
                give_up("building it failed %d times", ARMY_TRIES)
                self._army_done, self._army_tries = key, 0
            raise
        if space is not None and kept_file is not None:
            armydata.save(kept_file, space=space, today=self._now().date())
        if result is None:
            self._army_tries += 1
            if self._army_tries < ARMY_TRIES:
                return  # (tried again at the next visit home)
            give_up("My Army couldn't be used %d times", ARMY_TRIES)
        elif result is False:
            give_up("couldn't build it (%s); your own army was put back", army.describe(kept), kept_over_restarts=True)
        elif kept_file is not None and "given_up" in armydata.load(kept_file):
            armydata.save(kept_file, given_up=[], today=self._now().date())
        self._army_done, self._army_tries = key, 0

    def _read_my_army(self) -> None:
        """Read my army from the game (Army tab): My Army's units and space
        kept in the account's army file, where the window takes them from."""
        links = diag.links(("Army recipe", "attack.recipe"))  # (the Army card sits under it)
        village = self._village_path(self._account)
        if village is None:
            log.warning("Army: there's no file to keep the army read in", extra=links)
            self.read_army.discard(self._account or "")
            return
        if clan._open_army(self.game) is not None:
            try:
                read, space = army_reading.read_army(self.game)
            except army_reading.ArmyReadError as exc:
                log.warning("Army: couldn't read My Army: %s", exc, extra=links)
                read = None
            finally:
                clan._close_army(self.game)
        else:
            account = self._account or ""
            self._army_read_tries[account] = self._army_read_tries.get(account, 0) + 1
            if self._army_read_tries[account] < ARMY_TRIES:
                return  # (tried again at the next visit home)
            log.warning("Army: the army window didn't open %d times: My Army wasn't read", ARMY_TRIES, extra=links)
            read = None
        if read is not None:  # (kept before the name goes: the window takes the file once it has)
            armydata.save(_army_file(village), army=read, space=space, today=self._now().date())
            log.info("Army: read My Army: %s", army.describe(read) or "nothing in it", extra=links)
        self.read_army.discard(self._account or "")
        self._army_read_tries.pop(self._account or "", None)

    def _army_recipe(self) -> None:
        """attack.recipe: the saved recipe of that name made the army, once
        each time the setting changes (an attack setup loaded, say)."""
        name = " ".join(self.config.attack.recipe.split())
        if not name or name == self._recipe_done:
            return
        done = recipes.use_recipe(self.game, name)
        if done is None:
            self._recipe_tries += 1
            if self._recipe_tries < RECIPE_TRIES:
                return  # (tried again at the next visit home)
            log.warning("Army: the saved recipes couldn't be looked at %d times: \"%s\" isn't tried again until "
                        "Army recipe changes", RECIPE_TRIES, name, extra=diag.links(("Army recipe", "attack.recipe")))
        self._recipe_done, self._recipe_tries = name, 0

    def _settle_attack(self, after: Loot | None) -> None:
        """Log the last attack once we know what it brought in."""
        record, self._pending = self._pending, None
        if record is None:
            return
        if after is not None and record.account != self.config.profiles.active:
            # Its "after" wasn't read before the game switched account: this
            # one's storages less the other's "before" would be millions
            # "gained" (less than nothing; Discord, 6 Dec). Kept, gain unknown.
            log.info("The last attack's gain is unknown: the account changed before it was read")
            after = None
        record.after = after
        if record.gained:
            self.gained = history.add(self.gained, record.gained)
            g = record.gained
            log.info("Gained gold %s, elixir %s, dark %s", f"{g.gold:+,}", f"{g.elixir:+,}", f"{g.dark:+,}")
        if self.config.bot.history:
            try:
                history.append(instances.resolve(self.config, self.config.bot.history), record)
            except OSError as exc:
                log.warning("Could not write %s: %s", self.config.bot.history, exc)
        if self._on_attack:
            self._on_attack(record)

    def maintain_village(self) -> None:
        """A visit home: popups closed, the last attack's gain settled, then
        the village's jobs, each failing on its own without stopping the rest."""
        cfg = self.config
        self.game.ledger.begin("home", "village")
        self.status("Looking after the village")
        village.leave_battle(self.game)
        village.clear_popups(self.game)
        # A pinch finger on a building left selected would move it (one
        # being upgraded shows no Upgrade button to tell).
        if self._left_selected:
            village.deselect(self.game)
        else:
            self.game.deselect()
        self._left_selected = False
        # The village comes back from battles zoomed in a little: zoomed out
        # (and centred) only before a job that taps the map (see _centred).
        # A round without one leaves it be: the battle zooms out by itself.
        self._zoom_due = True
        self._centre_due = True  # (looked at by the first job that taps the map: see _centred)
        if self._home_fresh:
            self._centred()  # the village as the game just loaded it: kept as the centred one
        if self._pending:
            # Before collecting or training, which would blur the gain.
            self._settle_attack(self.read_resources())
        self.read_storage_max()
        self.know_village()
        self.checkpoint()
        # "Village jobs in a new order": none of these needs another first.
        for job in human.order(self.game.rng, [self._collect, self._loot_cart, self._gravestones],
                               self.game.uses("chore_order")):
            self._extra(job)
        self._extra(self._treasury)  # (after the others: their order stays as it was)
        self._extra(self._craft_orders)
        self._extra(self._army)
        self._extra(self._snacks)
        self._extra(self._season_pass)
        self.checkpoint()
        for job in human.order(self.game.rng, [self._clan_visit, self._capital, self._clan_games],
                               self.game.uses("chore_order")):
            # (The clan visit's steps are extras of their own: one failing,
            # the game crashing even, doesn't pause the others.)
            job() if job == self._clan_visit else self._extra(job)
        self._extra(self._browse)
        self._extra(self._upgrades)
        if cfg.bot.remove_obstacles is True and self._obstacles_due("home"):
            self._extra(self._remove_home_obstacles)

    def _obstacles_ran(self) -> dict[str, datetime]:
        """When this account's obstacles were last removed, by village."""
        cache = self.__dict__.setdefault("_obstacles_at", {})
        account = getattr(self, "_account", None)
        if account not in cache:
            ran: dict[str, datetime] = {}
            path = self._obstacles_path()
            if path is not None and path.exists():
                try:
                    ran = {k: datetime.fromisoformat(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    log.debug("Couldn't read %s: %s", path, exc)
            cache[account] = ran
        return cache[account]

    def _obstacles_path(self) -> Path | None:
        village_path = getattr(self, "_village_path", None)
        village = village_path(getattr(self, "_account", None)) if village_path else None
        return _obstacles_file(village) if village else None

    def _obstacles_due(self, where: str) -> bool:
        """Whether ``where``'s ("home", "builder") obstacles are due: once a day."""
        last = self._obstacles_ran().get(where)
        try:
            return last is None or self._now() - last >= OBSTACLES_EVERY
        except TypeError:  # (a time saved with or without its zone, the other way now)
            return True

    def _obstacles_done(self, where: str) -> None:
        ran = self._obstacles_ran()
        ran[where] = self._now()
        path = self._obstacles_path()
        if path is None:
            return
        try:
            path.write_text(json.dumps({k: v.isoformat() for k, v in ran.items()}), encoding="utf-8")
        except OSError as exc:
            log.debug("Couldn't save %s: %s", path, exc)

    def _remove_home_obstacles(self) -> None:
        cfg = self.config
        storage = cfg.storage
        if (not callable(getattr(self.game.device, "tap_once", None)) or
                (storage.read and storage.read_on != self._now().date().isoformat())):
            return
        keep = storage.keep("home", {"gold": cfg.search.min_own_gold_share, "elixir": cfg.walls.keep_elixir})
        options = ((cfg.bot.remove_gem_boxes, "gem_box", "elixir"),
                   (cfg.bot.remove_stones, "stone", "gold"),
                   (cfg.bot.remove_trees, "tree", "elixir"),
                   (cfg.bot.remove_bushes, "bush", "elixir"),
                   (cfg.bot.remove_trunks, "trunk", "elixir"),
                   (cfg.bot.remove_mushrooms, "mushroom", "elixir"))
        targets = [(kind, keep[resource]) for enabled, kind, resource in options
                   if enabled and resource in keep and village.obstacle_pictures(self.game, kind)]
        if not targets:
            return
        village.close_all_windows(self.game)
        if screens.identify(self.game) is not screens.Screen.HOME:
            return
        self._centred(zoom=True)
        # An obstacle still selected (its panel hiding the village's south)
        # from before: the Build list drops it. Only then: the removals drop
        # their own (see village.remove_home_obstacle).
        self.game.refresh()
        if self.game.find_all(village.OBSTACLE_REMOVE, village.OBSTACLE_CONFIDENCE, village.OBSTACLE_ACTION):
            village.deselect(self.game)

        def read_bank() -> Loot | None:
            screen = self.game.refresh()
            if self._account_mask is not None:
                mask = accounts.name_mask(screen)
                if mask is None or accounts.likeness(mask, self._account_mask) < accounts.SAME:
                    return None
            elif screens.identify(self.game, refresh=False) is not screens.Screen.HOME:
                return None
            return search.own_resources(self.game, cfg.regions)

        # One after another, each kind in turn from the first again, until
        # none left can be paid for.
        def clear(shift: tuple[int, int]) -> int:
            removed = 0
            while removed < village.OBSTACLE_ROUND_MAX:
                for kind, floor in targets:
                    if village.remove_home_obstacle(self.game, kind, read_bank, floor, self.checkpoint, shift):
                        removed += 1  # (it's gone: nothing left selected; an obstacle can't be dragged anyway)
                        self.game.wait(village.OBSTACLE_GONE)
                        break
                else:
                    break
            return removed

        removed = clear((0, 0))
        # Then behind the buttons: the map dragged each way in turn, and put
        # back where it was after each look.
        if removed < village.OBSTACLE_ROUND_MAX:
            centred = self.game.refresh().copy()
            w, h = self.game.size
            middle = (w // 2, round(h * 0.42))
            for dx, dy in village.OBSTACLE_LOOKS:
                self.checkpoint()
                self.game._drag_view(*middle, dx, dy)
                shift = view_shift(centred, self.game.refresh())
                if shift is not None and screens.identify(self.game, refresh=False) is screens.Screen.HOME:
                    removed += clear(shift)
                # Put back with the same slow drags, as many as it takes: the
                # quick ones of Game.recentre fling the map on (one of 219
                # px moved it 330), and missed by 30 to 100 px.
                for _ in range(village.OBSTACLE_PUT_BACK):
                    shift = view_shift(centred, self.game.refresh())
                    if shift is None or off_centre(centred, self.game.screen) is None:
                        break
                    self.game._drag_view(*middle, -shift[0], -shift[1])
                if off_centre(centred, self.game.refresh()) is not None or view_shift(centred, self.game.screen) is None:
                    log.info("The village view didn't go back after looking behind the buttons: obstacles left for now")
                    break
        self._obstacles_done("home")
        if removed > 1:
            log.info("Removed %d obstacles this round", removed)

    def _extra_off(self, name: str) -> bool:
        """True while the extra ``name`` is left alone after failing."""
        until = self._extra_paused.get(name)
        if until is None:
            return False
        if self._now() < until:
            return True
        del self._extra_paused[name]
        log.info("Trying %s again", EXTRA_NAMES.get(name, name))
        return False

    def _extra_failed(self, name: str, exc: Exception) -> None:
        """An extra failed: after EXTRA_TRIES rounds in a row it's left
        alone for EXTRA_PAUSE (said once), so the farm keeps attacking."""
        what = EXTRA_NAMES.get(name, name)
        self._extra_fails[name] += 1
        log.warning("%s failed (%s); the farm goes on [%s]", what[0].upper() + what[1:], diag.failure(exc),
                    self._diagnostics())
        diag.traceback_to_file(log, exc, what)
        self._save_error_screen()
        if self._extra_fails[name] >= EXTRA_TRIES:
            self._extra_fails[name] = 0
            self._extra_paused[name] = self._now() + EXTRA_PAUSE
            hours = EXTRA_PAUSE.total_seconds() / 3600
            log.warning("Leaving %s alone for %g hours: it failed %d rounds in a row (%s)", what, hours,
                        EXTRA_TRIES, exc)

    def _extra(self, job: Callable[[], None]) -> None:
        """Run one of the village's extras; its failure doesn't fail the
        round (the village is put back on screen), unless the game is gone."""
        name = job.__name__
        if self._extra_off(name):
            return
        try:
            job()
        except EXTRA_HARD:
            raise
        except Exception as exc:
            self._extra_failed(name, exc)
            self._left_selected = self._left_zoomed_in = True  # (whatever it left open or zoomed)
            if screens.settle(self.game) is not screens.Screen.HOME:  # (raises StuckError if it can't)
                raise
            self.game.deselect()
            self.game.zoom_out()
        else:
            self._extra_fails[name] = 0

    def know_village(self) -> None:
        """What this account has unlocked: the game's village export, read
        once a day (kept beside the profile). Only in the home village."""
        if not self.config.bot.read_village:
            return
        account = self._account
        path = self._village_path(account)
        now = self._now()
        if self.village is None and path is not None:
            self.village = townhall.load(path)
            if self.village is not None:
                self._village_read_at.setdefault(account, now)  # (kept: as good as read now)
        today = now.date().isoformat()
        if self._village_stale(account, now):
            day, tries = self._village_tries.get(account, ("", 0))
            tries = tries if day == today else 0
            if tries < VILLAGE_TRIES and screens.identify(self.game) is screens.Screen.HOME:
                self._village_tries[account] = (today, tries + 1)
                self.status("Reading the village data (Settings → Data Export)")
                text = export.copy_village(self.game)
                fresh = townhall.parse(text)
                if fresh is not None:
                    fresh.read_on = today
                    self._reread_due.discard(account)
                    self._village_tries.pop(account, None)
                    self._village_read_at[account] = now
                    if path is not None:
                        try:
                            townhall.save(path, text, today)
                        except OSError as exc:
                            log.info("Couldn't keep the village data: %s", exc)
                    if self.village is None or self.village.town_hall != fresh.town_hall:
                        log.info("Village: Town Hall %d", fresh.town_hall)
                    self._upgrade_started(self.village, fresh)
                    self.village = fresh
        if self.village is not None:
            self._fit_search_minimums()
            if self._on_village:
                self._on_village(account, self.village)

    def _upgrade_survey(self) -> upgradable.Survey | None:
        """Where what's left to upgrade is kept (beside the village data):
        the lists are read through for it once a day, and the window told."""
        if self.village is None:
            return None  # (kept for the Town Hall level it was read at: not known)
        account = self._account
        path = upgradable.path_for(self._village_path(account))
        on_saved = (lambda: self._on_village(account, self.village)) if self._on_village else None
        return upgradable.Survey(path, self.village, self._now().date().isoformat(), on_saved)

    def _village_stale(self, account: str | None, now: datetime) -> bool:
        """Read the village data again: not read today, or, while the
        village is young (research, heroes... still locked), not read in
        YOUNG_REREAD this session; a Town Hall level or a Laboratory that
        finished since unlocks them the same day."""
        if self.village is None or self.village.read_on != now.date().isoformat() or account in self._reread_due:
            return True
        if not YOUNG_LOCKS & set(self.locked()):
            return False
        last = self._village_read_at.get(account)
        return last is None or now - last >= YOUNG_REREAD

    def _village_changed(self) -> None:
        """A new building went up (a Laboratory, say, unlocking research):
        the village data is read again next round, not tomorrow."""
        self.game.built_new = 0
        # Only while a building could still unlock something (each reading takes a trip to Settings).
        if self.village is not None and YOUNG_LOCKS & set(self.locked()):
            log.info("Upgrades: a new building went up; the village data is read again next round")
            self.village.read_on = ""
            self._village_tries.pop(self._account, None)
            self._village_read_at.pop(self._account, None)

    def _fit_search_minimums(self) -> None:
        """Search minimums never set by hand: from the Town Hall if it's
        known, else from the storages (``config.search_minimums_for``)."""
        s = self.config.search
        town_hall = self.village.town_hall if self.village is not None else None
        fitted = search_minimums_for(self._storage_sizes("home"),
                                     {k: getattr(s, f"min_{k}") for k in ("gold", "elixir", "dark")}, town_hall,
                                     s.minimums_by_hand)
        for kind, least in fitted.items():
            setattr(s, f"min_{kind}", least)
        if fitted:
            log.info("Search minimums set for %s: %s",
                     f"Town Hall {town_hall}" if town_hall else "your storages",
                     ", ".join(f"{v:,} {k}" for k, v in fitted.items()))

    def locked(self) -> dict[str, str]:
        """What this account can't do yet (``townhall.locked``)."""
        return townhall.locked(self.village)

    def _not_yet(self, feature: str, what: str) -> bool:
        """True if ``feature`` isn't unlocked; said once per account."""
        why = self.locked().get(feature)
        if why and feature + what not in self._said_locked:
            self._said_locked.add(feature + what)
            log.info("Skipping %s: %s", what, why)
        return bool(why)

    def _collect_gap(self) -> float:
        """Seconds to the next collecting by time (bot.collect_minutes_*)."""
        bot = self.config.bot
        return self.game.rng.randint(max(1, bot.collect_minutes_min), max(1, bot.collect_minutes_max)) * 60.0

    def _collect(self) -> None:
        cfg = self.config
        if cfg.bot.collect_resources:
            now = self.game.clock()
            first = self._since_home_collect is None
            if first and not cfg.bot.collect_on_start:
                first, self._since_home_collect = False, 0  # (rounds counted from here)
            timed = bool(cfg.bot.collect_minutes_max)
            if not timed:
                self._collect_at = None
            elif self._collect_at is None:
                self._collect_at = now + self._collect_gap()
            # The first round of a session (bot.collect_on_start), the first after a
            # break (collect_after_break), every N rounds, and every N to M minutes.
            due = self._collect_due or cfg.bot.collect_every
            back, self._collect_back = self._collect_back, False
            by_time = self._collect_at is not None and now >= self._collect_at
            if first or back or by_time or self._since_home_collect + 1 >= due:
                if by_time:
                    log.info("Collectors: their timer is up")
                elif back:
                    log.info("Collectors: back from a break")
                kinds = tuple(k for k in ("gold", "elixir", "dark", "ice") if getattr(cfg.bot, f"collect_{k}")
                              and not (k == "dark" and self._not_yet("dark", "collecting dark elixir drills")))
                full = self.full_storages() if self._storage_sizes("home") else set()
                if full & set(kinds):
                    # A full storage takes nothing more: its collectors keep theirs.
                    log.info("Collectors: leaving the %s ones (storage full)", " and ".join(sorted(full & set(kinds))))
                    kinds = tuple(k for k in kinds if k not in full)
                if kinds:
                    self._centred()
                    village.collect_resources(self.game, kinds)
                self._since_home_collect = 0
                self._collect_at = now + self._collect_gap() if timed else None
                # ("Village jobs in a new order": not every N rounds on the dot.)
                self._collect_due = (human.collect_gap(self.game.rng, cfg.bot.collect_every)
                                     if self.game.uses("chore_order") and cfg.bot.collect_every > 1 else None)
            else:
                self._since_home_collect += 1
                minutes = (f" or {-(-(self._collect_at - now) // 60):.0f} min" if self._collect_at is not None
                           else "")
                log.info("Collectors: next in %d round(s)%s", due - self._since_home_collect, minutes)

    def _all_full(self) -> bool:
        """Whether every home storage is full (their sizes known): what a
        loot cart or collector holds would have nowhere to go."""
        sizes = self._storage_sizes("home")
        return {"gold", "elixir"} <= set(sizes) and set(sizes) <= self.full_storages()

    def _snacks(self) -> None:
        """Use the snacks waiting in the box. When it holds none to use (only
        grey "Full!" ones), it isn't opened again until its number changes
        or SNACKS_LOOK has passed."""
        if not self.config.bot.use_snacks:
            return
        game = self.game
        game.refresh()
        box = snacks._box(game)
        number = snacks.badge(game, box) if box is not None else None
        if number is None:
            return
        now = self._now()
        last = getattr(self, "_snack_badge", None)
        if last is not None and snacks.same_badge(last[0], number) and now < last[1]:
            return
        used = snacks.use_snacks(game)
        if used == 0:
            log.info("Snacks: none to use now (looked again when the box's number changes)")
            game.refresh()
            box = snacks._box(game)
            self._snack_badge = (snacks.badge(game, box) if box is not None else None, now + SNACKS_LOOK)
        else:
            self._snack_badge = None

    def _season_pass(self) -> None:
        """Claim unlocked Season Pass / Gold Pass rewards when the shield
        button right of Battle shows a red badge."""
        if not self.config.bot.claim_season_pass or not season_pass.available(self.game):
            return
        game = self.game
        game.refresh()
        btn = season_pass.find_button(game)
        mark = season_pass.badge(game.screen, btn) if btn is not None else None
        if mark is None:
            return
        now = self._now()
        last = getattr(self, "_pass_badge", None)
        if last is not None and season_pass.same_badge(last[0], mark) and now < last[1]:
            return
        claimed = season_pass.claim_rewards(game)
        game.refresh()
        btn = season_pass.find_button(game)
        after_mark = season_pass.badge(game.screen, btn) if btn is not None else None
        if claimed == 0:
            log.info("Season Pass: no claimable rewards now (looked again when badge changes)")
            self._pass_badge = (after_mark, now + season_pass.LOOK_EVERY)
        elif after_mark is not None and season_pass.same_badge(mark, after_mark):
            log.info("Season Pass: badge unchanged after claiming %d; waiting before checking again", claimed)
            self._pass_badge = (after_mark, now + season_pass.LOOK_EVERY)
        else:
            self._pass_badge = None

    def _craft_orders(self) -> None:
        """The Craft Event's free orders, crafted once a material is full
        (looked at every craft.LOOK_EVERY): the station in the village is
        the event, whatever the date."""
        if not self.config.bot.craft_event or not craft.available(self.game):
            return
        now = self._now()
        if self._craft_after and now < self._craft_after:
            return
        self._craft_after = now + craft.LOOK_EVERY
        self._centred()
        craft.craft_orders(self.game)

    def _loot_cart(self) -> None:
        if self.config.bot.collect_loot_cart:
            if self._all_full():
                # It keeps what's in it until it's collected.
                log.info("Loot cart: left for later (the storages are full)")
                return
            if self._shows(T.LOOT_CART):
                self._centred()
                village.collect_loot_cart(self.game)

    def _treasury(self) -> None:
        if not self.config.bot.collect_treasury:
            return
        now = self._now()
        if self._treasury_after and now < self._treasury_after:
            return
        library = self.game.vision.library
        if not (library.has(T.CASTLE_LABEL) or library.has(T.CASTLE_BADGE)):
            log.info("Treasury: no picture of the Clan Castle's label or badge (Advanced → Pictures); not collecting",
                     extra=diag.links(("Advanced → Pictures", diag.page("Advanced", "pictures"))))
            self._treasury_after = now + timedelta(days=1)
            return
        if self._all_full():
            # It keeps what's in it, protected, until it's collected. (With
            # some room, Collect takes what fits and the rest stays in it.)
            log.info("Treasury: left for later (the storages are full)")
            self._treasury_after = now + TREASURY_FULL_RETRY
            return
        self._centred()
        done = village.collect_treasury(self.game)
        self._treasury_after = now + (TREASURY_EVERY if done else TREASURY_FULL_RETRY)

    def _gravestones(self) -> None:
        if self.config.bot.clear_gravestones and self._shows(T.GRAVESTONE):
            self._centred()
            village.clear_gravestones(self.game)

    def _upgrades(self) -> None:
        cfg = self.config
        self.game.ledger.begin("home", "upgrades")
        # Upgrades last, just before the battle: they leave the camera zoomed
        # in on what they upgraded, and a battle zooms out and centres its
        # view by itself, so nothing needs putting back.
        handed: dict = {}  # Buildings & Heroes, left open by the upgrades for the walls
        # The kinds of upgrade before the walls' place in "What to upgrade
        # first", and after it (none: the walls last, as by default). Those
        # before get a full storage first and the walls what's left (one
        # builder is kept for them); those after get what the walls leave.
        before, after = upgrade.around_walls(cfg.upgrade.order, upgrade.home_kinds(cfg.upgrade), cfg.walls.enabled)
        full: set[str] = set()
        if cfg.upgrade.enabled:
            full = self.full_storages()
            if full and self._recheck_storages("home"):
                full = self.full_storages()  # bigger now (a storage built or upgraded): maybe not full
            full |= self._upgrade_amounts_reached()  # (or holding the amount set to start at)
            if cfg.upgrade.wake_up or cfg.upgrade.pause_when_idle:
                full = {"gold", "elixir", "dark"}  # tried with the loot held: what it covers starts
            if not full:
                self._why_no_upgrades()
                if cfg.upgrade.equipment:  # (ore: not from the storages, so looked at with none full too)
                    self.status("Upgrading equipment")
                    self._count_started(upgrade.upgrade(self.game, cfg, self.read_resources, set(),
                                                        locked=self.locked(), kinds=["equipment"]))
                self._assign_helpers_due()
            if full and (before or not after):
                self._home_upgrades(full, before, walls_after=cfg.walls.enabled, handed=handed)
        runs_after = bool(cfg.upgrade.enabled and full and after)  # (upgrades after the walls, this round)
        if cfg.walls.enabled:
            self.status("Upgrading walls")
            # (With the list still open, the numbers beside it aren't read: the upgrades say what's left.)
            walls_full = (self.full_storages(loot=handed.get("loot"))
                          if cfg.walls.only_when_full or self._saving_for_builder() else None)
            # Walls leave the gold searching needs: spent below it, there'd be no more battles to earn it back.
            search_gold = 0.0 if cfg.search.maintain_only else cfg.search.min_own_gold_share
            keep = cfg.storage.keep("home", {"gold": max(cfg.walls.keep_gold, search_gold),
                                             "elixir": cfg.walls.keep_elixir})
            walls = cfg.walls
            if walls.use != "gold" and self._not_yet("wall_elixir", "elixir on walls"):
                walls = dataclasses.replace(walls, use="gold")
            self._round_walls = village.upgrade_walls(self.game, walls, self.read_resources, keep, walls_full,
                                                      self._walls_known, last=not runs_after, handed=handed)
            self.session["walls"] += self._round_walls
            # Even with none paid for, walls tapped are left selected and zoomed in on (unless put back for the rest).
            self._left_selected = self._left_zoomed_in = not runs_after
        if runs_after:
            self.status("Upgrading")
            self._home_upgrades(full, after, walls_after=False, handed=None, first=not before)

    def _saving_for_builder(self) -> bool:
        """walls.save_minutes: a builder's job ends that soon, and building
        upgrades would start the next: walls take only from full storages."""
        from farmbot import advice

        cfg = self.config
        minutes = cfg.walls.save_minutes
        if not (minutes and cfg.upgrade.enabled and cfg.upgrade.buildings):
            return False
        left = advice.builder_free_in(self.village, self._now().timestamp())
        if left is None or left > minutes * 60:
            return False
        log.info("A builder is free in %d min: walls take only from full storages until then", max(1, left // 60))
        return True

    def _home_upgrades(self, full: set[str], kinds: list[str], walls_after: bool, handed: dict | None,
                       first: bool = True) -> None:
        """The home village's upgrades of ``kinds`` (see :meth:`_upgrades`),
        the list left open for the walls when they come next (``handed``).
        ``first``: the round's first look at the list, so it's surveyed."""
        cfg = replace(self.config, upgrade=self._planned_upgrade())
        self.status("Upgrading")
        report: dict = {}
        started = upgrade.upgrade(self.game, cfg, self.read_resources, full, last=not walls_after,
                                  hand_over=handed if walls_after else None, locked=self.locked(),
                                  total=self.village.builders if self.village else 0, report=report,
                                  survey=self._upgrade_survey() if first else None, kinds=kinds,
                                  walls_after=walls_after)
        self._count_started(started)
        if first or self._upgrade_report is None:
            self._upgrade_report = (report, started)
        else:  # the round's second run (after the walls): its findings over the first's
            was, before = self._upgrade_report
            self._upgrade_report = ({**was, **{k: v for k, v in report.items() if v is not None}},
                                    before + started)
        if "building" in kinds or first:
            # (what the round's buildings did: whether more loot has anywhere to go)
            self._upgrade_idle = bool(report.get("idle")) and cfg.upgrade.buildings
        if report.get("town_hall"):
            self._read_village_again()  # for when it'll be done
        if started:
            self._left_selected = self._left_zoomed_in = not walls_after
        if self.game.built_new:
            self._village_changed()

    def _read_village_again(self) -> None:
        """The village data is read again next round, not tomorrow."""
        if self.village is not None:
            self.village.read_on = ""
        self._reread_due.add(self._account)  # (kept per account: a switch reloads the village from the disk)
        self._village_tries.pop(self._account, None)

    def _town_hall_done_at(self, now: datetime) -> datetime | None:
        """When the Town Hall's upgrade under way ends, by the village data; None if none is."""
        until = self.village.town_hall_until if self.village is not None else 0
        if not until:
            return None
        done = datetime.fromtimestamp(until, now.tzinfo)
        return done if done > now else None

    def _rest_for_town_hall(self, loot: Loot | None) -> bool:
        """The Town Hall is being upgraded, gold and elixir are full, and
        for TOWN_HALL_ROUNDS rounds the upgrades found nothing to start
        (a builder free, the list looked through) and no wall went up:
        more loot has nowhere to go. The game is closed until the Town
        Hall is done, or TOWN_HALL_LOOK if that's sooner (then the round
        after looks again: a potion or a book ends the upgrade early, a
        laboratory that finished takes elixir). True if it rested."""
        cfg = self.config
        idle, walls = self._upgrade_idle, self._round_walls
        self._upgrade_idle, self._round_walls = False, 0
        alone = cfg.bot.mode != "auto" or "builder_base" in self.locked() or self._no_boat
        if not (cfg.upgrade.enabled and cfg.upgrade.wait_for_town_hall and alone and idle and not walls
                and {"gold", "elixir"} <= self.full_storages(loot=loot)):
            if self._town_hall_rested:
                log.info("Town Hall: there's something to spend loot on again: farming again")
                self.notifier.send("Farming again", "The Town Hall is done (or loot has somewhere to go again), "
                                   "so the farm carries on.", "on_stopped", "good")
            self._idle_rounds, self._town_hall_rested = 0, False
            return False
        self._idle_rounds += 1
        now = self._now()
        done = self._town_hall_done_at(now)
        if done is None:
            # Not known to be upgrading: the data may be from before it began (or it has ended since).
            # Asked for at most every TOWN_HALL_LOOK (each reading is a trip to Settings, and may fail).
            last = max(filter(None, (self._village_read_at.get(self._account), self._town_hall_asked)),
                       default=None)
            if self.village is not None and (last is None or now - last >= TOWN_HALL_LOOK):
                self._town_hall_asked = now
                self._read_village_again()
            return False
        if self._idle_rounds < TOWN_HALL_ROUNDS:
            return False
        back = min(done + timedelta(minutes=1), now + TOWN_HALL_LOOK)
        if not self._town_hall_rested:
            log.info("Town Hall: it's being upgraded until %s, gold and elixir are full and there's nothing left "
                     "to upgrade: resting until then (looking in every %g hours)", f"{done:%a %H:%M}",
                     TOWN_HALL_LOOK.total_seconds() / 3600)
            self.notifier.send("Resting while the Town Hall upgrades", "Gold and elixir are full and nothing is "
                               f"left to upgrade, so the farm rests until the Town Hall is done ({done:%a %H:%M}).",
                               "on_stopped", "info")
        self._town_hall_rested = True
        self.status(f"Town Hall upgrading (done {done:%a %H:%M}), nothing left to upgrade: "
                    f"looking again at {back:%H:%M}")
        try:
            self.game.device.stop_app(cfg.device.package)
        except DeviceError as stop:
            log.info("Couldn't close the game: %s", stop)
        self._left_selected = self._left_zoomed_in = False  # (the game opens afresh)
        self._wait_offline((back - now).total_seconds())
        self.checkpoint()
        self._read_village_again()  # is it done? (and the new Town Hall's level)
        return True

    def _wake_note(self, why: str) -> None:
        if why != self._wake_said:
            self._wake_said = why
            log.info("Close between upgrades: %s", why)

    def _planned_upgrade(self):
        """The upgrade settings with the plan for the village's Town Hall
        level in place of the picks (``farmbot/thplans.py``); as set without
        one. Said in the log when the plan in use changes."""
        from farmbot import thplans

        u = self.config.upgrade
        th = self.village.town_hall if self.village is not None else None
        plan = thplans.plan_for(u.plans, th)
        if plan is None:
            self._plan_said = (th, None)
            return u
        said = (th, thplans.describe(plan))
        if self._plan_said != said:
            log.info("Upgrades: Town Hall %d's plan: %s", th, said[1])
        self._plan_said = said
        return replace(u, only=list(plan["only"]), research_only=list(plan["research_only"]))

    def _slots_left(self, wanted: dict[str, bool]) -> dict[str, bool]:
        """For each slot ("builders", "lab"): True if nothing is left to start
        with it (by the lists read through, and the village data)."""
        from farmbot import gamedata

        u = self._planned_upgrade()
        path = upgradable.path_for(self._village_path(self._account))
        now = self._now().timestamp()
        builders: tuple[str, ...] | None = None  # (anything in the list, walls aside)
        if u.only:  # the buildings picked, and what builders go to besides
            builders = (*u.only, *(("Town Hall",) if u.town_hall else ()),
                        *(gamedata.HEROES.values() if u.heroes and "heroes" not in self.locked() else ()))
        elif not u.buildings and u.heroes and "heroes" not in self.locked():
            builders = tuple(gamedata.HEROES.values())
        out = {}
        for slot, which, picks in (("builders", "buildings", builders),
                                   ("lab", "research", tuple(u.research_only) or None)):
            left = upgradable.left_to_start(path, self.village, which, picks, now) if wanted[slot] else set()
            if left is not None and picks is None:
                left.discard("Wall")  # (walls have settings of their own)
            out[slot] = left is not None and not left
        return out

    def _village_recent(self) -> bool:
        """The village data is from the last WAKE_REREAD (its own time)."""
        stamp = self.village.timestamp if self.village is not None else 0
        return bool(stamp) and self._now() - datetime.fromtimestamp(stamp) < WAKE_REREAD

    def _fresh_village(self, now: bool = False) -> bool:
        """Read the village data again (when what's under way ends): at most
        every WAKE_REREAD, or ``now``. True if read."""
        when = self._now()
        if not now and self._wake_read_at is not None and when - self._wake_read_at < WAKE_REREAD:
            return False
        self._wake_read_at = when
        if self._left_selected:
            village.deselect(self.game)
            self._left_selected = False
        village.clear_popups(self.game)
        before = self.village
        self._read_village_again()
        self.know_village()
        return self.village is not None and self.village is not before

    def _wake_on(self) -> bool:
        """Upgrades → "Close COCFARM between upgrades" or "Pause when there's
        nothing left to upgrade" is on, with upgrades on in either village."""
        u = self.config.upgrade
        return bool((u.wake_up or u.pause_when_idle) and (u.enabled or self.config.builder.upgrade))

    def _home_slots_wanted(self) -> dict[str, bool]:
        """The home village's slots its upgrades use ("builders", "lab");
        none in mode "builder" (while the builder base can be farmed)."""
        u, locked = self.config.upgrade, self.locked()
        on = u.enabled and (self.config.bot.mode != "builder" or "builder_base" in locked)
        return {"builders": bool(on and (u.buildings or (u.heroes and "heroes" not in locked))),
                "lab": bool(on and u.lab and "research" not in locked)}

    def _bb_slots_wanted(self) -> dict[str, bool]:
        """The builder base's slots its upgrades use ("bb_builders",
        "bb_lab"): only while the builder base is farmed (mode "auto" or
        "builder", unlocked, its boat found)."""
        b, mode, locked = self.config.builder, self.config.bot.mode, self.locked()
        on = (b.upgrade and mode != "home" and "builder_base" not in locked
              and not (mode == "auto" and (self._no_boat or self._extra_off("builder"))))
        return {"bb_builders": bool(on and (b.upgrade_buildings or (b.upgrade_heroes
                                                                    and "builder_heroes" not in locked))),
                "bb_lab": bool(on and b.upgrade_lab)}

    def _bb_ended_since(self) -> set[str]:
        """The builder base's slots with an upgrade done since it last looked there."""
        if self._bb_report is None or self.village is None:
            return set()
        at, now = self._bb_report[1], self._now().timestamp()
        return {"bb_" + slot for slot, times in self.village.builder_finishing.items()
                if any(at < t <= now for t in times)}

    def _bb_free(self) -> dict[str, int | None]:
        """What the builder base's last upgrades found free; None (not
        known): not looked at yet, or one of its upgrades ended since."""
        if self._bb_report is None:
            return {"bb_builders": None, "bb_lab": None}
        report = self._bb_report[0]
        free = {"bb_builders": report.get("builders_left"), "bb_lab": report.get("lab_free")}
        for slot in self._bb_ended_since():
            free[slot] = None
        return free

    def _bb_spent(self) -> dict[str, bool]:
        """The builder base's slots free with nothing to start there (its
        storages full and nothing started), unless one ended since."""
        spent = dict(self._bb_report[0].get("spent") or {}) if self._bb_report is not None else {}
        for slot in self._bb_ended_since():
            spent.pop(slot, None)
        return spent

    def _bb_go_home(self) -> bool:
        """After the builder base's upgrades, with "Close COCFARM between
        upgrades": a builder or the Star Laboratory free there farms on
        here for the loot; all busy, it sails home (once after each start
        there) to read the village data and decide there. True: home."""
        needs = wakeup.needing(self._bb_slots_wanted(), self._bb_free(), self._bb_spent())
        if needs:
            self._wake_note("a builder or the Star Laboratory is free in the builder base: farming there for "
                            "the loot to start the next upgrade")
            known = self._bb_report is not None and any(self._bb_report[0].get(k) is not None
                                                        for k in ("builders_left", "lab_free"))
            self._wake_visit = "builder" if known and self.config.bot.mode == "auto" else None
            return False
        if self._bb_sent_home:
            return False  # (decided at home since: farming on here)
        self._bb_sent_home = True
        self._wake_visit = "home"
        log.info("Close between upgrades: every builder base builder busy: sailing home to read when they're done")
        return True

    def _leave_for_upgrades(self) -> bool:
        """Upgrades → "Close COCFARM between upgrades": after the round's
        upgrades, with every builder (and laboratory) the upgrades may use
        in both villages busy, or with nothing left to start, close the
        game; Windows opens COCFARM again when the first upgrade under way
        is done (``farmbot/wakeup.py``). Sooner than wakeup.SOON, or with
        the task not set, it's waited out here. A slot free with something
        left for it: farm on for the loot, in its village. Decided in the
        home village, where the village data is read. True if this round
        ends here (closed; or off to the builder base, to farm or look)."""
        found, self._upgrade_report = self._upgrade_report, None
        visiting = self._wake_visit == "home"
        if not self._wake_on() or (found is None and not visiting):
            return False
        self._wake_visit = None
        if not self.config.bot.read_village:
            self._wake_note("it needs the village data (Read the village data, under Advanced) for when "
                            "upgrades are done: farming on")
            return self.playing() != "home"
        report, started = found if found is not None else ({}, 0)
        wanted = {**self._home_slots_wanted(), **self._bb_slots_wanted()}

        def decide() -> tuple[str, float | None, list[str]]:
            free = {"builders": report.get("builders_left"), "lab": report.get("lab_free"), **self._bb_free()}
            spent = {**self._slots_left(wanted), **self._bb_spent()}
            what_, at_ = wakeup.decide(wanted, free, spent, wakeup.ends(self.village, self._now().timestamp()))
            return what_, at_, wakeup.needing(wanted, free, spent)

        if (started or self._bb_started) and self._fresh_village(now=True):  # (what was just started: busy now)
            self._bb_started = False
        what, at, needs = decide()
        if what != "farm" and not self._village_recent() and self._fresh_village():
            what, at, needs = decide()  # the time it closes until: from new data
        if what == "farm":
            u_cfg = self.config.upgrade
            if (not u_cfg.buildings and u_cfg.heroes and not started
                    and {"dark", "elixir"} <= self.full_storages()
                    and wakeup.ends(self.village, self._now().timestamp()).get("builders")):
                # Storages are already completely full for both hero resources and no hero started:
                # stop farming forever and pause until the soonest builder/hero finishes.
                log.info("Close between upgrades: hero-only mode has full dark & elixir with nothing startable; pausing")
                at_times = wakeup.ends(self.village, self._now().timestamp())["builders"]
                return self._close_or_pause_until(min(at_times))
            if {"builders", "lab"} & set(needs):
                self._wake_note("a builder or the laboratory is free: farming for the loot to start the next "
                                "upgrade")
                self._wake_visit = "home" if self.config.bot.mode == "auto" else None
                return False
            self._wake_note("a builder or the Star Laboratory may be free in the builder base: going there")
            self._wake_visit = "builder"
            return self.playing() != "home"
        if not self._village_recent() or self._bb_started:
            self._wake_note("couldn't read the village data for when the upgrades are done: farming on")
            return self.playing() != "home"
        ends = wakeup.ends(self.village, self._now().timestamp())
        unknown = [s for s in ("bb_builders", "bb_lab") if wanted[s] and not ends[s] and not self._bb_spent().get(s)]
        if what == "stop" and unknown:
            self._wake_note("the builder base's upgrades are under way, but the village data doesn't say when "
                            "they're done: farming on")
            return self.playing() != "home"
        if what == "stop":
            self._wake_note("nothing is being upgraded and nothing is left to start: farming on")
            return self.playing() != "home"
        return self._close_or_pause_until(at)

    def _close_or_pause_until(self, at: float) -> bool:
        """Every slot the upgrades may use is busy until ``at`` (seconds since 1970): close the
        game, and COCFARM until Windows opens it again, or (sooner than wakeup.SOON, or that not
        set) wait it out here. True: the round ends here."""
        self._wake_said = None
        if self._switch_while_busy(at):
            return True  # (another account on this emulator farms meanwhile)
        mine, at = at, self._first_free(at)
        if at < mine:
            log.info("Switch accounts: every account on this emulator is busy or full: the next is free at %s",
                     f"{datetime.fromtimestamp(at) + wakeup.AFTER:%a %H:%M}")
        return self._leave_until(at)

    def _leave_until(self, at: float) -> bool:
        """Close the game until ``at`` (seconds since 1970), and COCFARM till
        Windows opens it again, or (sooner than wakeup.SOON, or that not set)
        wait it out here. True: the round ends here."""
        now = self._now()
        back = datetime.fromtimestamp(at) + wakeup.AFTER
        try:
            self.game.device.stop_app(self.config.device.package)
        except DeviceError as stop:
            log.info("Couldn't close the game: %s", stop)
        self._left_selected = self._left_zoomed_in = False  # (the game opens afresh)
        closes = self.config.upgrade.wake_up and self._schedule_wake is not None  # (else: paused, COCFARM open)
        if back - now >= wakeup.SOON and closes and self._schedule_wake(back):
            self.left_until = back
            log.info("Close between upgrades: every builder and laboratory is busy: closing until %s",
                     f"{back:%a %H:%M}")
            self.notifier.send("Closed until the next upgrade", "Every builder (and laboratory) is busy, so "
                               f"COCFARM closed. Windows opens it again at {back:%a %H:%M} for the next upgrade.",
                               "on_stopped", "info")
            self.status(f"Closed until {back:%a %H:%M}: Windows opens COCFARM for the next upgrade")
            return True
        if back - now >= wakeup.SOON and self.config.upgrade.wake_up:
            log.info("Close between upgrades: Windows wasn't set to open COCFARM: waiting with it open")
        log.info("Pause between upgrades: every builder and laboratory is busy (or has nothing left to start): "
                 "not attacking until %s, when the next upgrade is done", f"{back:%a %H:%M}")
        if not self.config.upgrade.wake_up:
            self.notifier.send("Paused until the next upgrade", f"Every builder (and laboratory) is busy, so the "
                               f"farm paused. It carries on at {back:%a %H:%M}, once the next upgrade is done.",
                               "on_stopped", "info")
        self.status(f"Every builder busy: paused until the next upgrade at {back:%a %H:%M}")
        self._wait_offline(max((back - now).total_seconds(), 0))
        self.checkpoint()
        return True

    def _upgrade_start_amounts(self) -> dict[str, int]:
        """The amounts set for upgrades to start at (resource -> amount),
        less dark elixir before the account has it."""
        u = self.config.upgrade
        starts = {"gold": u.start_gold, "elixir": u.start_elixir, "dark": u.start_dark}
        return {k: v for k, v in starts.items() if v > 0 and not (k == "dark" and "dark" in self.locked())}

    def _upgrade_amounts_reached(self) -> set[str]:
        """The resources holding at least the amount set for upgrades to
        start at (the storages' sizes needn't be known)."""
        starts = self._upgrade_start_amounts()
        if not starts:
            return set()
        loot = self.read_resources()
        return set() if loot is None else {k for k, v in starts.items() if getattr(loot, k) >= v}

    def _why_no_upgrades(self) -> None:
        """Say why no upgrade starts this round (they wait for a full
        storage, or the amount set): how full each is and the amounts set,
        or that the sizes aren't known yet, and when walls are what keeps
        them from filling."""
        maxes = self._storage_sizes("home")
        starts = self._upgrade_start_amounts()
        if not maxes and not starts:
            log.info("Upgrades: waiting to read how much the storages hold (from their \"Max\" box)")
            return
        loot = self.read_resources()
        if loot is None:
            return
        shares = ", ".join(f"{k} {min(getattr(loot, k) / most, 1):.0%}" for k, most in maxes.items() if most)
        amounts = ", ".join(f"{k} {getattr(loot, k):,} of {v:,}" for k, v in starts.items())
        walls = self.config.walls
        hint = ("; walls spend it down each round: turn on Walls → \"Only when storage is full\" to let it fill"
                if walls.enabled and not walls.only_when_full else "")
        if starts:
            log.info("Upgrades: they start once a storage is full or holds the amount set (%s)%s",
                     "; ".join(filter(None, (shares and f"full: {shares}", f"amounts: {amounts}"))), hint)
        else:
            log.info("Upgrades: they start once a storage is full (%s)%s", shares, hint)

    def playing(self) -> str:
        """The village being farmed: "home" or "builder" (mode "auto" starts
        at home and moves to the builder base once the storages are full)."""
        mode = self.config.bot.mode
        if self._games_building():
            return "builder"  # a Clan Games Builder Base challenge going
        village = (self.auto_village or self.config.bot.auto_first) if mode == "auto" else mode
        if self._wake_visit and mode != "home" and self._wake_on():
            village = self._wake_visit  # (Close between upgrades: to read the village data, or for loot)
        if village == "builder" and self._not_yet("builder_base", "the Builder Base (farming the home village)"):
            return "home"
        if village == "builder" and mode == "auto" and (self._no_boat or self._extra_off("builder")):
            return "home"
        return village

    def cycle(self) -> bool:
        """One round: look after the village, then (unless told not to)
        find a base and attack it. Returns True if an attack happened."""
        cfg = self.config
        self.game.habits = cfg.human.active()  # a profile switched in may differ
        self.game.during_wait = None  # (a battle that failed part way: no more looks for its reward popups)
        self._closed_for = None  # playing: whatever it was closed for is over
        self._tire()
        self.ensure_game_running()
        self._mend_pinch()
        if self._check_account_first():
            return self.cycle()  # with that account's settings
        if self.playing() == "builder":
            return self.builder_cycle()
        where = screens.settle(self.game)  # deal with chests, rewards, results, popups...
        if where in (screens.Screen.HOME, screens.Screen.BUILDER) and self.check_account():
            return self.cycle()  # with that account's settings (which may farm the other village)
        if self.reread_switch_list.is_set():
            self._forget_switch_list()
        if where is screens.Screen.HOME and not self._switch_list_read and self._switching():
            self._read_switch_list()
        if where is screens.Screen.HOME and self._switch_back_when_free():
            return False  # (the next round farms that account)
        if where is screens.Screen.BUILDER:
            # The game can open in the builder base (it opens where it was left).
            self.status("Sailing to the home village")
            if not builder.go_to_home_village(self.game):
                raise builder.BuilderError("couldn't sail back to the home village")
        self._look_after_update(home=where in (screens.Screen.HOME, screens.Screen.BUILDER))
        self._upgrade_idle, self._round_walls = False, 0
        self.maintain_village()
        if self._games_building():  # a Clan Games Builder Base challenge just started: its battles are there
            self._no_battle()
            return self.builder_cycle()
        self._mend_pinch()  # (the village's zoom-out after the last battle is where it shows)
        if self._leave_for_upgrades():
            return False
        self._extra(self.war_attacks)  # before farming: the clan's war comes first
        self._extra(self.ranked_attacks)  # ...then the day's ranked attacks
        before = self.read_resources()
        if self._rest_for_town_hall(before):
            return False
        # Attacking off (donating, collecting): full storages or a target reached
        # don't end the run; it goes on until stopped by hand (or the schedule).
        waiting = cfg.search.maintain_only
        stops = cfg.bot.stop_when_full or any((cfg.bot.stop_at_gold, cfg.bot.stop_at_elixir, cfg.bot.stop_at_dark))
        if waiting and stops and not self._said_no_stops:
            self._said_no_stops = True
            log.info("Attack bases is off: full storages and resource targets (When these storages are full, When "
                     "you have this much) don't stop the bot",
                     extra=diag.links(("Attack bases", "search.maintain_only"),
                                      ("When these storages are full", "bot.stop_when_full"),
                                      ("When you have this much", "bot.stop_at_gold")))
        wanted = [] if waiting else cfg.bot.stop_when_full
        if "dark" in wanted and self._not_yet("dark", "waiting for a full dark elixir storage"):
            wanted = [k for k in wanted if k != "dark"]  # (there's none to fill yet)
        if wanted and set(wanted) <= self.full_storages(loot=before):
            return self._stop_storage_full(wanted)
        if self.resting_full:
            self.resting_full = False
            log.info("Room in the storages again: attacking again")
        reached = [] if waiting else targets_reached(cfg.bot, before)
        if reached:
            self._no_battle()
            if self._switch_when_full():
                return False
            self.storage_full = True  # (as good as full: the run ends here)
            names = {"gold": "gold", "elixir": "elixir", "dark": "dark elixir"}
            text = ", ".join(f"{getattr(before, k):,} {names[k]}" for k in reached)
            log.info("Resource target reached (%s): stopping", text)
            self.notifier.send("Target reached", f"You have {text}, so the bot stopped.", "on_storage_full", "good",
                               attacks=self.attacks, loot=self.gained, fields=self.session_fields())
            self.status(f"Stopped: target reached ({text})")
            return False
        if cfg.search.maintain_only:
            self._no_battle()
            return False
        least = cfg.storage.keep("home", {"gold": cfg.search.min_own_gold_share}).get("gold", 0)
        if least:
            gold = before.gold if before else search.own_gold(self.game, cfg.regions)
            if gold is not None and gold < least:
                self.status(f"Saving up: {gold:,} gold is below {least:,}")
                log.info("Not searching: %s gold is below %s", f"{gold:,}", f"{least:,}")
                self._no_battle()
                return False
        self.checkpoint()
        bonus = self._star_bonus_due()  # (read on the village: the battle menu covers the strip)
        star_recipe = " ".join(getattr(cfg.attack, "star_bonus_recipe", "").split())
        if bonus is not None and star_recipe and star_recipe != self._recipe_done:
            if recipes.use_recipe(self.game, star_recipe):
                self._recipe_done = star_recipe
        self.game.ledger.begin("home", "search")
        self.status("Searching for a base")
        boosts = cfg.attack.super_troops and not self._not_yet("super_troops", "super troop boosts")
        boosted = search.start_search(self.game, boosts, before.dark if before else None)
        self.session["super troops"] += boosted
        if boosted and before is not None:
            # What the boosts cost isn't the battle's: it's counted from after them.
            before = replace(before, dark=before.dark - boosted * super_troops.BOOST_PRICE)
        too_high = unreachable_minimums({k: getattr(cfg.search, f"min_{k}") for k in ("gold", "elixir", "dark")})
        if too_high and too_high != self._warned_minimums:
            for k, v in too_high.items():
                log.warning("Search minimums: %s", unreachable_note(k, v, cfg.search.match_any))
        self._warned_minimums = too_high
        wants = cfg.search
        if wants.min_dark and self._not_yet("dark", "the dark elixir minimum (no base offers any yet)"):
            wants = replace(wants, min_dark=0)
        if cfg.attack.objective == "farming" and cfg.attack.league_bonus and bonus is None:
            # League bonus farming: the bonus is the loot, whatever the base holds; every base is attacked.
            wants = wants.scaled(0)
        seen = self.searched
        need_dead = bool(getattr(wants, "dead_base_only", False) or getattr(wants, "dead_min_total", 0))
        target = search.search(self.game, wants, cfg.regions, self._base_seen, zoom_out=self._left_zoomed_in,
                               look=self.game.uses("look_at_bases"), near=self.game.uses("near_misses"),
                               judge=self._loot_reach,
                               dead_judge=self._is_dead_base if need_dead else None)
        if bonus is not None and star_recipe:
            self._recipe_done = ""  # restore normal farming recipe on next visit home
        self._left_zoomed_in = False
        self.game.ledger.begin("home", "battle")
        self.status("Attacking")
        self._pending = AttackRecord(self._now(), target, before, searches=self.searched - seen,
                                     account=self.config.profiles.active)
        self.game.last_result = None  # (this battle's own, once its result screen is read)
        # (Its note is caught right after Return Home, and read once home.)
        self.game.note_wanted, self.game.games_note = bool(self.config.clan_games.enabled and self._games_going), None
        self._pending.taken = attack.attack(self.game, cfg, target, room=self._room(before, wanted),
                                            for_stars=bonus is not None or self._fight_for_games(),
                                            push=False,  # (fought to its end; the sides stay the army's)
                                            village=self.village)
        fought = getattr(self.game, "last_result", None)
        if fought is not None:
            self._pending.stars, self._pending.damage = fought.stars, fought.damage
        self._left_selected = False  # the battle dropped it
        self.attacks += 1
        self.attacks_today += 1
        self._since_break += 1
        log.info("Attack #%d done", self.attacks)
        # Read the gain as soon as we're home, so the last attack of a run
        # is logged with it too.
        if self._home_after_battle():
            self._games_note()  # (it shows for a few seconds only)
            claimed = self._star_bonus_window()
            village.clear_popups(self.game)
            after = self._settled_resources() if claimed else self.read_resources()
            if after is not None:  # otherwise the next round's reading settles it
                self._settle_attack(after)
        self._ai_suggest()
        self.status(f"Attack {self.attacks} done")
        return True

    def _stop_storage_full(self, wanted: list[str]) -> bool:
        """The ``wanted`` storages are full: on to the builder base (mode "auto"), or the run
        stops. False: no attack this round."""
        cfg = self.config
        self._no_battle()
        if cfg.bot.mode == "auto" and "builder_base" not in self.locked() and not self._no_boat:
            self._village_full("home")  # on to the builder base (both full: kept on, resting at home)
            return False
        if self._switch_when_full():
            return False
        if cfg.bot.keep_on_when_full:
            self.rest_full(", ".join(wanted))
            return False
        self.storage_full = True
        log.info("Storage full (%s): stopping", ", ".join(wanted))
        full = {"gold": "gold", "elixir": "elixir", "dark": "dark elixir"}
        self.notifier.send("Storage full", f"Your {' and '.join(full.get(w, w) for w in wanted)} storage"
                           f"{'s are' if len(wanted) > 1 else ' is'} full, so the bot stopped.",
                           "on_storage_full", "good", attacks=self.attacks, loot=self.gained,
                           fields=self.session_fields())
        self.status(f"Stopped: storage full ({', '.join(wanted)})")
        return False

    def _switching(self) -> bool:
        """Switch accounts when full is on (the Farms page: every farm's), and
        the window tells accounts apart (profiles)."""
        return self._on_account is not None and instances.switching()

    def _forget_switch_list(self) -> None:
        """Read again (Farms page): what this run knew of the emulator's
        accounts is dropped (an account may have been added to its game),
        so the list is read at the next Home and switching tries anew."""
        self.reread_switch_list.clear()
        log.info("Switch accounts: reading this emulator's accounts again")
        self._switch_list_read = False
        self._switch_list_tries = 0
        self._switch_accounts = None
        self._switch_none_at = None
        self._switch_dead.clear()

    def _read_switch_list(self) -> None:
        """Once a run, switching on: which accounts this emulator's game holds
        (its Switch ID list), for the Farms page and to know if it can switch."""
        self._switch_list_read = True
        cards = switch_account.read_list(self.game)
        # Not read (tried again next round, once; nothing kept): the list didn't
        # open, or a card's names were missed. The account playing is always
        # in it, and an account's card has three lines (names, Town Hall).
        if not cards or any(len(c.lines) < 3 for c in cards):
            log.info("Switch accounts: the list of accounts wasn't read%s",
                     f" ({len(cards)} card(s), not all read)" if cards else "")
            self._switch_list_read = self._switch_list_tries >= 1
            self._switch_list_tries += 1
            return
        names = [c.village for c in cards]
        log.info("Switch accounts: this emulator holds %d account(s)%s", len(cards),
                 f" ({', '.join(names)})" if names else "")
        if self._on_switch_list is not None:
            self._on_switch_list(names, True, set(self._full_accounts))
        self._switch_accounts = len(cards)  # (the window keeps the names: in the farm's settings)

    def _linked(self, key: str) -> str | None:
        """The profile the Supercell ID ``key`` loaded on an earlier switch."""
        try:
            return self._supercell_ids.get(key) if self._supercell_ids is not None else None
        except OSError:
            return None

    def _busy_now(self) -> set[str]:
        """The accounts left with every builder busy that still are."""
        now = self._now().timestamp()
        return {name for name, at in self._busy_until.items() if at > now}

    def _switch_while_busy(self, at: float) -> bool:
        """Close/pause between upgrades with switching on: every builder of
        this account is busy until ``at``, so another account on this
        emulator (not full, not busy, nor another farm's) is farmed
        meanwhile. True if it now plays another account."""
        if not self._switching():
            return False
        if self._account:
            self._busy_until[self._account] = at
        return self._switch_when_full(busy=True)

    def _first_free(self, at: float) -> float:
        """When the first account on this emulator is free again: this one's
        ``at``, or sooner another busy one's (switching on)."""
        if not self._switching():
            return at
        now = self._now().timestamp()
        others = [t for name, t in self._busy_until.items() if name != self._account and t > now]
        return min([at, *others])

    def _switch_when_full(self, busy: bool = False) -> bool:
        """Switch accounts when full: this account is full (``busy``: its
        builders are all busy), so the game is signed in to the next account
        of its Switch ID list that is neither (nor played by another farm),
        and its profile put in place. True if it now plays another account
        (this round ends; the next farms it)."""
        if not self._switching():
            return False
        if self._switch_accounts is not None and self._switch_accounts < 2:
            return False  # (one account on this emulator: nothing to switch to)
        if self._switch_none_at is not None:
            if self.game.clock() - self._switch_none_at >= SWITCH_AGAIN:
                self._switch_none_at = None
                self._full_accounts.clear()
                self._switch_dead.clear()
            elif not busy:  # (busy: a wait follows anyway, and a busy account may be free again)
                return False  # (every account was full a moment ago: not every round)
        if self._account and not busy:
            self._full_accounts.add(self._account)
        out = self._full_accounts | self._busy_now() | ({self._account} if self._account else set())

        def avoid(card: switch_account.Card) -> bool:
            if card.key in self._switch_dead:
                return True
            led = self._switch_led.get(card.key) or self._linked(card.key)
            if led is not None and (led in out or instances.account_taken(led)):
                return True
            if any(card.names(name) for name in out):
                return True
            return any(instances.account_taken(line) for line in card.lines)

        first = was = self._account
        for _ in range(SWITCH_TRIES):
            self.status("Every builder busy: switching accounts" if busy else "Account full: switching accounts")
            cards: list[switch_account.Card] = []
            card = switch_account.switch(self.game, avoid, cards)
            if cards and self._on_switch_list is not None:  # (a card with a line missed: its name unsure)
                read = [c for c in cards if len(c.lines) >= 3]
                whole = card is None and len(read) == len(cards)  # (the list read to its end, every card)
                self._on_switch_list([c.village for c in read], whole, set(self._full_accounts))
            if card is None:
                break
            self.game.wait(SWITCH_LOAD_WAIT)
            self._home_fresh = True  # (the game loaded again)
            screens.settle(self.game)
            self.game.refresh()  # (the village as it is now: its name)
            self.check_account()
            self._switch_led[card.key] = self._account
            if self._account and self._account != was and self._supercell_ids is not None:
                # (known next run too; the same account as before may be its name not read)
                try:
                    self._supercell_ids.link(card.key, self._account)
                except OSError:
                    log.debug("Switch account: couldn't keep %s's Supercell ID", self._account)
            if self._account != was and self._account not in out:
                why = "has every builder busy" if busy else "is full"
                log.info("Account %s %s: now farming %s", first, why, self._account)
                self.notifier.send("Switching accounts", f"{first}'s " + (
                    "builders are all busy" if busy else "storages are full") + f". Now farming {self._account}.",
                                   "on_storage_full", "info", attacks=self.attacks, loot=self.gained)
                return True
            # The same account again, or a full one: that card isn't tapped again. A busy one's
            # card is passed over by where it led (``_switch_led``), only till it's free.
            if self._account == was or self._account in self._full_accounts:
                self._switch_dead.add(card.key)
            was = self._account
        log.info("Switch accounts: no other account to farm (every one is full, busy or another farm's)")
        free = self._first_free(float("inf"))
        if not busy and free != float("inf"):
            # Full, with another account's builders busy only a while: waited out, then switched to.
            log.info("Switch accounts: %s is full; the next account is free at %s", first,
                     f"{datetime.fromtimestamp(free) + wakeup.AFTER:%a %H:%M}")
            return self._leave_until(free)
        self._switch_none_at = self.game.clock()
        return False

    def _switch_back_when_free(self) -> bool:
        """Switching on: an account left with every builder busy is free again
        (its upgrade done), so the game is signed in to it (the account
        playing farms again when that one's are busy or it's full). True if
        it now plays another account."""
        if not self._busy_until or not self._switching():
            return False
        now = self._now().timestamp()
        due = sorted((t, name) for name, t in self._busy_until.items() if t <= now)
        for _, name in due:
            del self._busy_until[name]
        due = [name for _, name in due if name != self._account and name not in self._full_accounts
               and not instances.account_taken(name)]
        if not due:
            return False
        want = due[0]

        def avoid(card: switch_account.Card) -> bool:
            led = self._switch_led.get(card.key) or self._linked(card.key)
            return not (led == want or card.names(want))

        log.info("Switch accounts: %s's upgrade is done: going back to it", want)
        self.status(f"{want}'s builder is free: switching accounts")
        card = switch_account.switch(self.game, avoid)
        if card is None:
            log.info("Switch accounts: %s's card wasn't found in the list: farming on with %s", want, self._account)
            return False
        was = self._account
        self.game.wait(SWITCH_LOAD_WAIT)
        self._home_fresh = True
        screens.settle(self.game)
        self.game.refresh()
        self.check_account()
        self._switch_led[card.key] = self._account
        if self._account == was:
            return False
        self.notifier.send("Switching accounts", f"{want}'s upgrade is done. Now farming {self._account}.",
                           "on_storage_full", "info", attacks=self.attacks, loot=self.gained)
        return True

    def rest_full(self, what: str) -> None:
        """bot.keep_on_when_full: the storages are full (``what``), so no
        attacks; donating, collecting and upgrades go on. Said once."""
        if self.resting_full:
            return
        self.resting_full = True
        log.info("Storage full (%s): not attacking; donating, collecting and upgrades go on", what)
        self.notifier.send("Storage full", f"Storage full ({what}): the bot stopped attacking and goes on "
                           "donating, collecting and upgrading. It attacks again once there's room.",
                           "on_storage_full", "good", attacks=self.attacks, loot=self.gained,
                           fields=self.session_fields())
        self.status(f"Storage full ({what}): not attacking, the rest goes on")

    def _ai_suggest(self) -> None:
        """Every ai.suggest_every attacks: the AI asked what to do next
        (``farmbot/aiadvice.py``), off this thread; nothing waits for it."""
        cfg = self.config.ai
        if not (cfg.enabled and self._adviser.due(cfg.suggest_every, self.attacks)):
            return
        try:
            state = self._ai_state()
        except Exception as exc:
            log.info("No AI suggestion: %s", exc)
            return
        self._adviser.ask_now(cfg.ollama_url, cfg.model, state, self.attacks)

    def _assign_helpers_due(self) -> None:
        """Assign idle Builder's Apprentice / Lab Assistant even while storages fill."""
        from farmbot.tasks import build_list, helpers
        from farmbot.tasks.village import close_all_windows

        u = self.config.upgrade
        if not (u.apprentice or u.lab_assistant):
            return
        now_clock = self.game.clock()
        if now_clock - self._helpers_checked_at < 900.0:
            return
        now_ts = self._now().timestamp()
        want_app = u.apprentice
        want_lab = u.lab_assistant and "research" not in self.locked()
        if self.village is not None:
            want_app = want_app and townhall.apprentice_job(
                self.village, now_ts, helper=townhall.BUILDERS_APPRENTICE) is not None
            want_lab = want_lab and townhall.apprentice_job(
                self.village, now_ts, ids={*gamedata.TROOPS, *gamedata.SPELLS},
                helper=townhall.LAB_ASSISTANT) is not None
            if not (want_app or want_lab):
                return
        self._helpers_checked_at = now_clock
        need_app = want_app and all(self.game.has(n) for n in helpers.needed(helpers.APPRENTICE))
        need_lab = want_lab and all(self.game.has(n) for n in helpers.needed(helpers.LAB_ASSISTANT))
        if not (need_app or need_lab):
            return
        if not upgrade._open_list(self.game):
            return
        try:
            if need_app:
                build_list.open_tab(self.game, helpers.APPRENTICE.tab, build_list.HOME)
                helpers.assign_helper(self.game, helpers.APPRENTICE)
            if need_lab:
                build_list.open_tab(self.game, helpers.LAB_ASSISTANT.tab, build_list.HOME)
                helpers.assign_helper(self.game, helpers.LAB_ASSISTANT)
        finally:
            close_all_windows(self.game)

    def _ai_state(self) -> str:
        """How things stand, for the AI (numbers and settings only)."""
        from farmbot import advice, aiadvice

        cfg = self.config
        try:
            rows = history.read_all(instances.resolve(cfg, cfg.bot.history))
        except OSError:
            rows = []
        account = cfg.profiles.active
        recent = [r for r in rows if not account or r.account == account][-aiadvice.RECENT:]
        v = self.village
        now = self._now()
        free_in = advice.builder_free_in(v, now.timestamp())
        busy = None
        if v is not None and v.builders:
            busy = (min(v.builders, advice.builders_busy(v, now.timestamp())), v.builders)
        s = cfg.search
        settings = {
            "search minimums": f"gold {s.min_gold:,}, elixir {s.min_elixir:,}, dark {s.min_dark:,}",
            "searches at most": s.max_searches,
            "upgrades": "on" if cfg.upgrade.enabled else "off",
            "walls": "on" if cfg.walls.enabled else "off",
            "breaks": (f"every {cfg.schedule.break_every_min}-{cfg.schedule.break_every_max} "
                       f"{'attacks' if cfg.schedule.break_by == 'attacks' else 'min of play'}"
                       if cfg.schedule.breaks else "off"),
        }
        return aiadvice.describe(now, self.resources, cfg.storage.of("home"), busy, free_in, recent,
                                 self.attacks, self.attacks_today, self._daily_limit, self._since_break, settings)

    def _star_bonus_window(self) -> bool:
        """Whether the Star Bonus window opened over the village after a
        battle: it does a moment after the village shows (its button "Claim"
        since November 2026, "Okay" before), so it's waited for a few
        seconds; not when the strip read before the battle says this battle
        couldn't complete the bonus (done already, or more stars short than
        a battle wins)."""
        before = self._bonus_before
        if before is not None and not before.within_reach:
            return False
        closes = [name for name in (T.STAR_BONUS_CLAIM, T.OKAY) if self.game.has(name)]
        deadline = self.game.clock() + STAR_BONUS_WAIT
        while closes and not any(self.game.find(name) for name in closes) and self.game.clock() < deadline:
            self.game.wait(STAR_BONUS_POLL, exact=True)
            self.game.refresh()
        return bool(closes) and any(self.game.find(name) for name in closes)

    def _home_after_battle(self, timeout: float = 20) -> bool:
        """Until the village shows after a battle, opening any event chest
        that comes up first (one can follow the result a moment after Return
        Home). True once the village shows. A few chests at most: a chest room
        that stays whatever is tapped (a window over it) is left to the next
        round, which deals with what's on screen."""
        deadline = self.game.clock() + timeout
        chests = 0
        while True:
            self.game.refresh()
            if self.game.find(T.BATTLE):
                return True
            if chests < HOME_CHESTS and village.in_chest_room(self.game) and village.open_event_chests(self.game):
                chests += 1
                continue
            if self.game.clock() >= deadline:
                return False
            self.game.wait(HOME_POLL, exact=True)

    def _save_error_screen(self) -> None:
        """Keep what the bot was looking at when a round failed, for debugging."""
        folder, screen = self.config.bot.error_screens, self.game.screen
        if not folder or screen is None:
            return

        path = instances.resolve(self.config, folder) / f"{self._now():%Y%m%d-%H%M%S}.png"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            old = sorted(path.parent.glob("[0-9]" * 8 + "-" + "[0-9]" * 6 + ".png"))  # only the bot's own
            for stale in old[:max(0, len(old) - ERROR_SCREENS_KEPT + 1)]:
                stale.unlink()
            imagefile.write(str(path), screen)
            log.info("Saved the screen to %s", path)
        except OSError as exc:
            log.warning("Could not save %s: %s", path, exc)

    def run(self) -> None:
        """Plays until Stop, or ``max_attacks``: rounds of village jobs and
        attacks, with the schedule's pauses and breaks in between. A failed
        round is counted and the game restarted."""
        limit = self.config.bot.max_attacks
        self._session_start = self._now()
        language.warn_once(self.game.device)
        self._check_display()
        self._log_device()
        self._break_now()  # (breaks by minutes of play: counted from Start)
        try:
            while not limit or self.attacks < limit:
                self.checkpoint()
                reason = self.pause_reason()
                if reason:
                    self.status(f"Paused: {reason}")
                    self.game.habits = self.config.human.active()
                    self._go_offline(reason.split(" (")[0].split(" at ")[0])
                    self._fresh_at = None  # fresh when it plays again
                    self._break_at = None  # (minutes of play counted afresh)
                    self._was_paused = True
                    self._wait_offline(IDLE_WAIT)
                    continue
                if self._was_paused:  # back from the schedule's pause: as from a break
                    self._was_paused = False
                    self._collect_back = self.config.bot.collect_after_break
                attacked = False
                builder_extra = self.config.bot.mode == "auto" and self.playing() == "builder"
                try:
                    attacked = self.cycle()
                    self._deploy_alert()
                    self._progress_update()
                    self.errors = 0
                    if self._maintenance_since is not None:
                        log.info("The maintenance break is over: farming again")
                        self.notifier.send("Back after the maintenance break", "The game opened again, so the "
                                           "farm carries on.", "on_stopped", "good")
                        self._maintenance_since = None
                    if builder_extra:
                        self._extra_fails["builder"] = 0
                    if self.storage_full or self.left_until is not None:
                        break
                    if self._hand_off is not None and not (limit and self.attacks >= limit):
                        self._hand_off(0)  # a farm waiting for an emulator slot gets its turn
                except Stopped:
                    raise
                except AccountPending:
                    self.status("Waiting for a clear account name")
                    self.game.wait(NAME_REREAD_WAIT)
                    continue
                except search.GameRefreshed as exc:  # the game reloaded itself for new content: search again
                    log.info("%s; searching again", exc)
                    continue
                except search.SearchBlocked as exc:  # a battle left midway: closing the game a while clears it
                    self._wait_out_blocked(exc)
                except screens.MaintenanceBreak as exc:  # over in an hour or so: waited out
                    self._wait_out_maintenance(exc)
                    continue
                except (screens.NotLoggedIn, SameAccount, GameNotInstalled,
                        builder.DeploymentCountError) as exc:  # restarting won't help
                    log.error("%s: stopping", exc)
                    self._save_error_screen()
                    raise
                except Exception as exc:  # keep farming through recoverable failures
                    if builder_extra and not isinstance(exc, DeviceError):
                        # Mode "auto": the builder base is an extra, the home village goes on.
                        self._extra_failed("builder", exc)
                        self.errors = 0
                        self.notifier.alert("round_failed", "A builder base round failed: restarting the game",
                                            f"**{type(exc).__name__}**\n```{str(exc)[:900]}```\nThe home "
                                            "village carries on.", "on_critical_error", "error",
                                            attacks=self.attacks)
                        try:
                            self.recover()
                        except (Stopped, GaveUp, GameNotInstalled):
                            raise
                        except Exception as again:
                            log.error("Recovery failed: %s", diag.failure(again))
                        self._rest_after_round(max(self.config.bot.loop_delay, IDLE_WAIT))
                        continue
                    self._round_failed(exc)
                self.take_break()
                self.status("Waiting")
                rest = self.config.bot.loop_delay if attacked else max(self.config.bot.loop_delay, IDLE_WAIT)
                self._rest_after_round(self._idle_wait(rest))
                self._round_over(attacked)
        except Stopped:
            log.info("Stopped")
        except Exception as exc:
            from farmbot.friendly import explain

            problem = explain(str(exc))
            title, text = "Stopped by a problem", f"**{problem.title}**\n{problem.why}\n```{str(exc)[:900]}```"
            summary = dict(attacks=self.attacks, loot=self.gained, fields=self.session_fields())
            if self.config.notify.on_stopped:  # as always: every stop
                self.notifier.send(title, text, "on_stopped", "error", **summary)
            else:  # the alert alone: limited, as the window may start the farm again and again
                self.notifier.alert("stopped", title, text, "on_critical_error", "error",
                                    attacks=self.attacks, loot=self.gained, fields=self.session_fields())
            raise
        self._settle_attack(None)
        if self.playing() == "builder" and self.config.builder.return_home_after and self.left_until is None:
            try:
                builder.go_to_home_village(self.game)
            except Exception as exc:  # the bot is stopping anyway
                log.info("Couldn't sail home: %s", exc)
        if not self.storage_full and self.left_until is None:
            self.status(f"Stopped: all {limit} attacks played" if limit and self.attacks >= limit else "Stopped")
        log.info("Finished after %d attack(s)", self.attacks)
        if not self.storage_full and self.left_until is None:
            g = self.gained
            self.notifier.send("Bot stopped", f"Finished after {self.attacks:,} "
                               f"attack{'' if self.attacks == 1 else 's'}.", "on_stopped", "summary",
                               attacks=self.attacks, loot=g, fields=self.session_fields())

    def _round_failed(self, exc: Exception) -> None:
        """A round failed (not one to stop on): counted, its screen kept, and the game restarted.
        Raises :class:`RoundsFailed` after MAX_CONSECUTIVE_ERRORS in a row."""
        if self._update_game(self.config.device.package):
            # The game's update window, over the village since the round began (it opened after
            # the start's look): what the round's taps hit. Updated, the game is started again.
            log.warning("A round failed under the game's update window (%s): updated it instead of restarting",
                        diag.failure(exc))
            return
        dev = getattr(self.game, "device", None)
        if callable(getattr(dev, "stop_stream", None)):
            dev.stop_stream()
        self.errors += 1
        log.error("Cycle failed (%d in a row): %s [%s]", self.errors, diag.failure(exc),
                  self._diagnostics())
        diag.traceback_to_file(log, exc, "the round")
        self._save_error_screen()
        self._deploy_alert()  # a battle that failed after its army was refused
        if self.errors >= MAX_CONSECUTIVE_ERRORS:
            raise RoundsFailed(f"{self.errors} rounds in a row failed, though the game was restarted "
                               f"after each: {exc}") from exc
        self.notifier.alert("round_failed", "A round failed: restarting the game",
                            f"**{type(exc).__name__}**\n```{str(exc)[:900]}```\nFailure {self.errors} "
                            f"of {MAX_CONSECUTIVE_ERRORS} in a row before the bot stops.",
                            "on_critical_error", "error", attacks=self.attacks)
        self.status("Restarting the game")
        try:
            self.recover()
        except (Stopped, GaveUp, GameNotInstalled):  # GaveUp: the emulator was started 3 times, never answering
            raise
        except Exception as error:  # the next round tries again
            log.error("Recovery failed: %s", diag.failure(error))
