"""The ``Game`` facade: screenshot → find templates → tap."""

from __future__ import annotations

import logging
import math
import os
import random
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable

import cv2
import numpy as np

from farmbot import human
from farmbot.device import Device
from farmbot.timings import Ledger
from farmbot.geometry import Rect
from farmbot.text import TextStyle
from farmbot.vision import Match, Vision, _resized, _scale_pool, _score, best_scale, match_template

log = logging.getLogger(__name__)

# Screens are scaled to this height before any matching, so templates and
# coordinates (all taken at this height) work on any device resolution.
REFERENCE_HEIGHT = 920


# The game draws its buttons bigger on some screens than on the one the
# templates came from (about 1.2x on a 16:9 BlueStacks window). Screens are
# scaled to ``REFERENCE_HEIGHT / ui_scale`` so the buttons come out the size
# of the templates; the UI is anchored to the screen edges, so edge-relative
# coordinates still line up.
UI_SCALES = [round(0.6 + 0.05 * i, 2) for i in range(19)]  # 0.6 .. 1.5
WATCH_EVERY = 0.5  # s: in battle, how often a longer wait looks for a reward popup
CALIBRATE_RETRY = 5.0  # seconds before an anchor that didn't give the UI scale is measured again
COARSE_MARGIN = 0.1  # how far below the threshold the half-size search may score and still be worth refining


def normalize(image: np.ndarray, height: int = REFERENCE_HEIGHT, ui_scale: float = 1.0) -> np.ndarray:
    """Scale a screenshot to the reference height every coordinate is given in."""
    h, w = image.shape[:2]
    if ui_scale > 0:
        height = round(height / ui_scale)
    if not height or h == height:
        return image
    interpolation = cv2.INTER_AREA if height < h else cv2.INTER_LINEAR
    return cv2.resize(image, (round(w * height / h), height), interpolation=interpolation)


def detect_ui_scale(image: np.ndarray, vision: Vision, names: list[str], threshold: float | None = None) -> float | None:
    """The UI scale at which any of ``names`` matches best on a raw screenshot,
    or ``None`` if none of them is on the screen at any scale."""
    threshold = vision.default_threshold if threshold is None else threshold
    screen = normalize(image)
    small = cv2.resize(screen, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    templates = [image_ for name in names if vision.library.has(name) for _, image_ in vision.library.get(name)]

    def score(scale: float, coarse: bool = False) -> float:
        area, factor = (small, scale / 2) if coarse else (screen, scale)
        best = 0.0
        for template in templates:
            t = cv2.resize(template, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA if coarse else cv2.INTER_LINEAR)
            if t.shape[0] <= area.shape[0] and t.shape[1] <= area.shape[1]:
                best = max(best, float(cv2.minMaxLoc(cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED))[1]))
        return best

    # Each size is its own match, and matchTemplate lets go of the GIL: tried side by side.
    pool = _scale_pool()
    coarse_score, coarse = max(zip(pool.map(lambda s: score(s, coarse=True), UI_SCALES), UI_SCALES))
    # Not even close at half size: the button isn't there, so skip the slow
    # full-size search. (On the real screenshots in tests/fixtures, a button
    # that is there scores 0.89 or more here, one that isn't 0.81 at most.)
    if coarse_score < threshold - COARSE_MARGIN:
        return None
    # The match falls off within a couple of hundredths, so finish in fine steps.
    sizes = [round(coarse + 0.01 * i, 2) for i in range(-4, 5)]
    scores = list(pool.map(score, sizes))
    fine = sizes[scores.index(max(scores))]  # the first of equal bests, as max() gives
    # Verify the way the bot will actually see it: the screen rescaled, templates as they are.
    rescaled = normalize(image, ui_scale=fine)
    found = any(match_template(rescaled, t, threshold) for t in templates)
    return fine if found else None


def normalize_screen(image: np.ndarray, vision: Vision, ui_scale: float = 0.0) -> np.ndarray:
    """``normalize`` with a configured UI scale, or one worked out from the
    buttons the bot uses when ``ui_scale`` is 0 (falling back to 1)."""
    if not ui_scale:
        ui_scale = detect_ui_scale(image, vision, ANCHORS) or 1.0
    return normalize(image, ui_scale=ui_scale)


class T:
    """Template names the bot expects under the template root.

    See ``templates/README.md`` for what to crop for each one.
    """

    # Getting into a battle: Battle → Find a Match → Attack! (army screen)
    BATTLE = "buttons/battle"  # directory: the button with its old and new icons
    FIND_MATCH = "buttons/find_match"
    ARMY_ATTACK = "buttons/attack"
    # A super troop that isn't boosted: "Activate" under its card on the army screen, the
    # "Boost?" window that opens, and that window's dark elixir button (never the Super Potion)
    SUPER_ACTIVATE = "buttons/super_activate"
    SUPER_BOOST_TITLE = "buttons/super_boost_title"
    SUPER_BOOST_DARK = "buttons/super_boost_dark"
    # Scouting / battle
    NEXT = "buttons/next"
    END_BATTLE = "buttons/end_battle"  # directory: "End Battle", or "Surrender" once units are out
    SURRENDER_OK = "buttons/okay"
    SPEED = "buttons/speed_1x"  # "1x" in the last minute of a home battle: tap for 4x
    SPEED_ON = "buttons/speed_4x"  # the same button once tapped: the battle plays at 4x (it matches "1x" closely)
    RETURN_HOME = "buttons/return_home"  # directory: "Return Home", or "Claim Reward" after a star bonus
    EVENT_CHEST = "buttons/event_chest"  # chest room shown after some battles during events
    # "Skip", bottom right of every chest room: the room's scenery changes with
    # the events (a hall with an arched window, a kitchen, ...), its Skip doesn't.
    CHEST_SKIP = "buttons/chest_skip"
    CHEST_TAP = "buttons/chest_tap"  # "Tap!" over a chest in a room without Skip (the Star Bonus chest, Nov 2026)
    CONTINUE = "buttons/continue"  # under the chest's reward
    PICK_REWARD = "buttons/pick_reward"  # "Pick a Reward!" banner over event reward cards
    # Home village (optional)
    CLOSE = "buttons/close"
    BUILD = "buttons/build"  # home village, bottom right: opens Buildings & Heroes
    GOBLIN = "buttons/goblin"  # over the builder/lab counter: the Goblin Builder/Researcher (gems)
    WALL_SUGGESTION = "buttons/wall_suggestion"  # "Wall x N" in that list
    TOWN_HALL_ROW = "buttons/town_hall_row"  # "Town Hall" in that list: left to the player if they want
    UPGRADE_LOCKED = "buttons/upgrade_locked"  # the title of the window a locked upgrade opens (the Town Hall's)
    FREE_ROW = "buttons/free_row"  # "FREE" on a row of that list: a new wall to put down
    # Over a new building being put down: the green tick (build it there) and red cross (don't).
    PLACE_OK = "buttons/place_ok"
    PLACE_CANCEL = "buttons/place_cancel"
    UPGRADE = "buttons/upgrade"  # under a selected building (gold and elixir versions look alike)
    UPGRADE_CONFIRM = "buttons/upgrade_confirm"  # "Confirm" in the upgrade window
    # The helpers (farmbot/tasks/helpers.py): beside Buildings & Heroes, a helper's bubble's word
    # "Available" (idle), and the Builder's Apprentice's face in his; his window's title; its rows'
    # Assign; the assign window's unticked "Keep assigned" box, and its Confirm (with his face).
    HELPER_AVAILABLE = "buttons/helper_available"
    APPRENTICE_FACE = "buttons/apprentice_face"
    APPRENTICE_TITLE = "buttons/apprentice_title"
    LAB_ASSISTANT_FACE = "buttons/lab_assistant_face"  # (beside Army Upgrades)
    LAB_ASSISTANT_TITLE = "buttons/lab_assistant_title"
    HELPER_ASSIGN = "buttons/helper_assign"
    HELPER_KEEP = "buttons/helper_keep"
    HELPER_CONFIRM = "buttons/helper_confirm"
    UPGRADE_MORE = "buttons/upgrade_more"  # under a selected wall: starts picking more of its level
    # then: the words "Add Wall" under the +10 button (left) and the +1 one (only +1
    # when fewer than ten walls of that level are left). The words, not the
    # buttons' wall pictures: those look different at every wall level.
    ADD_WALL = "buttons/add_wall"
    # The Buildings & Heroes list's filter menu (the slider button left of its
    # title). The buttons light up yellow when on; the resource and type
    # ones aren't used yet (for upgrading other things later).
    LIST_FILTER = "buttons/list_filter"
    SORT_COST_MAX = "buttons/filter/cost_max"  # "Max" of Cost Max: dearest first
    SORT_COST_MIN = "buttons/filter/cost_min"  # "Min" of Cost Min: cheapest first
    FILTER_GOLD = "buttons/filter/gold"
    FILTER_ELIXIR = "buttons/filter/elixir"
    FILTER_DARK = "buttons/filter/dark"
    FILTER_ARMY = "buttons/filter/army"
    FILTER_DEFENSE = "buttons/filter/defense"
    FILTER_HERO = "buttons/filter/hero"
    FILTER_RESOURCE = "buttons/filter/resource"
    FILTER_NEW = "buttons/filter/new"
    FILTER_PERMANENT = "buttons/filter/permanent"
    FILTER_TROOPS = "buttons/filter/troops"  # the Army Upgrades tab's types
    FILTER_SPELLS = "buttons/filter/spells"
    FILTER_SIEGE = "buttons/filter/siege"
    # A list row's price icon (right of the number).
    COST_GOLD = "buttons/cost/gold"
    COST_ELIXIR = "buttons/cost/elixir"
    COST_DARK = "buttons/cost/dark"
    # Builder base
    BB_HOME_BOAT = "builder/home_boat"  # home village, bottom left: sails to the builder base
    BB_BUILDER_BOAT = "builder/builder_boat"  # builder base, top right: sails back
    BB_BOAT_MARKER = "builder/boat_marker"  # home village, a scenery whose boat looks different: the pin above it
    BB_BATTLE = "builder/battle"  # builder base Battle (crossed axes)
    BB_FIND_NOW = "builder/find_now"
    BB_SEARCH_CANCEL = "builder/search_cancel"
    BB_ATTACK_COOLDOWN = "builder/attack_cooldown"
    BB_BATTLE_STARTS = "builder/battle_starts"  # "Battle starts in:" before the first troop
    BB_BATTLE_ENDS = "builder/battle_ends"  # "Battle ends in:" once it started
    BB_RETURN_HOME = "builder/return_home"  # builder battle result
    BB_OKAY = "builder/okay"  # Star Bonus window after a builder battle
    BB_CHANGE_HEROES = "builder/change_heroes"  # the hero picker that opens from the hero card's swap button
    BB_HERO_MACHINE = "builder/hero_machine"  # the Battle Machine's card art
    BB_HERO_COPTER = "builder/hero_copter"  # the Battle Copter's card art
    BB_SPEED = "builder/speed_1x"  # "1x" during a builder battle: tap for 4x
    BB_COLLECT_GOLD = "builder/collect_gold"  # bubbles over full builder base collectors
    BB_COLLECT_ELIXIR = "builder/collect_elixir"  # (the elixir cart's tag looks the same)
    BB_COLLECT_GEMS = "builder/collect_gems"  # the green gem over a full gem mine
    BB_CART_COLLECT = "builder/cart_collect"  # Collect in the Elixir Cart window
    BB_CLOCK_READY = "builder/clock_ready"  # the clock over the Clock Tower while its free boost is ready
    BB_CLOCK_FREE_BOOST = "builder/clock_free_boost"  # "Free Boost!" under the selected Clock Tower
    BB_FREE_BOOST_WINDOW = "builder/free_boost_window"  # title of the window it opens
    BB_FREE_BOOST_CONFIRM = "builder/free_boost_confirm"  # its green Boost (no price: free)
    BB_UPGRADE = "builder/upgrade"  # under a selected builder base building
    BB_UPGRADE_TITLE = "builder/upgrade_title"  # "Upgrade to level N?" window (price on a green button)
    BB_FILTER_GOLD = "builder/filter/gold"  # the Build list's filter menu, builder base resources
    BB_FILTER_ELIXIR = "builder/filter/elixir"
    BB_COST_GOLD = "builder/cost/gold"  # right of a builder base row's price
    BB_COST_ELIXIR = "builder/cost/elixir"
    LOOT_CART = "buttons/loot_cart"  # the "Collect" label over the loot cart
    LOOT_CART_COLLECT = "buttons/loot_cart_collect"  # the Collect button once it is selected
    CRAFT_STATION = "craft/station"  # directory: the Craft Event's anvil in the village (grass left out)
    CRAFT_EVENT = "craft/event"  # the Orders board's title, "Craft Event"
    CRAFT_ORDER = "craft/order"  # a free order's green Craft button: its word and arrow
    CRAFT_FULL = "craft/full"  # the red "!" by a full material's count on the board
    SNACK_BOX = "buttons/snack_box"  # the box left of Build: snacks and potions (a red number: some waiting)
    SNACK_USE = "buttons/snack_use"  # the green "Use" ribbon over a snack that can be used, in the box's strip
    SNACK_USE_WINDOW = "buttons/snack_use_window"  # the big green Use in a snack's window
    SNACK_CONFIRM_TITLE = "buttons/snack_confirm_title"  # "Use Magic Snack?": the game asking again after Use
    SNACK_CONFIRM_USE = "buttons/snack_confirm_use"  # the green Use beside Cancel under that question
    SEASON_PASS_BTN = "season_pass/button"  # directory: Silver/Gold Pass shield right of Battle
    SEASON_PASS_REWARDS = "season_pass/rewards_tab"  # the "Pass Rewards" tab header inside the Season Pass
    SEASON_PASS_CLAIM = "season_pass/claim"  # neon-green "Claim!" text mask over unlocked reward cards
    CASTLE_BADGE = "redact/castle_badge"  # your own Clan Castle's clan badge, village zoomed out (personal: kept out of git)
    CASTLE_LABEL = "buttons/castle_label"  # "Full!" or "Request" over the Clan Castle (the same in every clan)
    TREASURY = "buttons/treasury"  # under the selected Clan Castle
    TREASURY_TITLE = "buttons/treasury_title"  # the Treasury window's title
    TREASURY_COLLECT = "buttons/treasury_collect"  # its green Collect button
    TREASURY_CONFIRM = "buttons/treasury_confirm"  # "Collect Resources?", the question Collect asks
    TREASURY_OKAY = "buttons/treasury_okay"  # its green Okay
    GRAVESTONE = "collectors/gravestone"  # left by an attacker's troops: tapping one clears them all
    # Full-collector bubbles (one tap empties every collector of that kind)
    COLLECT_GOLD = "collectors/gold"
    COLLECT_ELIXIR = "collectors/elixir"
    COLLECT_DARK = "collectors/dark"
    TRY_AGAIN = "buttons/try_again"
    RELOAD = "buttons/reload"
    # "New Content: Builder needs a moment to add new game data to the village,
    # Chief. Choose Refresh to reload the game" (after Attack!, Nov 2026): its title and its Refresh
    NEW_CONTENT = "buttons/new_content"
    NEW_CONTENT_REFRESH = "buttons/new_content_refresh"
    LOGIN = "buttons/login"  # the game's start screen with no account logged in: "Log in with Supercell ID"
    RATE_TITLE = "buttons/rate_title"  # Google Play's "Rate Clash of Clans" dialog, over the game
    RATE_NEVER = "buttons/rate_never"  # its NEVER: it isn't asked again
    MAINTENANCE = "buttons/maintenance"  # the "Maintenance break" banner: the game can't be played meanwhile
    OKAY = "buttons/okay"
    STAR_BONUS_CLAIM = "buttons/star_bonus_claim"  # "Claim" on "Star Bonus received!" (Nov 2026; Okay before)
    DAILY_REWARD_CLAIM = "buttons/daily_reward_claim"  # "Claim" on "Daily Reward!" (Dec 2026: its X brings it back)
    REMOVE_ADS = "buttons/remove_ads"  # an ad's window, top right: its Okay opens the ad, its small X closes it
    # Clan (optional)
    REQUEST = "buttons/request"
    REQUEST_SEND = "buttons/request_send"
    OPEN_CHAT = "buttons/open_chat"
    CLOSE_CHAT = "buttons/close_chat"
    NO_CLAN = "buttons/no_clan"  # "Join A Clan" in the chat panel: not in a clan
    EDIT_ARMY = "buttons/edit_army"  # battle menu, bottom left: "Edit Army" (opens the army window)
    CASTLE_ROW = "buttons/castle_remove/castle_row"  # army window: the Clan Castle row's first icon (castle, troop)
    CASTLE_TRASH = "buttons/castle_remove/trash"  # the bin at that row's right (only while the castle holds something)
    CASTLE_REQUEST = "buttons/castle_remove/request"  # the army window's request button, free (a castle, a "+" bubble)
    REMOVE_TROOPS = "buttons/castle_remove/title"  # the bin's question: "Remove troops?" (its Okay removes them)
    CASTLE_EMPTY = "buttons/castle_remove/tap_to_edit"  # that row's "Tap to edit": the castle holds nothing, none asked for
    REQUEST_TRASH = "buttons/request_trash"  # the chat: the bin on a request of our own (deletes it, no question)
    DONATE = "buttons/donate"
    CONFIRM = "buttons/confirm"  # "Confirm" on notices such as "The Event has ended"
    GEM = "icons/gem"  # a gem: a Confirm window showing one is never pressed
    STORAGE_MAX = "icons/storage_max"  # "Max:" in the box a tapped resource bar opens
    STAR_BONUS_DONE = "icons/star_bonus_done"  # the green check on Battle: the day's Star Bonus received
    STAR_BONUS = "icons/star_bonus"  # a star of the Star Bonus strip above Battle (earned or not: see starbonus.py)
    # "Defensive Layout obstructed" after asking for a battle, and its Attack button
    LAYOUT_OBSTRUCTED = "buttons/layout_obstructed"
    OBSTRUCTED_ATTACK = "buttons/obstructed_attack"
    # "Unable to attack Village! Try again later." after Find a Match: the last battle,
    # left without surrendering, still runs on the server
    UNABLE_TO_ATTACK = "buttons/unable_to_attack"
    # That screen's Return Home (a portrait, its words on two lines): looked
    # for only once Unable to attack is seen, since the searching screen
    # shows a faded one that would pass for a lockout.
    LOCKOUT_RETURN_HOME = "buttons/lockout_return_home"
    # ...shown in the battle menu instead: the regular card's "Attack available in:" countdown
    ATTACK_COOLDOWN = "buttons/attack_cooldown"
    # The village export (tasks/export.py): profile → Settings → More Settings → Data Export
    SETTINGS_TAB = "buttons/settings_tab"  # directory: the tab picked, or not
    MORE_SETTINGS = "buttons/more_settings"
    # Switching accounts (tasks/switch_account.py): that Settings tab's round arrows beside Supercell
    # ID's "Open", and the X at the top left of the Switch ID list it opens
    SWITCH_ACCOUNT = "buttons/switch_account"
    SWITCH_CLOSE = "buttons/switch_close"
    DATA_EXPORT = "buttons/data_export"  # "Export Village data in JSON format"
    EXPORT_COPY = "buttons/export_copy"  # its "Copy" (looked for in that row only)
    # Clan Capital raids (Raid Weekends)
    CAPITAL_BADGE = "capital/raid_badge"  # the sword on the red badge over the capital airship: raids left
    CAPITAL_COLLAPSE = "capital/collapse_bar"  # "<" at the end of the event buttons: folds them off the airship
    CAPITAL_AIRSHIP = "capital/airship"  # the capital airship's balloons (found without its badge)
    CAPITAL_START_RAID = "capital/start_raid"  # "Start Raid", bottom right of the capital before the raid began
    CAPITAL_NEXT_RAID = "capital/next_raid"  # "Next Raid" under the last raid's summary
    CAPITAL_RAID_MAP = "capital/raid_map"  # "Raid Map", bottom right of the capital
    CAPITAL_LEAVE_RAID = "capital/leave_raid"  # the airship "Map" button, bottom left of the raid map
    CAPITAL_RETURN_HOME = "capital/return_home"  # "Return Home", bottom left of the capital
    CAPITAL_DISTRICT_ATTACK = "capital/district_attack"  # red Attack under a picked district
    CAPITAL_ATTACK_NOW = "capital/attack_now"  # "Attack Now?" title
    CAPITAL_ATTACK_GO = "capital/attack_go"  # its Attack, green only with a full army
    CAPITAL_SURE_ATTACK = "capital/sure_attack"  # "Capital Gold storage is full. Attack anyway?"
    CAPITAL_NOT_MEMBER = "capital/not_member"  # "Only members who were in the Clan before the Raid Weekend..."
    CAPITAL_CARD_DIR = "capital/cards"  # capital/cards/<name>.png: the army editor's units, found in the troop bar too
    CAPITAL_BATTLE_HEAL = "capital/battle_heal"  # the heal spell's card in the raid's troop bar
    CAPITAL_RESULT_MAP = "capital/result_map"  # "Map" under a raid's result
    # Clan Games (tasks/clan_games.py)
    CG_ICON = "clan_games/icon"  # the bearded builder among the event buttons, bottom of the village
    CG_UNFOLD = "clan_games/unfold"  # ">" after the event buttons when they're folded away
    CG_CHOOSE = "clan_games/choose"  # "Choose" over the caravan while no challenge is going
    CG_TITLE = "clan_games/title"  # the "Clan Games" sign, top left of the board
    CG_CHALLENGES_TAB = "clan_games/challenges_tab"  # the board's "Challenges" tab
    CG_REWARDS_TAB = "clan_games/rewards_tab"  # its "Rewards" tab
    CG_MEDAL = "clan_games/medal"  # the medal after a challenge's points (in colour: it can be started)
    CG_GOING = "clan_games/going"  # the stopwatch on the challenge that's going
    CG_START = "clan_games/start"  # a challenge's "Start" (green; grey while another one goes)
    CG_TRASH = "clan_games/trash"  # the started challenge's "Trash"
    CG_TRASH_TITLE = "clan_games/trash_title"  # "Trash Challenge?" (then Okay)
    CG_CLOSE = "clan_games/close"  # the board's red X
    CG_NOTE = "clan_games/note"  # "Challenge Progress", on the note after a battle that helped the challenge
    CG_INFO = "clan_games/info"  # the "i" on a reward that's an item (Rewards tab)
    WAR_BUTTON = "war/button"  # the crossed swords of the war button, left of the home village
    WAR_RETURN_HOME = "war/return_home"  # "Return Home", bottom left of the war map
    WAR_BATTLE_DAY = "war/battle_day"  # "Battle Day" under the war's timer
    WAR_TO_ENEMY = "war/to_enemy"  # "Enemy" on the map's side button (the home map is showing)
    WAR_TO_HOME = "war/to_home"  # "Home" on it (the enemy map is showing)
    WAR_RECOMMENDED = "war/recommended"  # "Recommended target" under an enemy base
    WAR_ATTACK = "war/attack"  # "Attack!" on a base's panel
    WAR_SCOUT = "war/scout"  # "Scout" under it
    WAR_ARMY_ATTACK = "war/army_attack"  # "Attack!" on the war army's window (after a base's Attack!)
    WAR_CONFIRM_TITLE = "war/confirm_title"  # "Confirm Attack": "Proceeding will use one of your remaining attacks"
    WAR_CONFIRM_ATTACK = "war/confirm_attack"  # its green "Attack!"
    BAT_SPELL_CARD = "cards/bat_spell"  # the Bat Spell card's picture in the troop bar
    EARTHQUAKE_SPELL_CARD = "cards/earthquake_spell"  # the Earthquake Spell card's
    TOTEM_SPELL_CARD = "cards/totem_spell"  # the Totem Spell card's: cast with the troops, to tank for them
    WARDEN_CARD = "cards/grand_warden"  # the Grand Warden card's picture in the troop bar
    WARDEN_GROUND = "cards/warden_ground"  # his walk/fly picker: the boot on the Warden who walks
    WARDEN_AIR = "cards/warden_air"  # ...the cloud on the one who flies
    QUEEN_CARD = "cards/archer_queen"  # the Archer Queen card's (her face): she walks first
    CHAMPION_CARD = "cards/royal_champion"  # the Royal Champion card's (her face)
    HEALER_CARD = "cards/healer"  # the Healer card's: they follow the Queen on her walk
    INVISIBILITY_SPELL_CARD = "cards/invisibility_spell"  # the Invisibility Spell card's: hides the walker
    ROCKET_SPEAR = "cards/rocket_spear"  # the Rocket Spear over the Royal Champion's card, once she's down
    GIANT_ARROW = "cards/giant_arrow"  # the Giant Arrow over the Archer Queen's card, once she's down (optional)
    AIR_CARDS = "cards/air"  # air troops' card pictures (one per troop): the army is an air army
    GROUND_CARDS = "cards/ground"  # ground troops' card pictures: the army is a ground army
    UNIT_CARDS = "cards/units"  # each troop's and spell's card picture, by name: troops and spells by role
    LURE_CARDS = "cards/lure"  # a cheap troop's card picture: one goes in first to pull out the Clan Castle
    AIR_DEFENSE = "buildings/air_defense"  # an enemy Air Defense, battle view zoomed out (a few turns per level)
    CLAN_CASTLE = "buildings/clan_castle"  # an enemy Clan Castle, battle view zoomed out (one per level)
    LOOT_BUILDINGS = "buildings/loot"  # enemy storages, collectors, drills (any): troops go toward the loot
    DONATE_ITEM_DIR = "donate"  # donate/<unit slug>.png: units in the donate window
    DONATE_WINDOW = "buttons/donate_window"  # the donate window's "Donation Resource" title
    ARMY_CARDS = "army"  # army/<unit slug>.png: each unit's card art in the army window (My Army, its pickers, heroes' Select Hero)
    ARMY_BIN = "buttons/army_bin"  # My Army: the bin right of a troop, spell or siege row's label (lit while the row holds something)
    # Digit glyphs (directory, made with ``farmbot learn-digits``)
    LOOT_FONT = "fonts/loot"


# HUD buttons, drawn at the same scale as the loot numbers and troop bar,
# used to work out the UI scale. (Windows such as the army screen are sized
# differently; Vision finds their buttons' sizes on its own.)
ANCHORS = [T.BATTLE, T.NEXT, T.END_BATTLE]

# Window buttons that give the windows' size when it isn't the HUD's: MuMu
# draws the game's windows (the battle menu, the army screen) about 0.95x the
# size the HUD buttons work out to, where the other emulators draw them alike.
WINDOW_ANCHORS = [T.FIND_MATCH]
WINDOW_SIZES = (0.9, 0.95, 1.05, 1.1)  # each looked at give or take 0.03

# The buttons under a selected building change size with the layout: with
# the Buildings & Heroes list open they move into two rows, drawn about 1.3x
# (the wall's Upgrade, Upgrade More, Add Wall). When one isn't found at the
# usual sizes these are tried too, and the size that matched is tried first
# from then on.
ANY_SIZE = {T.UPGRADE, T.UPGRADE_MORE, T.ADD_WALL}
ANY_SIZES = (1.3, 1.2, 1.1, 1.4, 0.85)

# Zooming out: pinches at most, and the share of the middle of the screen
# whose grey level changes by more than VIEW_GREY (0-255) below which the
# view has stopped moving. The village's animations (water, flags, troops
# walking) change 2-4% of it; a zoom or a drag, over half.
def _pinch_once(pinch) -> bool:
    """One pinch, from a device that can do just one (else its usual)."""
    try:
        return pinch(times=1)
    except TypeError:
        return pinch()


ZOOM_PASSES = 3
ZOOM_TRIES = 2  # zoom-outs, when one leaves a building selected
VIEW_GREY = 40
VIEW_STILL = 0.12
SELECTED_TOP = 0.6  # a selected building's buttons show below this share of the screen's height


# A pinch the emulator turned into a one-finger drag (LDPlayer, once its
# multi-touch stops working: its ctrl+scroll zoom fails then too): the map
# moves over instead of shrinking. Told apart by how much of the view simply
# slid over (a zoom slides nothing): further than PAN_LEAST of the screen's
# width, and plainly a slide (phase correlation's peak, PAN_SURE: a slide
# reads 0.5-0.85, a zoom under 0.35).
PAN_LEAST = 0.04
PAN_SURE = 0.42
PAN_BACK_MS = 900  # the drag back: slow, so the map doesn't fling on past where it's let go
ZOOM_SETTLE = 0.5  # after a pinch out, before looking whether the view still moves
PAN_BACK_SETTLE = 0.6  # after each drag that undoes a pinch that slid the map
DESELECT_LIST_OPEN = 4  # seconds for the Build list to open, to drop a selected building
DESELECT_LIST_SETTLE = 0.5  # the Build list open, before closing it
DESELECT_CLOSE_SETTLE = 0.8  # after each Close, before looking for another window to close


def pinch_slid(before: np.ndarray, after: np.ndarray) -> tuple[int, int] | None:
    """How far the map slid between two screens (dx, dy), if it plainly
    slid (rather than zoomed, or hardly moved); else None."""
    if before.shape != after.shape:
        return None
    h, w = before.shape[:2]

    def middle(screen: np.ndarray) -> np.ndarray:
        part = cv2.resize(screen[h // 6:h * 5 // 6, w // 6:w * 5 // 6], None, fx=0.5, fy=0.5)
        return cv2.cvtColor(part, cv2.COLOR_BGR2GRAY).astype(np.float32)

    a, b = middle(before), middle(after)
    (dx, dy), sure = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    dx, dy = round(dx * 2), round(dy * 2)
    if sure < PAN_SURE or math.hypot(dx, dy) < PAN_LEAST * w:
        return None
    return dx, dy


def view_change(before: np.ndarray, after: np.ndarray) -> float:
    """How much the map moved between two screens: the share (0-1) of the
    middle of the screen that changed."""
    if before.shape != after.shape:
        return 1.0
    h, w = before.shape[:2]
    a, b = (cv2.cvtColor(s[h // 6:h * 5 // 6, w // 6:w * 5 // 6], cv2.COLOR_BGR2GRAY) for s in (before, after))
    return float((cv2.absdiff(a, b) > VIEW_GREY).mean())


# Looks at one screenshot for several pictures run side by side (OpenCV lets
# go of Python's lock while matching): the screen check's dozen or two
# pictures take a fraction of the time one after another would.
FIND_THREADS = max(2, min(8, (os.cpu_count() or 2) // 2))
_find_pool: ThreadPoolExecutor | None = None
_find_pool_lock = threading.Lock()


def find_pool() -> ThreadPoolExecutor:
    """The thread pool picture searches share (made on first use)."""
    global _find_pool
    with _find_pool_lock:
        if _find_pool is None:
            _find_pool = ThreadPoolExecutor(FIND_THREADS, thread_name_prefix="farmbot-find")
        return _find_pool


class Stopped(Exception):
    """Raised inside long waits when the bot is asked to stop."""


class GameNotInFront(RuntimeError):
    """Another app is in front of the game (it crashed or closed): taps
    would land in that app instead."""


FRONT_CHECK = 3.0  # seconds between checks that the game is still the app in front, before tapping
PLAY_STORE = "com.android.vending"
# Google Play's "Update available" screen (the game asks for its update) says one of these, in the
# languages Play shows: what makes the bot say so, rather than "crashed or closed"
UPDATE_WORDS = ("update", "actualiz", "atualiz", "mettre à jour", "mise à jour", "aktualisier", "aggiorn",
                "güncelle", "обнов", "оновл", "aktualiz", "bijwerk", "perbarui", "cập nhật", "更新", "업데이트")


# Matching two pictures of the map by features (they only need to overlap
# in part): how far the camera moved between them.
VIEW_AREA = (150, 240, 1000, 760)  # x0, y0, x1, y1: the map, clear of the buttons, trophies and resource bars
VIEW_FEATURES = 1500
VIEW_RATIO = 0.75  # Lowe's ratio test
VIEW_AGREE = 15  # matches that must agree on the shift (within VIEW_NEAR px)
VIEW_NEAR = 6


# A reference view is matched against several screens in a row (putting the
# camera back, checking it's still zoomed out): its features are kept, by
# its memory and shape and a sprinkling of its pixels (so one drawn on since
# is seen), for the last few looked at. Keyed by the frame's address with a
# sparse pixel sample beside it, and holding a weak reference to the frame
# itself: a freed frame's address is reused by the next screenshot of the
# same size, and its sample can coincide where the change is local.
_VIEW_KEPT = 4
_view_features: dict[tuple, tuple[bytes, object, object, weakref.ReferenceType]] = {}
_view_features_lock = threading.Lock()


def _features(image: np.ndarray):
    """ORB keypoints and descriptors of the map area of ``image``."""
    key = (image.__array_interface__["data"][0], image.shape, image.strides)
    sample = image[::53, ::59].tobytes()
    with _view_features_lock:
        kept = _view_features.get(key)
        if kept is not None and kept[0] == sample and kept[3]() is image:
            return kept[1], kept[2]
    x0, y0, x1, y1 = VIEW_AREA
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = 255
    keys, descriptors = cv2.ORB_create(VIEW_FEATURES).detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)

    def _gone(_ref, key=key):
        with _view_features_lock:
            _view_features.pop(key, None)

    with _view_features_lock:
        _view_features.pop(key, None)
        while len(_view_features) >= _VIEW_KEPT:
            del _view_features[next(iter(_view_features))]
        _view_features[key] = (sample, keys, descriptors, weakref.ref(image, _gone))
    return keys, descriptors


# A village zoomed out measures 0.96-1.0x the one zoomed out at load, and
# 1.03-1.04x back from a battle (the game zooms in a little): further in
# than ZOOMED_IN, a zoom-out didn't happen.
ZOOMED_IN = 1.12


def view_scale(reference: np.ndarray, screen: np.ndarray) -> float | None:
    """How much bigger the map shows on ``screen`` than on ``reference``
    (2.0: zoomed in twice as close), or ``None`` if they don't overlap
    enough to tell (another base, a window over the map)."""
    if reference.shape != screen.shape:
        return None
    k1, d1 = _features(reference)
    k2, d2 = _features(screen)
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < VIEW_RATIO * p[1].distance]
    if len(good) < VIEW_AGREE:
        return None
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    fit, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
    if fit is None or inliers is None or int(inliers.sum()) < VIEW_AGREE:
        return None
    return float(math.hypot(fit[0, 0], fit[1, 0]))


def view_shift(reference: np.ndarray, screen: np.ndarray) -> tuple[int, int] | None:
    """How far the map has moved from ``reference`` to ``screen`` (what was
    at p is now at p + shift), or ``None`` if they don't overlap enough."""
    k1, d1 = _features(reference)
    k2, d2 = _features(screen)
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < VIEW_RATIO * p[1].distance]
    if len(good) < VIEW_AGREE:
        return None
    shifts = np.array([np.subtract(k2[m.trainIdx].pt, k1[m.queryIdx].pt) for m in good])
    shift = np.median(shifts, axis=0)
    if int(np.sum(np.all(np.abs(shifts - shift) <= VIEW_NEAR, axis=1))) < VIEW_AGREE:
        return None
    return round(shift[0]), round(shift[1])


CENTRE_NEAR = 20  # px: a village view this close to the centred one is left alone
RECENTRE_DRAGS = 2
RECENTRE_DRAG_MS = 300
RECENTRE_SETTLE = 0.3


def off_centre(reference: np.ndarray, screen: np.ndarray) -> tuple[int, int] | None:
    """How far the map on ``screen`` has moved from ``reference``, if more
    than CENTRE_NEAR px; None if not, or if the two can't be matched."""
    shift = view_shift(reference, screen)
    if shift is None or max(map(abs, shift)) <= CENTRE_NEAR:
        return None
    return shift


SCOUT_Y = 0.42  # the look-around drags go through the middle of the map: the base, where nothing deploys
SCOUT_NEAR = 6  # px: the view back this close counts as back
SCOUT_FIXES = 3
SCOUT_LEAST = 40  # px: a shorter drag could read as a tap
SCOUT_SETTLE = 0.4
CURVE_STEP_MS = 40  # a curved swipe moves the finger about this often
CURVE_STEPS_LEAST = 6
CURVE_EXTRA = 0.08  # s a curved swipe takes over a plain one, about (writing it to the touchscreen)


class Game:
    def __init__(
        self,
        device: Device,
        vision: Vision,
        stop_event: threading.Event | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.monotonic,
        reference_height: int = REFERENCE_HEIGHT,
        ui_scale: float = 0.0,
        window_scale: float = 0.0,
        picture_scales: dict[str, float] | None = None,
    ):
        self.device = device
        self.vision = vision
        self.stop_event = stop_event or threading.Event()
        self._sleep = sleep
        self.rng = rng or random.Random()
        self.clock = clock
        self.reference_height = reference_height
        self.scale = 1.0  # device pixels per reference pixel
        # 0 = not known yet: found from the first button that is on screen.
        self.ui_scale = ui_scale
        self.window_scale = window_scale
        self.picture_scales = dict(picture_scales or {})
        vision.scales.update(self.picture_scales)
        vision.fixed_scales = set(self.picture_scales)
        vision.two_sizes = {T.OKAY}  # the surrender Okay and the Star Bonus window's
        self.raw: np.ndarray | None = None
        self.screen: np.ndarray | None = None
        # When each anchor last failed to give the UI scale. Measuring takes about a second, so while
        # the game loads it's tried again every CALIBRATE_RETRY seconds, not on every screenshot.
        self._calibration_tried: dict[str, float] = {}
        self._any_sizes: dict[str, float] = {}  # ANY_SIZE picture -> the size it last matched at
        self._selected_sizes: dict[str, float] = {}  # the same, under a selected building (no list open)
        self._zoomed_view: np.ndarray | None = None  # the screen the last full zoom-out ended on
        # Finds on the screenshot in ``_seen_on``: (name, threshold, region) -> matches.
        self._seen_on: np.ndarray | None = None
        self._seen: dict[tuple, list[Match]] = {}
        # The game's package, set by the bot: taps stop if another app comes in front.
        self.package = ""
        self._front_checked = -FRONT_CHECK
        # The human-like habits in use (the bot sets them from cfg.human):
        # see farmbot/human.py. None: everything exact.
        self.habits: set[str] = set()
        # "Slow down over a session": what waits are multiplied by (the bot sets it each round).
        self.tiredness = 1.0
        # "Hold to deploy": units a held finger drops a second, once measured; holds that dropped nothing.
        self.hold_rate: float | None = None
        self.hold_misses = 0
        # The last battle's army wouldn't go down at all (attack.attack): why, for the bot's alert; else None.
        self.deploy_failed: str | None = None
        self.deploy_origins: dict[str, str] = {}  # the last battle's deploy sides: where their points came from
        self.deploy_outline: list = []  # the last battle's whole base edge, every side (see deploy_edges)
        self.last_result = None  # the last battle's stars and damage, off its result screen (see attack.read_result)
        self.pinch_pans = False  # a zoom-out moved the map instead (see _pinch_panned): the game wants a restart
        # The village all the way out (the bot's, from when the game loaded): a
        # zoom-out that leaves the village well bigger than it didn't work.
        self.zoom_reference: np.ndarray | None = None
        # Reward cards come into the bar in battle: (from x, by px) moves of its cards, in order; see _rescale.
        self.bar_shift: tuple[tuple[int, int], ...] = ()
        self.bar_top: int | None = None
        # In a battle: a look for a reward popup, made every WATCH_EVERY s of a longer wait (see wait).
        self.during_wait: Callable[[], None] | None = None
        self.star_plan: dict = {}  # the last battle fought for stars: its plan and times (see farmbot/starlog.py)
        # This round's parts and what the habits add to them (farmbot/timings.py).
        self.ledger = Ledger(clock)
        # New buildings the upgrades put down (not free walls): the bot reads
        # the village data again, since one may unlock something (a Laboratory).
        self.built_new = 0
        # Build list rows (resource, price) that wouldn't upgrade (no window,
        # a locked Town Hall), and until when (clock) they're passed over.
        self.unupgradable: dict[tuple, float] = {}  # (resource, price, look) -> until

    # -- timing ---------------------------------------------------------
    def uses(self, habit: str) -> bool:
        """Whether the person-like ``habit`` (a :class:`human.Habit` key) is on."""
        return habit in self.habits

    def note(self, habit: str, expected: float, added: float = 0.0) -> None:
        """A human-like step: it adds ``expected`` s on average, and added
        ``added`` (0 with its habit off). Kept for the "Like a person" page."""
        self.ledger.note(habit, expected, added)

    def wait(self, seconds: float, exact: bool = False) -> None:
        """Wait ``seconds`` (human-like: a little longer, never shorter).
        ``exact``: just ``seconds``: a battle's own pauses (which vary by
        themselves), or a poll that waits for something to show (a longer
        one wouldn't make the round longer, only the look less often)."""
        if self.stop_event.is_set():
            raise Stopped
        if not exact:
            longer = human.linger(self.rng, seconds, self.uses("waits"))
            self.note("waits", human.linger_extra(seconds), longer - seconds)
            slower = human.tired(seconds, self.tiredness)
            self.note("fatigue", human.tired_extra(seconds), slower)
            seconds = longer + slower
        look = self.during_wait
        if look is not None and seconds > WATCH_EVERY:
            # (a popup in battle taken as it shows, not once the wait is over: a reward's at 30% damage
            # came up during the heroes' ability wait and sat there 10 s)
            steps = int(seconds // WATCH_EVERY)
            for _ in range(steps):
                self._pause(WATCH_EVERY)
                look()
            seconds -= steps * WATCH_EVERY
        self._pause(seconds)

    def _pause(self, seconds: float) -> None:
        if self._sleep is time.sleep:
            self.stop_event.wait(seconds)  # "Stop now" cuts the wait short
        else:
            self._sleep(seconds)
        if self.stop_event.is_set():
            raise Stopped

    # -- screen ---------------------------------------------------------
    def refresh(self) -> np.ndarray:
        """A new screenshot, scaled to the reference frame; earlier looks are
        forgotten."""
        self.raw = self.device.screenshot()
        self.frame_at = getattr(self.device, "frame_at", time.monotonic())
        self._has = {}
        return self._rescale()

    def _rescale(self) -> np.ndarray:
        h = self.raw.shape[0]
        ui = self.ui_scale or 1.0
        self.vision.window_scale = self.window_scale or round(1 / ui, 2)
        self.scale = h * ui / self.reference_height if self.reference_height else 1.0
        self.screen = normalize(self.raw, self.reference_height, ui)
        if self.bar_shift and self.bar_top is not None:
            # A reward's card came into the bar and pushed the cards right of it along:
            # the bar is drawn back where the battle found its cards (taps follow: bar_x).
            w = self.screen.shape[1]
            cols = np.arange(w)
            for start, by in self.bar_shift:
                cols = np.where(cols >= start, cols + by, cols)
            shifted = self.screen.copy()
            band = np.zeros_like(shifted[self.bar_top:])
            inside = cols < w
            band[:, inside] = self.screen[self.bar_top:, cols[inside]]
            shifted[self.bar_top:] = band
            self.screen = shifted
        return self.screen

    def bar_x(self, x: float, y: float) -> float:
        """``x`` on the bar where it is now (see bar_shift); elsewhere as it is."""
        if self.bar_shift and self.bar_top is not None and y >= self.bar_top:
            for start, by in self.bar_shift:
                if x >= start:
                    x += by
        return x

    def _calibrate(self, name: str) -> bool:
        """Work out the UI scale from ``name`` when it isn't known yet."""
        if self.ui_scale or self.raw is None or not self.has(name):
            return False
        if self.clock() - self._calibration_tried.get(name, -CALIBRATE_RETRY) < CALIBRATE_RETRY:
            return False
        self._calibration_tried[name] = self.clock()
        scale = detect_ui_scale(self.raw, self.vision, [name])
        if scale is None:
            return False
        log.info("Buttons on this screen are %.2fx the pictures' size; scaling screenshots to match", scale)
        self.ui_scale = scale
        # Sizes found before were relative to the old scale.
        self.vision.scales.clear()
        self.vision.scales.update(self.picture_scales)
        self._rescale()
        return True

    def _calibrate_window(self, screen: np.ndarray, name: str, threshold: float | None,
                          region: Rect | None) -> bool:
        """Work out the windows' size from ``name`` when it isn't on screen at
        the size the HUD gives (and none is set in the config)."""
        if self.window_scale or not self.has(name):
            return False
        key = "window:" + name
        if self.clock() - self._calibration_tried.get(key, -CALIBRATE_RETRY) < CALIBRATE_RETRY:
            return False
        self._calibration_tried[key] = self.clock()
        threshold = self.vision.default_threshold if threshold is None else threshold
        now = self.vision.window_scale
        for tname, image in self.vision.library.get(name):
            size, score = best_scale(screen, image, list(WINDOW_SIZES), region)
            if score >= threshold and abs(size - now) >= 0.02:
                log.info("Windows on this screen are %.2fx the pictures' size; looking for their buttons at it", size)
                self.window_scale = size
                self.vision.scales.clear()  # sizes found before were relative to the old one
                self.vision.scales.update(self.picture_scales)
                self.vision.scales.setdefault(tname, size)
                self._rescale()
                return True
        return False

    def recalibrate(self, name: str) -> bool:
        """Measure the UI scale again from ``name``, even though one is known:
        a button that isn't found at the scale worked out earlier (another
        screen, or the emulator's window resized since). True if it changed."""
        if self.raw is None or not self.has(name):
            return False
        scale = detect_ui_scale(self.raw, self.vision, [name])
        old = self.ui_scale or 1.0
        if scale is None or abs(scale - old) < 0.02:
            return False
        log.info("Buttons on this screen are now %.2fx the pictures' size (were %.2fx); scaling to match", scale, old)
        self.ui_scale = scale
        self.vision.scales.clear()
        self.vision.scales.update(self.picture_scales)
        self._seen_on = None
        self._rescale()
        return True

    def best_score(self, name: str, region: Rect | None = None) -> float:
        """How closely ``name`` (the best of its pictures) matches anywhere on
        the current screen, 0-1, for the log when it isn't found."""
        screen = self._current()
        best = 0.0
        for tname, image in self.vision.library.get(name):
            for size in {1.0, self.vision.scales.get(tname, 1.0), self.vision.window_scale}:
                best = max(best, _score(screen, _resized(image, size), region))
        return best

    def scores(self, *names: str) -> str:
        """``"next 0.62, return_home 0.31"``: each picture's best score, for the log."""
        return ", ".join(f"{n.rsplit('/', 1)[-1]} {self.best_score(n):.2f}" for n in names if self.has(n))

    def _current(self) -> np.ndarray:
        return self.screen if self.screen is not None else self.refresh()

    @property
    def size(self) -> tuple[int, int]:
        """The current screenshot's size (width, height), in reference pixels."""
        h, w = self._current().shape[:2]
        return w, h

    def region(self, values: list[int] | Rect) -> Rect:
        """A config rectangle resolved against the current screen size."""
        rect = values if isinstance(values, Rect) else Rect.from_list(values)
        return rect.resolve(*self.size)

    def has(self, name: str) -> bool:
        """Whether the picture ``name`` is in the library (some are optional)."""
        # Asked before nearly every look, and each ask reads the pictures'
        # folder: answered once a screenshot (a picture added since shows on the next).
        known = self.__dict__.setdefault("_has", {})
        if name not in known:
            known[name] = self.vision.library.has(name)
        return known[name]

    def find(self, name: str, threshold: float | None = None, region: Rect | None = None) -> Match | None:
        """The best match of the picture ``name`` on the current screenshot, or
        None."""
        matches = self.find_all(name, threshold, region)
        return matches[0] if matches else None

    def find_all(self, name: str, threshold: float | None = None, region: Rect | None = None) -> list[Match]:
        """Every match of the picture ``name`` on the current screenshot, best
        first (within ``region`` when given). The first look at an anchor
        measures the UI scale."""
        screen = self._current()
        if not self.ui_scale and name in ANCHORS and self._calibrate(name):
            screen = self.screen
        # The same look at the same screenshot (the screen check, then the
        # step that acts on it, say) is answered from the first one.
        if self._seen_on is not screen:
            self._seen_on, self._seen = screen, {}
        key = (name, threshold, region)
        if key not in self._seen:
            found = self.vision.find_all(screen, name, threshold, region)
            if not found and name in ANY_SIZE:
                found = self._find_any_size(screen, name, threshold, region)
            if not found and name in WINDOW_ANCHORS and self._calibrate_window(screen, name, threshold, region):
                found = self.vision.find_all(self.screen, name, threshold, region)
            self._seen[key] = found
        return list(self._seen[key])

    def prefetch(self, looks: list[tuple[str, Rect | None]]) -> None:
        """Look for each ``(name, region)`` on the current screenshot at
        once, ahead of the finds that will ask for them (answered from what
        this found). Pictures whose look can change what the game knows
        (working out the UI or window size, any-size buttons) are left to
        their own find."""
        screen = self._current()
        if not self.ui_scale:
            return
        if self._seen_on is not screen:
            self._seen_on, self._seen = screen, {}
        todo = [(name, region) for name, region in dict.fromkeys(looks)
                if (name, None, region) not in self._seen and name not in ANY_SIZE
                and not (name in WINDOW_ANCHORS and not self.window_scale) and self.has(name)]
        if len(todo) < 2:
            return
        pool = find_pool()
        futures = [(name, region, pool.submit(self.vision.find_all, screen, name, None, region))
                   for name, region in todo]
        for name, region, future in futures:
            self._seen[(name, None, region)] = future.result()

    def find_any_size(self, name: str, sizes: tuple[float, ...], threshold: float | None = None,
                      region: Rect | None = None) -> list[Match]:
        """``name`` at a size near one of ``sizes`` (each give or take 0.03),
        for a window drawn at a size its picture wasn't taken at. Slow (a
        look per size): only once the window is known to be open. The size
        found is then the picture's usual one, so the next look is quick."""
        found = self._find_any_size(self._current(), name, threshold, region, sizes)
        for m in found[:1]:
            size = self._any_sizes.get(m.name)
            if size:
                self.vision.scales[m.name] = size
            if self._seen_on is self.screen:  # (the miss on this screenshot, remembered, is now a find)
                self._seen[(name, threshold, region)] = list(found)
        return found

    def _find_any_size(self, screen: np.ndarray, name: str, threshold: float | None,
                       region: Rect | None, sizes: tuple[float, ...] = ANY_SIZES) -> list[Match]:
        """``name`` at a size near one of ``sizes`` (the one that last
        matched is tried first, on its own: quick)."""
        threshold = self.vision.default_threshold if threshold is None else threshold
        for tname, image in self.vision.library.get(name):
            last = self._any_sizes.get(tname)
            if last:
                found = match_template(screen, _resized(image, last), threshold, region, tname)
                if found:
                    return found
            size, score = best_scale(screen, image, list(sizes), region)
            if score >= threshold:
                log.debug("%s found at %.2fx its picture's size", tname, size)
                self._any_sizes[tname] = size
                return match_template(screen, _resized(image, size), threshold, region, tname)
        return []

    def likeness(self, name: str) -> float:
        """How close ``name``'s best picture comes to matching the screen
        (0..1): for logs, when a button that should be there isn't found."""
        if not self.has(name):
            return 0.0
        screen = self._current()
        return max(max(self.vision.likeness(screen, image),
                       best_scale(screen, image, list(ANY_SIZES))[1] if name in ANY_SIZE else 0.0)
                   for _, image in self.vision.library.get(name))

    def read_number(self, region: Rect, font: str, style: TextStyle = TextStyle()) -> int | None:
        """The number in ``region`` of the current screenshot, read in ``font``,
        or None (a font folder gone missing reads as unreadable, not a crash)."""
        try:
            return self.vision.read_number(self._current(), region, font, style)
        except (FileNotFoundError, ValueError) as exc:
            log.debug("Couldn't read a number (%s): %s", font, exc)
            return None

    # -- input ----------------------------------------------------------
    def check_in_front(self) -> None:
        """Raise ``GameNotInFront`` if another app has come in front of the
        game (a crash drops to the emulator's home screen, whose icons and
        ads the next taps would open). Looked at every FRONT_CHECK seconds."""
        if not self.package or self.clock() - self._front_checked < FRONT_CHECK:
            return
        front = self.device.foreground_package()
        if front and front != self.package:
            self._front_checked = -FRONT_CHECK  # look again before the next tap
            if front == PLAY_STORE and self._play_asks_update():
                raise GameNotInFront("Google Play is asking to update Clash of Clans: update it in Google Play on "
                                     "this emulator (the bot never does); not tapping")
            raise GameNotInFront(f"{front} is in front instead of the game (it crashed or closed); not tapping")
        self._front_checked = self.clock()

    def _play_asks_update(self) -> bool:
        """Whether Google Play, in front of the game, shows its "Update
        available" screen (read by its words; False if they can't be read)."""
        from farmbot import wordbuttons

        try:
            lines = wordbuttons.read(self.device.screenshot())
        except Exception as exc:
            log.debug("Google Play's screen can't be read: %s", exc)
            return False
        text = " ".join(str(t).lower() for _, t in lines)
        return any(word in text for word in UPDATE_WORDS)

    def tap(self, x: int, y: int, jitter: int = 0) -> None:
        """Tap (x, y); ``jitter``: up to that many pixels off it, mostly
        less (a finger lands near where it aims, not on a uniform square)."""
        self.check_in_front()
        spread = self.uses("tap_spread")
        if not jitter and spread:
            jitter = human.TAP_JITTER  # a finger never lands on the same pixel twice
        x = self.bar_x(x, y)
        if jitter:
            dx, dy = self._offset(jitter, spread)
            x, y = x + dx, y + dy
        x, y = round(x * self.scale), round(y * self.scale)
        press = getattr(self.device, "press", None)
        if self.uses("tap_hold") and press is not None:
            ms = human.hold_ms(self.rng)
            press(x, y, ms)
            self.note("tap_hold", human.hold_extra(), ms / 1000)
        else:
            self.device.tap(x, y)
            self.note("tap_hold", human.hold_extra())

    def hold(self, x: int, y: int, ms: int) -> bool:
        """A finger held on (x, y) for ``ms`` (in a battle, the selected
        troop streams out under it). False on a device that can't hold."""
        press = getattr(self.device, "press", None)
        if press is None:
            return False
        if self.stop_event.is_set():
            raise Stopped
        self.check_in_front()
        dx, dy = self._offset(3, self.uses("tap_spread"))
        press(round((x + dx) * self.scale), round((y + dy) * self.scale), int(ms))
        self.screen = None
        return True

    def slide(self, points: list[tuple[int, int]], ms: int) -> bool:
        """A finger held down and slid through ``points`` over ``ms`` (in a
        battle, the selected troop streams out along its path). False on
        a device that can't (no touchscreen to write to): nothing was done."""
        drag = getattr(self.device, "drag", None)
        if drag is None or len(points) < 2:
            return False
        if self.stop_event.is_set():
            raise Stopped
        self.check_in_front()
        dx, dy = self._offset(3, self.uses("tap_spread"))
        path = human.slide_path([(x + dx, y + dy) for x, y in points], int(ms))
        if not drag([(round(x * self.scale), round(y * self.scale)) for x, y in path], int(ms)):
            return False
        self.screen = None
        return True

    def _offset(self, jitter: int, spread: bool) -> tuple[int, int]:
        """Where a tap lands around its point: mostly near it (human-like),
        or anywhere in the square ``jitter`` px around it."""
        if spread:
            return human.offset(self.rng, jitter)
        return self.rng.randint(-jitter, jitter), self.rng.randint(-jitter, jitter)

    def tap_many(self, points: list[tuple[int, int]], jitter: int = 0, pause: float | list[float] = 0.0) -> None:
        """Tap each point in quick succession: one burst on devices that
        support it, single taps ``pause`` seconds apart otherwise (a list:
        the pause after each tap)."""
        if self.stop_event.is_set():
            raise Stopped
        self.check_in_front()
        scaled = []
        spread = self.uses("tap_spread")
        for x, y in points:
            x = self.bar_x(x, y)
            if jitter:
                dx, dy = self._offset(jitter, spread)
                x, y = x + dx, y + dy
            scaled.append((round(x * self.scale), round(y * self.scale)))
        burst = getattr(self.device, "tap_many", None)
        if burst is not None:
            burst(scaled, pause)
            return
        gaps = pause if isinstance(pause, list) else [pause] * len(scaled)
        for point, gap in zip(scaled, gaps + [0.0] * (len(scaled) - len(gaps))):
            self.device.tap(*point)
            if gap:
                self.wait(gap, exact=True)

    def stop_fast_taps(self) -> bool:
        """Switch the device from its fast tap bursts to plain taps. True if
        that changed anything (so a refused deploy is worth trying again)."""
        stop = getattr(self.device, "stop_fast_taps", None)
        return bool(stop and stop())

    def zoom_out(self, force: bool = False, quick: bool = False) -> bool:
        """Pinch the view all the way out, on devices that can. The game
        keeps its zoom between battles, and a zoomed-in view hides the
        map's edges where troops go. A pinch close in on a wall just
        upgraded can select it (and a pinch finger on a selected building
        moves it, so whoever left one selected drops it first): one that
        did is dropped, and the view pinched again. ``force``: pinch even
        if the view looks like the one the last zoom-out ended on (it
        turned out not to be zoomed out after all). ``quick``: a view the
        game opens at its own default zoom (a builder battle's stage): the
        first pinch (it goes twice) takes it all the way out, so once it
        plainly zoomed, no third pinch checks that the view stopped moving
        (one the game missed is still told apart, and pinched again): a
        village back from a battle, or a builder battle's stage."""
        pinch = getattr(self.device, "zoom_out", None)
        if pinch is None:
            return False
        self.check_in_front()
        can = pinch

        def pinch(**kw) -> bool:
            done = can(**kw)
            if not done and not getattr(self, "_no_pinch_said", False):
                self._no_pinch_said = True
                log.warning("Can't zoom out: no touchscreen to pinch on was found on this emulator. A view "
                            "left zoomed in stays so, and troops dropped on it may be refused")
            return done

        if not force and self._still_zoomed_out(self.refresh()):
            # The view the last zoom-out ended on, unmoved: still all the
            # way out. Another pinch would only make the map spring back.
            log.debug("Still zoomed out: no pinch")
            return True
        self._zoomed_view = None
        for _ in range(ZOOM_TRIES):
            # Pinch again while the view keeps changing: a pinch the game misses
            # (it happens on LDPlayer) must not leave a battle zoomed in.
            before = self.refresh()
            still = False
            for i in range(ZOOM_PASSES):
                log.debug("Pinching out")
                # The first goes twice; after it one pinch is enough to see
                # whether the view still moves (a second costs ~1 s a battle).
                if not (pinch() if i == 0 else _pinch_once(pinch)):
                    return False
                self.wait(ZOOM_SETTLE)
                after = self.refresh()
                moved = pinch_slid(before, after)
                if moved is not None:
                    self._pinch_panned(moved)
                    return True
                # The first pinch changing nothing isn't enough: a pinch the
                # game missed (LDPlayer misses some) looks just the same as
                # one on a view already all the way out. A second one tells.
                change = view_change(before, after)
                if change < VIEW_STILL and i:
                    still = True
                    break
                if quick and i == 0 and change >= VIEW_STILL:
                    log.debug("Zoomed out (the game's default zoom: one pinch is enough)")
                    still = True  # all the way out: kept as the view the zoom-out ended on
                    break
                before = after
            if still and i and self._pinch_ignored(after):
                return True
            if not self.deselect():
                if still:
                    self._zoomed_view = after
                return True
            log.info("Zooming out selected a building: dropped it, zooming again")
        return True

    def _pinch_panned(self, moved: tuple[int, int]) -> None:
        """The pinch moved the map over instead of zooming it: the emulator
        let only one of its two fingers through. Drag the map back where it
        was (else troops go down beside a base that's half off the screen),
        and say so: pinching again would only move it further. The bot
        restarts the game, which brings the pinch back."""
        dx, dy = moved
        log.warning("Zooming out moved the view %+d,%+d px instead of zooming (the emulator's two-finger pinch "
                    "isn't getting through; on LDPlayer its ctrl+scroll zoom stops too): dragging it back", dx, dy)
        h, w = self.screen.shape[:2]
        x, y = w // 2, round(h * 0.45)
        # Back by as much, in two drags if it's far (one drag stops at the screen's edge).
        for part in (0.5, 0.5) if abs(dx) > w // 3 or abs(dy) > h // 3 else (1.0,):
            self.swipe(x, y, x - round(dx * part), y - round(dy * part), duration_ms=PAN_BACK_MS)
            self.wait(PAN_BACK_SETTLE)
        self.pinch_pans = True
        self._zoomed_view = None
        self.refresh()

    def _pinch_ignored(self, screen: np.ndarray) -> bool:
        """The pinches changed nothing, yet the village is still well bigger
        than all the way out (``zoom_reference``): the game took none of the
        pinch (it thinks a finger is still down; its taps go unanswered too).
        A view that doesn't change looks just like one already all the way
        out, and was kept as such: the village stayed zoomed in from then
        on. Said, and left to the bot's mend (as a pinch that slid)."""
        if self.zoom_reference is None:
            return False
        scale = view_scale(self.zoom_reference, screen)
        if scale is None or scale < ZOOMED_IN:
            return False
        log.warning("Zooming out didn't zoom: the village is still %.2fx its zoomed-out size (the game isn't "
                    "taking the two-finger pinch)", scale)
        self.pinch_pans = True
        self._zoomed_view = None
        return True

    def _still_zoomed_out(self, screen: np.ndarray) -> bool:
        """``screen`` shows the very view the last full zoom-out ended on:
        hardly anything changed, and the map's features sit where they did
        (another base, mostly grass too, can change as little)."""
        view = self._zoomed_view
        if view is None or view_change(view, screen) >= VIEW_STILL:
            return False
        shift = view_shift(view, screen)
        return shift is not None and abs(shift[0]) <= VIEW_NEAR and abs(shift[1]) <= VIEW_NEAR

    def selected(self) -> bool:
        """A building is selected in a village (its Upgrade button shows
        under it). The button's size is looked for once (about a second),
        then only that size is (quick)."""
        buttons = [n for n in (T.UPGRADE, T.BB_UPGRADE) if self.has(n)]
        if not buttons or not self.has(T.BUILD):
            return False
        self.refresh()
        if self.find(T.BUILD) is None:
            return False
        w, h = self.size
        below = Rect(0, round(h * SELECTED_TOP), w, h - round(h * SELECTED_TOP))  # where the buttons show
        for name in buttons:
            if self.vision.find_all(self.screen, name, None, below):
                return True
            if name not in ANY_SIZE:
                continue
            for tname, image in self.vision.library.get(name):
                size = self._selected_sizes.get(tname)
                if size is None:
                    size, score = best_scale(self.screen, image, list(ANY_SIZES), below)
                    if score < self.vision.default_threshold:
                        continue
                    self._selected_sizes[tname] = size
                if match_template(self.screen, _resized(image, size), self.vision.default_threshold, below, tname):
                    return True
        return False

    def deselect(self, always: bool = False) -> bool:
        """Leave nothing selected: a building stays selected once the windows
        over it are closed. Opening the Build list and closing it again drops
        it (Back would ask to quit the game). ``always``: even when no
        Upgrade button shows (a building being upgraded has none). True if
        the list was opened for it."""
        if not (always or self.selected()):
            return False
        self.refresh()
        if self.click(T.BUILD) and self.wait_for(T.CLOSE, timeout=DESELECT_LIST_OPEN):
            self.wait(DESELECT_LIST_SETTLE)
            for _ in range(2):
                self.refresh()
                if not self.click(T.CLOSE):
                    break
                self.wait(DESELECT_CLOSE_SETTLE)
        return True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 500) -> None:
        """A swipe from (x1, y1) to (x2, y2), in reference pixels, over
        ``duration_ms``: varied and curved when those habits are on."""
        self.check_in_front()
        plain = duration_ms
        x1, y1, x2, y2, duration_ms = human.swipe(self.rng, x1, y1, x2, y2, duration_ms, self.uses("swipes"))
        self.note("swipes", human.swipe_extra(plain), (duration_ms - plain) / 1000)
        s = self.scale
        start, end = (round(x1 * s), round(y1 * s)), (round(x2 * s), round(y2 * s))
        drag = getattr(self.device, "drag", None)
        if self.uses("curved_swipes") and drag is not None:
            steps = max(CURVE_STEPS_LEAST, round(duration_ms / CURVE_STEP_MS))
            began = self.clock()
            if drag(human.curve(self.rng, *start, *end, steps), duration_ms):
                taken = self.clock() - began
                self.note("curved_swipes", CURVE_EXTRA, max(taken - duration_ms / 1000, 0.0))
                self.screen = None
                return
        self.note("curved_swipes", CURVE_EXTRA)
        self.device.swipe(*start, *end, duration_ms)
        self.screen = None

    def look_around(self) -> None:
        """"Look around before deploying": drag the view a little, look,
        and drag it back, checking it came back (and putting it right if
        not). The drags start on the base, where nothing can be deployed,
        and none is short enough to count as a tap."""
        self.note("scout_look", human.scout_extra())
        if not self.uses("scout_look"):
            return
        began = self.clock()
        w, h = self.size
        cx, cy = w // 2, round(h * SCOUT_Y)
        before = self.refresh().copy()
        dx, dy = human.scout_drag(self.rng)
        self._drag_view(cx, cy, dx, dy)
        self.wait(human.pause(self.rng, human.SCOUT_LOOK, spread=0.3, shortest=0.5), exact=True)
        self._drag_view(cx, cy, -dx, -dy)
        for _ in range(SCOUT_FIXES):
            shift = view_shift(before, self.refresh())
            log.debug("Look around: the view is %s from where it was", shift)
            if shift is None or max(map(abs, shift)) <= SCOUT_NEAR:
                break
            self._drag_view(cx, cy, -shift[0], -shift[1])
        self.note("scout_look", 0.0, self.clock() - began)

    def recentre(self, reference: np.ndarray) -> tuple[int, int] | None:
        """Drag the map back to where it is on ``reference`` (the village as
        the game centred it), if it has moved more than CENTRE_NEAR px. The
        drags go through the middle of the screen. Returns how far it had
        moved, or None if it hadn't (or the two views couldn't be matched)."""
        w, h = self.size
        cx, cy = w // 2, round(h * SCOUT_Y)
        first = None
        for _ in range(RECENTRE_DRAGS):  # one drag; a second only if the first fell short
            shift = off_centre(reference, self.refresh())
            if shift is None:
                break
            if first is None:
                first = shift
                log.info("The village view is %+d,%+d px off where the game put it: dragging it back", *shift)
            dx, dy = -shift[0], -shift[1]
            self.swipe(cx - dx // 2, cy - dy // 2, cx + dx - dx // 2, cy + dy - dy // 2, RECENTRE_DRAG_MS)
            self.wait(RECENTRE_SETTLE, exact=True)
        if first is not None:
            # Still all the way out, only moved: the next zoom-out needn't pinch.
            self._zoomed_view = self.refresh().copy()
        return first

    def _drag_view(self, cx: int, cy: int, dx: int, dy: int) -> None:
        """Move the map by (dx, dy) with a drag through (cx, cy): two, when
        one would be short enough to read as a tap."""
        moves = [(dx, dy)] if math.hypot(dx, dy) >= SCOUT_LEAST else [(dx + SCOUT_LEAST, dy), (-SCOUT_LEAST, 0)]
        for mx, my in moves:
            self.swipe(cx - mx // 2, cy - my // 2, cx + mx - mx // 2, cy + my - my // 2, human.SCOUT_DRAG_MS)
            self.wait(SCOUT_SETTLE, exact=True)
        self.screen = None

    def tap_match(self, match: Match) -> None:
        """A tap near the middle of a matched picture."""
        # Tap somewhere inside the middle of the matched button.
        self.tap(match.x, match.y, jitter=max(0, min(match.w, match.h) // 5))

    def tap_once(self, x: int, y: int) -> None:
        """Send a verified payment input without a transport retry."""
        if self.stop_event.is_set():
            raise Stopped
        self.check_in_front()
        self.device.tap_once(round(x * self.scale), round(y * self.scale))

    def click(self, name: str, threshold: float | None = None, region: Rect | None = None, leftmost: bool = False) -> bool:
        """Taps the picture ``name`` if it shows (the leftmost of several with
        ``leftmost``). True if it was tapped."""
        matches = self.find_all(name, threshold, region)
        if not matches:
            return False
        match = min(matches, key=lambda m: m.x) if leftmost else matches[0]
        log.debug("tap %s at %s (%.2f)", name, match.point, match.score)
        self.tap_match(match)
        self.screen = None
        return True

    def wait_for(self, name: str, timeout: float, interval: float = 0.5, threshold: float | None = None) -> Match | None:
        """Looks for the picture ``name`` every ``interval`` seconds for up to
        ``timeout``: its match, or None."""
        deadline = self.clock() + timeout
        while True:
            self.refresh()
            match = self.find(name, threshold)
            if match or self.clock() >= deadline:
                return match
            self.wait(interval, exact=True)  # a poll: see wait()

    def click_when_visible(self, name: str, timeout: float, threshold: float | None = None, leftmost: bool = False) -> bool:
        """Waits up to ``timeout`` for the picture ``name``, then taps it. True
        if it was tapped."""
        if not self.wait_for(name, timeout, threshold=threshold):
            return False
        return self.click(name, threshold, leftmost=leftmost)
