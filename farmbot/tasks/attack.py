"""Deploy every troop in the bar around the base and see the battle through."""

from __future__ import annotations

import itertools
import logging
import math
import time
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING
from collections.abc import Callable, Iterator
from uuid import uuid4

import cv2
import numpy as np

from farmbot import (
    armybar,
    buildings,
    combat,
    combat_vision,
    deployzone,
    diag,
    human,
    kalman,
    learner,
    live_spells,
    lootspots,
    plan,
    redline as rl,
    result,
    roles,
    tactical_plan,
    tactical_vision,
    text,
)
from farmbot.armybar import Card
from farmbot.config import HEROES, QUAKE_SPELLS, Config
from farmbot.game import VIEW_STILL, Game, T, view_change
from farmbot.geometry import STANDARD_WIDTH, Point, Rect, middle, points_along, scaled
from farmbot.tasks.search import Loot, loot_value, read_loot
from farmbot.tasks.village import open_event_chests, pick_reward

if TYPE_CHECKING:
    import random
    
    from farmbot.config import AttackConfig
    from farmbot.text import Font
    from farmbot.townhall import Village

log = logging.getLogger(__name__)


def deploy_edges(game: Game, cfg: Config, war_map: bool = False) -> tuple[dict[str, list[Point]], Point | None]:
    """Points to drop troops on, per attacked side, and the base centre.

    Tries the red line, then the ring around the building area (by its
    grass or its cluster of buildings, then, on busy scenery, the busy blob
    round the middle: :func:`deployzone.detect_busy`), and fills
    any side still empty from the fixed ``deploy_lines``. ``war_map``: a
    clan war base, whose ground ends at the line (rock and lava beyond
    it): the line isn't judged by the ground around it there. Where each
    side's points came from ("red line", "building ring" or "fixed line")
    is kept in ``game.deploy_origins``.
    """
    screen = game.refresh()
    sides = cfg.attack.sides
    found: dict[str, list[Point]] = {}
    sources: dict[str, str] = {}
    center: Point | None = None
    outline: list[Point] = []  # the whole base's edge, as first found (see :func:`loot_front`)
    detectors = (
        ("red line", cfg.redline.enabled, lambda: rl.detect(screen, cfg.redline), cfg.redline.min_side_points),
        ("building ring", cfg.zone.enabled, lambda: deployzone.detect(screen, cfg.zone), 1),
        # busy scenery round the map: the ring round the base's clutter, cut loose from it
        ("building ring", cfg.zone.enabled, lambda: deployzone.detect_busy(screen, cfg.zone), 1),
    )
    def take(name, result, minimum, on):
        nonlocal center
        if result is None:
            return
        blocked = deployzone.open_ground(on, cfg.zone) if name == "red line" and not war_map else None
        if not outline:
            outline.extend(p for pts in result.sides.values() for p in pts)  # every side's, in use or not
        for side in sides:
            points = result.sides.get(side, [])
            if name == "red line" and not war_map:
                points = on_open_ground(on, points, cfg, blocked, result.rims)
            if side not in found and len(points) >= minimum:
                found[side] = points
                sources[side] = name
                center = center or result.center  # (not from a line none of whose sides were used)

    for name, enabled, detect, minimum in detectors:
        if not enabled or all(s in found for s in sides):
            continue
        take(name, detect(), minimum, screen)
        if name == "red line" and not all(s in found for s in sides):
            # the line pulses: a side too faint on one frame shows on the next
            again = game.refresh()
            take(name, rl.detect(again, cfg.redline), minimum, again)
    lines = fixed_lines(screen.shape[1], cfg)
    for side in sides:
        if side not in found:
            found[side] = lines[side]
            sources[side] = "fixed line"
    floor = button_row_top(game)
    if floor is not None:
        # A side emptied by the filter falls back to its fixed line, filtered
        # the same way: an unfiltered fallback could drop troops on End
        # Battle. Both under the buttons: the fixed line stands, as before.
        for s, pts in found.items():
            kept = [p for p in pts if p[1] < floor]
            if not kept:
                kept = [p for p in lines[s] if p[1] < floor]
                if kept:
                    sources[s] = "fixed line"
            if kept:
                found[s] = kept
    w, h = screen.shape[1], screen.shape[0]
    for s, pts in found.items():
        # The speed button and the Overall Damage on the right: a troop tap there toggles 4x.
        kept = [p for p in pts if not in_corner(p, w, h)]
        found[s] = kept or pts
    log.info("Deploy points: %s", ", ".join(f"{s} {len(found[s])} ({sources[s]})" for s in sides))
    game.deploy_origins = dict(sources)
    game.deploy_outline = outline
    return found, center


BUTTON_ROW_MARGIN = 24  # px on a screen 860 wide kept clear above End Battle's picture: the buttons' outlines
# (Boost Army's and Boost Heroes' too) start about 7 px above the picture's top there, and a troop tap lands up
# to 3 px off (Discord, 30 Nov: 12 px, unscaled, left 2 px at 1177 wide; taps pressed Boost Heroes, and the
# heroes were never placed)
RIGHT_CORNER = (0.88, 0.56, 0.86)  # the speed button and the Overall Damage: x from, y from, y to (screen shares)


def in_corner(point: Point, width: int, height: int) -> bool:
    """``point`` is on the speed button or the Overall Damage, right of the map."""
    x0, y0, y1 = RIGHT_CORNER
    return point[0] >= x0 * width and y0 * height <= point[1] <= y1 * height


def _rhythm(cfg: Config) -> bool:
    """The "Battle rhythm varies" habit is on."""
    return cfg.human.uses("battle_rhythm")


def _wait(game: Game, cfg: Config, seconds: float, shortest: float = human.SHORTEST, note: bool = True) -> None:
    """Wait about ``seconds``: exactly, or, with the battle rhythm varying,
    give or take (``shortest`` 1: a wait for the game to show something,
    which may run long but never short). ``note``: count what it adds to
    the battle (not for a poll while the battle plays itself out)."""
    varied = human.pause(game.rng, seconds, _rhythm(cfg), shortest=shortest)
    if note:
        game.note("battle_rhythm", human.pause_extra(seconds, shortest=shortest), varied - seconds)
    game.wait(varied, exact=True)


def _beat(game: Game, cfg: Config, seconds: float, plain: float = 0.0, shortest: float = human.SHORTEST) -> None:
    """A person's pause of about ``seconds`` with the battle rhythm varying;
    ``plain`` (often none) without it."""
    on = _rhythm(cfg)
    varied = human.pause(game.rng, seconds, shortest=shortest) if on else plain
    game.note("battle_rhythm", seconds + human.pause_extra(seconds, shortest=shortest) - plain, varied - plain)
    if varied:
        game.wait(varied, exact=True)


def _burst(game: Game, cfg: Config, taps: int, gap: float) -> float | list[float]:
    """The pauses between a burst's ``taps``: ``gap`` each, or each its own."""
    pause = human.pauses(game.rng, taps, gap, _rhythm(cfg))
    added = sum(pause[:-1]) - gap * (taps - 1) if isinstance(pause, list) else 0.0
    game.note("battle_rhythm", human.pauses_extra(taps, gap), added)
    return pause


SETTLE = 1.0  # shortest: a wait the game needs (a card's count, a hero landing)


SPEED_SETTLE = 2.5  # s after tapping the speed button before it's looked at again (it changes a moment later)
SPEED_GREEN = 0.3  # share of the button that's green, at least (grey: just pressed, not to be tapped)


def speed_up(game: Game, cfg: Config) -> bool:
    """Tap the speed button if it shows "1x" on the screen last taken, so the
    battle plays at 4x. It usually shows only in a battle's last minute;
    during some events, from the start. Asked once the whole army is down,
    heroes and siege too, and their abilities fired (sped up sooner, the
    troops walk in before the rest are placed), then on each look while the
    battle runs. The button toggles: tapped again it goes back to 1x. So it
    is tapped only when it reads "1x" (not "4x", which the 1x picture
    matches nearly as well), is green (grey: just pressed), and wasn't
    tapped in the last SPEED_SETTLE seconds."""
    if getattr(game, "combat_v2", False) and (
        game.later_spells or game.reward_cards or game.unfinished_pages or game.reward_needs_sweep
        or getattr(game, "abilities_waiting", False) or game.recharging
        or game.reward_pending is not None or game.check_bar_end
    ):
        return False
    if not cfg.attack.speed_up or not game.has(T.SPEED):
        return False
    if game.clock() - getattr(game, "speed_tapped_at", -SPEED_SETTLE) < SPEED_SETTLE:
        return False
    one = game.find(T.SPEED)
    if one is None:
        return False
    if game.has(T.SPEED_ON):
        four = game.find(T.SPEED_ON, threshold=0.3, region=Rect(one.x - one.w, one.y - one.h, one.w * 2, one.h * 2))
        if four is not None and four.score >= one.score:
            return False  # already 4x
    box = game.screen[max(one.y - one.h // 2, 0):one.y + one.h // 2, max(one.x - one.w // 2, 0):one.x + one.w // 2]
    hsv = cv2.cvtColor(box, cv2.COLOR_BGR2HSV) if box.size else None
    if hsv is None or float(((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 90)).mean()) < SPEED_GREEN:
        return False  # grey: pressed a moment ago, changing
    # A partial recovery clears its retry record while the stack is still live.
    if getattr(game, "combat_v2", False) and _active_troops(game, cfg):
        return False
    game.tap_match(one)
    game.speed_tapped_at = game.clock()
    log.info("Battle speed: 4x")
    return True


DAMAGE_JUMP = 30  # league: an Overall Damage reading this many points above the last one is a misread
LEAGUE_TAPS = 12  # league bonus farming: taps in one go, at least (fewer looks at the card between)
LEAGUE_LOOK = 0.5  # s between looks at the Overall Damage while waiting for it
LEAGUE_READS = 2  # readings in a row at the damage wanted before leaving (one misread doesn't end it)
DAMAGE_FONT = "fonts/capital"  # the Overall Damage's digits: the same white outlined ones as the Capital map's %


def league_settings(cfg: Config) -> Config:
    """The settings a league bonus battle is fought with: everything down at
    once, as fast as it goes, round the whole base (heroes too, their
    abilities straight away, the Earthquakes anywhere); no waves, walks,
    funnels or waits that only pay off in a long battle. The battle is left
    on the Overall Damage (see :func:`finish_battle`), not the loot."""
    a = cfg.attack
    fast = replace(a, placement="spread", waves=1, troop_speed=9, wave_speed=9, hero_walk="off", funnel="off",
                   quake_aim="spots", spell_placement="spread", hero_ability_delay=0.0, ability_health=0.0,
                   taps_per_batch=max(a.taps_per_batch, LEAGUE_TAPS),
                   end_at_loot_share=0.0,  # (the bonus wants the damage: not left once most of the loot is in)
                   end_at_damage=0.0, end_at_stars=0)  # (nor before its damage, at a lower one or a star)
    return replace(cfg, attack=fast)


def damage_font(game: Game) -> Font | None:
    """The Overall Damage's digits, or None without them."""
    try:
        return game.vision.font(DAMAGE_FONT)
    except (FileNotFoundError, ValueError, AttributeError):
        return None


def button_row_top(game: Game) -> int | None:
    """Top of the row of battle buttons (End Battle, Boost Army, Boost
    Heroes, Next): taps at or below it could press one of them, so no troop
    is dropped there. ``None`` if neither End Battle nor Next is seen."""
    tops = [m.y - m.h // 2 for name in (T.END_BATTLE, T.NEXT) if game.has(name)
            for m in game.find_all(name)[:1]]
    width = game.screen.shape[1] if game.screen is not None else STANDARD_WIDTH
    return round(min(tops) - scaled(BUTTON_ROW_MARGIN, width)) if tops else None


POINT_MAX_BLOCKED = 0.5  # a red-line point with more non-ground around it is dropped
SIDE_MAX_BLOCKED = 0.2  # and a side whose points typically have more is not trusted
TEXTURE_SIDE_MAX = 0.2  # with no grass to judge by: a side whose points are typically busier with edges is a wall's
# Grass in shade (the skull jungle's forest) reads partly as non-ground: a
# side just over SIDE_MAX_BLOCKED is still trusted where its points sit on
# plain ground, hardly any edges round them.
SHADED_SIDE_MAX = 0.35
PLAIN_SIDE_MAX = 0.1


def on_open_ground(screen: np.ndarray, points: list[Point], cfg: Config, blocked: np.ndarray | None = None,
                   rims: bool = False) -> list[Point]:
    """Red-line points that sit on open ground. The real boundary runs over
    grass; wall edges that look like it (golden walls do) sit among
    buildings, so a side whose points are mostly cluttered is dropped.
    ``blocked``: the screen's ``deployzone.open_ground``, if already made.
    ``rims``: a line found along the rims of ground of its colour
    (``RedLine.rims``): wall edges inside a base can look like that too,
    so with no grass to judge by it isn't used.

    With hardly any grass or dirt on screen (a city's paving, a stone
    floor, snow, ice) the ground's colour tells nothing; there a point is
    judged by how busy with edges it is round about instead
    (:func:`deployzone.texture`): the line runs over plain ground, a
    (golden) wall's edge through a clutter of buildings. Texture also
    rescues a side on grass in shade, just over the grass limit
    (``SHADED_SIDE_MAX``), whose points are plain round about."""
    if not points:
        return points
    if blocked is None:
        blocked = deployzone.open_ground(screen, cfg.zone)
    most, side_most = POINT_MAX_BLOCKED, SIDE_MAX_BLOCKED
    if deployzone.unknown_ground(blocked):
        if rims:
            return []
        blocked, most, side_most = deployzone.texture(screen), deployzone.TEXTURE_BUSY, TEXTURE_SIDE_MAX
    shares = [float(blocked[y, x]) for x, y in points]
    kept = [p for p, b in zip(points, shares) if b <= most]
    if not kept:
        return []
    typical = sorted(b for b in shares if b <= most)[len(kept) // 2]
    if typical > side_most:
        if side_most != SIDE_MAX_BLOCKED or typical > SHADED_SIDE_MAX:
            return []
        busy = deployzone.texture(screen)
        if sorted(float(busy[y, x]) for x, y in kept)[len(kept) // 2] > PLAIN_SIDE_MAX:
            return []
    return kept


def fixed_lines(width: int, cfg: Config) -> dict[str, list[Point]]:
    """Points along the configured ``deploy_lines``. They are for a screen
    ``deploy_lines_width`` wide; the map is centred, so they shift with the
    screen's width, and points that end up off screen are dropped."""
    shift = (width - cfg.attack.deploy_lines_width) // 2
    lines = {}
    for side, (x1, y1, x2, y2) in cfg.attack.deploy_lines.items():
        line = points_along((x1 + shift, y1), (x2 + shift, y2), 12)
        lines[side] = [p for p in line if 10 <= p[0] < width - 10] or line
    return lines


class DeployPoints:
    """Endless deploy points that alternate between sides and walk along
    each side, so troops spread around the base. A batch can be taken from
    one side (:meth:`take`), so a side whose points the game refuses (a
    guessed line running through a base that fills the map, say) shows up,
    and is dropped: troops then go only where they land."""

    def __init__(self, edges: dict[str, list[Point]], sides: list[str], rng=None, human_like: bool = False,
                 spare: list[str] | tuple[str, ...] = ()):
        # ``spare``: sides kept back ("Fewer sides some battles"), brought in
        # if the game refuses the ones in use, so troops always have somewhere to go.
        # Human-like: each side's points from a random one, in a random
        # direction, and the sides in a new order each battle (the same
        # points: only where along them, and which side first).
        self.rng, self.human_like = rng, human_like and rng is not None
        on = self.human_like
        self.streams = {s: itertools.cycle(human.walk(rng, edges[s], on)) for s in [*sides, *spare]
                        if edges.get(s)}
        if not self.streams:
            raise RuntimeError("no deploy points on any side")
        first = [s for s in self.streams if s in sides] or list(self.streams)
        self.reserve = [s for s in self.streams if s not in first]
        self.live = human.order(rng, first, on) if on else first
        self.misses: dict[str, int] = {}
        self.turn = 0
        self.seen_land: set[str] = set()  # sides where troops have landed
        self.redrawn: set[str] = set()  # sides moved onto the red line a refusal showed
        self.war_map = False  # a clan war base: the red line isn't judged by the ground around it
        self.dropped: dict[str, int] = {}  # troop taps per side
        self.spots: list[tuple[str, Point, float]] = []  # where units went out: side, point, how many
        self.all_round = False  # league bonus farming: each batch round every side, a tap each (not one side's)
        self.round_sides: list[str] = []  # the sides the last :meth:`round` batch went to
        self.center = base_center(edges)
        self.stepped: dict[int, Point] = {}  # hero/siege cards (by x) the game refused: where to try next

    def __iter__(self) -> DeployPoints:
        return self

    def _side(self) -> str:
        side = self.live[self.turn % len(self.live)]
        self.turn += 1
        return side

    def __next__(self) -> Point:
        return next(self.streams[self._side()])

    def take(self, count: int) -> tuple[str, list[Point]]:
        """``count`` points along one side, the sides taking turns. Human-
        like, now and then one is passed over: a person's taps along a side
        aren't evenly spaced."""
        side = self._side()
        stream = self.streams[side]
        batch = []
        for _ in range(count):
            if self.human_like and self.rng.random() < SKIP_POINT:
                next(stream)
            batch.append(next(stream))
        self.dropped[side] = self.dropped.get(side, 0) + count
        return side, batch

    def line(self, units: int) -> tuple[str, list[Point]]:
        """A stretch of one side for a finger to slide along with ``units``
        streaming out: its next points, as far as they follow on from one
        another (not across the gap between the side's two ends), about
        SLIDE_PER_UNIT of it for each unit. One point: no room to slide."""
        side = self._side()
        stream = self.streams[side]
        path = [next(stream)]
        length = 0.0
        while length < units * human.SLIDE_PER_UNIT and len(path) < LINE_POINTS:
            point = next(stream)
            step = math.hypot(point[0] - path[-1][0], point[1] - path[-1][1])
            if step > human.SLIDE_JUMP or point in path:
                break
            path.append(point)
            length += step
        self.dropped[side] = self.dropped.get(side, 0) + 1
        return side, path

    def round(self, count: int) -> list[Point]:
        """``count`` troop taps round the sides, a point each."""
        batch, self.round_sides = [], []
        for _ in range(count):
            side = self._side()
            self.dropped[side] = self.dropped.get(side, 0) + 1
            self.round_sides.append(side)
            batch.append(next(self.streams[side]))
        return batch

    def went(self, side: str, points: list[Point], units: int) -> None:
        """``units`` went out on ``points`` of ``side`` (seen on the card's count)."""
        if units > 0 and points:
            self.spots += [(side, point, units / len(points)) for point in points]

    def heart(self) -> tuple[str, Point, int] | None:
        """Where the troops are thickest: the point units went out on with
        the most of them within HEART_REACH of it, as (side, point, how
        many), or None if none were seen to go out."""
        best = None
        for side, (x, y), _ in self.spots:
            if side not in self.live:
                continue
            near = sum(n for _, (px, py), n in self.spots if math.hypot(px - x, py - y) <= HEART_REACH)
            if best is None or near > best[2]:
                best = (side, (x, y), near)
        return None if best is None else (best[0], best[1], round(best[2]))

    def busiest(self) -> str | None:
        """The side most troops went to (of those still in use), if any did."""
        sides = [s for s in self.live if self.dropped.get(s)]
        return max(sides, key=lambda s: self.dropped[s]) if sides else None

    def on_side(self, side: str) -> Iterator[Point]:
        """Points along just ``side``."""
        stream = self.streams[side]
        while True:
            yield next(stream)

    def refused(self, side: str) -> bool:
        """A batch from ``side`` went nowhere: after SIDE_REFUSALS of them
        in a row the side is dropped. True while there are other sides to
        try (False: this is the last one)."""
        if len(self.live) == 1 and self.reserve:
            log.info("Deploy points: the %s side is refused; bringing in %s", side, ", ".join(self.reserve))
            self.live += self.reserve
            self.reserve = []
        if len(self.live) == 1:
            return False
        self.misses[side] = self.misses.get(side, 0) + 1
        if self.misses[side] >= SIDE_REFUSALS and side in self.live:
            self.live.remove(side)
            log.info("Deploy points: the %s side is refused; using %s", side, ", ".join(self.live))
        return True

    def landed(self, side: str) -> None:
        """Troops landed on ``side``: its misses are forgotten."""
        self.misses[side] = 0
        self.seen_land.add(side)

    def redraw(self, side: str, screen: np.ndarray, cfg: Config) -> bool:
        """A batch from ``side`` was refused, and a refused tap makes the
        game show the red line: read it off ``screen`` and move the sides
        it shows (that haven't landed troops yet) onto it, once each. True
        if ``side`` moved."""
        if side in self.redrawn or not cfg.redline.enabled:
            return False
        self.redrawn.add(side)
        found = rl.detect(screen, cfg.redline)
        if found is None:
            return False
        moved = []
        for s, points in found.sides.items():
            if s not in self.streams or (s != side and (s in self.seen_land or s in self.redrawn)):
                continue
            if not self.war_map:
                points = on_open_ground(screen, points, cfg, rims=found.rims)
            if len(points) >= cfg.redline.min_side_points:
                self.streams[s] = itertools.cycle(human.walk(self.rng, points, self.human_like))
                self.redrawn.add(s)
                self.misses[s] = 0
                moved.append(s)
        if moved:
            log.info("Deploy points: the red line showed; %s moved onto it", ", ".join(moved))
        return side in moved

    def restore(self) -> None:
        """Every side back (the taps were lost, not refused)."""
        self.live = [s for s in self.live if s in self.streams] + [s for s in self.streams if s not in self.live]
        self.reserve = []
        self.misses.clear()


SIDE_REFUSALS = 2  # batches in a row a side's points go nowhere before it's dropped
SKIP_POINT = 0.2  # human-like: chance a point along a side is passed over


def cycle_points(edges: dict[str, list[Point]], sides: list[str], rng: random.Random | None = None,
                 human_like: bool = False, spare: list[str] | tuple[str, ...] = ()) -> DeployPoints:
    """Deploy points round ``sides`` in turn (:class:`DeployPoints`)."""
    return DeployPoints(edges, sides, rng, human_like, spare)


GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))  # each spread spell this far round from the last: evenly round, any count
SPREAD_JITTER = 0.15  # spread spells: this share in or out of the reach, and of a radian round, at random
RING_GAP = math.radians(15)  # no deploy point this near a direction (cut off by the buttons): the ring's ellipse there


def _ring(edges: dict[str, list[Point]], center: Point | None):
    """The base's centre and a function giving, for a direction (in the
    base's own proportions: radians round an ellipse), the point of the
    deploy ring that way."""
    every = [p for pts in edges.values() for p in pts]
    cx, cy = center or base_center(edges)
    rx = max(*(abs(x - cx) for x, _ in every), 1)
    ry = max(*(abs(y - cy) for _, y in every), 1)
    angles = [(math.atan2((y - cy) / ry, (x - cx) / rx), (x, y)) for x, y in every]

    def toward(angle: float) -> tuple[float, float]:
        def off(a: float) -> float:
            return abs((a - angle + math.pi) % math.tau - math.pi)

        gap, point = min(((off(a), p) for a, p in angles), key=lambda t: t[0])
        if gap > RING_GAP:
            return cx + rx * math.cos(angle), cy + ry * math.sin(angle)
        return point

    return (cx, cy), toward, min(rx, ry)


def spell_points(edges: dict[str, list[Point]], center: Point | None, reach: float,
                 rng: random.Random | None = None) -> Iterator[Point]:
    """Spread spells: points ``reach`` of the way from the centre to the
    deploy ring, evenly round the centre (each one a golden angle on from
    the last, from a random start), a little in or out at random. However
    many spells there are, they go all round the base, not in a row."""
    (cx, cy), toward, _ = _ring(edges, center)
    start = rng.random() * math.tau if rng is not None else 0.0
    for k in itertools.count():
        angle, out = start + k * GOLDEN_ANGLE, reach
        if rng is not None:
            angle += rng.uniform(-SPREAD_JITTER, SPREAD_JITTER)
            out *= 1 + rng.uniform(-SPREAD_JITTER, SPREAD_JITTER)
        x, y = toward(angle)
        yield round(cx + (x - cx) * out), round(cy + (y - cy) * out)


SPOT_REACH = 0.4  # random spell spot: this share of the way from the centre to the deploy ring, at most (the middle half)
SPOT_MOVE = 0.5  # a random spot is at least this share of SPOT_REACH from the last battle's
SPOT_TRIES = 30


def spell_spot(edges: dict[str, list[Point]], center: Point | None, how: str, rng: random.Random,
               last: Point | None = None) -> Point:
    """The one spot for spells cast together: the middle of the base, or a
    random spot within its middle half, a new one each battle (well away
    from ``last``, the last battle's). The deploy ring lies outside the
    walls, so "half the base" is under half the way out to it."""
    (cx, cy), toward, near = _ring(edges, center)
    if how != "random":
        return round(cx), round(cy)
    spot = (round(cx), round(cy))
    for _ in range(SPOT_TRIES):
        x, y = toward(rng.random() * math.tau)
        reach = SPOT_REACH * math.sqrt(rng.random())  # sqrt: spread evenly over the area, not bunched at the centre
        spot = round(cx + (x - cx) * reach), round(cy + (y - cy) * reach)
        if last is None or math.dist(spot, last) >= SPOT_MOVE * SPOT_REACH * near:
            break
    return spot


def spell_aim(edges: dict[str, list[Point]], center: Point | None, focus: list[str] | None,
              acfg: AttackConfig, rng: random.Random,
              last: Point | None = None) -> Point:
    """The spells' one spot this battle. Fought for stars, they follow the
    push (``focus``: its sides): its spot, or with "random" somewhere
    round it, new each battle. Else :func:`spell_spot`."""
    if not focus:
        return spell_spot(edges, center, acfg.spell_spot, rng, last)
    px, py = plan.push_spot(edges, center, focus, acfg.star_spell_depth)
    if acfg.spell_spot != "random":
        return px, py
    _, _, near = _ring(edges, center)
    spot = (px, py)
    for _ in range(SPOT_TRIES):
        angle, reach = rng.random() * math.tau, SPOT_REACH * near * 0.5 * math.sqrt(rng.random())
        spot = round(px + reach * math.cos(angle)), round(py + reach * math.sin(angle))
        if last is None or math.dist(spot, last) >= SPOT_MOVE * SPOT_REACH * near * 0.25:
            break
    return spot


def _cards_like(game: Game, spells: list[Card], name: str) -> list[Card] | None:
    """The cards of ``spells`` that show the picture ``name`` (None: there's no such picture)."""
    if not game.vision.library.has(name):
        return None
    [(_, picture)] = game.vision.library.get(name)[:1]
    screen = game.refresh()
    return [c for c in spells if armybar.card_is(screen, c, picture)]


def spells_to_cast(game: Game, spells: list[Card], cfg: Config) -> list[Card]:
    """The spell cards to use: all of them, only the Bat Spells, or the
    Bat Spells and Earthquakes (see :func:`quake_cards` for which those are).
    Never the Invisibility Spells: spread round the base they hide nothing
    (a hero walk casts its own on the walker)."""
    if not spells:
        return spells
    hidden = _cards_like(game, spells, T.INVISIBILITY_SPELL_CARD) or []
    if hidden:
        log.info("Reserving %d Invisibility Spell card(s) for targeted use", len(hidden))
        spells = [c for c in spells if c not in hidden]
    if cfg.attack.spells in ("all", "auto") or not spells:
        return spells
    bats = _cards_like(game, spells, T.BAT_SPELL_CARD)
    if bats is None:
        log.warning("No Bat Spell picture (%s.png): casting no Bat Spells", T.BAT_SPELL_CARD)
        bats = []
    quakes = quake_cards(game, spells) if cfg.attack.spells == "earthquake" else []
    if cfg.attack.spells == "earthquake" and not game.vision.library.has(T.EARTHQUAKE_SPELL_CARD):
        log.warning("No Earthquake Spell picture (%s.png): casting no Earthquakes", T.EARTHQUAKE_SPELL_CARD)
    totems = totem_cards(game, spells)  # (always: they tank for the troops, whichever spells are cast)
    revives = revive_cards(game, spells)  # (always: for the heroes, whichever spells are cast)
    chosen = [c for c in spells if c in bats or c in quakes or c in totems or c in revives]
    if len(chosen) < len(spells):
        log.info("Casting %d Bat Spell card(s)%s%s; leaving %d other spell card(s)",
                 len([c for c in chosen if c in bats]), f" and {len(quakes)} Earthquake card(s)" if quakes else "",
                 f" and {len(totems)} Totem card(s)" if totems else "", len(spells) - len(chosen))
    return chosen


REVIVE_CARD = f"{roles.UNIT_DIR}/{roles.REVIVE_NAME}"  # the Revive Spell card's picture


def revive_cards(game: Game, spells: list[Card]) -> list[Card]:
    """The Revive Spell cards among ``spells`` (none without their picture)."""
    return (_cards_like(game, spells, REVIVE_CARD) or []) if spells else []


def totem_cards(game: Game, spells: list[Card]) -> list[Card]:
    """The Totem Spell cards among ``spells`` (none without their picture)."""
    return (_cards_like(game, spells, T.TOTEM_SPELL_CARD) or []) if spells else []


def quake_cards(game: Game, spells: list[Card]) -> list[Card]:
    """The Earthquake Spell cards among ``spells`` (none without their picture)."""
    return (_cards_like(game, spells, T.EARTHQUAKE_SPELL_CARD) or []) if spells else []


QUAKE_SPOTS = 5  # Earthquake spots at most: a card whose count isn't read stops there


def quake_spots(first: Point, edges: dict[str, list[Point]], center: Point | None,
                rng: random.Random) -> Iterator[Point]:
    """Where Earthquakes go, a few at a time: the spells' spot first, then
    new random spots in the middle half, each well away from the last."""
    spot = first
    while True:
        yield spot
        spot = spell_spot(edges, center, "random", rng, spot)


def cast_quakes(game: Game, card: Card, spots: Iterator[Point], count: int | None, cfg: Config) -> None:
    """The Earthquakes on ``card``, ``quakes_per_spot`` on a spot, then the
    next ones on the next spot, until the card's spent. No spot gets more
    than ``quakes_per_spot``: that many break its wall and more are wasted
    there, so what's left over goes on the next spot, further in (5 by 4: 4,
    then 1 on the next wall; 11 by 4: 4, 4 and 3)."""
    per = cfg.attack.quakes_per_spot
    left = count
    groups = QUAKE_SPOTS if count is None else max(1, -(-count // per))
    for group in range(groups):
        spot = next(spots)
        taps = per if left is None else (left if group == groups - 1 else min(per, left))
        game.tap(*card.center)
        _wait(game, cfg, 0.1, SETTLE)
        game.tap_many([spot] * taps, jitter=3, pause=max(SPELL_GAP, QUAKE_GAP) if _rhythm(cfg) else QUAKE_GAP)
        _wait(game, cfg, 0.3, SETTLE)
        if left is None:
            log.info("Earthquakes: %d on %s", taps, spot)
        else:
            left -= taps
            went = taps - _top_up_quakes(game, card, spot, left, taps, cfg)
            log.info("Earthquakes: %d of %d on %s", went, taps, spot)
        # (a known count was just checked on a screen taken after the taps)
        if (left is not None and left <= 0) or armybar.is_spent(
                game.screen if left is not None else game.refresh(), card, cfg.bar):
            return


QUAKE_GAP = 0.12  # s between Earthquakes on one spot at the least: taps on one spot closer than
# that, the game took some as one (issue 28: 2 or 3 of 4 went down)
QUAKE_TOP_UPS = 2  # times the Earthquakes a spot missed are tapped again


def _settled_count(game: Game, card: Card, cfg: Config) -> int | None:
    """The card's count once it reads the same twice running (the number
    can lag the last spell by a moment), or ``None`` if it won't settle or
    can't be read."""
    first = read_count(game, card, cfg)
    for _ in range(3):
        game.wait(0.25, exact=True)
        game.refresh()
        now = read_count(game, card, cfg)
        if now == first:
            return now
        first = now
    return None


def _top_up_quakes(game: Game, card: Card, spot: Point, left: int, taps: int, cfg: Config) -> int:
    """After ``taps`` Earthquakes on ``spot``: the card should hold ``left``.
    Any it still holds beyond that didn't go down, so they're tapped there
    again, slower, a few times at most; never more than the spot was meant
    to get (the rest are the next spot's). Returns how many still didn't go."""
    missing = 0
    for attempt in range(QUAKE_TOP_UPS + 1):
        if armybar.is_spent(game.refresh(), card, cfg.bar):
            return 0  # all gone (no count to read on a spent card)
        now = read_count(game, card, cfg)
        if now is not None and now > left:  # (a count still catching up reads high, never low)
            now = _settled_count(game, card, cfg)
        if now is None or now <= left:
            return 0 if now is not None else missing  # all went down, or there's no telling
        missing = min(now - left, taps)
        if attempt == QUAKE_TOP_UPS:
            break
        log.info("Earthquakes: %d of %d didn't go down on %s; again", missing, taps, spot)
        game.tap(*card.center)
        _wait(game, cfg, 0.15, SETTLE)
        game.tap_many([spot] * missing, jitter=3, pause=QUAKE_GAP * 2)
        _wait(game, cfg, 0.3, SETTLE)
    log.warning("Earthquakes: %d of %d still didn't go down on %s", missing, taps, spot)
    return missing


# Earthquakes on the troops' way in ("path"): each spot this share of the way
# from the stretch the troops go down on to the base's centre. The deploy
# line lies a little outside the walls: the first opens the outer walls in
# front of them, the next the walls round the core.
QUAKE_DEPTHS = (0.3, 0.55, 0.8)
QUAKE_CLEAR = 45.0  # px on a screen 860 wide: an Earthquake spot is this far from the troops' deploy points at least
QUAKE_STEP = 0.05  # ...moved this share further in at a time until it is
QUAKE_DEEPEST = 0.9


def path_spots(edges: dict[str, list[Point]], center: Point | None, sides: list[str],
               width: int = STANDARD_WIDTH) -> Iterator[Point]:
    """Where Earthquakes go on the troops' way in from ``sides`` (their
    stretches in ``edges``): the outer walls in front of them first, then
    deeper toward the core; any more spots on the deepest. Never on the
    grass the troops go down on: a deploy line far out from the walls (a
    wide field, the fixed lines) puts a share of the way in still outside
    them, so a spot that near the troops' points goes further in."""
    near = [p for s in sides for p in edges.get(s, [])]
    clear = scaled(QUAKE_CLEAR, width)
    for depth in itertools.chain(QUAKE_DEPTHS, itertools.repeat(QUAKE_DEPTHS[-1])):
        spot = plan.push_spot(edges, center, sides, depth)
        while near and depth < QUAKE_DEEPEST and min(math.dist(spot, p) for p in near) < clear:
            depth = min(depth + QUAKE_STEP, QUAKE_DEEPEST)
            spot = plan.push_spot(edges, center, sides, depth)
        yield spot


def quake_front(edges: dict[str, list[Point]], troop_edges: dict[str, list[Point]], center: Point | None,
                sides: list[str], push: list[str] | None, origins: dict[str, str],
                rng: random.Random, width: int
                ) -> tuple[list[str], dict[str, list[Point]]]:
    """Where the troops go in behind the Earthquakes: the push's sides when
    fought for stars, else one side (the widest found on the base itself; the
    one with the most points if none was), and on each only its stretch
    facing the quakes' line, so the whole army goes through the opening
    together. Returns those sides and the troops' points with the stretches."""
    have = [s for s in sides if troop_edges.get(s)]
    if not have:
        return sides, troop_edges
    entry = [s for s in push or [] if s in have]
    if not entry:
        entry = plan.focus_sides(troop_edges, origins, have, "side", rng) or [
            max(have, key=lambda s: len(troop_edges[s]))]
    at = plan.push_spot(troop_edges, center, entry, 0.0)  # the middle of the entry's points
    return entry, {**troop_edges, **{s: lootspots.front(troop_edges[s], at, width) for s in entry}}


FUNNEL_REACH = 1.6  # a funnel's two ends: this many FRONT_REACHes either way of the middle of the way in
FUNNEL_TROOPS = 2  # funnel "troops": this many units of the first troop card at each end
FUNNEL_WAIT = 6.0  # s for the funnel to clear the outside before the main army goes in
HERO_LEAD_REACH = 0.7  # push_lead "heroes": the heroes this many FRONT_REACHes either way of the troops' drop,
# close enough to clear what stands right in front of it (FUNNEL_REACH's ends left that to the troops, who
# then went round the base after it)
HERO_LEAD_WAIT = 10.0  # s for the leading heroes to clear the front before the Earthquakes and the troops
TIGHT_REACH = 35.0  # px on a screen 860 wide: push_lead "heroes": the troops' drop either way of the way in's middle


def tight_front(points: list[Point], at: Point, width: int) -> list[Point]:
    """push_lead "heroes": the troops' drop, the few points of ``points``
    nearest ``at`` (the middle of the way in), so they all go through the
    opening the heroes cleared either side of, none wandering round outside."""
    nearest = min(points, key=lambda p: math.dist(p, at))
    reach = scaled(TIGHT_REACH, width)
    return [p for p in points if math.dist(p, nearest) <= reach] or [nearest]


def funnel_ends(edges: dict[str, list[Point]], sides: list[str], at: Point, width: int,
                share: float = FUNNEL_REACH) -> tuple[Point, Point] | None:
    """The two ends of a funnel round ``at`` (the middle of the way in), on
    the deploy points of ``sides`` (their whole length): the point nearest
    FUNNEL_REACH away on one side of it, then the one nearest that far on the
    other (well away from the first). None without points both ways.
    ``share``: how far, in FRONT_REACHes, if not FUNNEL_REACH."""
    points = [p for s in sides for p in edges.get(s, [])]
    if not points:
        return None
    reach = lootspots.scaled(lootspots.FRONT_REACH * share, width)
    first = min(points, key=lambda p: abs(math.dist(p, at) - reach))
    other = [p for p in points if math.dist(p, first) >= reach]
    if not other:
        return None
    second = min(other, key=lambda p: abs(math.dist(p, at) - reach))
    return first, second


WARDEN_BUTTON = (0.72, 0.87)  # the green walk/fly button on his card (before he's out): across, down, in card shares
WARDEN_PICKS = {"ground": T.WARDEN_GROUND, "air": T.WARDEN_AIR}  # the picker's two Wardens, by the icon on each
WARDEN_PICK_LIKENESS = 0.78  # (30 Nov: each icon 1.00 on its own Warden, 0.72 at most anywhere else;
# 1 Dec: the cloud 0.83 on its Warden, 0.63 elsewhere; the boot 0.91, 0.69 on the cloud's Warden)
WARDEN_PICK_UP = 0.4  # the picker opens above the troop bar: within this share of the screen's height over it


def warden_pick(game: Game, screen: np.ndarray, card: Card, want: str) -> Point | None:
    """Where the picker opened over the Warden's card shows the Warden who
    walks ("ground", a boot on him) or flies ("air", a cloud): the middle of
    the best match of that icon, or None if it isn't there. The match must
    also be more like that icon than the other one there (the bar is low
    enough for the cloud's 0.83 of 1 Dec, so a boot mustn't pass for it)."""
    name = WARDEN_PICKS[want]
    library = game.vision.library
    if not library.has(name):
        return None
    top = max(card.top - int(WARDEN_PICK_UP * screen.shape[0]), 0)
    area = screen[top:card.top]
    other = [p for n, pictures in WARDEN_PICKS.items() if n != want and library.has(pictures)
             for _, p in library.get(pictures)]
    best, at = WARDEN_PICK_LIKENESS, None
    for _, picture in library.get(name):
        if area.shape[0] < picture.shape[0] or area.shape[1] < picture.shape[1]:
            continue
        result = cv2.matchTemplate(area, picture, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(result)
        if score < best:
            continue
        spot = area[y:y + picture.shape[0], x:x + picture.shape[1]]
        if any(p.shape[:2] == spot.shape[:2]
               and cv2.matchTemplate(spot, p, cv2.TM_CCOEFF_NORMED)[0, 0] >= score for p in other):
            continue  # more like the other Warden's icon
        best, at = score, (x + picture.shape[1] // 2, top + y + picture.shape[0] // 2)
    return at


def army_kind(game: Game, cards: list[Card]) -> str | None:
    """"air" or "ground": what most of the troop cards are, by the pictures
    the user has of each kind's cards; None if not known."""
    library = game.vision.library

    def pictures(name: str) -> list:
        return [p for _, p in library.get(name)] if library.has(name) else []

    units = [c for c in cards if c.kind == "troop"]
    return plan.army_kind(game.screen, units, pictures(T.AIR_CARDS), pictures(T.GROUND_CARDS), armybar.card_is)


def set_warden_mode(game: Game, cfg: Config, cards: list[Card], singles: list[Card]) -> None:
    """Before anyone goes down: the Grand Warden walks or flies as
    ``warden_mode`` says ("auto": as the army does: 30 Nov, he walked behind
    an air army). The green button on his card opens a picker of the two;
    the one wanted is picked (picking it again changes nothing, so his mode
    needn't be read first). Not found there, the picker is shut again."""
    how = cfg.attack.warden_mode
    if how == "off" or not singles:
        return
    want = army_kind(game, cards) if how == "auto" else how
    if want is None:
        return
    warden = warden_card(game, singles)
    if warden is None or not game.vision.library.has(WARDEN_PICKS[want]):
        return
    w, h = warden.right - warden.left, warden.bottom - warden.top
    button = (warden.left + round(WARDEN_BUTTON[0] * w), warden.top + round(WARDEN_BUTTON[1] * h))
    game.tap(*button)
    _wait(game, cfg, 0.6, SETTLE)
    at = warden_pick(game, game.refresh(), warden, want)
    if at is None:
        log.warning("Grand Warden: the walk/fly picker didn't show him %s: left as he is",
                    "flying" if want == "air" else "walking")
        game.tap(*button)  # (shut it again, if it opened)
        _wait(game, cfg, 0.4, SETTLE)
        return
    game.tap(*at)
    _wait(game, cfg, 0.4, SETTLE)
    log.info("Grand Warden: set to %s, %s", "fly" if want == "air" else "walk",
             f"as the {want} army" if how == "auto" else "as the settings say",
             extra=diag.links(("Grand Warden", "attack.warden_mode")))


def warden_card(game: Game, singles: list[Card]) -> Card | None:
    """The Grand Warden's card among ``singles`` (by his picture), if known."""
    if not singles or not game.vision.library.has(T.WARDEN_CARD):
        return None
    pictures = [picture for _, picture in game.vision.library.get(T.WARDEN_CARD)]
    screen = game.refresh()
    return next((c for c in singles if any(armybar.card_is(screen, c, p) for p in pictures)), None)


FLANK_CLEARER_PRIORITY: dict[str, int] = {
    "baby_dragon": 100,
    "electro_dragon": 95,
    "valkyrie": 92,
    "super_barbarian": 90,
    "wizard": 88,
    "minion": 85,
    "super_minion": 85,
    "archer": 82,
    "thrower": 80,
    "bowler": 78,
    "dragon": 75,
    "witch": 72,
    "pekka": 68,
}
NO_FLANK_UNITS: frozenset[str] = frozenset({
    "healer",
    "wall_breaker",
    "super_wall_breaker",
    "root_rider",
    "lava_hound",
    "ice_hound",
    "golem",
    "ice_golem",
    "giant",
    "yeti",
    "super_yeti",
    "balloon",
    "hog_rider",
    "miner",
})


def _funnel_troop_card(game: Game, troops: list[Card], counts: dict[Card, int | None],
                       found: dict[Card, str] | None, prefer_funnel: bool) -> Card:
    """Pick a flank-clearing troop card rather than heavy tanks, healers, or wall breakers."""
    candidates = [c for c in troops if counts.get(c) is None or counts[c] > 2] or list(troops)
    names = dict(found or {})
    if prefer_funnel and len(candidates) > 1 and not any(names.get(c) for c in candidates):
        library = getattr(getattr(game, "vision", None), "library", None)
        if library is not None and getattr(game, "screen", None) is not None:
            pics = roles.pictures(library)
            if pics:
                names.update(roles.identify(game.screen, candidates, pics))

    if any(names.get(c) for c in candidates):
        def _flank_score(c: Card) -> int:
            unit = names.get(c)
            if not unit:
                return 20
            if unit in FLANK_CLEARER_PRIORITY:
                return FLANK_CLEARER_PRIORITY[unit]
            if unit in NO_FLANK_UNITS or roles.troop_rank(unit) in (roles.TANK, roles.BREAKER):
                return -10
            return 60 if roles.troop_rank(unit) in (roles.MELEE, roles.RANGED) else 30

        return max(candidates, key=_flank_score)

    card = candidates[0]
    if prefer_funnel and len(troops) >= 2:
        c0, c1 = counts.get(troops[0]), counts.get(troops[1])
        # Legacy fallback when unit names are unknown: balloons/tanks lead slot 0, chain clearers sit in slot 1.
        if c0 is not None and c1 is not None and c0 >= 8 and 3 <= c1 <= 9:
            card = troops[1]
    return card


def open_funnel(game: Game, cfg: Config, ends: tuple[Point, Point], troops: list[Card], singles: list[Card],
                counts: dict[Card, int | None], fallback: Iterator[Point], how: str | None = None,
                wait: float = FUNNEL_WAIT, per_end: int | None = None,
                prefer_funnel: bool = False, found: dict[Card, str] | None = None) -> list[Card]:
    """Before the main army: a few flank-clearing units at each end of the way in, to clear
    outer buildings so the main army behind them walks straight into the core."""
    how = how or cfg.attack.funnel
    went: list[Card] = []
    if how == "heroes":
        warden = warden_card(game, singles)
        heroes = [c for c in singles if c.kind == "single" and c is not warden]
        if heroes:
            log.info("Funnel: %d hero(es) at the ends of the way in, %s and %s%s", len(heroes), ends[0], ends[1],
                     "; the Grand Warden stays with the army" if warden else "")
            went = place_singles(game, heroes, itertools.cycle(ends), cfg, fallback)
    elif how == "troops" and troops:
        card = _funnel_troop_card(game, troops, counts, found, prefer_funnel)
        avail = counts.get(card)
        n_end = max(1, per_end if per_end is not None else FUNNEL_TROOPS)
        if prefer_funnel and per_end is None:
            n_end = 1 if (avail is not None and avail <= 9) else 2
        if prefer_funnel and getattr(game, "combat_v2", False) and avail and avail >= 8:
            n_end += int(game.learner_params.get("funnel_extra", 0))
        if avail is not None and avail <= 2:
            return []
        if avail is not None:
            n_end = min(n_end, max(1, avail // 3))
        log.info("Funnel: %d %s at each end of the way in, %s and %s",
                 n_end, roles.label(card, found or {}), ends[0], ends[1])
        used = deploy_taps(game, card, iter([ends[0]] * n_end + [ends[1]] * n_end), 2 * n_end, cfg)
        if used == 0:
            return []  # Both flanks refused. Keep the full stack for the push.
        if avail:
            counts[card] = max(avail - (2 * n_end if used is None else used), 0)
        went = [card]
    if went:
        field_map = getattr(game, "battlefield", None)
        targets = field_map.flanks(ends) if field_map and prefer_funnel else ()
        if targets and wait > 2:
            _watch_flanks(game, cfg, targets, wait)
        else:
            _wait(game, cfg, wait, SETTLE)
    return [c for c in went if c.kind == "single"]


def quakes_ready(game: Game, cfg: Config) -> bool:
    """Earthquakes to cast first, on the troops' way in: chosen, on show on
    the bar's first screenful (a bar that scrolls shows its spells last), and
    enough to open a wall (``quakes_per_spot``; a count not read is taken as
    enough)."""
    acfg = cfg.attack
    game.quake_screen = 0  # (screens the bar is swiped on to reach them: 0, on show at the start)
    if acfg.spells not in QUAKE_SPELLS or acfg.quake_aim != "path":
        return False
    quakes = quake_cards(game, [c for c in _bar_cards(game, cfg) if c.kind == "spell"])
    counts = [read_count(game, c, cfg) for c in quakes]
    if not quakes:
        # A big army: the bar scrolls, and its spells are on its last screen.
        game.quake_screen, counts = far_quakes(game, cfg)
        if not game.quake_screen:
            log.info("Earthquakes: none brought: the troops go in as usual")
            return False
        log.info("Earthquakes: on screen %d of the bar: cast from there first, then the bar goes back to "
                 "its start", game.quake_screen + 1)
    if None not in counts and sum(counts) < acfg.quakes_per_spot:
        log.info("Earthquakes: only %d, too few to open a wall: the troops go in as usual", sum(counts))
        game.quake_screen = 0
        return False
    return True


def far_quakes(game: Game, cfg: Config) -> tuple[int, list[int | None]]:
    """The Earthquakes past the screen's edge on a bar that scrolls: how many
    swipes on they are (0 if they aren't anywhere) and their counts. The bar
    is swiped back to its start after."""
    if bar_fits(game, cfg):
        return 0, []
    found: tuple[int, list[int | None]] = (0, [])
    for swipes in range(1, BAR_PAGES):
        if not scroll_bar(game, cfg):
            if swipes == 1:
                return found  # (it doesn't scroll: nothing past the edge)
            break
        quakes = quake_cards(game, [c for c in _bar_cards(game, cfg) if c.kind == "spell"])
        if quakes:
            found = (swipes, [read_count(game, c, cfg) for c in quakes])
            break
    rewind_bar(game, cfg)
    return found


def cast_far_quakes(game: Game, cfg: Config, spots: Iterator[Point]) -> bool:
    """The Earthquakes on a later screen of the bar (:func:`far_quakes`),
    cast before anyone goes down; then the bar goes back to its start, where
    the troops are. True if any were cast."""
    for _ in range(game.quake_screen):
        if not scroll_bar(game, cfg):
            break
    quakes = quake_cards(game, [c for c in _bar_cards(game, cfg) if c.kind == "spell"])
    for card in quakes:
        cast_quakes(game, card, spots, read_count(game, card, cfg), cfg)
    rewind_bar(game, cfg)
    return bool(quakes)


def step_out(point: Point, center: Point, px: float) -> Point:
    """``point`` moved ``px`` further from ``center``, along the line from it."""
    dx, dy = point[0] - center[0], point[1] - center[1]
    far = math.hypot(dx, dy) or 1.0
    return round(point[0] + dx / far * px), round(point[1] + dy / far * px)


def base_center(edges: dict[str, list[Point]]) -> Point:
    """The middle of the deploy points' extent (:func:`geometry.middle`)."""
    x, y = middle([p for pts in edges.values() for p in pts])
    return int(x), int(y)


SPELL_BURST = 11  # taps in one go when a spell card's count can't be read
SPELL_GAP = 0.06  # human-like: about this long between one spell and the next (else as quick as it goes)


def cast_together(game: Game, card: Card, spot: Point, count: int | None, cfg: Config) -> None:
    """Every spell on ``card`` at once, on one spot: one burst of as many
    taps as the card holds, then more only if some are left."""
    taps = count or SPELL_BURST
    game.tap(*card.center)
    _wait(game, cfg, 0.1, SETTLE)
    if _rhythm(cfg):  # spells one after another, not all in one instant
        pause = _burst(game, cfg, taps, SPELL_GAP)
        game.note("battle_rhythm", SPELL_GAP * (taps - 1), SPELL_GAP * (taps - 1))
    else:
        pause = 0.0
        game.note("battle_rhythm", SPELL_GAP * (taps - 1) + human.pauses_extra(taps, SPELL_GAP))
    game.tap_many([spot] * taps, jitter=4, pause=pause)
    _wait(game, cfg, 0.3, SETTLE)
    if not armybar.is_spent(game.refresh(), card, cfg.bar):
        deploy_card(game, card, itertools.repeat(spot), cfg)


RIM_REACH = 0.45  # league spells: this share of the way from the base's centre out to its deploy diamond (the outer buildings)
RIM_ISO = 0.75  # the map's diamond: its half-height at most this share of its half-width
RIM_FINGERS = 2  # league spells: this many go down together, as with two fingers
RIM_PACE = (0.06, 0.14)  # s between one pair and the next, at random
RIM_GAP = 0.04  # s between the two fingers of a pair


def rim_points(edges: dict[str, list[Point]], center: Point | None, count: int, rng: random.Random | None = None,
               reach: float = RIM_REACH, width: int | None = None) -> list[Point]:
    """``count`` spots evenly round the base's outer part (not its middle),
    from a random start, a little in or out and round at random. ``width``:
    the screen's, whose middle the base's is taken to be when the deploy
    points show on its left or right half only."""
    # A diamond, as the map is (an oval through the deploy points reaches out
    # past the base's corners, onto the grass the troops went down on). Its
    # width from the side points; its height no more than the map's shape
    # allows (the top and bottom points are cut short by the screen).
    every = [p for pts in edges.values() for p in pts]
    cx, cy = center or base_center(edges)
    left = [p for side in ("nw", "sw") for p in edges.get(side, [])]
    right = [p for side in ("ne", "se") for p in edges.get(side, [])]
    if left and right:
        # The diamond's left and right corners are level with its middle
        # (the top and bottom points are cut short by the screen's edges).
        low, high = min(left), max(right)
        cx, cy = (low[0] + high[0]) / 2, (low[1] + high[1]) / 2
    elif width and (left or right):
        # One half only (2 Dec: ne and se): the red line's own middle is that
        # half's, so the spots bunched there at half the size. The battle
        # opens with the base in the screen's middle; the corner found is
        # level with it.
        corner = max(right) if right else min(left)
        if (corner[0] - width / 2) * (1 if right else -1) > 0:
            cx, cy = width / 2, corner[1]
    rx = max(*(abs(x - cx) for x, _ in every), 1)
    ry = rx * RIM_ISO
    start = rng.random() * math.tau if rng is not None else 0.0
    step = math.tau / max(count, 1)
    spots = []
    for k in range(count):
        angle, out = start + k * step, reach
        if rng is not None:
            angle += rng.uniform(-SPREAD_JITTER, SPREAD_JITTER) * step / 2
            out *= 1 + rng.uniform(-SPREAD_JITTER, SPREAD_JITTER) / 2
        c, s = math.cos(angle), math.sin(angle)
        edge = abs(c) + abs(s)  # (on the diamond |x|/rx + |y|/ry = 1)
        spots.append((round(cx + rx * c / edge * out), round(cy + ry * s / edge * out)))
    return spots


def cast_round_rim(game: Game, card: Card, edges: dict[str, list[Point]], center: Point | None,
                   count: int | None, cfg: Config) -> None:
    """Every spell on ``card`` (the Totems of a league bonus battle) evenly
    round the base's outer part, two at a time as with two fingers, a
    short pause between pairs: quick, not a burst in one blink."""
    taps = count or SPELL_BURST
    width = game.screen.shape[1] if game.screen is not None else None
    spots = rim_points(edges, center, taps, game.rng, width=width)
    game.tap(*card.center)
    _wait(game, cfg, 0.1, SETTLE)
    for i in range(0, len(spots), RIM_FINGERS):
        game.tap_many(spots[i:i + RIM_FINGERS], jitter=4, pause=RIM_GAP)
        if i + RIM_FINGERS < len(spots):
            game.wait(game.rng.uniform(*RIM_PACE), exact=True)
    _wait(game, cfg, 0.3, SETTLE)
    if not armybar.is_spent(game.refresh(), card, cfg.bar):
        deploy_card(game, card, itertools.cycle(rim_points(edges, center, max(taps, 4), game.rng, width=width)), cfg)


RAGE_FIRST = 4.0  # rage_ahead: s after the troops are down that the first Rage goes, as they reach the walls
RAGE_GAP = 9.0  # ...and between one Rage and the next (Valkyries fight their way in slowly)
RAGE_DEPTH = 0.25  # the first this far in along the way (0: the deploy line, 1: the centre)
RAGE_STEP = 0.12  # each next one this much further in (30 Nov: 0.2 every 6 s ran well ahead of the Valkyries)
RAGE_DEEPEST = 0.85


def rage_plan(count: int | None, start: float, edges: dict[str, list[Point]], center: Point | None,
              sides: list[str]) -> list[tuple[float, Point]]:
    """rage_ahead: when (by the game's clock) and where each of a Rage card's
    ``count`` spells goes: one at a time, ahead of the troops on their way in
    from ``sides``, each further in than the last. None: the count wasn't
    read, so one card's worth is guessed at 3."""
    return [(start + RAGE_FIRST + i * RAGE_GAP,
             plan.push_spot(edges, center, sides, min(RAGE_DEPTH + i * RAGE_STEP, RAGE_DEEPEST)))
            for i in range(count or 3)]


HEAL_GAP = 7.0  # a Heal card's spells one at a time: s between one and the next (a Heal lasts about that long)
HEAL_STEP = 0.1  # ...each this much further in than the last, following the troops in
HEAL_DEEPEST = 0.85


def heal_plan(count: int | None, start: float, edges: dict[str, list[Point]], center: Point | None,
              sides: list[str], depth: float) -> list[tuple[float, Point]]:
    """When (by the game's clock) and where each of a Heal card's ``count``
    spells goes: one at a time, from ``start``, the first ``depth`` of the
    way in from ``sides``, each next one further in as the troops get there."""
    return [(start + i * HEAL_GAP, plan.push_spot(edges, center, sides, min(depth + i * HEAL_STEP, HEAL_DEEPEST)))
            for i in range(count or 1)]


def cast_one(game: Game, card: Card, spot: Point, cfg: Config) -> None:
    """One spell from ``card`` on ``spot`` (the card keeps the rest)."""
    game.tap(*card.center)
    _wait(game, cfg, 0.1, SETTLE)
    game.tap(*spot, jitter=4)
    _wait(game, cfg, 0.2, SETTLE)


SPELL_ART_LIKE = 0.72  # match card art when verifying/relocating a live card after reward shifts


def _safe_card_art(screen: np.ndarray | None, card: Card) -> np.ndarray | None:
    """Art crop for ``card`` on ``screen``, or None if unavailable or textureless."""
    if screen is None or card.right <= card.left or card.bottom <= card.top:
        return None
    art = armybar.card_art(screen, card)
    # CCOEFF_NORMED returns a perfect match everywhere for a constant
    # template. A flat purple patch varies across channels but has no detail.
    if not getattr(art, "size", 0) or float(art.std(axis=(0, 1)).max()) < 4.0:
        return None
    return art.copy()


def _unshifted_bar(game: Game, cfg: Config) -> tuple[list[tuple[Card, bool]], np.ndarray | None]:
    """Read cards on ``game.raw`` without applying ``game.bar_shift`` (zero ADB calls)."""
    raw = getattr(game, "raw", None)
    if raw is None:
        return [], None
    previous, shift = game.screen, game.bar_shift
    try:
        game.bar_shift = ()
        screen = game._rescale() if shift or previous is None else previous
        cards = [(c, armybar.is_spent(screen, c, cfg.bar)) for c in armybar.find_cards(screen, cfg.bar)]
        return cards, screen
    finally:
        game.bar_shift, game.screen = shift, previous


def _find_live_card_by_art(
    game: Game,
    cfg: Config,
    art: np.ndarray,
    kind: str | None = None,
    threshold: float = SPELL_ART_LIKE,
) -> tuple[Card | None, bool]:
    """Locate an active card matching ``art`` directly on the unshifted bar.
    Returns ``(card_or_None, saw_bar)``."""
    cards, raw_screen = _unshifted_bar(game, cfg)
    if raw_screen is None:
        return None, bool(cards)
    best_card: Card | None = None
    best_score = threshold
    for c, spent in cards:
        if spent:
            continue
        if kind is not None and c.kind != kind and {kind, c.kind} != {"troop", "spell"}:
            continue
        area = armybar.card_art(raw_screen, c, armybar.ART_SLACK)
        if area.shape[0] < art.shape[0] or area.shape[1] < art.shape[1]:
            continue
        score = float(cv2.matchTemplate(area, art, cv2.TM_CCOEFF_NORMED).max())
        effective = score + (0.04 if kind is None or c.kind == kind else 0.0)
        if score >= threshold and effective > best_score:
            best_score, best_card = effective, c
    return best_card, bool(cards)


def _resolve_live_card(
    game: Game,
    cfg: Config,
    card: Card,
    art: np.ndarray | None,
    kind: str | None = None,
) -> tuple[Card | None, bool]:
    """Return ``(card_to_tap, use_raw_coords)`` for a card whose bar slot may have moved.
    Returns ``(None, False)`` only when the card is relocated nowhere and the old slot
    is spent, missing, or occupied by a different kind (e.g. a Hero)."""
    screen = getattr(game, "screen", None)
    if art is None or screen is None or not getattr(art, "size", 0):
        return card, False
    if armybar.card_is(screen, card, art, threshold=SPELL_ART_LIKE) and not armybar.is_spent(screen, card, cfg.bar):
        return card, False
    live_card, saw_bar = _find_live_card_by_art(game, cfg, art, kind)
    if live_card is not None:
        return live_card, True
    if saw_bar:
        # Check if original slot on the bar is still an active card of the expected kind
        # (protects synthetic low-texture cards & glow-tinted spells when no reward shifted them).
        cards, raw_screen = _unshifted_bar(game, cfg)
        same_slot = next((c for c, sp in cards if not sp and abs(c.left - card.left) <= CARD_MOVED * 2), None)
        if same_slot is None or (kind is not None and same_slot.kind != kind):
            return None, False
        if raw_screen is not None and armybar.is_spent(raw_screen, same_slot, cfg.bar):
            return None, False
    return card, False


@dataclass
class LaterSpell:
    """A spell card cast a while after the push's spells (see :mod:`farmbot.roles`)."""
    card: Card
    role: str
    due: float  # by the game's clock
    spot: Point | None  # one spot; None: round the base's outer part, where the troops are
    count: int | None
    edges: dict = field(default_factory=dict)
    center: Point | None = None
    heroes: list = field(default_factory=list)  # placed heroes: one hurt brings a Heal sooner, one gone a Revive
    one: bool = False  # just one spell of the card (rage_ahead), not all it holds
    tries: int = 0  # a Revive's taps that brought no one back: given up on after REVIVE_TRIES
    not_before: float = 0.0  # a Revive the game wouldn't select (no one down after all): looked at again from then
    name: str | None = None  # the spell, on a bar that scrolls: its card is found again by its picture when due
    page: int = 0  # the bar's screenful it was seen on (swipes on from the start): looked for that way first
    art: np.ndarray | None = None  # original card art crop to verify/relocate after reward bar shifts
    kind: str | None = None  # original card.kind ("spell", "troop", ...)
    reactive: bool = False  # fires as soon as live combat triggers (after min_due) before falling back to due
    min_due: float = 0.0  # earliest game clock time a reactive spell may trigger early
    live_key: str | None = None  # one queue entry per live card, not per charge


def cast_at(game: Game, card: Card, spot: Point | None, edges: dict[str, list[Point]], center: Point | None,
            count: int | None, cfg: Config) -> None:
    """Every spell on ``card`` on ``spot``, or (None) round the base's outer part."""
    if spot is None:
        cast_round_rim(game, card, edges, center, count, cfg)
    else:
        cast_together(game, card, spot, count, cfg)


def role_spot(role: str, focus: list[str] | None, troop_edges: dict[str, list[Point]], edges: dict[str, list[Point]],
              center: Point | None, sides: list[str], castle: Point | None, cfg: Config) -> Point | None:
    """Where a later spell of ``role`` goes: a Poison on the Clan Castle (or
    the middle); a Freeze or Ice Block on the base ahead of the troops, never
    on them (it freezes them too): further in than the Skeletons from one side,
    else the middle; a Heal a little further in than the push's spells when
    the army goes in from one side, else round the base's outer part with
    the troops."""
    if role in roles.AT_CASTLE:
        return castle or center or base_center(edges)
    if role in roles.FROZEN:
        if focus:  # (an Ice Block after the Freeze: the next stretch in)
            depth = cfg.attack.star_spell_depth + roles.AHEAD + roles.DEEPER * (2 if role == roles.ICE else 1)
            return plan.push_spot(troop_edges, center, sides, min(depth, 0.9 if role == roles.FREEZE else 0.95))
        return center or base_center(edges)
    if focus:
        return plan.push_spot(troop_edges, center, sides, min(cfg.attack.star_spell_depth + roles.DEEPER, 0.9))
    return None


def _record_cast(game: Game, role: str, spot: Point) -> None:
    """Remember where ``role`` spells landed this battle so repeated drops never stack."""
    hist = getattr(game, "cast_history", None)
    if not isinstance(hist, dict):
        hist = {}
        game.cast_history = hist
    hist.setdefault(role, []).append(spot)


def _troop_search_mask(
    screen: np.ndarray,
    exclude: list[list[int]] = (),
    edges: dict[str, list[Point]] | None = None,
) -> np.ndarray:
    """Build interior uint8 search mask excluding HUD/edges and user-excluded zones."""
    h, w = screen.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if edges:
        outline = [p for pts in edges.values() for p in pts]
        if len(outline) >= 3:
            mask = lootspots.base_mask(screen.shape, outline)
        else:
            mask[60:max(h - 190, 61), :] = 255
    else:
        mask[60:max(h - 190, 61), :] = 255
    lootspots._blank(mask, list(exclude))
    return mask


def _extract_bar_cluster(
    binary: np.ndarray,
    reach: float,
    *,
    min_w: int = 4,
    max_h: int = 9,
    min_aspect: float = 1.6,
    min_area: int = 10,
    max_area: int = 260,
    min_fill: float = 0.55,
    prefer_count: bool = False,
) -> tuple[Point, int] | None:
    """Cluster thin horizontal health bars on ``binary`` and return ``(center, neighbor_count)``."""
    count, _, stats, centres = cv2.connectedComponentsWithStats(binary)
    bars: list[tuple[Point, float]] = []
    for i in range(1, count):
        _, _, bw, bh, area = stats[i]
        if bw >= min_w and 2 <= bh <= max_h and bw >= min_aspect * bh and min_area <= area <= max_area and area >= min_fill * bw * bh:
            cx, cy = centres[i]
            bars.append(((round(cx), round(cy)), float(area)))
    if not bars:
        return None
    scored = [
        (
            pt,
            sum(1 for other, _ in bars if math.dist(pt, other) <= reach),
            sum(wt for other, wt in bars if math.dist(pt, other) <= reach),
        )
        for pt, _ in bars
    ]
    key_fn = (lambda item: (item[1], item[2])) if prefer_count else (lambda item: item[2])
    best_pt, best_cnt, _ = max(scored, key=key_fn)
    return best_pt, best_cnt


def live_troop_cluster(screen: np.ndarray, exclude: list[list[int]] = (),
                       edges: dict[str, list[Point]] | None = None) -> Point | None:
    """Densest cluster of live friendly troop health bars on ``screen`` (green + Rage/Tome/Heal auras)."""
    if screen is None or getattr(screen, "size", 0) == 0:
        return None
    mask = _troop_search_mask(screen, exclude, edges)
    hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    # Match crisp green HP bars, spell-washed cyan/green bars under Rage/Tome, and active yellow-amber bars.
    green = cv2.inRange(hsv, (26, 120, 140), (90, 255, 255))
    tinted = cv2.inRange(hsv, (24, 78, 155), (98, 255, 255))
    fighting = cv2.inRange(hsv, (11, 135, 160), (25, 255, 255))
    friendly = (green | tinted | fighting) & mask
    hit = _extract_bar_cluster(friendly, scaled(90.0, screen.shape[1]))
    return hit[0] if hit is not None else None


def track_live_wave(
    game: Game,
    screen: np.ndarray | None,
    exclude: list[list[int]] = (),
    edges: dict[str, list[Point]] | None = None,
) -> Point | None:
    """Track friendly army centroid using 2D Kalman filter + Lucas-Kanade optical flow fallback."""
    if screen is None or getattr(screen, "size", 0) == 0:
        return None
    now = game.clock() if callable(getattr(game, "clock", None)) else time.monotonic()
    h, w = screen.shape[:2]
    observed = live_troop_cluster(screen, exclude, edges)

    tracker = getattr(game, "_kalman_tracker", None)
    if tracker is None:
        tracker = kalman.TroopKalmanTracker(max_speed=scaled(52.0, w))
        game._kalman_tracker = tracker

    est = tracker.step(screen, observed, now, max_jump=scaled(380.0, w))
    if est is None:
        return None
    px = max(20, min(w - 20, int(est[0])))
    py = max(50, min(max(60, h - 180), int(est[1])))
    pt = (px, py)
    track = list(getattr(game, "_wave_track", None) or [])
    if observed is not None:
        track.append((now, pt))
        game._wave_track = track[-12:]
    return pt


def live_hurt_cluster(screen: np.ndarray, exclude: list[list[int]] = (),
                      edges: dict[str, list[Point]] | None = None) -> tuple[Point, int] | None:
    """Cluster of damaged yellow/orange friendly troop HP bars inside the base: ``(center, count)`` or None."""
    if screen is None or getattr(screen, "size", 0) == 0:
        return None
    mask = _troop_search_mask(screen, exclude, edges)
    hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    # Damaged troop HP bars glow yellow-amber to orange (hue 10-25, distinct from green >26 and enemy red <=7).
    hurt = cv2.inRange(hsv, (10, 135, 155), (25, 255, 255)) & mask
    return _extract_bar_cluster(hurt, scaled(95.0, screen.shape[1]), prefer_count=True)


def live_threat_cluster(screen: np.ndarray, exclude: list[list[int]] = (),
                        edges: dict[str, list[Point]] | None = None) -> Point | None:
    """Densest cluster of enemy CC/hero red health bars inside the base, or None."""
    if screen is None or getattr(screen, "size", 0) == 0:
        return None
    mask = _troop_search_mask(screen, exclude, edges)
    hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    red = (cv2.inRange(hsv, (0, 165, 155), (7, 255, 255))
           | cv2.inRange(hsv, (173, 165, 155), (179, 255, 255))) & mask
    hit = _extract_bar_cluster(red, scaled(80.0, screen.shape[1]), min_w=6, max_h=30, min_aspect=1.5, min_area=16, max_area=1000, min_fill=0.0)
    return hit[0] if hit is not None else None


def _resolve_smart_spell_spot(
    game: Game,
    cfg: Config,
    spell: LaterSpell,
    *,
    scanned_live: bool,
    live_cluster: Point | None,
    reactive_freeze: tuple[Point, str] | None,
    reactive_heal: Point | None,
    hurt: float | None,
    hazards: list[dict] | None = None,
) -> Point | None:
    """Choose the final tap coordinate for a due ``LaterSpell`` using Kalman wave tracking + combat hazards."""
    spot = spell.spot
    if reactive_freeze is not None:
        return reactive_freeze[0]
    if reactive_heal is not None and hurt is None:
        return reactive_heal
    if not getattr(cfg.attack, "smart_spells", True) or game.screen is None:
        return spot
    if not spell.one and spot is None:
        return None
    live = live_cluster if scanned_live else track_live_wave(game, game.screen, cfg.zone.exclude, spell.edges)
    if live is None:
        track = getattr(game, "_wave_track", ())
        if track and game.clock() - track[-1][0] <= .5:
            live = track[-1][1]
    threat = live_threat_cluster(game.screen, cfg.zone.exclude, spell.edges)
    t_scan = getattr(game, "tactical_scan", None)
    t_sides = getattr(game, "tactical_sides", [])
    avoid = getattr(game, "cast_history", {}).get(spell.role, [])
    if getattr(cfg.attack, "tactical_spells", True) and t_scan is not None:
        t_spot = tactical_plan.tactical_spell_spot(
            t_scan,
            live,
            threat,
            spell.edges or {},
            spell.center,
            t_sides,
            spell.role,
            game.screen.shape[1],
            avoid_points=avoid,
            fallback=spell.spot,
            inferno_modes=getattr(game, "inferno_modes", None),
            hazards=hazards,
            arm_params=getattr(game, "learner_params", None),
        )
        if t_spot is not None:
            return t_spot
    elif spell.role in (roles.PUSH, roles.HEAL, roles.HEROIC) and live is not None:
        return live if spell.one or spell.role in (roles.HEAL, roles.HEROIC) else spot
    elif spell.role in (roles.FREEZE, roles.ICE, roles.POISON) and threat is not None:
        return threat
    return spot


def _tracking_bounds(game, battle):
    # A selected attack edge can be a single line. Track the whole measured
    # perimeter without changing where deployments are legal.
    outline = getattr(game, "deploy_outline", None) or ()
    return {"base": outline} if len(outline) >= 3 else battle.edges


def _live_map(game, cfg):
    scan = tactical_vision.scan_live(game.screen, tactical_vision.visible_regions(cfg.zone.exclude),
                                     getattr(game, "tactical_scan", None))
    field_map = getattr(game, "battlefield", None)
    if field_map:
        battle = getattr(game, "live_battle", None)
        if battle:
            battle.hazards = []
        if scan and scan.image_size != game.screen.shape[1::-1]:
            return None
        if time.monotonic() - game.frame_at <= live_spells.CANDIDATE_AGE:
            field_map.update(scan, game.frame_at)
            if battle and scan and scan.of("inferno", "monolith"):
                battle.hazards = combat_vision.detect_live_hazards(
                    game.screen, cfg.zone.exclude, _tracking_bounds(game, battle))
    return scan


def _watch_flanks(game, cfg, targets, wait):
    """Release early on repeated misses in a stable map. Always bound the wait."""
    until = game.clock() + wait
    field_map = game.battlefield
    for _ in range(6):
        left = until - game.clock()
        if left <= 0:
            return
        game.wait(min(left, .8), exact=True)
        game.refresh()
        if _result_visible(game):
            game.result_during_funnel = True
            return
        if took_reward(game, cfg) or game.clock() >= until:
            continue
        if game.live_battle:
            _observe_battle(game, cfg, game.live_battle)
        scan = _live_map(game, cfg)
        if (scan and field_map.stamp == game.frame_at
                and len(scan.detections) >= .5 * len(field_map.scout.detections)
                and all(field_map.misses.get(pt, 0) >= 2 for pt in targets)):
            log.info("Both funnel flanks clear on two reads, releasing main wave")
            return
    if game.clock() < until:
        game.wait(until - game.clock(), exact=True)


def _live_keys(game):
    return live_spells.EXTENDED_KEYS if getattr(game, "combat_v2", False) else live_spells.KEYS


def _queue_live(game, card, name, count, scroll=False):
    key = _live_keys(game)[name]
    now = game.clock()
    delay = {"freeze": 2.5, "heal": 3.0, "poison": 1.0}.get(key, 1.5)
    game.later_spells.append(LaterSpell(
        card, roles.SPELL_ROLES.get(name, key), now + delay, None, count,
        name=name if scroll else None, page=getattr(game, "bar_page", 0),
        art=_safe_card_art(game.screen, card), kind="spell", live_key=key,
    ))
    log.info("%s x%s waiting for live targets", key.capitalize(), count or "?")


def _live_candidates(game):
    return [s for s in getattr(game, "later_spells", ()) or () if getattr(s, "live_key", None)]


def _observe_battle(game, cfg, battle):
    screen = game.screen
    if screen is None:
        return False
    stamp = getattr(game, "frame_at", time.monotonic())
    if stamp < battle.stamp or time.monotonic() - stamp > live_spells.CANDIDATE_AGE:
        return False
    battle.effects = [e for e in battle.effects if e[3] > game.clock()]
    if stamp == battle.stamp:
        return True
    mask = _troop_search_mask(screen, cfg.zone.exclude, _tracking_bounds(game, battle))
    battle.observe(screen, mask, stamp)
    return True


def _live_slot(game, cfg, spell):
    """Match on this frame, without a blocking search through every bar page."""
    if not spell.name:
        # A raised card may be absent from find_cards even though its neighbours
        # are visible. Check the lifted portrait before looking for a new slot.
        if (armybar.is_selected(game.screen, spell.card)
                and _matches_live_spell(game, spell.card, spell)):
            return spell.card, False
        return _resolve_live_card(game, cfg, spell.card, spell.art, "spell")
    cards, screen = _unshifted_bar(game, cfg)
    visible = [c for c, spent in cards if not spent and c.kind in ("troop", "spell")]
    if spell.art is not None:
        for card in visible:
            if armybar.card_is(screen, card, spell.art, threshold=SPELL_ART_LIKE):
                return card, True
    found = roles.identify(screen, visible, game.unit_pictures)
    for card in visible:
        if found.get(card) == spell.name:
            return card, True
    # A selected card can lose its normal frame while its portrait rises.
    if spell.page == game.bar_page and armybar.is_selected(game.screen, spell.card):
        return spell.card, False
    return None, False


def _can_move_bar(game, cfg):
    if (not getattr(game, "can_scroll_live", False) or getattr(game, "abilities_waiting", False)
            or game.reward_pending or game.reward_cards
            or any(not s.live_key and not s.name for s in game.later_spells)):
        return False
    return not _active_troops(game, cfg)


def _active_troops(game, cfg):
    cards, screen = _unshifted_bar(game, cfg)
    active = [c for c, spent in cards if c.kind in ("troop", "spell") and not spent
              and armybar.card_is_active(screen, c)]
    known = getattr(game, "unit_pictures", None)
    if active and known:
        active, _ = _correct_card_kinds(active, roles.identify(screen, active, known))
    return any(c.kind == "troop" for c in active)


def _move_live_bar(game, cfg, forward):
    """A swipe invalidates every fixed coordinate, including other pending spells."""
    pushed = [s for s in _live_candidates(game) if forward and game.bar_shift
              and game.bar_x(s.card.right, s.card.center[1]) > game.size[0]]
    shift, game.bar_shift = game.bar_shift, ()
    moved = False
    try:
        moved = scroll_bar(game, cfg, forward=forward, live=True)
        if moved:
            game.bar_retries.clear()
            game.next_bar_check = 0.
            game.check_bar_end = None
            for queued in _live_candidates(game):
                if not queued.name:
                    queued.name = next(n for n, k in _live_keys(game).items() if k == queued.live_key)
            for queued in pushed:
                queued.page = game.bar_page
        return moved
    finally:
        if not moved and shift and game.bar_top is not None:
            game.bar_shift = shift
            game._rescale()


def _reveal_live_spell(game, cfg, spell):
    """One swipe per decision, only after the army and hero actions are done."""
    if spell.tries >= BAR_PAGES or not _can_move_bar(game, cfg):
        return
    clipped = game.bar_x(spell.card.right, spell.card.center[1]) > game.size[0]
    if not clipped and (not spell.name or spell.page == game.bar_page):
        return
    spell.tries += 1
    if _move_live_bar(game, cfg, clipped or spell.page > game.bar_page):
        log.info("Rechecking %s after moving the troop bar", spell.live_key)


def _revisit_troops(game, cfg):
    """Revisit a page that still had troops after its last deployment retry."""
    pages = getattr(game, "unfinished_pages", None)
    if not pages:
        return False
    pages.discard(game.bar_page)
    if not pages or not _can_move_bar(game, cfg):
        return False
    page = min(pages, key=lambda n: abs(n - game.bar_page))
    if not _move_live_bar(game, cfg, page > game.bar_page):
        pages.discard(page)
        return False
    log.info("Rechecking remaining troops on bar page %d", game.bar_page + 1)
    return True


def _check_bar_end(game, cfg):
    """A partial purple header warrants one look, never a tap on an unidentified slot."""
    if not getattr(game, "check_bar_end", False) or not _can_move_bar(game, cfg):
        return False
    game.check_bar_end = None
    if _move_live_bar(game, cfg, True):
        log.info("Checking for a spell past the right edge of the bar")
        return True
    return False


def _matches_live_spell(game, card, spell):
    """A white border can stay in the same slot while a reward slides in."""
    screen = game.screen
    positions = [card]
    if armybar.is_selected(screen, card):
        positions.append(replace(card, top=card.top - 12, bottom=card.bottom - 12))
    if spell.art is not None and any(
            armybar.card_is(screen, c, spell.art, threshold=SPELL_ART_LIKE) for c in positions):
        return True
    found = roles.identify(screen, positions, game.unit_pictures)
    return _live_keys(game).get(found.get(card) or found.get(positions[-1])) == spell.live_key


def _cast_feedback(game, cfg, card, spell, previous_stamp):
    """A stale count or a different portrait cannot confirm a charge."""
    if (getattr(game, "frame_at", 0.) <= previous_stamp
            or time.monotonic() - game.frame_at > live_spells.CANDIDATE_AGE
            or (isinstance(game, Game) and game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD))):
        return False, None
    if armybar.is_spent(game.screen, card, cfg.bar):
        return True, 0
    if not _matches_live_spell(game, card, spell):
        return False, None
    return False, read_count(game, card, cfg)


def _cast_live(game, cfg, spells):
    """Use one charge at most per frame. Never advance the queue on a hold."""
    battle = game.live_battle
    now = game.clock()
    if now < battle.pending_until:
        return
    # During long cooldowns follow established groups at low frequency.
    # Otherwise a turn away from the entry lane loses the group permanently.
    if all(s.due - now > 1.0 for s in spells):
        if (battle.packs or battle.entries) and getattr(game, "frame_at", battle.stamp) - battle.stamp >= .35:
            _observe_battle(game, cfg, battle)
        return
    if isinstance(game, Game) and time.monotonic() - getattr(game, "frame_at", 0.) > live_spells.MAX_AGE:
        # Bar checks and reward handling may have consumed most of the frame budget.
        game.refresh()
        if _result_visible(game) or (game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD)):
            return
    if not _observe_battle(game, cfg, battle):
        return
    ready = [s for s in spells if now >= s.due]
    if not ready:
        return
    width = game.screen.shape[1]
    scan = None
    # Refresh the defense map only when a nearby defense could actually be frozen.
    pressure_check = any(p.motion and p.seen >= 4 for p in battle.packs)
    if (any(s.live_key in ("freeze", "ice", "invisible") or (s.live_key == "heal" and pressure_check) for s in ready)
            and any(p.seen >= 3 and p.friendly for p in battle.packs)
            and now >= battle.next_scan):
        battle.next_scan = now + .5
        scan = _live_map(game, cfg)
    # A defense needs a fresh scan and can disappear before the next one.
    # Prefer these short windows over the order of icons in the troop bar.
    ready.sort(key=lambda s: s.live_key not in ("freeze", "ice"))
    hidden = None
    for spell in ready:
        key = spell.live_key
        target = battle.choose(key, now, width, scan, exclude=cfg.zone.exclude)
        if not target:
            continue
        card, raw = _live_slot(game, cfg, spell)
        clipped = (not raw and game.bar_shift
                   and game.bar_x(spell.card.right, spell.card.center[1]) > width)
        if card is not None and not clipped:
            break
        # A hidden Freeze must not consume the only frame available to
        # cast a visible Rage, especially while hero cards cannot move.
        if hidden is None:
            hidden = spell
    else:
        target = None
        if hidden is not None:
            _reveal_live_spell(game, cfg, hidden)
            if now - battle.message_at >= 3:
                log.info("%s held: card no longer visible at x=%d", hidden.live_key, hidden.card.left)
                battle.message_at = now
            hidden.due = game.clock() + .5
            return
    age = time.monotonic() - battle.stamp
    if age > live_spells.CANDIDATE_AGE:
        target = None
    if target:
        message = f"{key} candidate {target[0]} ({target[2]})"
    else:
        if age > live_spells.CANDIDATE_AGE:
            reason = "stale frame"
        elif not any(p.friendly and p.seen >= 3 for p in battle.packs):
            reason = "no confirmed friendly group"
        elif scan is None and all(s.live_key in ("freeze", "ice") for s in ready):
            reason = "no fresh defense scan"
        else:
            reason = "no eligible target"
        message = f"{','.join(s.live_key for s in ready)} held ({reason})"
        if now - battle.message_at >= 5:
            _sample_training_frame(game, cfg, "held_spell")
            log.info("%s, %d groups, frame %.0f ms", message, len(battle.packs), age * 1000)
            battle.message_at = now
    if battle.debug and (target or now - battle.debug_at >= .4):
        battle.debug_at = now
        battle.write_overlay(game.screen, scan, target, f"{message} {age*1000:.0f} ms")
    if not target:
        return
    shift = game.bar_shift
    if raw:
        game.bar_shift = ()
        game._rescale()
    try:
        if _result_visible(game) or (isinstance(game, Game) and game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD)):
            return
        if armybar.is_spent(game.screen, card, cfg.bar):
            if now - battle.message_at >= 3:
                log.info("%s held: card looks spent at x=%d", key.capitalize(), card.left)
                battle.message_at = now
            spell.due = now + 1.
            return
        if not _matches_live_spell(game, card, spell):
            if now - battle.message_at >= 3:
                log.info("%s held: could not verify card at x=%d", key.capitalize(), card.left)
                battle.message_at = now
            spell.due = now + .75
            return
        if spell.name and raw:
            spell.card, spell.page, spell.tries = card, game.bar_page, 0
        before = read_count(game, card, cfg)
        selected_at = battle.stamp
        if time.monotonic() - selected_at > live_spells.CANDIDATE_AGE:
            return
        # Even a cancelled cast can leave the spell selected for the next wave.
        battle.spell_selected = True
        if not armybar.is_selected(game.screen, card):
            game.tap(*card.center)
        game.wait(.1, exact=True)
        game.refresh()
        if _result_visible(game) or not _observe_battle(game, cfg, battle):
            return
        if battle.stamp <= selected_at or not armybar.is_selected(game.screen, card):
            # One additional frame for a slow card animation, without another tap.
            game.wait(.09, exact=True)
            game.refresh()
            if _result_visible(game) or not _observe_battle(game, cfg, battle):
                return
            if battle.stamp <= selected_at or not armybar.is_selected(game.screen, card):
                if now - battle.message_at >= 3:
                    log.info("%s held: selection not confirmed at x=%d", key.capitalize(), card.left)
                    battle.message_at = now
                spell.due = game.clock() + .5
                return
        if isinstance(game, Game) and game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD):
            return
        if armybar.is_spent(game.screen, card, cfg.bar) or not _matches_live_spell(game, card, spell):
            spell.due = game.clock() + .5
            return
        needs_scan = key in ("freeze", "ice", "invisible") or (key == "heal" and pressure_check)
        if needs_scan:
            scan = _live_map(game, cfg)
        if time.monotonic() - battle.stamp > live_spells.MAX_AGE:
            # A slow defense scan can outlive the frame. Give the selection
            # one fresh look, never reuse the stale tower or re-tap the card.
            old = battle.stamp
            game.refresh()
            if (_result_visible(game) or not _observe_battle(game, cfg, battle)
                    or battle.stamp <= old or not armybar.is_selected(game.screen, card)
                    or armybar.is_spent(game.screen, card, cfg.bar) or not _matches_live_spell(game, card, spell)
                    or (isinstance(game, Game) and game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD))):
                return
            if needs_scan:
                scan = _live_map(game, cfg)
        if key in ("freeze", "ice") and scan is not None:
            # Keep a nearby companion of a different type so a two-tower
            # Freeze stays centered between both live defenses.
            nearby = tuple(d for d in scan.detections if math.dist(d.center, target[0]) <= target[1])
            if not any(d.label == target[2] for d in nearby):
                return
            scan = replace(scan, detections=nearby)
        tolerance = .95 if key in ("freeze", "ice") else .6
        fresh = battle.choose(key, game.clock(), width, scan, exclude=cfg.zone.exclude,
                              near=(target[0], target[1] * tolerance))
        if (not fresh or tactical_vision._in_excluded(fresh[0], width, game.screen.shape[0], cfg.zone.exclude)
                or math.dist(target[0], fresh[0]) > target[1] * tolerance
                or (key in ("freeze", "ice") and not any(
                    math.dist(d.center, fresh[0]) <= fresh[1] for d in scan.of(target[2])))
                or time.monotonic() - battle.stamp > live_spells.MAX_AGE):
            if now - battle.message_at >= 3:
                log.info("%s held after selection: target changed or stale (%.0f ms)",
                         key.capitalize(), (time.monotonic() - battle.stamp) * 1000)
                battle.message_at = now
            spell.due = game.clock() + .35
            return
        point, radius, reason = fresh
        if in_corner(point, width, game.screen.shape[0]):
            return
        game.tap(*point, jitter=1)
        cast_at = game.clock()
        battle.pending_until = cast_at + .35
        game.wait(.25, exact=True)
        game.refresh()
        if _result_visible(game):
            return
        spent, after = _cast_feedback(game, cfg, card, spell, battle.stamp)
        # A delayed count animation is common on busy emulators. Only a
        # second fresh, unchanged read on the same selected card permits
        # an earlier retry. Ambiguous taps still reserve the full area.
        if (not spent and before and after == before and getattr(game, "frame_at", 0.) > battle.stamp
                and armybar.is_selected(game.screen, card) and _matches_live_spell(game, card, spell)):
            first_stamp = game.frame_at
            game.wait(.18, exact=True)
            game.refresh()
            if _result_visible(game):
                return
            spent, after = _cast_feedback(game, cfg, card, spell, first_stamp)
            if (not spent and after == before and game.frame_at > first_stamp
                    and armybar.is_selected(game.screen, card) and _matches_live_spell(game, card, spell)
                    and _active_field(game)):
                spell.due = game.clock() + 1.5
                log.info("%s count still x%d after two reads, rechecking the target later", key, before)
                return
        battle.reserve(key, point, radius, cast_at)
        spell.due = cast_at + battle.gap(key)
        if spent or (before and after == before - 1):
            log.info("%s confirmed at %s (%s)", key.capitalize(), point, reason)
            if spent or after == 0:
                # The final charge exhausted this slot. Its lingering white
                # animation cannot cast again or block the following wave.
                battle.spell_selected = False
                game.later_spells.remove(spell)
            else:
                spell.count = after
        else:
            log.info("%s tap at %s unconfirmed, holding retries", key.capitalize(), point)
    finally:
        # Result detection clears bar_top and must win over temporary raw-card coordinates.
        if raw and getattr(game, "bar_top", None) is not None:
            game.bar_shift = shift
            game._rescale()


def _wait_with_live_spells(game, cfg, duration):
    """Poll during a planned pause. Inference and taps count toward the pause."""
    deadline = game.clock() + duration
    while (remaining := deadline - game.clock()) > 0:
        if not _live_candidates(game):
            game.wait(remaining, exact=True)
            break
        game.wait(min(.25, remaining), exact=True)
        if _between_deployments(game, cfg):
            return True
    return False


def _between_deployments(game, cfg):
    """Check live spells only at a boundary where the next card will be selected anew."""
    live = _live_candidates(game)
    tracking = getattr(game, "live_battle", None)
    if not live and not (tracking and tracking.entries):
        return False
    game.refresh()
    if _result_visible(game):
        return True
    if not took_reward(game, cfg):
        if getattr(game, "reward_pending", None):
            check_late_reward(game, cfg)
            game.refresh()
            if _result_visible(game):
                return True
            live = _live_candidates(game)
        if not live:
            _observe_battle(game, cfg, tracking)
            return False
        if tracking and any(s.due <= game.clock() for s in live):
            # A slow burst can outlast the tracker's matching window. Give a
            # visible group up to two fresh observations before the next burst.
            # A repeated capture never counts and a missing group costs no wait.
            for _ in range(2):
                if not _observe_battle(game, cfg, tracking):
                    return False
                if not tracking.packs or any(p.friendly and p.seen >= 3 for p in tracking.packs):
                    break
                game.wait(.08, exact=True)
                game.refresh()
                if _result_visible(game):
                    return True
                if game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD):
                    return False
                if game.frame_at <= tracking.stamp:
                    return False
        _cast_live(game, cfg, live)
        return _result_visible(game)
    return False


def cast_due(game: Game, cfg: Config) -> None:
    """Cast the later spells whose time has come (reactively when troops hurt or enter
    heavy fire, or at their ``due`` deadline). Looked at while the battle plays on."""
    later = getattr(game, "later_spells", None)
    if not isinstance(later, list) or not later:
        return
    live = _live_candidates(game)
    if live:
        _cast_live(game, cfg, live)
        if all(s.live_key for s in later):
            return
        if _result_visible(game):
            return
    now = game.clock()
    raged = False
    scanned_live = False
    scanned_hazards = False
    live_cluster: Point | None = None
    hurt_cluster: tuple[Point, int] | None = None
    live_hazards: list[dict] = []
    for spell in list(later):
        if spell.live_key:
            continue
        if spell.one and spell.role == roles.PUSH and raged:
            continue  # (one Rage a look: two due at once, late, would land on top of each other)
        if spell.role == roles.REVIVE:
            revive(game, cfg, spell)
            continue
        hurt = None
        # (a Heal one at a time: a hurt hero brings the next one sooner, but not before the last one has run out)
        spaced = spell.one and now - getattr(game, "one_cast_at", {}).get(spell.role, -HEAL_GAP) < HEAL_GAP
        if spell.role in roles.HURT and spell.heroes and game.screen is not None and not spaced:
            hurt = next((h for h in (armybar.hero_health(game.screen, c) for c in spell.heroes)
                         if h is not None and h <= roles.HEAL_HURT), None)
        if spell.role in roles.FROZEN and now - getattr(game, "frozen_at", -roles.FROZEN_GAP) < roles.FROZEN_GAP:
            continue  # (the last Freeze or Ice Block still holds: this one freezes the next stretch after it)

        reactive_freeze: tuple[Point, str] | None = None
        reactive_heal: Point | None = None
        if not scanned_hazards and game.screen is not None and getattr(cfg.attack, "tactical_spells", True):
            live_hazards = combat_vision.detect_live_hazards(game.screen, cfg.zone.exclude, spell.edges)
            scanned_hazards = True
        if spell.reactive and now >= spell.min_due and game.screen is not None:
            if not scanned_live:
                live_cluster = track_live_wave(game, game.screen, cfg.zone.exclude, spell.edges)
                hurt_cluster = live_hurt_cluster(game.screen, cfg.zone.exclude, spell.edges)
                scanned_live = True
            if spell.role in roles.HURT and not spaced and hurt_cluster is not None:
                hurt_pt, hurt_cnt = hurt_cluster
                avoid_heal = getattr(game, "cast_history", {}).get(spell.role, [])
                if hurt_cnt >= 2 and all(
                    math.dist(hurt_pt, a) > scaled(85.0, game.screen.shape[1]) for a in avoid_heal
                ):
                    reactive_heal = hurt_pt
            elif spell.role in roles.FROZEN:
                t_scan = getattr(game, "tactical_scan", None)
                avoid_frz = getattr(game, "cast_history", {}).get(spell.role, [])
                hurt_pt = hurt_cluster[0] if hurt_cluster is not None else None
                reactive_freeze = tactical_plan.tactical_freeze_threat_near_troops(
                    t_scan,
                    live_cluster,
                    hurt_pt,
                    spell.edges or {},
                    spell.center,
                    avoid_points=avoid_frz,
                    width=game.screen.shape[1],
                    inferno_modes=getattr(game, "inferno_modes", None),
                    hazards=live_hazards,
                    arm_params=getattr(game, "learner_params", None),
                )

        if now >= spell.due or hurt is not None or reactive_heal is not None or reactive_freeze is not None:
            if spell.name:
                busy = getattr(game, "abilities_waiting", False)  # (their cards mustn't move meanwhile)
                card = refind_card(game, cfg, spell, scroll=not busy)
                if card is None and busy:
                    continue  # not on show: looked for again once the abilities are out
                if card is None:
                    later.remove(spell)
                    log.info("%s Spell: its card wasn't found on the bar any more", spell.role.capitalize())
                    continue
                for other in later:  # (the card's other spells, one at a time: where it is now)
                    if other.card is spell.card or other is spell:
                        other.card, other.page = card, getattr(game, "bar_page", other.page)
            tap_card, use_raw = _resolve_live_card(
                game, cfg, spell.card, spell.art, spell.kind or spell.card.kind,
            )
            if tap_card is None:
                later.remove(spell)
                log.info("%s Spell: card at x=%d is already spent or gone; skipping",
                         spell.role.capitalize(), spell.card.left)
                continue
            if use_raw and tap_card.left != spell.card.left:
                log.info("%s Spell: re-located card from x=%d to live slot x=%d",
                         spell.role.capitalize(), spell.card.left, tap_card.left)
            later.remove(spell)
            if spell.role in roles.FROZEN:
                game.frozen_at = now
            if spell.one and spell.spot is not None:
                spot = _resolve_smart_spell_spot(
                    game,
                    cfg,
                    spell,
                    scanned_live=scanned_live,
                    live_cluster=live_cluster,
                    reactive_freeze=reactive_freeze,
                    reactive_heal=reactive_heal,
                    hurt=hurt,
                    hazards=live_hazards,
                )
                if spell.role == roles.PUSH:
                    log.info("Rage ahead of the troops: one on %s", spot,
                             extra=diag.links(("Rage ahead of the troops", "attack.rage_ahead")))
                elif reactive_freeze is not None:
                    log.info("%s Spell reactively froze %s at %s", spell.role.capitalize(), reactive_freeze[1], spot)
                elif reactive_heal is not None and hurt is None and hurt_cluster is not None:
                    log.info("%s Spell, one on %s, healing hurt cluster (%d bars)",
                             spell.role.capitalize(), spot, hurt_cluster[1])
                else:
                    log.info("%s Spell, one on %s, following the troops%s", spell.role.capitalize(), spot,
                             f" (a hero is hurt: {hurt:.0%})" if hurt is not None and now < spell.due else "")
                if use_raw:
                    saved_shift, game.bar_shift = game.bar_shift, ()
                    try:
                        cast_one(game, tap_card, spot, cfg)
                    finally:
                        game.bar_shift = saved_shift
                else:
                    cast_one(game, tap_card, spot, cfg)
                _record_cast(game, spell.role, spot)
                if spell.role == roles.PUSH:
                    raged = True
                if not isinstance(getattr(game, "one_cast_at", None), dict):
                    game.one_cast_at = {}
                game.one_cast_at[spell.role] = now
                rest = [s for s in later if s.one and s.role == spell.role and s.role in roles.HURT]
                for k, other in enumerate(sorted(rest, key=lambda s: s.due), start=1):
                    other.due = max(other.due, now + k * HEAL_GAP)  # (one brought sooner: the rest keep their gaps)
                continue
            spot = _resolve_smart_spell_spot(
                game,
                cfg,
                spell,
                scanned_live=scanned_live,
                live_cluster=live_cluster,
                reactive_freeze=reactive_freeze,
                reactive_heal=reactive_heal,
                hurt=hurt,
                hazards=live_hazards,
            )
            if reactive_freeze is not None:
                log.info("%s Spell reactively froze %s at %s", spell.role.capitalize(), reactive_freeze[1], spot)
            elif reactive_heal is not None and hurt is None and hurt_cluster is not None:
                log.info("%s Spell on %s, healing hurt cluster (%d bars)",
                         spell.role.capitalize(), spot, hurt_cluster[1])
            else:
                log.info("%s Spell %s%s", spell.role.capitalize(),
                         f"now a hero is hurt ({hurt:.0%})" if hurt is not None and now < spell.due else "on its time",
                         f", on {spot}" if spot is not None else ", round the base with the troops")
            if use_raw:
                saved_shift, game.bar_shift = game.bar_shift, ()
                try:
                    cast_at(game, tap_card, spot, spell.edges, spell.center, spell.count, cfg)
                finally:
                    game.bar_shift = saved_shift
            else:
                cast_at(game, tap_card, spot, spell.edges, spell.center, spell.count, cfg)
            if spot is not None:
                _record_cast(game, spell.role, spot)


HERO_LIKE = 0.75  # a card is a hero when its picture (in grey: a fallen card is too) matches this well...
HERO_MARGIN = 0.2  # ...and better by this than any other hero's (seen 12 Dec: 0.95-0.99 against 0.43 at most)
HERO_TITLES = {"king": "Barbarian King", "queen": "Archer Queen", "warden": "Grand Warden",
               "champion": "Royal Champion", "prince": "Minion Prince", "duke": "Dragon Duke"}
REVIVE_TRIES = 3  # taps of a Revive that bring no one back before it's given up on
REVIVE_SETTLE = 1.2  # s for a revived hero's card to light again (it flashes green first)
REVIVE_AGAIN = 3.0  # s before a Revive the game wouldn't select is tried again


def hero_pictures(game: Game) -> dict[str, list[np.ndarray]]:
    """Each hero's card picture (cards/heroes/<hero>), in grey, by hero."""
    library = game.vision.library
    return {hero: [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for _, p in library.get(f"{roles.HERO_DIR}/{hero}")]
            for hero in HEROES if library.has(f"{roles.HERO_DIR}/{hero}")}


def hero_likeness(screen: np.ndarray, card: Card, pictures: list[np.ndarray]) -> float:
    """How much ``card`` looks like a hero's ``pictures``, in grey (0 to 1)."""
    area = cv2.cvtColor(armybar.card_art(screen, card, armybar.ART_SLACK), cv2.COLOR_BGR2GRAY)
    return max((float(cv2.matchTemplate(area, p, cv2.TM_CCOEFF_NORMED).max()) for p in pictures
                if area.shape[0] >= p.shape[0] and area.shape[1] >= p.shape[1]), default=0.0)


def name_heroes(screen: np.ndarray, cards: list[Card], pictures: dict[str, list[np.ndarray]]) -> dict[str, Card]:
    """Which hero's card each of ``cards`` is, by its picture. Any card but a
    spell: a placed Dragon Duke's card is taken for a troop's (12 Dec)."""
    best: dict[str, tuple[float, Card]] = {}
    for card in cards:
        if card.kind == "spell":
            continue
        scores = sorted(((hero_likeness(screen, card, pics), hero) for hero, pics in pictures.items()), reverse=True)
        if not scores:
            continue
        top, hero = scores[0]
        if top >= HERO_LIKE and top - (scores[1][0] if len(scores) > 1 else 0.0) >= HERO_MARGIN \
                and top > best.get(hero, (0.0, card))[0]:
            best[hero] = (top, card)
    return {hero: card for hero, (_, card) in best.items()}


def revive(game: Game, cfg: Config, spell: LaterSpell) -> None:
    """A Revive Spell: once a hero it's for (``revive_heroes``; none picked:
    any) has fallen, its card, then the fallen hero's card on the bar. One
    spell each fall, while the card holds any. Tested live 12 Dec (BOB): the
    King's grey card flashed green, then lit with his health bar.

    A fallen hero's card is grey and no longer found as a card, so where each
    hero's card is gets read while they're lit, a screenful of the bar at a
    time, and kept."""
    screen = game.screen
    if screen is None or game.clock() < spell.not_before:
        return
    page = getattr(game, "bar_page", 0)
    known = getattr(game, "hero_cards", None)
    if not isinstance(known, dict):
        game.hero_cards = known = {}
    pictures = None
    if not known.get(page):
        pictures = hero_pictures(game)
        known[page] = name_heroes(screen, armybar.find_cards(screen, cfg.bar), pictures)
        unknown = [HERO_TITLES[h] for h in cfg.attack.revive_heroes if h not in pictures]
        if unknown and not getattr(game, "revive_warned", False):
            game.revive_warned = True
            log.warning("Revive Spells: no card picture of the %s (%s/<hero>.png): they can't be told on the bar",
                        ", ".join(unknown), roles.HERO_DIR,
                        extra=diag.links(("Revive Spells bring back", "attack.revive_heroes")))
        if known[page]:
            log.info("Heroes on the bar: %s", ", ".join(f"{HERO_TITLES[h]} at x={c.left}" for h, c in known[page].items()))
    wanted = cfg.attack.revive_heroes or HEROES
    fallen = next((h for h in wanted if h in known[page] and armybar.hero_down(screen, known[page][h], cfg.bar)),
                  None)
    if fallen is None:
        return
    hero = known[page][fallen]
    pictures = pictures or hero_pictures(game)
    if hero_likeness(screen, hero, pictures.get(fallen, [])) < HERO_LIKE:
        known.pop(page)  # (the bar moved under it: a reward's card came in) read again next look
        return
    card = refind_card(game, cfg, spell, scroll=False) if spell.name else spell.card
    if card is None:
        return  # (on another screenful: the hero's card would scroll away; looked for again next time)
    if card is not spell.card:
        spell.card, spell.page = card, page
    game.tap(*card.center)
    _wait(game, cfg, 0.5, SETTLE)
    if not armybar.is_selected(game.refresh(), card):
        # 12 Dec, BOB: the Duke and the Warden, alive, their cards grey from their abilities and their bars
        # nearly empty, were read as fallen; the game didn't select the Revive (no one down), and a tap on
        # the Duke's card only said "You have used the ability already!". Not tapped: looked at again soon.
        log.debug("Revive Spell: the game didn't select it; the %s isn't down after all", HERO_TITLES[fallen])
        spell.not_before = game.clock() + REVIVE_AGAIN
        return
    log.info("Revive Spell: the %s has fallen; bringing them back by their card", HERO_TITLES[fallen],
             extra=diag.links(("Revive Spells bring back", "attack.revive_heroes")))
    game.tap(*hero.center)
    _wait(game, cfg, REVIVE_SETTLE, SETTLE)
    after = game.refresh()
    if armybar.hero_down(after, hero, cfg.bar):
        spell.tries += 1
        log.warning("Revive Spell: the %s is still down after it (%d of %d tries)", HERO_TITLES[fallen],
                    spell.tries, REVIVE_TRIES)
    else:
        spell.tries = 0
        if spell.count is not None:
            spell.count -= 1
    if spell.tries >= REVIVE_TRIES or spell.count == 0 or armybar.is_spent(after, card, cfg.bar):
        game.later_spells.remove(spell)


def nearest_air_defense(read: BaseRead, troop_edges: dict[str, list[Point]], sides: list[str]) -> Point | None:
    """The Air Defense nearest where an air army goes in (a Lightning's
    target), or None: not an air army, or no Air Defense found."""
    targets = air_defense_targets(read, troop_edges, sides)
    return targets[0] if targets else None


def air_defense_targets(
    read: BaseRead,
    troop_edges: dict[str, list[Point]],
    sides: list[str],
    width: int = STANDARD_WIDTH,
) -> list[Point]:
    """All detected Air Defenses sorted nearest to the push front, or empty."""
    if read.kind != "air":
        return []
    scan = getattr(read, "scan", None)
    if scan is not None:
        return tactical_plan.tactical_zap_spots(scan, troop_edges, sides, width, read.air_defenses)
    front = [p for s in sides for p in troop_edges.get(s, [])]
    if not read.air_defenses or not front:
        return []
    fx, fy = plan.middle(front)
    return sorted(read.air_defenses, key=lambda a: math.dist(a, (fx, fy)))


def cast_zaps(game: Game, card: Card, targets: list[Point], count: int | None, cfg: Config) -> None:
    """Split Lightning Spells across detected Air Defenses using ``zaps_per_target``."""
    total = count or 1
    per = max(1, int(getattr(cfg.attack, "zaps_per_target", 4)))
    if len(targets) <= 1 or total <= per:
        log.info("Lightning Spell (%d) on Air Defense %s", total, targets[0])
        cast_together(game, card, targets[0], count, cfg)
        return
    game.tap(*card.center)
    _wait(game, cfg, 0.1, SETTLE)
    left = total
    for idx, target in enumerate(targets):
        if left <= 0:
            break
        n = left if idx == len(targets) - 1 else min(per, left)
        log.info("Lightning Spell: %d zap(s) on Air Defense #%d at %s", n, idx + 1, target)
        for _ in range(n):
            game.tap(*target, jitter=4)
            _wait(game, cfg, 0.08, SETTLE)
        left -= n
    _wait(game, cfg, 0.3, SETTLE)


def waits_already(game: Game, name: str | None) -> bool:
    """A spell already waiting by its picture: a spell is one card, and on a
    bar that scrolls it shows on two screenfuls where they overlap."""
    return name is not None and any(s.name == name for s in getattr(game, "later_spells", []))


def refind_card(game: Game, cfg: Config, spell: LaterSpell, scroll: bool = True) -> Card | None:
    """The card of a later spell on a bar that scrolls, found again by its
    picture: on show now, or (``scroll``) a screenful back or on. After a
    scroll, the heroes the later spells watch are found again too."""
    known = getattr(game, "unit_pictures", None) or {}
    if spell.name == roles.REVIVE_NAME and spell.name not in known and game.vision.library.has(REVIVE_CARD):
        known = {**known, spell.name: [p for _, p in game.vision.library.get(REVIVE_CARD)]}

    def look() -> Card | None:
        screen = game.refresh()
        cards = [c for c in armybar.find_cards(screen, cfg.bar) if c.kind == "spell"]
        if spell.page == getattr(game, "bar_page", -1) and not any(
                min(c.right, spell.card.right) - max(c.left, spell.card.left) > 0 for c in cards):
            # Where it was, the bar not moved since: a card that's still selected after one of its spells
            # (a white frame, raised) isn't found by its frame (7 Dec: BOB's second Heal never went).
            cards.append(spell.card)
        found = roles.identify(screen, cards, known)
        return next((c for c in cards if found.get(c) == spell.name), None)

    card = look()
    if card is not None or not scroll:
        return card
    moved = False
    # Toward the screenful it was seen on first (the bar may have gone back a screenful for the heroes'
    # abilities since); with nothing to go by, back first, from where the deploying ended.
    on = spell.page > getattr(game, "bar_page", 0)
    for forward in (on, not on):
        for _ in range(BAR_PAGES):
            if not scroll_bar(game, cfg, forward=forward):
                break
            moved = True
            card = look()
            if card is not None:
                break
        if card is not None:
            break
    if moved:
        heroes = abilities_to_fire(_placed_on_show(game, cfg))
        for other in getattr(game, "later_spells", []):
            other.heroes = list(heroes)
    return card


LIVE_BATCH_LIMIT = 8  # bound the gap between live spell checks, even on large stacks


def batches_for(count: int | None, cfg: Config, *, live: bool = False) -> int:
    """How many batches a card of ``count`` units may take: enough for half
    its taps to be refused (too close to the base, or lost in a burst), and
    never fewer than max_batches_per_card."""
    acfg = cfg.attack
    if not count:
        return acfg.max_batches_per_card
    taps = max(acfg.taps_per_batch, 1)
    needed = math.ceil(count * TAPS_PER_UNIT / (min(taps, LIVE_BATCH_LIMIT) if live else taps)) + 2
    return min(max(acfg.max_batches_per_card, needed), MAX_BATCHES)


TAPS_PER_UNIT = 1.5  # taps allowed per unit on a card
MAX_BATCHES = 60  # a card's batches at most, whatever its count


Rescue = Callable[[], "tuple[Iterator[Point], Iterator[Point] | None] | None"]


def _select_deployment(game, card, cfg, delay=.15):
    """After a live spell, confirm the switch before any edge taps can spend it."""
    battle = getattr(game, "live_battle", None)
    verify = getattr(battle, "spell_selected", False)
    if verify or getattr(game, "combat_v2", False):
        game._current()
        if isinstance(game, Game) and time.monotonic() - game.frame_at > live_spells.MAX_AGE:
            game.refresh()
            if time.monotonic() - game.frame_at > live_spells.MAX_AGE:
                return False
        if _result_visible(game) or (game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD)):
            return False
        stamp = game.frame_at
        if getattr(game, "combat_v2", False):
            if game.bar_x(card.right, card.center[1]) > game.size[0]:
                return False
            if card.kind == "troop" and armybar.is_spent(game.screen, card, cfg.bar):
                return False
    game.tap(*card.center)
    _wait(game, cfg, delay, SETTLE)
    if not verify:
        return True
    for attempt in range(2):
        if attempt:
            game.wait(.09, exact=True)
        game.refresh()
        if not _active_field(game):
            return False
        if (game.frame_at > stamp and armybar.is_selected(game.screen, card)
                and not armybar.is_spent(game.screen, card, cfg.bar)):
            battle.spell_selected = False
            return True
    # Also allow deployment once a fresh visible spell bar confirms no spell remains selected.
    if (not getattr(game, "combat_v2", False) and game.frame_at > stamp
            and not armybar.is_spent(game.screen, card, cfg.bar)):
        bar = armybar.find_cards(game.screen, cfg.bar)
        spells = [c for c in bar if c.kind == "spell"]
        if spells and not any(armybar.is_selected(game.screen, c) for c in spells):
            battle.spell_selected = False
            return True
    log.info("Holding deployment at x=%d: switch from spell was not confirmed", card.left)
    return False


def deploy_card(game: Game, card: Card, points: Iterator[Point], cfg: Config,
                fallback: Iterator[Point] | None = None, count: int | None = None,
                rescue: Rescue | None = None) -> bool | None:
    """Select ``card`` and deploy until it greys out. True if it emptied,
    False if it was still deploying when its batches ran out, ``None`` if
    the game wouldn't take any more of it. If the game refuses ``points``,
    the ``fallback`` points are tried. ``count``: its units, when read (big
    cards get more batches). ``rescue``: asked once, the first time a
    batch goes nowhere: new points and fallback points to carry on with
    (the view turned out zoomed in, and was zoomed out), or None.

    A batch is never more taps than the card has units left (its count is
    read again after each one), so the last units don't come with spare
    taps that would drop whatever the game selects once the card is empty."""
    acfg = cfg.attack
    if card.kind in ("single", "siege", "castle"):  # one deployment, including standalone Castle troops
        return place_single(game, card, points, cfg, fallback)
    stalled = 0
    progressed = False  # any of it went out
    before = game.refresh()
    # Wave and funnel counts are estimates: a refused burst consumes nothing.
    observed = read_count(game, card, cfg)
    left = observed or count
    # "Hold to deploy": a big card goes down in a mix of held fingers and bursts of taps.
    round_sides = isinstance(points, DeployPoints) and points.all_round
    holding = (card.kind == "troop" and isinstance(points, DeployPoints) and not round_sides
               and game.uses("hold_deploy"))
    live = bool(card.kind == "troop" and getattr(game, "combat_v2", False) and _live_candidates(game))
    batches = batches_for(left, cfg, live=live)
    for index in range(batches):
        # Before reselecting a large stack, give due live spells a chance.
        # Never interrupt a burst, a reward action or a held finger.
        if (index and card.kind == "troop" and progressed and getattr(game, "combat_v2", False)
                and not getattr(game, "in_reward", False)
                and any(s.due <= game.clock() for s in _live_candidates(game))):
            if _between_deployments(game, cfg):
                return False
        if not _select_deployment(game, card, cfg):
            return False if progressed else None
        if (holding and left and left >= human.HOLD_FROM and game.hold_misses < HOLD_MISSES
                and game.rng.random() < human.HOLD_SHARE):
            now = hold_out(game, card, points, cfg, left)
            if now is None:
                return True  # all of it went
            if now < left:
                observed = now
                left, progressed, stalled = now, True, 0
                before = game.refresh()
                continue
            holding = False  # nothing went: taps from here (they show which side is refused)
            if getattr(game, "combat_v2", False):
                continue  # A popup during the hold can change the selection.
        size = human.batch(game.rng, acfg.taps_per_batch, _rhythm(cfg))
        if round_sides and left:
            size = max(size, left)  # league bonus farming: the whole card in one go, round every side
        if live and _live_candidates(game):
            size = min(size, LIVE_BATCH_LIMIT)
        taps = min(size, left) if left else size
        went_round = round_sides
        if round_sides:
            side, batch = None, points.round(taps)  # every side in turn, a tap each: round the whole base
        elif isinstance(points, DeployPoints):
            side, batch = points.take(taps)
        else:
            side, batch = None, [next(points) for _ in range(taps)]
        stamp = getattr(game, "frame_at", 0.)
        game.tap_many(batch, jitter=3, pause=_burst(game, cfg, taps, acfg.tap_delay))
        _wait(game, cfg, 0.3, SETTLE)
        after = game.refresh()
        if took_reward(game, cfg):
            observed = None  # the physical slot may have moved
            after = game.refresh()  # (the pick leaves no screen held: place_reward_troops clears it)
        if getattr(game, "combat_v2", False):
            if game.frame_at <= stamp:
                game.wait(.09, exact=True)
                after = game.refresh()
            if (game.frame_at <= stamp or time.monotonic() - game.frame_at > live_spells.MAX_AGE
                    or _result_visible(game) or (game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD))):
                return False
        spent = armybar.is_spent(after, card, cfg.bar)
        now = None if spent else read_count(game, card, cfg)
        used = observed if spent else (observed - now if observed and now else None)
        if card.kind == "troop" and getattr(game, "live_battle", None):
            if not getattr(game, "combat_v2", False) or (used and 0 < used <= taps):
                _remember_entry(game, card, batch, used if getattr(game, "combat_v2", False) else None)
            _observe_battle(game, cfg, game.live_battle)
        if spent:
            _verified_drop(game, card, batch, observed)
            if side is not None and observed and observed <= taps:
                points.went(side, batch, observed)
            game.bursts_landed = True
            _landed(points, side, went_round)
            return True
        # The count on the card changes as units go out; if it stays the
        # same, the game refused that side's points: the side is dropped,
        # and once there's none left to drop, twice in a row means the game
        # is rejecting our points.
        if now and observed:
            _verified_drop(game, card, batch, used)
        observed = now
        # The selection glow changes the pixels even when no unit landed.
        went = now < left if now and left else armybar.card_changed(before, after, card)
        if not went and rescue is not None:
            fresh, rescue = rescue(), None
            if fresh is not None:
                points, fallback = fresh
                stalled = 0
                before = game.refresh()
                continue
        if round_sides and taps and left and now and (left - now) < taps * ROUND_LANDED:
            # Some sides' points are in the red area (a base that fills the map): a side at a
            # time from here, so the refused ones show up and are dropped.
            round_sides = False
        if went:
            stalled, progressed = 0, True
            game.bursts_landed = True  # (taps get through: a later stall is refused points, not lost taps)
            _landed(points, side, went_round)
            if side is not None:
                points.went(side, batch, (left - now) if now and left else len(batch))
            # Unread, it's at most the taps fewer (some may have been refused).
            left = now or (max(left - taps, 1) if left else None)
        elif side is not None and (points.redraw(side, after, cfg) or points.refused(side)):
            continue  # before stays: nothing changed
        else:
            stalled += 1
        if stalled >= 2:
            # Heroes go down with single taps, troops and spells with fast
            # bursts; on emulators where the bursts don't get through,
            # nothing but the card selection happens. Retry with plain taps
            # (not once bursts have landed: 30 Nov, a base whose sides were all
            # refused switched them off, and every later deploy went 3x slower).
            if not getattr(game, "bursts_landed", False) and game.stop_fast_taps():
                stalled = 0
                if isinstance(points, DeployPoints):
                    points.restore()  # the sides dropped lost their bursts, not their points
                continue
            if fallback is not None and points is not fallback:
                log.info("Card at x=%d is not deploying; trying the fixed deploy lines", card.left)
                points, stalled = fallback, 0
                continue
            log.warning("Card at x=%d is not deploying; moving on", card.left)
            return None
        before = after
    if not progressed:
        log.warning("Card at x=%d is not deploying; moving on", card.left)
        return None
    log.warning("Card at x=%d still has units after %d batches", card.left, batches)
    return False


def _landed(points: Iterator[Point], side: str | None, went_round: bool) -> None:
    """Troops went out on ``side``'s batch, or on a batch round every side
    (``went_round``: all its sides). Marked even when the batch emptied the
    card: else a battle whose cards each go down in one batch (league bonus
    farming) never shows a landing, and a later batch that seems to go
    nowhere is taken for a view still zoomed in: pinched mid-battle, its
    deploy points found again among the troops."""
    if side is not None:
        points.landed(side)
    elif went_round and isinstance(points, DeployPoints):
        for s in dict.fromkeys(points.round_sides):
            points.landed(s)


LINE_POINTS = 12  # of a side's points a slide goes through at most
ROUND_LANDED = 0.8  # a round-every-side burst with fewer of its taps landing: a side at a time after it
HOLD_MISSES = 3  # holds in a session that dropped nothing before it goes back to taps for good


def hold_out(game: Game, card: Card, points: DeployPoints, cfg: Config, left: int) -> int | None:
    """"Hold to deploy": stream some of a big card's units (it is selected)
    with one held finger: mostly sliding along a stretch of a side, now
    and then on one spot (always, where the device can't slide it), and
    read the card's count after. Returns the units left (never fewer
    than its last few, which are tapped: a hold a moment too long would
    drop the next card), ``left`` itself if nothing went, or None if the
    card emptied. How fast a held finger streams units is measured from
    each hold and kept (until then a quick stream is assumed, so the
    holds come out short); after HOLD_MISSES holds that dropped nothing,
    there are no more this session."""
    for _ in range(1):
        units = human.hold_units(game.rng, left)
        if getattr(game, "combat_v2", False) and _live_candidates(game):
            units = min(units, LIVE_BATCH_LIMIT)
        if not units:
            return left
        ms = human.hold_length(units, game.hold_rate)
        side, path = points.line(units)
        if game.rng.random() < human.HOLD_STILL:
            path = path[:1]
        stamp = getattr(game, "frame_at", 0.)
        began = time.monotonic()
        if not game.slide(path, ms):
            path = path[:1]
            if not game.hold(path[0][0], path[0][1], ms):
                game.hold_misses = HOLD_MISSES  # this device can't hold
                return left
        took = time.monotonic() - began
        _wait(game, cfg, 0.3, SETTLE)
        after = game.refresh()
        v2 = getattr(game, "combat_v2", False)
        if took_reward(game, cfg):
            if v2:
                return left
            after = game.refresh()  # (the pick leaves no screen held: place_reward_troops clears it)
        if v2 and (game.frame_at <= stamp or not _active_field(game)):
            return left
        if armybar.is_spent(after, card, cfg.bar):
            _remember_entry(game, card, path)
            points.landed(side)
            points.went(side, path, left)
            # More went than the hold was for (the device held longer than asked, or the card reads as empty).
            log.info("Card at x=%d: held %d ms for %d of its %d (the hold took %.1f s); the card emptied",
                     card.left, ms, units, left, took)
            return None
        now = read_count(game, card, cfg)
        if not now:
            # Not read (the number still settling, seen live after a slide): one more look.
            _wait(game, cfg, 0.3, SETTLE)
            game.refresh()
            if v2 and (game.frame_at <= stamp or not _active_field(game)):
                return left
            now = read_count(game, card, cfg)
        if not now or now >= left:
            # Refused there, or not read: the taps take it from here (and show which side is refused).
            game.hold_misses += 1
            log.info("Card at x=%d: a held finger dropped nothing (%d ms, %s; the count read %s after %d); "
                     "tapping instead", card.left, ms,
                     f"slid {path[0]} to {path[-1]}" if len(path) > 1 else f"on {path[0]}", now, left)
            return left
        _remember_entry(game, card, path)
        game.hold_rate = human.hold_rate(left - now, ms, game.hold_rate)
        game.hold_misses = 0
        log.debug("Card at x=%d: held %d ms for %d (took %.1f s, %s), %d went (stream: %s a second)", card.left, ms,
                  units, took, f"slid {path[0]} to {path[-1]}" if len(path) > 1 else f"on {path[0]}", left - now,
                  f"{game.hold_rate:.1f}" if game.hold_rate else "not measured")
        points.landed(side)
        points.went(side, path, left - now)
        points.dropped[side] = points.dropped.get(side, 0) + (left - now) - 1  # (take counted one)
        left = now
    return left


SINGLE_TRIES = 4  # deploy points tried per hero before giving up on it


def place_single(game: Game, card: Card, points: Iterator[Point], cfg: Config,
                 fallback: Iterator[Point] | None = None) -> bool:
    """Put a hero or siege machine down, checking that it went out.

    Once a unit is on the field its card shows the unit's green health bar
    (or greys out). If neither happens the point was refused (say, too close
    to the base), so the next point is tried. True if it was placed.
    """
    before = game.refresh()
    if card.kind == "single" and armybar.hero_bar(before, card) is not None:
        return True
    for attempt in range(SINGLE_TRIES):
        # Half the tries on the detected points, half on the fixed lines.
        source = fallback if fallback is not None and attempt >= SINGLE_TRIES // 2 else points
        if not _select_deployment(game, card, cfg):
            continue
        game.tap(*next(source), jitter=3)
        _wait(game, cfg, 0.6, SETTLE)
        after = game.refresh()
        if took_reward(game, cfg):
            after = game.refresh()  # (the pick leaves no screen held: place_reward_troops clears it)
        if armybar.unit_on_field(before, after, card) or armybar.is_spent(after, card, cfg.bar):
            return True
    log.warning("Hero/siege/Clan Castle card at x=%d was not placed after %d tries", card.left, SINGLE_TRIES)
    return False


HEART_REACH = 130  # px: troops this near a point count as with it (the Warden's aura reaches about as far)


def warden_points(game: Game, singles: list[Card], points: Iterator[Point]) -> dict[Card, Iterator[Point]]:
    """The Grand Warden's card (from its picture), with the point most
    troops went out at (then others on that side, should the game refuse
    it): a person puts him right with the troops he's to guard. Where
    they went wasn't seen (waves, an unread card): the side with the most."""
    if not singles or not isinstance(points, DeployPoints) or not game.vision.library.has(T.WARDEN_CARD):
        return {}
    heart = points.heart()
    side = heart[0] if heart else points.busiest()
    if side is None:
        return {}
    # His picture is just the mouth and beard: the card's corners show his equipment and the air/ground
    # button, which differ from one account to the next (with them in, it matched 0.77 on another account).
    pictures = [picture for _, picture in game.vision.library.get(T.WARDEN_CARD)]  # (his looks: one per portrait)
    screen = game.refresh()
    warden = next((c for c in singles if any(armybar.card_is(screen, c, p) for p in pictures)), None)
    if warden is None:
        log.debug("Grand Warden: his card isn't among the %d hero card(s) (not brought, or a look not known)", len(singles))
        return {}
    game.warden_id = id(warden)
    if heart is None:
        log.info("Grand Warden goes on the %s side, with the most troops (%d)", side, points.dropped[side])
        return {warden: points.on_side(side)}
    log.info("Grand Warden goes where most troops went out: (%d, %d) on the %s side, %d of them",
             heart[1][0], heart[1][1], side, heart[2])
    return {warden: itertools.chain([heart[1]], points.on_side(side))}


def troop_side_points(singles: list[Card], points: Iterator[Point],
                      own: dict[Card, Iterator[Point]]) -> dict[Card, Iterator[Point]]:
    """``hero_side`` "troops": every hero and siege machine with the troops,
    on the side most of them went out (from the point they were thickest, if
    seen); the Warden keeps his own points in ``own``."""
    if not singles or not isinstance(points, DeployPoints):
        return own
    heart = points.heart()
    side = heart[0] if heart else points.busiest()
    if side is None:
        return own
    together = itertools.chain([heart[1]] if heart else [], points.on_side(side))
    log.info("Heroes and siege go on the %s side, with the troops", side)
    return {c: own.get(c, together) for c in singles}


def giant_arrow_points(
    game: Game,
    cfg: Config,
    singles: list[Card],
    tact_scan,
    read_kind: str | None,
    edges: dict[str, list[Point]],
    troop_edges: dict[str, list[Point]],
    center: Point | None,
    sides: list[str],
) -> dict[Card, Iterator[Point]]:
    """Align the Archer Queen on a collinear Air Defense ray when Giant Arrow aiming applies."""
    aim = getattr(cfg.attack, "giant_arrow_aim", "auto")
    if aim == "off" or tact_scan is None or not getattr(tact_scan, "detections", None) or not singles:
        return {}
    if aim == "auto" and read_kind != "air":
        return {}
    library = getattr(getattr(game, "vision", None), "library", None)
    if library is None:
        return {}
    pics = hero_pictures(game)
    queen = None
    if pics:
        queen = name_heroes(game.refresh(), singles, pics).get("queen")
    if queen is None and library.has(T.QUEEN_CARD):
        q_pics = [p for _, p in library.get(T.QUEEN_CARD)]
        screen = game.refresh()
        queen = next((c for c in singles if any(armybar.card_is(screen, c, p) for p in q_pics)), None)
    if queen is None:
        return {}

    ray = tactical_plan.giant_arrow_deploy_point(tact_scan, troop_edges, center, game.size[0], sides)
    if ray is None:
        ray = tactical_plan.giant_arrow_deploy_point(tact_scan, edges, center, game.size[0])
    if ray is None:
        return {}
    arrow_pt, ad_hits, total_hits = ray
    try:
        cards_set = getattr(game, "giant_arrow_cards", None)
        if not isinstance(cards_set, set):
            cards_set = set()
            game.giant_arrow_cards = cards_set
        cards_set.add(id(queen))
    except AttributeError:
        pass
    log.info("Archer Queen: Giant Arrow aligned at %s (%d AD / %d target line)", arrow_pt, ad_hits, total_hits)
    fallback_pts = [p for s in sides for p in troop_edges.get(s, [])] or [
        p for pts in edges.values() for p in pts
    ]
    return {queen: itertools.chain([arrow_pt], iter(fallback_pts))}


def recall_walk_hero(
    game: Game,
    cfg: Config,
    went,
    kept: list[Card],
    edge_points: Iterator[Point],
    fixed_points: Iterator[Point],
) -> tuple[Card | None, bool]:
    """Recall a living walk hero (+ nearby Healers) and redeploy behind the main push.

    Returns ``(recalled_card, consumed_recall)``.
    """
    if not kept or went is None or not getattr(cfg.attack, "recall_walk", True):
        return None, False
    from farmbot.tasks import walk as hero_walk

    screen = game.refresh()
    if not hero_walk.walk_alive(screen, went, cfg):
        log.info("Recall Spell: walking hero already fell; leaving %d Recall Spell card(s)", len(kept))
        return None, False

    recall_card = kept[0]
    walk_pt = hero_walk.live_hero_point(went, game.clock())
    before_cards = armybar.find_cards(screen, cfg.bar)
    before_pos = {c.left: c for c in before_cards}
    before_spent = {c.left: armybar.is_spent(screen, c, cfg.bar) for c in before_cards}
    recall_art = _safe_card_art(screen, recall_card)

    log.info("Recall Spell: lifting %s walk from %s to rejoin the main push",
             hero_walk.NAMES.get(cfg.attack.hero_walk, "Hero"), walk_pt)
    game.tap(*recall_card.center)
    _wait(game, cfg, 0.1, SETTLE)
    game.tap(*walk_pt, jitter=3)
    _wait(game, cfg, 0.7, SETTLE)

    recalled_card: Card | None = None
    until = game.clock() + 3.0
    while game.clock() <= until:
        now_screen = game.refresh()
        now_cards = armybar.find_cards(now_screen, cfg.bar)
        for c in now_cards:
            if c.kind not in ("single", "troop", "castle"):
                continue
            if armybar.is_spent(now_screen, c, cfg.bar):
                continue
            near_prev = next((prev for pl, prev in before_pos.items() if abs(c.left - pl) <= CARD_MOVED), None)
            if near_prev is None:
                recalled_card = c
                break
            if before_spent.get(near_prev.left, False):
                recalled_card = c
                break
            if recall_art is not None and abs(c.left - recall_card.left) <= CARD_MOVED:
                continue
            if armybar.card_changed(screen, now_screen, near_prev):
                recalled_card = c
                break
        if recalled_card is not None:
            break
        _wait(game, cfg, 0.4, SETTLE)

    now_screen = game.refresh()
    used = armybar.is_spent(now_screen, recall_card, cfg.bar) or any(
        c.kind == "spell" and abs(c.left - recall_card.left) <= CARD_MOVED and armybar.is_spent(now_screen, c, cfg.bar)
        for c in armybar.find_cards(now_screen, cfg.bar)
    )
    if recalled_card is None:
        log.info("Recall Spell: no recalled hero card appeared in the bar after lift at %s", walk_pt)
        return None, used

    placed_back = place_singles(game, [recalled_card], edge_points, cfg, fixed_points)
    if placed_back:
        log.info("Recall Spell: redeployed recalled hero at x=%d behind the main push", recalled_card.left)
        return placed_back[0], True
    return None, used


HERO_BEAT = 0.6  # human-like: about this long between the last troops and the first hero
HERO_GAP = 0.35  # ...and between one hero and the next (else 0.08 s)
QUICK_HERO_GAP = 0.09  # league bonus farming: s between the taps of the heroes' one burst


def place_singles(game: Game, cards: list[Card], points: Iterator[Point], cfg: Config,
                  fallback: Iterator[Point] | None = None,
                  own: dict[Card, Iterator[Point]] | None = None,
                  tapped: dict[int, float] | None = None, quick: bool = False) -> list[Card]:
    """Put every hero and siege machine down in one quick pass (card, point,
    next card...), then check them all on one screenshot; any the game
    refused get another point. ``own``: points for some cards alone (the
    Warden's, where most troops went). ``tapped``: filled with when each
    card (by id) last went onto the field. Returns the cards that went out."""
    own = own or {}
    before = game.refresh()
    placed: list[Card] = []
    on = _rhythm(cfg)
    waiting = human.order(game.rng, cards, on)  # human-like: not always left to right
    # The Warden first, straight after the troops he's to guard (they're already walking in).
    waiting = [c for c in waiting if c in own] + [c for c in waiting if c not in own]
    if waiting and not quick:
        _beat(game, cfg, HERO_BEAT)  # a moment after the troops, as a person looks where to put them
    step = cfg.attack.hero_step_out
    stepped = getattr(points, "stepped", None) if step > 0 else None
    aimed: dict[int, Point] = {}

    def spot(card: Card, late: bool) -> Point:
        if late:
            return next(fallback)
        p = stepped.get(card.left) if stepped is not None else None
        aimed[card.left] = p or next(own.get(card, points))
        return aimed[card.left]

    for attempt in range(SINGLE_TRIES):
        if not waiting:
            break
        late = fallback is not None and attempt >= SINGLE_TRIES // 2
        if quick:
            # League bonus farming: every hero in one go, card then spot, card then spot.
            taps = [p for card in waiting for p in (card.center, spot(card, late))]
            game.tap_many(taps, jitter=3, pause=QUICK_HERO_GAP)
            now = game.clock()
            for card in waiting:
                if tapped is not None:
                    tapped[id(card)] = now
        for card in ([] if quick else waiting):
            if not _select_deployment(game, card, cfg, .08):
                continue
            game.tap(*spot(card, late), jitter=3)
            if tapped is not None:
                tapped[id(card)] = game.clock()
            _beat(game, cfg, HERO_GAP, plain=0.08)
        _wait(game, cfg, 0.5, SETTLE)
        after = game.refresh()
        if took_reward(game, cfg):
            after = game.refresh()
        out = [c for c in waiting if armybar.unit_on_field(before, after, c) or armybar.is_spent(after, c, cfg.bar)]
        placed += out
        waiting = [c for c in waiting if c not in out]
        if stepped is not None:
            # Refused: inside the red line. Out from the base along the same line, not off round the sides.
            for card in waiting:
                if card.left in aimed:
                    stepped[card.left] = step_out(aimed.pop(card.left), points.center, step)
    for card in waiting:
        log.warning("Hero/siege/Clan Castle card at x=%d was not placed after %d tries", card.left, SINGLE_TRIES)
    return placed


def read_count(game: Game, card: Card, cfg: Config) -> int | None:
    """The "xN" on a troop or spell card, or ``None`` if it cannot be read."""
    width = card.right - card.left
    region = Rect(card.left + int(width * 0.45), card.top - 6, int(width * 0.55), 28)
    count = _count_at(game, cfg, region)
    if count is None and armybar.is_selected(game._current(), card):
        # The selected portrait and count rise together above the normal band.
        for lift in (10, 17):
            count = _count_at(game, cfg, replace(region, y=region.y - lift))
            if count is not None:
                break
    return count


def _count_at(game: Game, cfg: Config, region: Rect) -> int | None:
    pieces = text.segment(game._current(), region)
    # A pale event card's top border wraps around the xN. It can segment as
    # an extra glyph wider than it is tall, before the actual x and digits.
    if len(pieces) >= 3 and pieces[0].shape[1] >= 2 * pieces[0].shape[0]:
        pieces = pieces[1:]
    # A selected card's white right border can look like a final "1".
    # It is 1-2 pixels wide at this scale, versus 5-6 for the count font.
    if pieces and pieces[-1].shape[0] >= 6 * pieces[-1].shape[1]:
        pieces = pieces[:-1]
    if len(pieces) < 2:
        return None
    try:
        font = game.vision.font(cfg.bar.count_font)
    except (FileNotFoundError, ValueError):
        return None
    classified = [(mask, *font.classify(mask)) for mask in pieces]
    start = 0
    if len(classified) > 1:
        # The "x" has no glyph in the count font: it classifies as its nearest
        # digit ("7", ~0.56) and stands a little shorter than the digits. A
        # leading piece like that is the "x", not a first digit. (It used to
        # be dropped by position alone, which loses the inner counts when the
        # "x" was filtered out by height instead.)
        mask0, char0, score0 = classified[0]
        if score0 < 0.45 or not char0.isdigit() \
                or (score0 < 0.72 and mask0.shape[0] <= classified[1][0].shape[0]):
            start = 1
    digits = []
    for _mask, char, score in classified[start:]:
        if score < 0.45 or not char.isdigit():
            return None
        digits.append(char)
    count = int("".join(digits))
    return count if 0 < count <= 400 else None


def _remember_entry(game, card, batch, used=None):
    # A partial drop across distant flanks cannot establish which side landed.
    if used is not None and used != len(batch) and (
        used <= 0 or used > len(batch) or
        any(math.dist(batch[0], pt) > game.screen.shape[1] * .05 for pt in batch[1:])
    ):
        return
    battle = getattr(game, "live_battle", None)
    if battle and card.kind == "troop":
        name = game.deployment_names.get(card, "troop")
        # A long reinforcement stack often repeats the same short route.
        battle.entries = list(dict.fromkeys([*battle.entries, *((pt, name) for pt in batch)]))


def _verified_drop(game, card, batch, spent):
    """Remember only locations witnessed by a matching drop in the troop count."""
    if (card.kind != "troop" or not batch or not spent or spent != len(batch)
            or not hasattr(game, "verified_drops")):
        return
    game.verified_drops = list(dict.fromkeys([*game.verified_drops, *batch]))[-48:]
    battle = getattr(game, "live_battle", None)
    if battle:
        battle.confirm_drop(batch, game.frame_at, game.screen.shape[1])


def _retry_troops(game, cfg, troops, unfinished, portraits, points, fallback):
    """One same-page audit, including falsely greyed cards and completely refused batches."""
    screen = game.refresh()
    landed = False
    for card in troops:
        if armybar.is_spent(screen, card, cfg.bar) or not armybar.card_is_active(screen, card):
            continue
        art = portraits[card]
        if art is None or not armybar.card_is(screen, card, art, threshold=SPELL_ART_LIKE):
            # An animated portrait can change as the count falls. Only trust the
            # same troop slot on an uninterrupted page that never took a reward.
            if (card not in unfinished or game.bar_shift or game.rewards_seen
                    or not any(c.kind == "troop" and abs(c.left - card.left) <= CARD_MOVED
                               for c in armybar.find_cards(screen, cfg.bar))):
                continue
        left = read_count(game, card, cfg)
        if not left and card not in unfinished:
            continue  # require a positive count to overturn a prior spent reading
        if _result_visible(game) or (game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD)):
            break
        log.info("Troop at x=%d still has %s; deploying the rest", card.left, left or "units")
        if isinstance(points, DeployPoints):
            points.restore()
        if isinstance(fallback, DeployPoints):
            fallback.restore()
        went = deploy_card(game, card, points, cfg, fallback, count=left)
        landed |= went is not None
        screen = game.refresh()
        if (went is not True and getattr(game, "live_battle", None)
                and armybar.card_is_active(screen, card) and read_count(game, card, cfg)):
            game.unfinished_pages.add(game.bar_page)
    return landed


def deploy_taps(game: Game, card: Card, points: Iterator[Point], taps: int, cfg: Config) -> int | None:
    """Send a wave and return the observed decrease, or None for an unread count."""
    verify = getattr(game, "combat_v2", False) and card.kind == "troop"
    before = read_count(game, card, cfg) if verify else None
    if before:
        taps = min(taps, before)
    if not _select_deployment(game, card, cfg):
        return 0
    batch = points.round(taps) if isinstance(points, DeployPoints) else [next(points) for _ in range(taps)]
    stamp = getattr(game, "frame_at", 0.)
    game.tap_many(batch, jitter=3, pause=_burst(game, cfg, taps, cfg.attack.tap_delay))
    if not verify:
        _remember_entry(game, card, batch)
        return None
    if not before:
        return None
    left = None
    for delay in (.14, .09):
        game.wait(delay, exact=True)
        screen = game.refresh()
        if _result_visible(game) or (game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD)):
            return None
        if game.frame_at <= stamp or time.monotonic() - game.frame_at > live_spells.MAX_AGE:
            continue
        stamp = game.frame_at
        left = 0 if armybar.is_spent(screen, card, cfg.bar) else read_count(game, card, cfg)
        if left is not None and 0 < before - left <= taps:
            used = before - left
            _remember_entry(game, card, batch, used)
            _verified_drop(game, card, batch, used)
            if getattr(game, "live_battle", None):
                _observe_battle(game, cfg, game.live_battle)
            if used == taps and isinstance(points, DeployPoints):
                for side, point in zip(points.round_sides, batch):
                    points.landed(side)
                    points.went(side, [point], 1)
            return used
    return 0 if left == before else None


def loot_left(game: Game, cfg: Config) -> Loot | None:
    """The base's loot still to take, read off the battle screen, or None."""
    return read_loot(game, cfg.regions)


def taken_share(target: Loot, left: Loot, cfg: Config) -> float:
    """Share of the base's reported loot already taken (0-1)."""
    # A base can't hold more of a kind than scouting saw: more read in battle is a misread there or
    # here (30 Nov: dark read 0 scouting, then some in battle, worth 100 each: "took -47%").
    left = Loot(*(min(getattr(left, k), getattr(target, k)) for k in ("gold", "elixir", "dark")))
    total = loot_value(target, cfg.search)
    return 1.0 - loot_value(left, cfg.search) / total if total > 0 else 0.0


def storages_filled(target: Loot, left: Loot, room: dict[str, int]) -> bool:
    """Whether the loot taken (``target``, what scouting reported, less
    what's ``left``) fills the ``room`` left in every storage that counts."""
    return bool(room) and all(getattr(target, k) - getattr(left, k) >= space for k, space in room.items())


STAR_BATTLE = 240.0  # s a battle fought for stars may take: its 3 min, the 30 s before it, and a margin
END_SETTINGS = "Attacking → Ending the battle"  # where the rules that end a battle are set, for the log


def end_reason(acfg, *, bonus: bool = False, at_end_damage: bool = False, at_stars: bool = False,
               full: bool = False, enough: bool = False, stalled: bool = False, damage: int | None = None,
               stars: int | None = None, share: float = 0.0, no_loot: float = 0.0, league_damage: bool = False,
               elapsed: float = 0.0) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Why a battle is being ended, for the log: what happened and the
    setting that asked for it (where it is), so a player whose battles end
    sooner than they expect can see which rule did it and change it.
    With it, the settings named, as (title as written, config path): the
    window makes each title a link to its setting (:func:`diag.links`)."""
    where = END_SETTINGS
    if bonus:
        return ("%d%% damage, the league bonus is paid in full (%s → League bonus farming, Leave at this damage: "
                "%d%%)" % (damage, where, round(acfg.league_bonus_damage * 100)),
                (("League bonus farming", "attack.league_bonus"),
                 ("Leave at this damage", "attack.league_bonus_damage")))
    if at_end_damage:
        return ("%d%% damage reached (%s → End at this damage: %d%%; 0 turns it off)"
                % (damage, where, round(acfg.end_at_damage * 100)), (("End at this damage", "attack.end_at_damage"),))
    if at_stars:
        return ("%d star%s earned (%s → End at this many stars: %d; 0 turns it off)"
                % (stars, "" if stars == 1 else "s", where, acfg.end_at_stars),
                (("End at this many stars", "attack.end_at_stars"),))
    if full:
        return ("the storages are full (%s → End when storages are full; turn it off to keep attacking)" % where,
                (("End when storages are full", "attack.end_when_full"),))
    if enough:
        return ("%d%% of the base's loot taken (%s → When exactly to leave → Leave once this much loot is taken: "
                "%d%%; 0 turns it off)" % (share * 100, where, round(acfg.end_at_loot_share * 100)),
                (("Leave once this much loot is taken", "attack.end_at_loot_share"),))
    if stalled:
        what = "no loot or damage gained" if league_damage else "no loot gained"
        varied = "" if round(no_loot) == round(acfg.no_loot_seconds) else ", varied a little each battle"
        return ("%s for %ds (%s → Leave when the loot stops, with When exactly to leave → No loot for: %ds%s; "
                "raise it to stay longer, or turn Leave when the loot stops off)"
                % (what, no_loot, where, acfg.no_loot_seconds, varied),
                (("Leave when the loot stops", "attack.end_when_no_loot"), ("No loot for", "attack.no_loot_seconds")))
    return "the bot's time limit for a battle (%ds) ran out" % elapsed, ()


def _sample_training_frame(game, cfg, reason):
    """Keep at most two physical frames in memory. Never encode during a tap."""
    samples = getattr(game, "_training_frames", None)
    if samples is None or not cfg.attack.training_capture or reason in samples or len(samples) >= 2:
        return
    if not _active_field(game):
        return
    if reason == "live_bar" and samples:
        return
    screen = _unshifted_bar(game, cfg)[1] if game.bar_shift else game.screen
    if screen is not None:
        samples[reason] = screen.copy()


def _finalize_battle_learning(game: Game, cfg: Config, taken: float | None) -> None:
    """Record battle outcome into contextual UCB1 bandit and capture hard-example scans on anomalies."""
    try:
        fought = getattr(game, "last_result", None)
        stars = getattr(fought, "stars", None)
        damage = getattr(fought, "damage", None)
        failures = learner.diagnose_battle(game, taken=taken, stars=stars, damage=damage)
        arch = getattr(game, "learner_arch", None)
        arm = getattr(game, "learner_choice", None)
        if arch and arm:
            bl = learner.BattleLearner(learner.learner_path(cfg))
            reward = bl.record_outcome(
                arch,
                arm,
                stars=stars,
                damage=damage,
                taken=taken,
                failures=failures,
                sweepers_hit=len(getattr(game, "sweeper_orientations", ()) or ()),
            )
            if reward is not None:
                log.info(
                    "Learner recorded [%s | arm=%s]: reward=%.3f%s",
                    arch,
                    arm,
                    reward,
                    f" (issues: {', '.join(failures)})" if failures else "",
                )
        if not cfg.attack.training_capture:
            return
        from farmbot import autotrain
        owner = learner.capture_owner(cfg)
        battle_id = uuid4().hex
        folder = learner.HARD_EXAMPLES_DIR / owner
        capture_tags = [
            tag for tag in failures
            if tag in (
                "no_th_detected",
                "th_duplicate_anomaly",
                "clancastle_duplicate_anomaly",
                "ad_duplicate_anomaly",
                "eagle_duplicate_anomaly",
                "inferno_duplicate_anomaly",
                "low_damage_abort",
                "spells_unused",
                "deploy_refused",
            )
        ]
        scout_scr = getattr(game, "_scout_screen", None)
        t_scan = getattr(game, "tactical_scan", None)
        if getattr(game, "unspent_spells_end", 0) and "spells_unused" not in capture_tags:
            capture_tags.append("spells_unused")
        for reason, image in (getattr(game, "_training_frames", None) or {}).items():
            learner.maybe_capture_hard_example(image, None, [reason, *capture_tags], stars=stars, damage=damage,
                                               out_dir=folder, battle_id=battle_id, scene="battle")
        if capture_tags:
            learner.maybe_capture_hard_example(scout_scr, t_scan, capture_tags, stars=stars, damage=damage,
                                               out_dir=folder, battle_id=battle_id)
        elif stars is not None and stars >= 2 and t_scan is not None and t_scan.detections:
            autotrain.maybe_capture_positive_example(scout_scr, t_scan, stars=stars, damage=damage,
                                                      out_dir=autotrain.POSITIVE_EXAMPLES_DIR / owner,
                                                      battle_id=battle_id)
    except Exception as exc:
        log.debug("Battle learner finalize skipped: %s", exc)


def _result_visible(game: Game) -> bool:
    """Look for the real result button, never a remapped troop bar.

    A reward inserts a card during combat. Keeping its offset on the result
    screen can cut the button in half or offset the eventual tap. Use the
    same screenshot for both views, restoring the battle view on a miss.
    """
    if isinstance(game, Game):
        if not game.has(T.RETURN_HOME):
            return False
        if game.screen is None:
            game.refresh()
    shifted = getattr(game, "bar_shift", ())
    if shifted and getattr(game, "raw", None) is not None:
        previous = game.screen
        # Rescaling creates a new image each time, defeating the template
        # cache. Reuse only a miss for this exact shifted screenshot.
        miss = getattr(game, "_shifted_result_miss", None)
        if miss is not None and miss() is previous:
            return False
        game.bar_shift = ()
        try:
            game._rescale()
            visible = game.find(T.RETURN_HOME)
        except Exception:
            game.screen, game.bar_shift = previous, shifted
            raise
        if not visible:
            game.screen, game.bar_shift = previous, shifted
            if isinstance(previous, np.ndarray):
                game._shifted_result_miss = weakref.ref(previous)
            return False
        log.info("Result detected beyond the reward card offset. Restoring normal coordinates.")
    elif not game.find(T.RETURN_HOME):
        return False
    game.bar_shift, game.bar_top = (), None
    game.during_wait = None
    return True


def finish_battle(game: Game, cfg: Config, target: Loot | None = None,
                  room: dict[str, int] | None = None, for_stars: bool = False,
                  league: bool = False) -> float | None:
    """Wait for the battle to end. End it early once the available loot has
    stopped dropping, or once ``end_at_loot_share`` of the ``target`` loot
    (what scouting reported) is taken, or once what's taken fills the
    ``room`` left in the storages, or once the Overall Damage reaches
    ``end_at_damage`` or ``end_at_stars`` stars are earned, or at the time
    limit; then go home.
    Returns the share of ``target`` taken, if it could be read.
    ``for_stars``: none of that: the battle is left to end by itself (all
    destroyed, the troops gone, or the game's own clock), however the
    loot stands. ``league``: league bonus farming: it ends as soon as the
    Overall Damage reaches ``league_bonus_damage`` too, looked at often
    (the battle plays at 4x)."""
    acfg = cfg.attack
    if for_stars:
        acfg = replace(acfg, end_when_no_loot=False, end_at_loot_share=0.0, end_when_full=False,
                       battle_timeout=max(acfg.battle_timeout, STAR_BATTLE))
        target = room = None
    if getattr(game, "live_battle", None):
        game.can_scroll_live = True
    started = last_change = game.clock()
    if for_stars and game.star_plan:
        game.star_plan.setdefault("times", {})["battle"] = started
    last_loot = None
    has_result = game.has(T.RETURN_HOME)
    can_return = has_result and game.has(T.SURRENDER_OK)
    # The reward watcher already took a screenshot every half second, then
    # discarded it. Use those frames directly without increasing loot OCR.
    live = getattr(game, "during_wait", None) is not None
    next_report = started + 15
    # Human-like: how long without loot before leaving, and the share of
    # loot that's enough, vary a little each battle.
    spread = cfg.human.uses("end_spread")
    no_loot = human.end_wait(game.rng, acfg.no_loot_seconds, spread)
    enough_share = human.end_share(game.rng, acfg.end_at_loot_share, spread)
    room = room if target and acfg.end_when_full else None
    filled_once = False  # full on two readings in a row: one misread doesn't end it
    end_damage = 0 if for_stars else round(acfg.end_at_damage * 100)
    end_stars = 0 if for_stars else acfg.end_at_stars
    by_damage = (league or end_damage) and not for_stars
    font = damage_font(game) if by_damage else None
    if by_damage and font is None:
        log.warning("%s: the Overall Damage can't be read (no %s font); the battle ends by the loot rules "
                    "instead", "League bonus farming" if league else "End at this damage", DAMAGE_FONT,
                    extra=diag.links(("League bonus farming", "attack.league_bonus"),
                                     ("End at this damage", "attack.end_at_damage")))
    watch = font is not None or bool(end_stars)  # the damage or the stars looked at often
    wanted = round(acfg.league_bonus_damage * 100) if league else 0
    at_damage = 0  # readings in a row at the damage wanted (league)
    at_end_damage = at_stars = 0  # readings in a row at end_at_damage, at end_at_stars
    stars = None
    damage = None
    best_damage = -1  # (league: the highest Overall Damage read, and when it last went up)
    loot_read_at = None  # when the loot was last read (league: not on every look)
    while True:
        # Nothing is tapped while the battle plays out, so the check made before
        # taps is made here: a game that crashed or closed shows no loot, and
        # the battle would otherwise be watched to its time limit.
        game.check_in_front()
        game.refresh()
        if took_reward(game, cfg):
            place_reward_troops(game, cfg)
            if game.clock() - started < acfg.battle_timeout:
                continue  # (over time: fall through to the ending checks below)
        if has_result and _result_visible(game):
            break
        if getattr(game, "reward_pending", None):
            check_late_reward(game, cfg)
            game.refresh()
            if has_result and _result_visible(game):
                break
        _sample_training_frame(game, cfg, "live_bar")
        recovered = _recover_bar(game, cfg)
        if recovered:
            last_change = game.clock()
        if has_result and _result_visible(game):
            break
        if not recovered and (_revisit_troops(game, cfg) or _check_bar_end(game, cfg)):
            continue  # Re-read physical slots before choosing another action.
        cast_due(game, cfg)
        if has_result and getattr(game, "live_battle", None) and _result_visible(game):
            break
        if not recovered and sweep_unspent_cards(game, cfg):
            last_change = game.clock()
        ability_again(game, cfg)
        if speed_up(game, cfg):
            game.refresh()
        now = game.clock()
        if now >= next_report:
            stats = getattr(getattr(game, "device", None), "stream_stats", None)
            capture = stats() if callable(stats) else None
            log.info("Waiting for battle result (%.0fs elapsed, %.0fs limit). Capture: %s",
                     now - started, acfg.battle_timeout, capture or "ADB screenshot")
            next_report = now + 15
        if font is not None:
            damage = result.overall_damage(game.screen, font)
            at_damage = at_damage + 1 if wanted and damage is not None and damage >= wanted else 0
            at_end_damage = at_end_damage + 1 if end_damage and damage is not None and damage >= end_damage else 0
            if league and damage is not None and damage > best_damage and (best_damage < 0 or damage - best_damage <= DAMAGE_JUMP):
                # Still rising (defences give damage but no loot): the battle isn't stalled.
                best_damage, last_change = damage, now
        if end_stars:
            lit = result.battle_stars(game.screen)
            stars = None if lit is None else result.stars_earned(lit)
            at_stars = at_stars + 1 if stars is not None and stars >= end_stars else 0
        looks_at_loot = acfg.end_when_no_loot or (target and acfg.end_at_loot_share) or room
        if (watch or live or _live_candidates(game)) and loot_read_at is not None and now - loot_read_at < 2:
            looks_at_loot = False  # (league: the damage is looked at often, the loot as before)
        loot = loot_left(game, cfg) if looks_at_loot else None
        if looks_at_loot:
            loot_read_at = now
        # Loot only goes down in a battle: a higher reading is a misread.
        if loot is not None and loot != last_loot and (last_loot is None or _not_more(loot, last_loot)):
            last_loot, last_change = loot, now
        used = getattr(game, "reward_used_at", None)
        if used is not None and used > last_change:
            last_change = used  # (a reward's troops or spell just went in: they get their own time to take loot)
        stalled = acfg.end_when_no_loot and last_loot is not None and now - last_change >= no_loot
        stalled = stalled and not getattr(game, "reward_pending", None)  # (a reward's card still on its way)
        share = taken_share(target, last_loot, cfg) if target and last_loot else 0.0
        enough = bool(acfg.end_at_loot_share) and share >= enough_share
        full = False
        if looks_at_loot:  # (league: two readings in a row, not two looks at one)
            filled_now = bool(room) and loot is not None and storages_filled(target, last_loot, room)
            full, filled_once = filled_once and filled_now, filled_now
        bonus = at_damage >= LEAGUE_READS
        at_end = at_end_damage >= LEAGUE_READS or at_stars >= LEAGUE_READS
        if bonus or at_end or stalled or enough or full or now - started >= acfg.battle_timeout:
            if not bonus and not at_end and now - started < acfg.battle_timeout:
                if sweep_unspent_cards(game, cfg, force=True):
                    last_change = game.clock()
                    continue
            why, links = end_reason(
                acfg, bonus=bonus, at_end_damage=at_end_damage >= LEAGUE_READS, at_stars=at_end, full=full,
                enough=enough, stalled=stalled, damage=damage, stars=stars, share=share, no_loot=no_loot,
                league_damage=league and font is not None, elapsed=now - started)
            log.info("Ending battle: %s", why, extra=diag.links(*links))
            if stalled:
                game.note("end_spread", human.end_wait_extra(acfg.no_loot_seconds), no_loot - acfg.no_loot_seconds)
            if not can_return:
                # Without the Return Home / Okay pictures, closing the game is
                # the way out: the attack ends with what it has already won,
                # and the next round starts the game again at home.
                log.info("Closing the game to leave the battle (add the Return Home and Okay pictures to skip this)")
                game.device.stop_app(cfg.device.package)
                game.wait(3)
                return
            if has_result and _result_visible(game):
                break
            game.click(T.END_BATTLE)
            _beat(game, cfg, 0.5)  # a moment to read the question
            game.click_when_visible(T.SURRENDER_OK, timeout=5)
            break
        if recovered:
            game.wait(.1, exact=True)
        elif live_cards := _live_candidates(game):
            # A long cooldown needs no fast polling. Keep result detection responsive.
            game.wait(.12 if min(s.due for s in live_cards) - now <= 1. else .4, exact=True)
        elif watch:
            game.wait(LEAGUE_LOOK, exact=True)  # (at 4x, 70% can come in a few seconds)
        elif live:
            game.wait(0.45, exact=True)
        else:
            _wait(game, cfg, 2, note=False)
    game.unspent_spells_end = sum((getattr(s, "count", None) or 1) for s in (getattr(game, "later_spells", None) or ()))
    game.later_spells = []  # (the battle is over: any not cast yet stay in the bar)
    game.recharging = []  # (and no ability comes back)
    if for_stars and game.star_plan:
        game.star_plan.setdefault("times", {})["end"] = game.clock()
    taken = taken_share(target, last_loot, cfg) if target and last_loot else None
    if taken is not None:
        log.info("Took %d%% of the base's loot", taken * 100)
    # No more card-following or reward callbacks during result animation.
    game.bar_shift, game.bar_top = (), None
    game.during_wait = None
    found = game.find(T.RETURN_HOME) or _wait_for_result(game, RESULT_TIMEOUT)
    if found == HOME:
        # (the game went home by itself, the result screen never shown: a reconnect reloads it in the village)
        log.warning("Back in the village without a result screen (the game reloaded, a reconnect?); "
                     "the battle counts as over")
        _finalize_battle_learning(game, cfg, taken)
        return taken
    if not found:
        _keep_result_screen(game)
        _keep_result_wait(game)
        raise ResultNotFound(f"result screen not detected: return-home button never appeared {RESULT_TIMEOUT}s "
                             f"after the battle "
                             f"({game.scores(T.RETURN_HOME, T.END_BATTLE, T.SURRENDER_OK)}; UI scale "
                             f"{game.ui_scale or 1.0:.2f})")
    log.info("Battle result visible. Reading stars and damage before returning home.")
    game.wait(0.5, exact=True)
    game.refresh()
    read_result(game)
    look_at_result(game)
    if not return_home(game):
        # Tapped, and still showing: the next round's popup check tries again.
        log.warning("Return Home was tapped %d times and still shows (%s)", RETURN_TRIES,
                    game.scores(T.RETURN_HOME))
        _keep_result_screen(game)
    if getattr(game, "note_wanted", False):
        # A Clan Games challenge going: the note saying it's completed shows only a few seconds.
        from farmbot.tasks import clan_games

        game.games_note = clan_games.catch_note(game)
    open_event_chests(game)
    _finalize_battle_learning(game, cfg, taken)
    return taken


class ResultNotFound(RuntimeError):
    """After a battle, no way home was found on its result screen."""


RESULT_TIMEOUT = 25  # s for the result screen after a battle (slow emulators, delayed results)
RESULT_SCREENS = Path("screens/results")  # the last few result screens the bot couldn't leave


HOME = "home"  # _wait_for_result: the village came instead of a result screen
RESULT_WAIT_FRAMES = 8  # the last looks of a result wait kept when it fails


def _keep_result_wait(game: Game) -> None:
    """The last looks of a result wait that found no way home, in RESULT_SCREENS
    (what came instead: a reconnect, a popup...)."""
    from datetime import datetime

    from farmbot import imagefile

    frames = getattr(game, "result_frames", None) or []
    try:
        RESULT_SCREENS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        for i, frame in enumerate(frames):
            imagefile.write(str(RESULT_SCREENS / f"{stamp}-wait{i:02d}.png"), frame)
    except OSError:
        log.debug("Couldn't keep the result wait's looks", exc_info=True)


def _keep_result_screen(game: Game) -> None:
    from farmbot.tasks.village import _keep_screen

    _keep_screen(RESULT_SCREENS, game.screen)
    log.warning("No way home on the result screen; kept it in %s", RESULT_SCREENS)


RECONNECT_WAIT = 20.0  # s more for the result screen after a "Connection lost" Try Again
END_AGAIN_TRIES = 2  # times a battle still on after a reconnect is ended again
TRY_AGAIN_TAPS = 3  # taps on a "Connection lost" Try Again that stays (each gives RECONNECT_WAIT more)


def _wait_for_result(game: Game, timeout: float) -> bool | str:
    """Until Return Home shows, taking any reward offered over the results
    on the way (a "Pick a Reward!" after a star bonus, say). True if it did.
    A "Connection lost" over the battle's end gets its Try Again; if the
    battle is still on once the game is back (the End Battle never got
    through), it's ended again."""
    game.bar_shift, game.bar_top = (), None  # (the battle's over: a reward's bar shift ends with it)
    game.during_wait = None  # (a popup over the results: taken below)
    deadline = game.clock() + timeout
    reconnected, ended_again, try_again = False, 0, 0
    game.result_frames = frames = []
    while True:
        game.check_in_front()  # a closed game is that, not a missing result screen
        game.refresh()
        if getattr(game, "screen", None) is not None:
            frames[:] = [*frames[-(RESULT_WAIT_FRAMES - 1):], game.screen]
        if game.find(T.RETURN_HOME):  # (its pictures include "Claim Reward")
            return True
        if game.find(T.BATTLE) and game.find(T.BUILD):  # (the home village's Battle and Build buttons)
            return HOME
        if pick_reward(game) and game.clock() < deadline:
            continue  # (True while its taps miss too: a popup that stays mustn't outlast the wait)
        if (try_again < TRY_AGAIN_TAPS and game.has(T.TRY_AGAIN)  # (an optional picture)
                and game.find(T.TRY_AGAIN)):
            # A button that stays (the network down) gets a few taps, not one
            # for ever: each tap gives the result screen more time.
            log.info("Connection lost as the battle ended: tapping Try Again")
            game.click(T.TRY_AGAIN)
            reconnected, try_again = True, try_again + 1
            deadline = max(deadline, game.clock() + RECONNECT_WAIT)
            game.wait(2.0, exact=True)
            continue
        if reconnected and ended_again < END_AGAIN_TRIES and game.has(T.END_BATTLE) and game.find(T.END_BATTLE):
            log.info("The battle is still on after the reconnect: ending it again")
            ended_again += 1
            game.click(T.END_BATTLE)
            game.click_when_visible(T.SURRENDER_OK, timeout=5)
            deadline = max(deadline, game.clock() + RECONNECT_WAIT)
            continue
        if game.clock() >= deadline:
            return False
        game.wait(0.4, exact=True)


RETURN_TRIES = 3


def return_home(game: Game) -> bool:
    """Press Return Home (or Claim Reward) on the result screen until it's
    gone. True once it is."""
    game.bar_shift, game.bar_top = (), None
    game.during_wait = None
    for attempt in range(RETURN_TRIES):
        game.refresh()
        if pick_reward(game):  # the 100% reward can show over the results
            continue
        if not game.click(T.RETURN_HOME):
            # One dropped or transitional frame is not proof that we left.
            game.wait(0.25, exact=True)
            game.refresh()
            if not game.find(T.RETURN_HOME):
                return True
            continue
        log.info("Tapped the battle result button (attempt %d/%d)", attempt + 1, RETURN_TRIES)
        if _gone(game):
            return True
    return False


def _gone(game: Game) -> bool:
    """Return Home went away within a few seconds of a tap."""
    deadline = game.clock() + 4
    misses = 0
    while game.clock() < deadline:
        game.wait(0.25, exact=True)
        game.refresh()
        misses = 0 if game.find(T.RETURN_HOME) else misses + 1
        if misses >= 2:
            return True
    return False


RESULT_READS = 6  # tries at a steady reading of the stars and damage (they count up)


def _steady_result(game: Game, font, shift: result.Shift, fresh: bool) -> result.Result | None:
    """A reading of the stars and damage (``shift`` off their usual spots)
    once two in a row agree; the last one if they never do."""
    last = object()
    for attempt in range(RESULT_READS):
        if attempt or not fresh:
            if attempt:
                # Leave time for the initial count-up. Retry an unreadable
                # score more quickly so it cannot hold up a visible exit.
                game.wait(0.6 if attempt == 1 else 0.3, exact=True)
            game.refresh()
        now = result.read(game.screen, font, shift)
        if now == last and (now is None or now.damage is not None):
            return now
        last = now
    return last if isinstance(last, result.Result) else None


def read_result(game: Game) -> result.Result | None:
    """The battle's stars and Total damage off its result screen, once two
    readings agree (kept in ``game.last_result``); None if not read. If the
    usual spots don't read (a war's "New Best" banner pushes the stars down;
    an update can move them), they're read again where the "Total damage:"
    label is."""
    try:
        font = game.vision.font(T.LOOT_FONT)
    except Exception:
        font = None
    found = _steady_result(game, font, (0, 0), fresh=True)
    if found is None or (font is not None and found.damage is None):
        shift = result.anchor(game.screen)
        if result.moved(shift):
            again = _steady_result(game, font, shift, fresh=False)
            if again is not None and (found is None or again.damage is not None):
                log.info("Result read %d px across, %d px down from its usual place (by its \"Total damage\" label)",
                         *shift)
                found = again
    if found is not None and found.stars == 3 and found.damage is None:
        found = result.Result(stars=3, damage=100)
    game.last_result = found
    if found is not None:
        log.info("Result: %d star%s, %s damage", found.stars, "" if found.stars == 1 else "s",
                 "?" if found.damage is None else f"{found.damage}%")
    return found


def look_at_result(game: Game) -> None:
    """A look at the stars and loot before going home ("Look at the
    result"), in either village."""
    seconds = human.result_look(game.rng) if game.uses("result_pause") else 0.0
    game.note("result_pause", human.result_extra(), seconds)
    if seconds:
        game.wait(seconds, exact=True)


def _not_more(loot: Loot, before: Loot) -> bool:
    return loot.gold <= before.gold and loot.elixir <= before.elixir and loot.dark <= before.dark


BAR_PAGES = 6  # screenfuls of the bar at most
BAR_SAME = 0.6  # the middle of the bar still matches this well where it was: it didn't scroll


def _bar_strip(game: Game, cfg: Config) -> np.ndarray:
    """The lower half of the troop bar in grey: the cards' level badges and
    pictures, which stay put when a card is selected, placed or hurt."""
    import cv2

    w, h = game.size
    band = Rect.from_list(cfg.bar.band).resolve(w, h)
    lower = game.refresh()[band.y + band.h // 2:band.y + band.h]
    return cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)


def bar_scrolled(before: np.ndarray, after: np.ndarray) -> bool:
    """True if the bar's cards slid sideways between the two strips (not just
    changed: a placed hero's card shows its health, a spent one greys out)."""
    import cv2

    if before.shape != after.shape or float(np.abs(before.astype(np.int16) - after).mean()) < 1:
        return False  # nothing changed at all
    w = before.shape[1]
    middle = before[:, int(w * 0.3):int(w * 0.7)]
    found = cv2.matchTemplate(after, middle, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, _) = cv2.minMaxLoc(found)
    return not (score >= BAR_SAME and abs(x - int(w * 0.3)) <= 10)


def scroll_bar(game: Game, cfg: Config, forward: bool = True, *, live: bool = False) -> bool:
    """Swipe the troop bar on to the next cards (or back). True if it moved:
    a big army doesn't fit on the screen, and the bar scrolls."""
    w, h = game.size
    band = Rect.from_list(cfg.bar.band).resolve(w, h)
    y = band.y + band.h // 2
    before = _bar_strip(game, cfg)
    if live and not _active_field(game):
        return False
    if forward:
        game.swipe(int(w * 0.85), y, int(w * 0.25), y, 400)
    else:
        game.swipe(int(w * 0.17), y, int(w * 0.93), y, 400)
    if live:
        game.wait(.4, exact=True)
    else:
        game.wait(0.8)
    moved = bar_scrolled(before, _bar_strip(game, cfg))
    if moved:
        try:  # (where the bar is: swipes on from its start)
            game.bar_page = max(0, getattr(game, "bar_page", 0) + (1 if forward else -1))
        except AttributeError:  # (a stand-in game that takes no new attributes)
            pass
    return moved


BAR_ROOM = 1.5  # card widths of room right of the last card: the bar can't scroll
BAR_GAP = 0.6  # of a card: more between cards (or before the first) is one not found


def bar_fits(game: Game, cfg: Config) -> bool:
    """The whole army is on show: its cards end well before the screen's
    right edge (empty slots after them), so there is nothing to scroll to
    and no test swipe is needed."""
    cards = sorted(armybar.find_cards(game.refresh(), cfg.bar), key=lambda c: c.left)
    if not cards or cards[0].left > BAR_GAP * cfg.bar.card_width:
        return False
    # a gap in the row: a card not found, so maybe more past the edge too
    if any(b.left - a.right > BAR_GAP * cfg.bar.card_width for a, b in zip(cards, cards[1:])):
        return False
    return cards[-1].right < game.size[0] - BAR_ROOM * cfg.bar.card_width


def rewind_bar(game: Game, cfg: Config) -> None:
    """Scrolls the troop bar back to its start: as many swipes back as went
    on (a swipe back goes further than one on), with no last one to see
    that it stopped; not known, until it stops."""
    known = getattr(game, "bar_page", 0)
    for _ in range(known or BAR_PAGES):
        if not scroll_bar(game, cfg, forward=False):
            break
    try:
        game.bar_page = 0
    except AttributeError:
        pass


PLACED_HEALTH = 0.5  # a hero/siege card with this much green bar on it is out already


def _out_already(screen, card: Card) -> bool:
    """A hero or siege machine placed on an earlier screenful: once the bar
    scrolls on, its card can still show at the edge. Tapping it again would
    fire its ability early. (An unplaced siege card shows a little green of
    its own, well under a placed unit's bar.)"""
    health = armybar.hero_health(screen, card)
    return health is not None and health >= PLACED_HEALTH


def _placed_on_show(game: Game, cfg: Config) -> list[Card]:
    screen = game.refresh()
    return [c for c in armybar.find_cards(screen, cfg.bar)
            if c.kind in ("single", "siege") and _out_already(screen, c)]


def _correct_card_kinds(cards, found):
    """A confident portrait match can correct a compressed count-header colour."""
    fixed = []
    names = {}
    for card in cards:
        name = found.get(card)
        if name and card.kind in ("troop", "spell"):
            kind = card.kind
            if name.endswith("_spell"):
                kind = "spell"
            elif name in roles.TROOP_ROLES:
                kind = "troop"
            if kind != card.kind:
                log.info("Bar x=%d: %s portrait corrects %s to %s", card.left, name, card.kind, kind)
                card = replace(card, kind=kind)
        if name:
            names[card] = name
        fixed.append(card)
    return fixed, names


def _bar_cards(game: Game, cfg: Config) -> list[Card]:
    acfg = cfg.attack
    cards = armybar.find_cards(game.refresh(), cfg.bar)
    if not acfg.use_siege and any(c.kind == "siege" for c in cards):
        log.info("Leaving the siege machine out (turn on Use siege machines to deploy it)",
                 extra=diag.links(("Use siege machines", "attack.use_siege")))
        cards = [c for c in cards if c.kind != "siege"]
    return cards


BASE_SCREENS = Path("screens/bases")  # the last few war and ranked bases: to cut building pictures from
LOOT_SCREENS = Path("screens/loot_bases")  # the last few bases troops went toward the loot on: the same


class BaseRead:
    """What a battle knows of its army and the enemy base."""

    def __init__(self, kind: str | None = None, lure: Card | None = None, castle: Point | None = None,
                 air_defenses: list[Point] | None = None, scan: tactical_vision.DefenseScan | None = None):
        self.kind = kind  # "air", "ground" or None (not known)
        self.lure = lure  # the lure troop's card, when there's one and the Clan Castle was found
        self.castle = castle
        self.air_defenses = air_defenses or []
        self.scan = scan

    @property
    def toward(self) -> list[Point]:
        """What the push faces: the Clan Castle when lured, else the Air Defenses for an air army."""
        if self.lure is not None and self.castle is not None:
            return [self.castle]
        if self.kind == "air":
            return self.air_defenses or (self.scan.air_defenses if self.scan else [])
        return []


def read_army_and_base(game: Game, cfg: Config) -> BaseRead:
    """The army's kind and lure troop (by their card pictures) and where the
    Clan Castle and Air Defenses stand (by taught pictures plus ONNX scan)."""
    from farmbot.tasks.village import _keep_screen

    library = game.vision.library
    screen = game.refresh()
    _keep_screen(BASE_SCREENS, screen)

    def pictures(name: str) -> list[np.ndarray]:
        return [p for _, p in library.get(name)] if library.has(name) else []

    cards = _bar_cards(game, cfg)
    units = [c for c in cards if c.kind != "spell"]
    kind = plan.army_kind(screen, units, pictures(T.AIR_CARDS), pictures(T.GROUND_CARDS), armybar.card_is)
    scan = getattr(game, "tactical_scan", None)
    if scan is None and getattr(cfg.attack, "tactical_ai", True):
        scan = tactical_vision.scan_base(
            screen, tactical_vision.visible_regions(cfg.zone.exclude), auto_download=True, scout=True)
        game.tactical_scan = scan
    lures = pictures(T.LURE_CARDS)
    lure = next((c for c in cards if c.kind == "troop" and any(armybar.card_is(screen, c, p) for p in lures)), None)
    castle = next(iter(buildings.find(game.vision, screen, T.CLAN_CASTLE)), None) if lure else None
    if lure is not None and castle is None and scan is not None and scan.clan_castles:
        castle = scan.clan_castles[0]
    if lure is not None and castle is None:
        log.info("Lure troop brought, but the Clan Castle wasn't found: no lure this battle")
    air = buildings.find(game.vision, screen, T.AIR_DEFENSE, buildings.AIR_DEFENSE_LIKENESS) if kind == "air" else []
    if kind == "air" and scan is not None and scan.air_defenses:
        air = tactical_plan._dedup_points(list(air) + list(scan.air_defenses), 28.0)
    if kind:
        log.info("The army is a%s %s army", "n" if kind == "air" else "", kind)
    return BaseRead(kind, lure if castle else None, castle, air, scan=scan)


@dataclass
class LootFront:
    """Where troops go toward the loot (see :func:`loot_front`)."""
    sides: list[str]  # the sides nearest the heaps of loot, troops split between them
    stretches: dict[str, list[Point]]  # each usable side's stretch nearest the loot (spare ones too)
    heaps: list[Point]  # where each heap of loot sits, biggest first
    spread: bool = False  # "By the base": the loot is all round it, so troops spread round every side


def loot_front(game: Game, cfg: Config, edges: dict[str, list[Point]], target: Loot | None = None,
               layout: bool = False) -> LootFront | None:
    """For troops going toward the loot: each big heap of loot on the base
    (storages spread round it make several), the side nearest it and the
    stretch of that side's points nearest it, troops split between those
    sides. The other usable sides get their stretch nearest the loot too,
    for when the game refuses the ones picked. None (spread as usual) when
    no loot, or no side on the base itself, was found. Looked for on the
    screen the deploy points were measured on, inside them (see
    ``farmbot/lootspots.py``); ``target``, the base's loot as scouted,
    weighs gold against elixir. ``layout`` ("By the base" placement): how
    the loot sits on the base also decides how troops go in (see
    :func:`lootspots.by_layout`)."""
    from farmbot.tasks.village import _keep_screen

    origins = game.deploy_origins or {}
    usable = [s for s in cfg.attack.sides if origins.get(s) in plan.TRUSTED and edges.get(s)]
    if not usable:
        log.info("Toward the loot: the base's edge wasn't found; troops spread as usual")
        return None
    screen = game.screen if game.screen is not None else game.refresh()
    _keep_screen(LOOT_SCREENS, screen)  # (to cut loot building pictures from)
    outline = game.deploy_outline or [p for s in usable for p in edges[s]]  # (the whole base)
    taught = buildings.find(game.vision, screen, T.LOOT_BUILDINGS)
    scan = getattr(game, "tactical_scan", None)
    if scan is not None:
        onnx_loot = scan.loot_storages + scan.loot_collectors
        if onnx_loot:
            taught = tactical_plan._dedup_points(list(taught) + list(onnx_loot), 24.0)
    spots = lootspots.find(screen, outline, cfg.zone.exclude, taught)
    width = screen.shape[1]
    found = [at for at, _ in lootspots.heaps(spots, width, target)]
    if not found:
        log.info("Toward the loot: no storage or collector was seen plainly; troops spread as usual")
        return None
    how = lootspots.by_layout(found, edges, usable) if layout else None
    if how is not None and how.spread:
        every = [s for s in cfg.attack.sides if edges.get(s)]
        log.info("By the base: %s; troops spread round every side", how.why)
        return LootFront(every, {}, found, spread=True)
    # A stream of points per heap, so each heap gets an even share of the
    # troops: named for its side ("nw"), or "nw-2" for a second heap nearest
    # the same side (the side's name is what the red line moves onto).
    stretches: dict[str, list[Point]] = {}
    sides, names = [], []
    for at in found:
        side = plan.nearest_side(edges, usable, at)
        name = side if side not in stretches else f"{side}-{sum(s.split('-')[0] == side for s in sides) + 1}"
        stretches[name] = lootspots.front(edges[side], at, width)
        sides.append(name)
        names.append(side)
    if how is not None and how.second and how.second not in stretches:  # (in on the core from two sides)
        stretches[how.second] = lootspots.front(edges[how.second], found[0], width)
        sides.append(how.second)
        names.append(how.second)
    if how is not None:
        log.info("By the base: %s; troops go in toward the loot", how.why)
    for s in usable:  # spares: toward the heap nearest them
        if s not in stretches:
            at = min(found, key=lambda h: min(math.dist(h, p) for p in edges[s]))
            stretches[s] = lootspots.front(edges[s], at, width)
    log.info("Toward the loot: %d heap(s) of loot seen, at %s (%d elixir patch(es), %d taught building(s)); "
             "troops go in from the %s side%s, on the points nearest each", len(found),
             ", ".join(map(str, found)), sum(s.kind == "elixir" for s in spots),
             sum(s.kind == "taught" for s in spots), ", ".join(names), "" if len(found) == 1 else "s")
    return LootFront(sides, stretches, found)


CONFIRM = Rect(280, 250, 620, 410)  # the "Confirm Attack" question (war and ranked alike)


def into_battle(game: Game, timeout: float, who: str) -> bool:
    """From a war base's or Ranked Battle's Find a Match to the base on
    screen, as both go: the army's window (its own Attack!), then "Confirm
    Attack" (this is where one of the day's or the war's attacks is spent),
    and an obstructed layout's question if the game asks. True once the
    battle's End Battle shows. ``who``: "War" or "Ranked", for the log."""
    deadline = game.clock() + timeout
    while game.clock() < deadline:
        game.wait(1.0, exact=True)
        game.refresh()
        if game.find(T.WAR_CONFIRM_TITLE):
            # Only its own green Attack!: a tap beside the question closes it.
            if game.click(T.WAR_CONFIRM_ATTACK, region=game.region(CONFIRM)):
                log.debug("%s: confirmed the attack", who)
            continue
        if game.click(T.WAR_ARMY_ATTACK) or (game.has(T.ARMY_ATTACK) and game.click(T.ARMY_ATTACK)):
            log.debug("%s: the army's Attack!", who)
            continue
        if game.has(T.LAYOUT_OBSTRUCTED) and game.find(T.LAYOUT_OBSTRUCTED):
            from farmbot.tasks.village import attack_despite_obstructed_layout

            attack_despite_obstructed_layout(game)
            continue
        if game.find(T.END_BATTLE):
            return True
    return False


def lure_out(game: Game, cfg: Config, card: Card, at: Point) -> None:
    """One lure troop by the Clan Castle, then a wait for its troops to come out to it."""
    log.info("Lure: one troop at %s to pull out the Clan Castle's troops; about %.0f s for them",
             at, cfg.attack.star_lure_wait)
    deploy_taps(game, card, iter([at]), 1, cfg)
    _wait(game, cfg, cfg.attack.star_lure_wait, SETTLE)



BATTLE_REFOCUS_SETTLE = 3.0  # back in front, the game takes a moment before it answers a pinch


def mend_slid_pinch(game: Game) -> bool:
    """A zoom-out that only dragged the map (the game thinks a finger is
    still down) leaves every tap of the battle unanswered too: before
    anything is deployed, the game is put in the background and brought
    back (it stays on this base, its timer running) and zoomed out again.
    True if the pinch works again; the bot reopens the game after the
    battle when it doesn't."""
    refocus = getattr(game.device, "refocus_app", None)
    if not game.pinch_pans or refocus is None or not game.package:
        return False
    log.info("Zooming out isn't working: putting the game in the background and back before deploying")
    try:
        refocus(game.package)
    except Exception as exc:
        log.info("Couldn't put the game in the background and back (%s)", exc)
        return False
    game.wait(BATTLE_REFOCUS_SETTLE)
    game.pinch_pans = False
    game.zoom_out(force=True)
    if game.pinch_pans:
        log.warning("Zooming out still moves the view; deploying as it is")
        return False
    log.info("Zooming out works again")
    return True


def _with_stream_cleanup(fn):
    from functools import wraps

    @wraps(fn)
    def guarded(game, *args, **kwargs):
        try:
            return fn(game, *args, **kwargs)
        finally:
            game._scout_screen = None
            game._training_frames = None
            game.live_battle = None
            game.battlefield = None
            game.combat_v2 = False
            game.deployment_names = {}
            game.bar_shift, game.bar_top = (), None
            game.during_wait = None
            dev = getattr(game, "device", None)
            if callable(getattr(dev, "stop_stream", None)):
                dev.stop_stream()
    return guarded


@_with_stream_cleanup
def attack(game: Game, cfg: Config, target: Loot | None = None, room: dict[str, int] | None = None,
           for_stars: bool = False, war_map: bool = False, village: Village | None = None,
           push: bool = True) -> float | None:
    """Attack the base on screen; ``target`` is its loot as scouted, and
    ``room`` what the storages still hold (the battle ends once that's taken).
    Returns the share of it taken, when the loot could be read.
    ``for_stars``: a ranked or war battle, fought for stars and percentage:
    it is never ended early over loot (see :func:`finish_battle`).
    ``push``: with ``for_stars``, the army goes in from one side (or corner),
    as ``star_focus`` says; off (a farming battle fought for the Star Bonus or
    the Clan Games), it goes where farming sends it, and only the army
    itself (Earthquakes, a hero walk) makes it one side.
    ``war_map``: the base is on the clan war map (see :func:`deploy_edges`).
    ``village``: the account's village export already kept, if any (a hero
    walk goes by its Rocket Spear's level).

    The bar goes troops, siege machines, heroes, spells. When it holds more
    than fits on the screen, it's deployed a screenful at a time, in that
    order, scrolling on until its end."""
    cfg, for_stars, push = combat.settings(cfg, for_stars, push)
    game.combat_v2 = cfg.attack.objective != "farming"
    game.battlefield = None
    game.warden_id = None
    game.result_during_funnel = False
    game.abilities_waiting = False
    league = cfg.attack.league_bonus and not for_stars
    if league:
        cfg = league_settings(cfg)
        log.info("League bonus farming: the whole army down at once, leaving at %d%% damage",
                 cfg.attack.league_bonus_damage * 100, extra=diag.links(("League bonus farming", "attack.league_bonus")))
    acfg = cfg.attack
    game.reward_picks = (acfg.reward_first, acfg.reward_second, acfg.reward_final)
    game.rewards_seen, game.reward_picked, game.reward_points = 0, False, None
    game.reward_cards = []
    game.unspent_sweep_tries = 0
    game.unspent_sweep_at = 0.0
    game.next_bar_check = 0.
    game.can_scroll_live = False
    game.unfinished_pages = set()
    game.check_bar_end = False
    game.bar_retries = {}
    game.reward_needs_sweep = False
    game.during_wait = None
    game.reward_closed_at = game.reward_used_at = game.reward_pending = None
    game.bar_shift, game.bar_top = (), None
    game.star_plan = {"times": {"start": game.clock()}} if for_stars else {}
    game.later_spells = []
    game.hero_cards = {}  # (each screenful of the bar: where each hero's card is, read while they're lit)
    game.recharging = []  # (heroes whose ability may come back: ability_again)
    game.giant_arrow_cards = set()  # (Archer Queen card id(s) aligned along a Giant Arrow AD ray)
    game.frozen_at = -roles.FROZEN_GAP  # (a new battle: nothing frozen yet)
    game.bar_page = 0  # (the bar at its start)
    by_role = acfg.unit_roles and not league  # (league: the whole army at once, biggest card first)
    # Spells told apart: by role, or with "Spells to cast" on auto (the troops then keep the bar's order).
    spells_by_role = (by_role or acfg.spells == "auto") and not league
    known = roles.pictures(game.vision.library) if spells_by_role else {}
    game.unit_pictures = known  # (a later spell's card, found again on a bar that scrolls)
    if spells_by_role and not known:
        log.warning("Troops and spells by role: no card pictures in templates/%s; the bar plays as it is",
                    roles.UNIT_DIR, extra=diag.links(("Troops and spells by role", "attack.unit_roles")))
    game.look_around()  # "Look around before deploying": before the view is measured
    # The game centres a battle's view by itself, at the village's zoom: a
    # zoom-out is all it needs.
    game.zoom_out()
    mend_slid_pinch(game)
    game.deploy_origins = {}  # (filled by deploy_edges)
    game.deploy_outline = []
    edges, center = deploy_edges(game, cfg, war_map)
    if center is None and (cfg.redline.enabled or cfg.zone.enabled):
        # Neither found the base: most likely still zoomed in (a pinch the
        # game missed, from a village left zoomed in on an upgrade).
        log.info("Deploy points: the base wasn't found; zooming out again")
        # Pinched for real: the view may only look like the last zoom-out's.
        game.zoom_out(force=True)
        edges, center = deploy_edges(game, cfg, war_map)
        if center is None and getattr(game.device, "refocus_app", None) is not None and game.package:
            # Still not found: the pinches changed nothing, so the game most
            # likely isn't taking them (its taps go unanswered then too).
            game.pinch_pans = True
            if mend_slid_pinch(game):
                edges, center = deploy_edges(game, cfg, war_map)
        if center is None:
            log.warning("Deploy points: the base still wasn't found after zooming out (the view may be zoomed "
                        "in); dropping troops on the fixed lines")
    game.tactical_scan = None
    game.tactical_sides = []
    game.cast_history = {}
    game._kalman_tracker = None
    game._wave_track = []
    game.sweeper_orientations = ()
    game.inferno_modes = {}
    game.sweeper_headwind_flag = False
    game.unspent_spells_end = 0
    game.last_result = None
    game._training_frames = {} if acfg.training_capture else None
    game._scout_screen = game.screen.copy() if game.screen is not None else None
    dev = getattr(game, "device", None)
    if callable(getattr(dev, "start_stream", None)) and getattr(cfg.device, "stream_capture", True):
        dev.start_stream()
    sides = acfg.sides
    # Fought for stars: the whole army in from one side (or corner), the rest kept as spares,
    # facing what the bot knows of the base (the Clan Castle to lure, an air army's Air Defenses).
    pushed = for_stars and push
    tact_scan = (
        tactical_vision.scan_base(
            game.screen, tactical_vision.visible_regions(cfg.zone.exclude), auto_download=True, scout=True)
        if not league and getattr(acfg, "tactical_ai", True)
        else None
    )
    if known and acfg.smart_spells and acfg.tactical_spells and acfg.tactical_ai:
        game.live_battle = live_spells.Battle(edges, center, game._scout_screen)
    else:
        game.live_battle = None
    game.deployment_names = {}
    game.tactical_scan = tact_scan
    if tact_scan is not None and tact_scan.detections:
        summary = ", ".join(f"{cnt} {lbl}" for lbl, cnt in sorted(tact_scan.counts.items()))
        log.info("Tactical AI (%s %s %dx %.0f ms, TH %s%s): %s", tact_scan.model_name,
                 tact_scan.provider, tact_scan.views, tact_scan.elapsed_ms, tact_scan.townhall_level or "?",
                 " via V3" if tact_scan.townhall_fallback else " via R7" if getattr(tact_scan, "hall_recovered", False) else "", summary)
        game.sweeper_orientations = combat_vision.analyze_sweeper_orientations(game.screen, tact_scan, center)
        game.inferno_modes = combat_vision.classify_inferno_modes(game.screen, tact_scan)
    if pushed and acfg.star_focus != "spread":
        read = read_army_and_base(game, cfg)
    elif tact_scan is not None and tact_scan.detections:
        cards_now = _bar_cards(game, cfg)
        units_now = [c for c in cards_now if c.kind != "spell"]
        lib = game.vision.library
        air_pics = [p for _, p in lib.get(T.AIR_CARDS)] if lib.has(T.AIR_CARDS) else []
        ground_pics = [p for _, p in lib.get(T.GROUND_CARDS)] if lib.has(T.GROUND_CARDS) else []
        r_kind = plan.army_kind(game.refresh(), units_now, air_pics, ground_pics, armybar.card_is)
        read = BaseRead(
            r_kind,
            air_defenses=list(tact_scan.air_defenses) if r_kind == "air" else [],
            scan=tact_scan,
        )
    else:
        read = BaseRead()
    game.learner_arch = learner.archetype_key(
        tact_scan,
        edges,
        center,
        read.kind,
        game.size[0],
        # Infer enemy base Town Hall tier from scanned defenses (not our own village TH).
        town_hall=getattr(tact_scan, "townhall_level", None),
    )
    army_names = set()
    visible = []
    if game.combat_v2:
        if tact_scan and tact_scan.detections:
            game.battlefield = combat.Battlefield(tact_scan)
        if known:
            visible = _bar_cards(game, cfg)
            army_names = set(roles.identify(game.screen, [c for c in visible if c.kind == "troop"], known).values())
        matchup = combat.matchup(army_names, getattr(village, "town_hall", None),
                                 getattr(tact_scan, "townhall_level", None))
        game.learner_arch = f"{acfg.objective}|{game.learner_arch}|{matchup}"
    arm_name, arm_params = learner.BattleLearner(learner.learner_path(cfg)).select_arm(game.learner_arch)
    game.learner_choice = arm_name
    game.learner_params = arm_params
    if game.live_battle:
        game.live_battle.army_kind = read.kind
        game.live_battle.params = arm_params
        game.live_battle.infernos = game.inferno_modes
    if tact_scan is not None and tact_scan.detections:
        inf_str = (
            f", infernos={list(game.inferno_modes.values())}"
            if getattr(game, "inferno_modes", None)
            else ""
        )
        log.info("Combat AI [%s]: arm=%s, sweepers=%d%s",
                 game.learner_arch, arm_name, len(game.sweeper_orientations), inf_str)
    focus = plan.focus_sides(edges, game.deploy_origins, acfg.sides, acfg.star_focus, game.rng,
                             read.toward) if pushed else None
    if pushed and acfg.star_focus != "spread" and getattr(acfg, "tactical_ai", True) and tact_scan and tact_scan.detections:
        if not (read.lure is not None and read.castle is not None):
            tact_focus = tactical_plan.tactical_focus_sides(
                tact_scan,
                edges,
                game.deploy_origins,
                acfg.sides,
                read.kind,
                acfg.star_focus,
                sweeper_orientations=game.sweeper_orientations,
                arm_params=arm_params,
            )
            if tact_focus:
                focus = tact_focus
    from farmbot.tasks import walk as hero_walk

    walking = hero_walk.ready(game, cfg)  # a Queen or Champion walk opens the battle: the army follows her in
    quakes_first = quakes_ready(game, cfg)  # Earthquakes open the way, and the troops go in through it
    route = None
    if (game.battlefield and not (read.lure is not None and read.castle is not None)
            and not walking and not quakes_first):
        options = combat.routes(tact_scan, edges, game.deploy_origins, acfg.sides, read.kind,
                                army_names, game.sweeper_orientations, game.inferno_modes,
                                arm_params, cfg.redline.iso_ratio,
                                heroes=sum(c.kind == "single" for c in visible),
                                siege=any(c.kind == "siege" for c in visible))
        if options:
            route = options[0]
            focus = list(route.sides)
            log.info("Combat %s chose %s near %s among %d routes (score %.2f)",
                     acfg.objective, focus, route.start, len(options), route.score)
    toward_loot = not pushed and acfg.placement in ("loot", "layout")
    by_base = acfg.placement == "layout"
    troop_edges = route.corridor(edges, game.size[0]) if route else edges
    loot_pick = loot_front(game, cfg, edges, target, by_base) if toward_loot else None
    tactical_push = False
    if for_stars:
        kept = sorted(BASE_SCREENS.glob("*.png")) if pushed and acfg.star_focus != "spread" else []  # (read_army_and_base's)
        game.star_plan.update(push=list(focus or []), kind=read.kind, air_defenses=list(read.air_defenses),
                              castle=read.castle, lure=read.lure is not None, center=center,
                              outline=list(game.deploy_outline or []), origins=dict(game.deploy_origins or {}),
                              base_screen=kept[-1].name if kept else "",
                              **tactical_plan.tactical_th_summary(tact_scan))
    if focus:
        sides = focus
        log.info("Fought for stars: the army goes in from the %s side%s", " and ".join(sides),
                 "" if len(sides) == 1 else "s")
    elif not pushed and not league and acfg.placement == "tactical" and tact_scan and tact_scan.detections:
        tact_sides = tactical_plan.tactical_focus_sides(
            tact_scan,
            edges,
            game.deploy_origins,
            acfg.sides,
            read.kind,
            "corner",
            sweeper_orientations=game.sweeper_orientations,
            arm_params=arm_params,
        )
        if tact_sides:
            sides = tact_sides
            tactical_push = True
            log.info("Tactical entry: the army pushes from the %s %s", " and ".join(sides),
                     "side" if len(sides) == 1 else "corner")
    elif loot_pick:
        sides = loot_pick.sides
        troop_edges = {**edges, **loot_pick.stretches}
    elif toward_loot and not league and getattr(acfg, "tactical_ai", True) and tact_scan and tact_scan.detections:
        tact_sides = tactical_plan.tactical_focus_sides(
            tact_scan,
            edges,
            game.deploy_origins,
            acfg.sides,
            read.kind,
            "corner",
            sweeper_orientations=game.sweeper_orientations,
            arm_params=arm_params,
        )
        if tact_sides:
            sides = tact_sides
            tactical_push = True
            log.info("Tactical fallback: no outer loot seen plainly; pushing from %s", " and ".join(sides))
    elif acfg.pair_sides and (pair := plan.opposite_pair(edges, game.deploy_origins or {}, acfg.sides)):
        sides = pair
        log.info("Opposite sides: the army goes in from the %s and %s sides", *pair)
    elif game.uses("few_sides"):
        # (Only sides that have points: one with none would leave nowhere to go.)
        sides = human.fewer_sides(game.rng, [s for s in acfg.sides if edges.get(s)]) or acfg.sides
        if len(sides) < len(acfg.sides):
            log.info("This battle goes in from the %s side%s", " and ".join(sides), "" if len(sides) == 1 else "s")
    if quakes_first:
        sides, troop_edges = quake_front(edges, troop_edges, center, sides, focus, game.deploy_origins,
                                         game.rng, game.size[0])
        log.info("Earthquakes first, on the walls in from the %s side; the army goes in behind them",
                 " and ".join(sides))
    if walking and not quakes_first:
        sides, troop_edges = quake_front(edges, troop_edges, center, sides, focus, game.deploy_origins,
                                         game.rng, game.size[0])
    if walking:
        log.info("%s walk from the %s side; the army follows her in", hero_walk.NAMES[acfg.hero_walk], sides[0])
    game.tactical_sides = list(sides)
    heroes_lead = quakes_first and acfg.push_lead == "heroes"
    tactical_funnel = bool(
        getattr(acfg, "tactical_funnel", True)
        and not league
        and not walking
        and not quakes_first
        and tact_scan is not None
        and tact_scan.detections
        and (focus or tactical_push or (acfg.placement == "tactical" and len(sides) <= 2))
    )
    ends = (funnel_ends(edges, sides, plan.push_spot(troop_edges, center, sides, 0.0), game.size[0],
                        HERO_LEAD_REACH if heroes_lead else FUNNEL_REACH)
            if quakes_first and (acfg.funnel != "off" or heroes_lead) else None)  # (where the funnel opens the way in)
    corridor = troop_edges
    if ends is None and tactical_funnel:
        ends = tactical_plan.tactical_funnel_ends(troop_edges, sides, center, scan=tact_scan)
    if heroes_lead:  # the troops all go through the middle of the opening
        middle_in = plan.push_spot(troop_edges, center, sides, 0.0)
        troop_edges = {**troop_edges, **{s: tight_front(troop_edges[s], middle_in, game.size[0])
                                         for s in sides if troop_edges.get(s)}}
    spare = [s for s in acfg.sides if s not in sides]  # brought in if the ones picked are refused
    edge_points = cycle_points(troop_edges, sides, game.rng, _rhythm(cfg), spare)
    # Keep all configured sides before a funnel narrows the opening push.
    game.reward_edges = edges if acfg.tactical_ai and not league else {}
    game.reward_points = edge_points
    game.verified_drops = []
    game.monitor_spells = False
    game.during_wait = _reward_watch(game, cfg)  # (from here on, a popup is taken as it shows)
    fixed_points = cycle_points(fixed_lines(game.size[0], cfg), sides, game.rng, _rhythm(cfg), spare)
    game.reward_fallback = fixed_points
    edge_points.war_map = fixed_points.war_map = war_map
    edge_points.all_round = league
    def aim() -> Point:
        """The spells' one spot: ONNX tactical core when enabled, else push/configured spot."""
        if getattr(acfg, "tactical_spells", True) and tact_scan is not None and tact_scan.detections:
            core = tactical_plan.tactical_core_point(tact_scan, edges, center, sides)
            if core is not None:
                game.spell_spot = core
                return core
        game.spell_spot = spell_aim(edges, center, focus, acfg, game.rng, getattr(game, "spell_spot", None))
        return game.spell_spot

    over_base = spell_points(edges, center, acfg.spell_reach, game.rng)
    spot = aim()
    quake_at = (path_spots(troop_edges, center, sides, game.size[0]) if quakes_first  # (Earthquakes: on the way in,
                else quake_spots(spot, edges, center, game.rng))  # or the spells' spot, then others)
    if acfg.spell_placement == "together":
        tact_core = bool(getattr(acfg, "tactical_spells", True) and tact_scan and tact_scan.detections)
        log.info("Spells go on %s (%s)", spot,
                 "tactical core" if tact_core else ("following the push" if focus else acfg.spell_spot),
                 extra=diag.links(("Spells go", "attack.spell_placement")))
    spells_held = 0.0  # s the spells waited for the push (once, not again on each screenful)

    rescued = False

    def rescue():
        """A troop's first taps went nowhere: if nothing has landed yet in
        this battle, pinch out for real. A view that moves was zoomed in
        (the points were measured on it, and sat inside the base): the
        deploy points are found again on the zoomed-out one."""
        nonlocal edges, center, edge_points, fixed_points, over_base, spot, rescued, troop_edges, sides, spare, quake_at
        if rescued or edge_points.seen_land or fixed_points.seen_land:
            return None
        rescued = True
        was = game.refresh()
        if not game.zoom_out(force=True) or view_change(was, game.refresh()) < VIEW_STILL:
            return None  # all the way out already: the game refuses those points for another reason
        log.warning("No troop was going out and the view was still zoomed in: zoomed out, finding the deploy "
                    "points again")
        edges, center = deploy_edges(game, cfg, war_map)
        troop_edges = edges
        if toward_loot:
            # (looked for again on the zoomed-out view)
            pick = loot_front(game, cfg, edges, target, by_base)
            if pick:
                sides, troop_edges = pick.sides, {**edges, **pick.stretches}
            else:
                sides = list(acfg.sides)
            spare = [s for s in acfg.sides if s not in sides]
        if quakes_first or walking:
            sides, troop_edges = quake_front(edges, troop_edges, center, sides, focus, game.deploy_origins,
                                             game.rng, game.size[0])
            spare = [s for s in acfg.sides if s not in sides]
        game.tactical_sides = list(sides)
        edge_points = cycle_points(troop_edges, sides, game.rng, _rhythm(cfg), spare)
        fixed_points = cycle_points(fixed_lines(game.size[0], cfg), sides, game.rng, _rhythm(cfg), spare)
        edge_points.war_map = fixed_points.war_map = war_map
        edge_points.all_round = league
        game.reward_edges = edges if acfg.tactical_ai and not league else {}
        game.reward_points, game.reward_fallback = edge_points, fixed_points
        game.verified_drops = []
        if game.live_battle:
            game._scout_screen = game._current().copy()
            game.live_battle = live_spells.Battle(edges, center, game._scout_screen,
                                                  params=arm_params, infernos=game.inferno_modes, army_kind=read.kind)
        game.battlefield = None  # old coordinates no longer apply after zoom rescue
        over_base = spell_points(edges, center, acfg.spell_reach, game.rng)
        spot = aim()
        quake_at = path_spots(troop_edges, center, sides, game.size[0]) if quakes_first else quake_spots(spot, edges, center,
                                                                                         game.rng)
        return edge_points, fixed_points

    if focus and read.lure is not None:
        side = plan.nearest_side(edges, [s for s in focus if edges.get(s)], read.castle)
        lure_out(game, cfg, read.lure, plan.nearest_point(edges, side, read.castle))
    # The heroes and siege open the way for a ground army, and behind the Earthquakes they clear the
    # outside of the way in before the troops go down (so the troops go on inside, not round the edge).
    lead = (bool(focus) and read.kind == "ground") or quakes_first
    led_at: float | None = None  # when they went (their abilities' clocks start there)

    far = quakes_first and game.quake_screen  # (the Earthquakes past the edge: the bar was seen to scroll)
    scrolls = bool(far) or (not bar_fits(game, cfg) and scroll_bar(game, cfg))
    if scrolls:
        log.info("The troop bar scrolls: deploying it a screenful at a time")
        if not far:
            rewind_bar(game, cfg)
    waves = 1 if scrolls else acfg.waves  # waves only when the whole army is on show

    placed: list[Card] = []
    singles_seen = placed_total = 0
    troops_seen = 0
    troops_out = False  # a troop card's units went (some or all)
    walk_done = None
    walk_recalled = False
    for page in range(BAR_PAGES):
        cards = _bar_cards(game, cfg)
        if not cards and page == 0:
            if callable(getattr(game, "check_in_front", None)):
                game.check_in_front()
            raise RuntimeError("no cards found in the troop bar")
        told = cards if by_role or game.live_battle else [c for c in cards if c.kind == "spell"]
        found = roles.identify(game.screen, told, known) if known else {}
        if game.live_battle:
            cards, found = _correct_card_kinds(cards, found)
        game.deployment_names.update(found)
        counts = {card: read_count(game, card, cfg) for card in cards
                  if card.kind not in ("single", "siege", "castle")}
        log.info("Troop bar%s: %s", f" (screen {page + 1})" if scrolls else "", ", ".join(
            f"{roles.label(c, found)} x{counts[c]}" if counts.get(c) else roles.label(c, found) for c in cards))
        troops = [c for c in cards if c.kind == "troop"]
        portraits = {c: _safe_card_art(game.screen, c) for c in troops}
        if found and by_role:
            troops = roles.troop_order(troops, found)  # tanks, up close, Wall Breakers, ranged
        singles = [c for c in cards if c.kind == "castle"
                   or (c.kind in ("single", "siege") and not _out_already(game.screen, c))]
        spells = spells_to_cast(game, [c for c in cards if c.kind == "spell"], cfg)
        if game.combat_v2 and game.live_battle and not walking and acfg.spells in ("auto", "all"):
            spells.extend(c for c in cards if c.kind == "spell" and c not in spells
                          and found.get(c) == "invisibility_spell")
        quakes = quake_cards(game, spells) if acfg.spells in QUAKE_SPELLS else []
        if far and page > 0:  # (cast before anyone went down: a card on show here is spent, or nearly)
            spells = [c for c in spells if c not in quakes or not armybar.is_spent(game.screen, c, cfg.bar)]
            quakes = [c for c in quakes if c in spells]
        # Totems go straight after the first troops, round where they go in, to tank for them
        # (league: with the other spells after the squad, as before).
        totems = [] if league else totem_cards(game, spells)
        revives = revive_cards(game, spells)  # (told by their picture: for the heroes, whatever's cast)
        spells = [c for c in spells if c not in totems]
        kept = [c for c in spells if roles.spell_role(c, found) == roles.KEEP]
        if kept:  # (a Recall: lifting units off to place them again is a step of its own)
            log.info("Leaving %d Recall Spell card(s) in the bar", len(kept))
            spells = [c for c in spells if c not in kept]

        def cast_totems() -> None:
            nonlocal totems
            for card in totems:
                log.info("Totem Spell: card at x=%d round the base, straight after the first troops", card.left)
                cast_round_rim(game, card, edges, center, counts.get(card), cfg)
            totems = []

        if page == 0 and not league:
            set_warden_mode(game, cfg, cards, singles)

        led_first: list[Card] = []
        if quakes_first and (quakes or far) and page == 0 and acfg.push_lead == "heroes" and singles:
            # The heroes and siege first, where the troops go in: they clear the outside of the
            # way, then the Earthquakes open its walls, then the troops follow.
            log.info("Heroes first, either side of the way in; the Earthquakes after them")
            led_first = (open_funnel(game, cfg, ends, troops, singles, counts, edge_points, how="heroes",
                                     wait=HERO_LEAD_WAIT) if ends
                         else place_singles(game, singles, edge_points, cfg, fixed_points))
            if led_first:
                led_at = game.clock()
                if not ends:
                    _wait(game, cfg, acfg.star_ground_lead, SETTLE)
        if quakes_first and (quakes or far) and page == 0:
            # Before anyone goes down: the walls are open when the troops get there.
            for card in quakes:
                cast_quakes(game, card, quake_at, counts.get(card), cfg)
            if not quakes:  # (on the bar's last screen: swiped on to them, and back after)
                cast_far_quakes(game, cfg, quake_at)
            spells = [c for c in spells if c not in quakes]
            _beat(game, cfg, SPELL_BEAT)

        jumps = [c for c in spells if roles.spell_role(c, found) == roles.JUMP] if focus or quakes_first else []
        for card in jumps:
            # On the walls in the army's way, before it gets there.
            log.info("%s on the walls in from the %s side",  # (a Jump, or an Overgrowth on the defences there)
                     found.get(card, "jump_spell").replace("_", " ").capitalize(), " and ".join(sides))
            cast_together(game, card, next(path_spots(troop_edges, center, sides, game.size[0])), counts.get(card), cfg)
        spells = [c for c in spells if c not in jumps]

        walked: list[Card] = []  # the walker: out already, her ability still to fire (if it didn't on the walk)
        if walking and page == 0:
            went = hero_walk.walk(game, cfg, abilities_to_fire(singles), troops,
                                  [c for c in cards if c.kind == "spell"], counts,
                                  troop_edges, sides, fixed_points, spear=hero_walk.spear_level(village))
            if went is not None:
                walk_done = went
                singles = [c for c in singles if c is not went.hero]
                troops = [c for c in troops if c not in went.healers]
                spells = [c for c in spells if c not in went.invisibility]
                walked = [] if went.fired else [went.hero]
                singles_seen += 1
                placed_total += went.fired  # (one still to fire is counted with the others, in ``here``)

        here: list[Card] = list(led_first)
        if ends and page == 0 and not here:
            funnel_how = "troops" if acfg.funnel == "off" and tactical_funnel else None
            here = open_funnel(game, cfg, ends, troops, singles, counts, edge_points,
                               how=funnel_how, prefer_funnel=tactical_funnel, found=found)
            if game.result_during_funnel:
                return finish_battle(game, cfg, target, room, for_stars, league)
            if here:
                led_at = game.clock()
            if tactical_funnel:
                corridor = tactical_plan.tactical_inner_corridor(troop_edges, sides, center)
                if corridor is not troop_edges:
                    edge_points = cycle_points(corridor, sides, game.rng, _rhythm(cfg), spare)
                    edge_points.war_map = war_map
                    game.reward_points = edge_points
        if lead and singles and not here:  # (heroes that opened a funnel led already: the Warden stays with the army)
            log.info("%s: the heroes and siege go first, to open the way",
                     "Behind the Earthquakes" if quakes_first else "Ground army")
            here = place_singles(game, singles, edge_points, cfg, fixed_points)
            if here:
                led_at = game.clock() if led_at is None else led_at
                _wait(game, cfg, acfg.star_ground_lead, SETTLE)

        def cast_spells() -> None:
            nonlocal spells, quakes
            if spells and not league:  # (league: straight after the squad, no pause)
                _beat(game, cfg, SPELL_BEAT)
            if spells and league:
                log.info("Spells: %d card(s) round the base's outer part, straight after the squad", len(spells))
            tact_on = bool(acfg.tactical_spells and not league and tact_scan and tact_scan.detections)
            # Plan before iterating: Lightning and Earthquake may be in either
            # order. A paired quake must never be selected a second time.
            zap_targets = []
            if (tact_on and quakes and not quakes_first
                    and any(roles.spell_role(c, found) == roles.ZAP for c in spells)):
                eq_spots, zap_targets = tactical_plan.tactical_zap_quake_plan(
                    tact_scan, troop_edges, sides, game.size[0], read.air_defenses,
                    eq_count=sum(counts.get(q) or 1 for q in quakes),
                )
                if eq_spots:
                    # cast_quakes consumes an iterator, possibly more groups
                    # than detected clusters when the card count is unreadable.
                    targets = itertools.chain(eq_spots, quake_at)
                    for qcard in quakes:
                        cast_quakes(game, qcard, targets, counts.get(qcard), cfg)
                    spells = [c for c in spells if c not in quakes]
                    quakes = []
            for card in spells:
                role = roles.REVIVE if card in revives else roles.spell_role(card, found)
                name = found.get(card) or (roles.REVIVE_NAME if card in revives else None)
                ad_targets = []
                if role == roles.ZAP:
                    ad_targets = zap_targets or air_defense_targets(read, troop_edges, sides, game.size[0])
                if game.live_battle and not name and card not in quakes:
                    log.info("Holding unidentified spell at x=%d", card.left)
                    continue
                if game.live_battle and name in _live_keys(game):
                    if not scrolls or not waits_already(game, name):
                        _queue_live(game, card, name, counts.get(card), scrolls)
                    continue
                if card in quakes:
                    cast_quakes(game, card, quake_at, counts.get(card), cfg)
                elif ad_targets:
                    cast_zaps(game, card, ad_targets, counts.get(card), cfg)
                elif role in (roles.CLONE, roles.SKELETON) and focus:
                    depth = roles.CLONE_DEPTH if role == roles.CLONE else acfg.star_spell_depth + roles.AHEAD
                    at = plan.push_spot(troop_edges, center, sides, min(depth, 0.9))
                    log.info("%s Spell %s, %s", role.capitalize(),
                             "on the troops" if role == roles.CLONE else "ahead of the troops", at)
                    cast_together(game, card, at, counts.get(card), cfg)
                elif role in (roles.CLONE, roles.SKELETON):  # (no one side: with the troops, round the base)
                    cast_round_rim(game, card, edges, center, counts.get(card), cfg)
                elif role in roles.LATER and scrolls and waits_already(game, name):
                    log.debug("%s waits already", name.replace("_", " ").capitalize())
                elif tact_on and role in (roles.FREEZE, roles.ICE) and not scrolls:
                    n_freeze = counts.get(card) or 1
                    card_art = _safe_card_art(game.screen, card)
                    threats = [d.center for d in tact_scan.of(*tactical_plan.FREEZE_THREATS)] or ([spot] if spot else [])
                    now_t = game.clock()
                    base_due = max(now_t + 5.5, (troops_at or now_t) + 5.5)
                    for idx in range(n_freeze):
                        init_at = threats[idx % len(threats)] if threats else spot
                        game.later_spells.append(
                            LaterSpell(card, role, base_due + idx * 6.5, init_at, 1,
                                       edges, center, one=True, art=card_art, kind=card.kind,
                                       reactive=True, min_due=now_t + 2.5 + idx * roles.FROZEN_GAP)
                        )
                    log.info("Freeze: %d reactive charge(s) watching core threats, from %.0f s", n_freeze,
                             max(base_due - now_t, 1.0))
                elif role == roles.HEAL and focus and (counts.get(card) or 1) > 1:
                    card_art = _safe_card_art(game.screen, card)
                    depth = min(acfg.star_spell_depth + roles.DEEPER, 0.9)
                    now_t = game.clock()
                    for idx, (due, at) in enumerate(heal_plan(counts.get(card), now_t + roles.LATER[role],
                                                              troop_edges, center, sides, depth)):
                        game.later_spells.append(LaterSpell(card, role, due, at, 1, edges, center, one=True,
                                                            name=found.get(card) if scrolls else None,
                                                            page=getattr(game, "bar_page", 0),
                                                            art=card_art, kind=card.kind,
                                                            reactive=tact_on,
                                                            min_due=now_t + 3.0 + idx * HEAL_GAP))
                    log.info("Heal: %d one at a time along the push, %.0f s apart", counts.get(card), HEAL_GAP)
                elif role in roles.LATER:
                    card_art = _safe_card_art(game.screen, card)
                    at = role_spot(role, focus, troop_edges, edges, center, sides, read.castle, cfg)
                    if tact_on:
                        at = tactical_plan.tactical_spell_spot(
                            tact_scan, None, None, troop_edges, center, sides, role, game.size[0],
                        ) or at
                    # (a bar that scrolls: the card may have gone from where it is now; found again when due)
                    now_t = game.clock()
                    game.later_spells.append(LaterSpell(card, role, now_t + roles.LATER[role], at,
                                                        counts.get(card), edges, center,
                                                        name=name if scrolls else None,
                                                        page=getattr(game, "bar_page", 0),
                                                        art=card_art, kind=card.kind,
                                                        reactive=bool(tact_on and role in (roles.HEAL, roles.HEROIC, roles.FREEZE, roles.ICE)),
                                                        min_due=now_t + 3.0))
                elif role == roles.PUSH and (tact_on or (acfg.rage_ahead and (focus or quakes_first))) and not scrolls:
                    n_rage = counts.get(card) or 3
                    card_art = _safe_card_art(game.screen, card)
                    now_t = game.clock()
                    if tact_on:
                        sched = tactical_plan.tactical_rage_waypoints(
                            n_rage, now_t, RAGE_GAP, 2.0, troop_edges, center, sides, spot,
                            scan=tact_scan, width=game.size[0],
                            arm_params=getattr(game, "learner_params", None),
                        )
                    else:
                        sched = rage_plan(n_rage, troops_at or now_t, troop_edges, center, sides)
                    for due, at in sched:
                        game.later_spells.append(LaterSpell(card, role, max(due, now_t + 1.5), at, 1,
                                                            edges, center, one=True, art=card_art, kind=card.kind))
                    log.info("Rage: %d one at a time ahead of the troops, from %.0f s", n_rage,
                             max(sched[0][0] - now_t, 1.5) if sched else RAGE_FIRST)
                elif role == roles.PUSH and not focus:
                    cast_round_rim(game, card, edges, center, counts.get(card), cfg)  # where the troops are
                elif acfg.spell_placement == "together":
                    cast_together(game, card, spot, counts.get(card), cfg)
                elif league:
                    cast_round_rim(game, card, edges, center, counts.get(card), cfg)
                else:
                    deploy_card(game, card, over_base, cfg)
            spells = []

        if league and troops:
            # The biggest card (the squad) first, then the Totems that tank for it, then the rest.
            troops = sorted(troops, key=lambda c: -(counts.get(c) or 0))
        # Troops in waves: earlier waves send a share of each card (by its
        # count, or one batch when unreadable); the last wave empties them.
        if acfg.totem_timing == "before" and totems:
            log.info("Totem Spells first, before the troops: the defences are on them as the troops get there")
            cast_totems()
        # Start tracking with the push, before hero placement and spell delays.
        # A scrolling bar often shows its first spells only on a later page.
        # Queue them there, before the star delay, without swiping mid-deployment.
        early = []
        if game.live_battle and (game.combat_v2 or (
                troops and not scrolls and not (focus and acfg.star_spell_delay > 0))):
            early = [c for c in spells if found.get(c) in _live_keys(game)]
            if early:
                game._current()
                for card in early:
                    if not scrolls or not waits_already(game, found[card]):
                        _queue_live(game, card, found[card], counts.get(card), scrolls)
                spells = [c for c in spells if c not in early]
        remaining = dict(counts)
        unfinished: list[Card] = []
        troops_at = None  # when the troops went down (the last wave)
        for wave in range(waves):
            if waves > 1:
                log.info("Wave %d of %d", wave + 1, waves)
            last = wave == waves - 1
            for index, card in enumerate(troops):
                if (early or (game.combat_v2 and game.live_battle)) and index and _between_deployments(game, cfg):
                    return finish_battle(game, cfg, target, room, for_stars, league)
                if (route and wave == 0 and game.battlefield and isinstance(edge_points, DeployPoints)):
                    for side in route.sides:
                        if side in edge_points.live and side not in edge_points.redrawn:
                            first = route.air_opening(found.get(card), corridor[side],
                                                      game.battlefield.latest or tact_scan)
                            if first:
                                edge_points.streams[side] = itertools.chain(first, edge_points.streams[side])
                # Wall Breakers a group to a spot, not one at a time round the cycle.
                points_for = (roles.grouped(edge_points, roles.breaker_group(card, found))
                              if roles.is_breaker(card, found) else edge_points)
                if last:
                    went = deploy_card(game, card, points_for, cfg, fixed_points, remaining.get(card),
                                       rescue=rescue)
                    troops_out = troops_out or went is not None
                    if went is not True:
                        unfinished.append(card)
                    if league and card is troops[0]:
                        cast_spells()
                    if card is troops[0]:
                        cast_totems()
                    continue
                left = remaining.get(card)
                share = (human.share(game.rng, left, waves - wave, _rhythm(cfg)) if left else
                         human.batch(game.rng, acfg.taps_per_batch, _rhythm(cfg)))
                # The last wave already polls between deploy_card batches.
                # Earlier waves must not tie up the device for a whole stack.
                live_wave = game.combat_v2 and game.live_battle and _live_candidates(game)
                limit = min(LIVE_BATCH_LIMIT, max(1, acfg.taps_per_batch)) if live_wave else share
                while share > 0:
                    chunk = min(share, limit)
                    used = deploy_taps(game, card, points_for, chunk, cfg)
                    if left:
                        left = remaining[card] = max(0, left - (chunk if used is None else used))
                    if used:
                        troops_out = True
                    share -= chunk
                    if not share or used != chunk:
                        break  # The final pass reads back and retries any remainder.
                    if _between_deployments(game, cfg):
                        return finish_battle(game, cfg, target, room, for_stars, league)
            if not last:
                if game.combat_v2 and _live_candidates(game):
                    if _wait_with_live_spells(game, cfg, acfg.wave_delay):
                        return finish_battle(game, cfg, target, room, for_stars, league)
                else:
                    _wait(game, cfg, acfg.wave_delay)
            if (early or (game.combat_v2 and _live_candidates(game))) and _between_deployments(game, cfg):
                return finish_battle(game, cfg, target, room, for_stars, league)
        troops_at = game.clock()
        cast_totems()  # (no troops on this screen: still with the army)

        if league:
            # The squad, its Totems, the other troops, then the heroes (4x once all is down).
            cast_spells()
            spells = []
        rest = [c for c in singles if c not in here]
        own = warden_points(game, rest, edge_points)
        if acfg.hero_side == "troops":
            own = troop_side_points(rest, edge_points, own)
        if not league and rest:
            own = {**own, **giant_arrow_points(game, cfg, rest, tact_scan, read.kind, edges, troop_edges, center, sides)}
            siege_pt = (
                tactical_plan.tactical_siege_spot(tact_scan, troop_edges, center, sides, game.size[0])
                if tact_scan is not None and tact_scan.detections
                else None
            )
            if siege_pt is not None:
                for sc in rest:
                    if sc.kind == "siege":
                        own[sc] = itertools.chain([siege_pt], own.get(sc, edge_points))
        here += place_singles(game, rest, edge_points, cfg, fixed_points, own, quick=league)
        if walk_done is not None and not walk_recalled and kept and getattr(acfg, "recall_walk", True):
            recalled, used_recall = recall_walk_hero(game, cfg, walk_done, kept, edge_points, fixed_points)
            if used_recall:
                walk_recalled = True
                kept = kept[1:]
                if recalled is not None:
                    walked = [recalled] if not walk_done.fired else []
                    here += [recalled] if recalled.kind != "single" else []
        if troops and _retry_troops(game, cfg, troops, unfinished, portraits, edge_points, fixed_points):
            troops_out = True
        if spells and focus and acfg.star_spell_delay > 0 and not spells_held:
            log.info("Spells: about %.0f s for the push to get going", acfg.star_spell_delay)
            began = game.clock()
            if game.combat_v2 and _live_candidates(game):
                # A timed opening (e.g. Lightning) must not block reactive charges.
                if _wait_with_live_spells(game, cfg, acfg.star_spell_delay):
                    return finish_battle(game, cfg, target, room, for_stars, league)
            else:
                _wait(game, cfg, acfg.star_spell_delay, SETTLE)
            spells_held = game.clock() - began
        cast_spells()
        # One more go for any hero that was refused, now on other points.
        here += place_singles(game, [c for c in singles if c not in here], edge_points, cfg, fixed_points, own)
        here += walked
        singles_seen += len(singles)
        troops_seen += len(troops)
        placed_total += len(here)
        # Abilities are fired from the cards on show at the end: earlier
        # screens' cards have scrolled away.
        placed = here if scrolls else placed + here
        if not scrolls or not scroll_bar(game, cfg):
            break
    if singles_seen:
        log.info("Placed %d of %d hero/siege/Clan Castle card(s)", placed_total, singles_seen)
    landed = troops_out or placed_total or edge_points.seen_land or fixed_points.seen_land
    if (troops_seen or singles_seen) and not landed:
        # Every card was given up on: plain taps, the fixed lines, a zoom-out, 4 points per hero.
        # (Only ever set here: the bot reads and clears it after the round, so a later battle in the
        # same round, ranked or war, doesn't wipe it.)
        game.deploy_failed = (f"No troop or hero went down: {troops_seen} troop card(s) and {singles_seen} "
                              "hero/siege/Clan Castle card(s) were refused after every retry")
        log.warning("%s", game.deploy_failed)
    if scrolls and len(placed) < placed_total:
        # Abilities need the cards on show: the bar's end may hold only some
        # of them (or none), so look one screenful back too.
        placed = _placed_on_show(game, cfg)
        if len(placed) < placed_total and scroll_bar(game, cfg, forward=False):
            back = _placed_on_show(game, cfg)
            if len(abilities_to_fire(back)) < len(abilities_to_fire(placed)):
                scroll_bar(game, cfg)
                # Re-read even on a failed swipe. Old coordinates could now be spells.
                placed = _placed_on_show(game, cfg)
            else:
                placed = back

    placed = abilities_to_fire(placed)
    if game.combat_v2 and placed and (scrolls or game.warden_id is None):
        # Re-detection creates new Card objects. Ground armies also lead with heroes.
        warden = warden_card(game, placed)
        game.warden_id = id(warden) if warden else None
    # Only reconcile missing cards after the opening plan and its configured delays.
    game.monitor_spells = bool(game.live_battle and not league and acfg.spells in ("auto", "all"))
    for spell in game.later_spells:
        spell.heroes = list(placed)
    if scrolls:
        # (the bar took a while: the heroes these watch went out only now, screens after the spells were
        # seen; the spells of one role move together, keeping their gaps)
        timed = [s for s in game.later_spells if not s.live_key]
        for role in {s.role for s in timed if s.role in roles.WATCH_HEROES}:
            group = [s for s in timed if s.role == role]
            shift = max(0.0, game.clock() + roles.LATER[role] - min(s.due for s in group))
            for spell in group:
                spell.due += shift
    if game.later_spells:
        log.info("Later: %s", ", ".join(f"{s.live_key or s.role} in {s.due - game.clock():.0f} s" if s.role != roles.REVIVE
                                        else "revive once a hero falls" for s in game.later_spells))
    if placed and acfg.hero_abilities:
        # Heroes: a second tap fires the ability.
        # (Their clocks leave out the spells' wait for the push: the heroes were out meanwhile.)
        since = game.clock() - spells_held if led_at is None else led_at  # (heroes that led: from then)
        game.abilities_waiting = True  # (a later spell found again doesn't scroll their cards away)
        try:
            if acfg.ability_health > 0:
                if getattr(acfg, "concurrent_speed_up", True):
                    speed_up(game, cfg)
                ended = fire_abilities_when_hurt(game, placed, cfg, since)
            else:
                ended = fire_abilities_on_time(game, placed, cfg, since)
        finally:
            game.abilities_waiting = False
        if ended:
            return finish_battle(game, cfg, target, room, for_stars, league)
        log.info("Activated %d hero ability(s)", len(placed))
    place_reward_troops(game, cfg)  # (a popup during the deploy: its troop after the army)
    game.refresh()
    speed_up(game, cfg)  # everything is down: troops, spells, heroes and siege (and their abilities)
    return finish_battle(game, cfg, target, room, for_stars, league)


REWARD_BAR_WAIT = 3.0  # s a picked troop's card is waited for, the battle held (it mostly takes 1-2 s)
REWARD_BAR_LATE = 5.0  # s more it is looked for while the battle goes on (seen: 5 s in all, at 74%, 12 Dec)
BAR_ROWS_ABOVE = 32  # px over the cards read with them (the heroes' health bars), moved with them
REWARD_USED_LOOK = 3.0  # s after a reward card's use to see it used up
CARD_MOVED = 8  # px a card's left edge may differ between two looks and still be the same place


def _reward_watch(game: Game, cfg: Config) -> Callable[[], None]:
    """A look for a reward popup, made while the battle waits (``Game.wait``):
    one showing is taken at once. The screen the wait began with is kept."""
    def look() -> None:
        if getattr(game, "in_reward", False):
            return  # (a wait inside the pick itself)
        game.in_reward = True
        saved = game.screen, game.raw, game._has, getattr(game, "frame_at", None)
        try:
            game.refresh()
            if game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD) is not None:
                took_reward(game, cfg, saved[1])
            else:
                check_late_reward(game, cfg)
                # Reuse the existing wait frame without interrupting a selected card.
                battle = getattr(game, "live_battle", None)
                if battle and battle.entries and not _result_visible(game):
                    _observe_battle(game, cfg, battle)
        finally:
            game.in_reward = False
            game.screen, game.raw, game._has, stamp = saved
            if stamp is not None:
                game.frame_at = stamp
    return look


def took_reward(game: Game, cfg: Config, prior: np.ndarray | None = None) -> bool:
    """A reward popup on screen: its card taken (``pick_reward``) and, if it put a
    card in the bar, the bar followed at once (``follow_bar``). True if one showed.
    ``prior``: the screenshot from before this look (the bar without the popup)."""
    before = _bar_under_popup(game, cfg) or _bar_on(game, cfg, prior)
    if not pick_reward(game):
        return False
    if getattr(game, "reward_picked", False):
        follow_bar(game, cfg, before)
        place_reward_troops(game, cfg)  # (at once: not after the army, by which time the battle has moved on)
    return True


def _bar_under_popup(game: Game, cfg: Config) -> list[tuple[Card, bool]] | None:
    """The bar as it shows under a reward popup on the screen now (before its card
    is taken): what a new card is told from. None if no popup shows."""
    if getattr(game, "raw", None) is None or not (game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD)):
        return None
    shift, game.bar_shift = game.bar_shift, ()
    try:
        screen = game._rescale()  # (the same screenshot, as it really is)
        # (the popup darkens the whole screen: the bar's cards mostly read as empty slots, so none are
        # found, 12 Dec 2026; then None, never [], which would make every card after it look new)
        cards = [(c, armybar.is_spent(screen, c, cfg.bar)) for c in armybar.find_cards(screen, cfg.bar)] or None
        game._before_bar_screen = screen if cards else None
        return cards
    finally:
        game.bar_shift = shift
        game._rescale()


def _bar_on(game: Game, cfg: Config, raw: np.ndarray | None) -> list[tuple[Card, bool]] | None:
    """The bar on an earlier screenshot (``raw``, as the device took it), cards where
    they really are: what a reward's new card is told from when the popup hides the
    bar. None if there is no such screenshot or the popup itself was up on ``raw``."""
    if raw is None:
        return None
    shift, game.bar_shift = game.bar_shift, ()
    now = game.raw
    try:
        game.raw = raw
        screen = game._rescale()
        cards = [(c, armybar.is_spent(screen, c, cfg.bar)) for c in armybar.find_cards(screen, cfg.bar)]
        if cards:
            game._before_bar_screen = screen
            return cards
        # When every card on the bar is already spent (greyed out), find_cards returns []:
        # confirm raw wasn't darkened by the popup itself, then mark all prior cards spent
        # so an incoming troop/spell reward card is still detected immediately.
        if hasattr(screen, "shape") and (not game.has(T.PICK_REWARD) or game.find(T.PICK_REWARD) is None):
            game._before_bar_screen = None
            return [(Card(0, 0, 0, 0, "troop", 0.0), True)]
        game._before_bar_screen = None
        return None
    finally:
        game.raw, game.bar_shift = now, shift
        game._rescale()


def _raw_bar(game: Game, cfg: Config) -> list[tuple[Card, bool]]:
    """The bar's cards where they really are (no shift applied), each with
    whether it is spent (grey, no units left)."""
    shift, game.bar_shift = game.bar_shift, ()
    try:
        screen = game.refresh()
        game._raw_bar_screen = screen
        return [(c, armybar.is_spent(screen, c, cfg.bar)) for c in armybar.find_cards(screen, cfg.bar)]
    finally:
        game.bar_shift = shift
        game.screen = None


def _detect_came_in(
    before: list[tuple[Card, bool]],
    after: list[tuple[Card, bool]],
    before_screen: np.ndarray | None = None,
    after_screen: np.ndarray | None = None,
) -> tuple[int, int, int | None] | None:
    """Internal reward detector returning ``(after_idx, moved_px, shift_from_x)``.
    When ``before_screen`` and ``after_screen`` are both present, existing cards are
    matched by card art so shifted spells/heroes are never mistaken for new rewards and
    actual rightward shifts (even when empty slots vanished) are measured accurately."""
    if not before:
        return None
    if (
        getattr(before_screen, "shape", None) is not None
        and getattr(after_screen, "shape", None) is not None
        and any(bc.right > bc.left for bc, _ in before)
    ):
        b_arts = [(idx, bc, b_spent, _safe_card_art(before_screen, bc)) for idx, (bc, b_spent) in enumerate(before)]
        if any(art is not None for _, _, _, art in b_arts):
            used_b: set[int] = set()
            matched_after: dict[int, Card] = {}
            for k, (ac, a_spent) in enumerate(after):
                if a_spent:
                    continue
                best_idx: int | None = None
                best_score = 0.0
                best_bc: Card | None = None
                for b_idx, bc, _b_spent, b_art in b_arts:
                    if b_idx in used_b or b_art is None:
                        continue
                    area = armybar.card_art(after_screen, ac, armybar.ART_SLACK)
                    if area.shape[0] < b_art.shape[0] or area.shape[1] < b_art.shape[1]:
                        continue
                    raw_score = float(cv2.matchTemplate(area, b_art, cv2.TM_CCOEFF_NORMED).max())
                    min_score = 0.62 if ac.kind == bc.kind else 0.76
                    eff_score = raw_score + (0.03 if ac.kind == bc.kind else 0.0)
                    if raw_score >= min_score and eff_score > best_score:
                        best_score, best_idx, best_bc = eff_score, b_idx, bc
                if best_idx is not None and best_bc is not None:
                    used_b.add(best_idx)
                    matched_after[k] = best_bc

            # If a hero ("single") stayed in place or shifted cleanly with cards right of it
            # while its glow/frame/spent state changed, match it so it is never treated as a reward card.
            right_shifts = [
                ac.left - matched_after[k].left
                for k, (ac, a_sp) in enumerate(after)
                if not a_sp and k in matched_after and ac.left - matched_after[k].left >= 40
            ]
            med_shift = sorted(right_shifts)[len(right_shifts) // 2] if right_shifts else 0
            for k, (ac, a_spent) in enumerate(after):
                if a_spent or k in matched_after or ac.kind != "single":
                    continue
                cand = next(
                    ((b_idx, bc) for b_idx, bc, _b_sp, _ in b_arts
                     if b_idx not in used_b and bc.kind == "single"
                     and abs(ac.left - (bc.left + med_shift)) <= 28),
                    None,
                )
                if cand is not None:
                    used_b.add(cand[0])
                    matched_after[k] = cand[1]

            i = next(
                (k for k, (c, spent) in enumerate(after)
                 if not spent and c.kind in ("troop", "spell", "single", "castle") and k not in matched_after),
                None,
            )
            if i is None:
                return None  # All active cards already existed (e.g. shifted while reward is mid-flight)

            right_pairs = [
                (matched_after[k], ac)
                for k, (ac, a_spent) in enumerate(after)
                if k > i and not a_spent and k in matched_after
            ]
            pos_shifts = [ac.left - bc.left for bc, ac in right_pairs if ac.left - bc.left >= 40]
            # Wait one tick if a rightward shift exposed an unmatched "single" mid-slide with no new troop/spell yet.
            if after[i][0].kind == "single" and pos_shifts and i > 0:
                return None
            if pos_shifts:
                pos_sorted = sorted(pos_shifts)
                moved = round(pos_sorted[len(pos_sorted) // 2])
                shift_from = min(bc.left for bc, ac in right_pairs if ac.left - bc.left >= 40) - CARD_MOVED
            else:
                moved = 0
                shift_from = None
            return i, moved, shift_from

    had = [(c.left, c.kind) for c, spent in before if not spent]
    allowed = ("troop", "spell")
    if len(after) > len(before):
        allowed = ("troop", "spell", "single", "castle")
    i = next((k for k, (c, spent) in enumerate(after) if not spent and c.kind in allowed
              and not any(abs(c.left - left) <= CARD_MOVED and c.kind == kind for left, kind in had)), None)
    if i is None:
        return None
    moved = 0
    if len(after) == len(before) + 1 and i < len(before) and before[i][0].right > 0:
        moved = after[i + 1][0].left - before[i][0].left
    return i, moved, None


def came_in(
    before: list[tuple[Card, bool]],
    after: list[tuple[Card, bool]],
    before_screen: np.ndarray | None = None,
    after_screen: np.ndarray | None = None,
) -> tuple[int, int] | None:
    """Where a reward's card came into the bar between two looks
    (each card with whether it is spent): its place among ``after``'s cards and how
    far the cards right of it moved (px; 0 when the bar kept its length: the game
    can drop an empty troop card as the new one comes in). None: no new card, or no
    card seen before to tell one from (every card would look new: the popup darkens the bar)."""
    det = _detect_came_in(before, after, before_screen, after_screen)
    return (det[0], det[1]) if det is not None else None


def _shifted(game: Game, x: int, since: int) -> int:
    """``x`` on the bar after the moves made since ``since`` (bar_shift's index)."""
    for start, by in game.bar_shift[since:]:
        if x >= start:
            x += by
    return x


def follow_bar(game: Game, cfg: Config, before: list[tuple[Card, bool]] | None = None) -> None:
    """After a pick: a troop or spell card the reward brought slides into the bar
    (at its left for a troop; a spell may go among the spells) and pushes the cards
    right of it along. From then on those cards (spells, heroes, troops left) are
    read and tapped that much further right; the new card itself is used by
    ``place_reward_troops``."""
    until = game.clock() + REWARD_BAR_WAIT
    before_screen = getattr(game, "_before_bar_screen", None) if before else None
    if not before:  # (no bar seen with the popup up: the first look after it)
        game._raw_bar_screen = None
        before = _raw_bar(game, cfg)
        before_screen = getattr(game, "_raw_bar_screen", None)
    while True:
        game.wait(0.4, exact=True)
        game._raw_bar_screen = None
        after = _raw_bar(game, cfg)
        after_screen = getattr(game, "_raw_bar_screen", None)
        if not before:  # (still nothing read, the popup fading: the first look with cards is the one to compare to)
            before, before_screen = after, after_screen
            if game.clock() < until:
                continue
        det = _detect_came_in(before, after, before_screen, after_screen)
        if det is not None:
            break
        if game.clock() >= until:
            # (a card can take longer to slide in, 5 s at 74% (12 Dec): looked for while the battle goes on)
            game.reward_pending = (before, game.clock() + REWARD_BAR_LATE)
            game._pending_before_screen = before_screen
            return
    _card_came_in(game, before, after, (det[0], det[1]), shift_from=det[2])


def check_late_reward(game: Game, cfg: Config) -> None:
    """A picked reward's card still awaited (``follow_bar``): looked for now, and
    followed and used if it has come in; given up once its time is past."""
    pending = getattr(game, "reward_pending", None)
    if not pending:
        return
    before, until = pending
    before_screen = getattr(game, "_pending_before_screen", None)
    game._raw_bar_screen = None
    after = _raw_bar(game, cfg)
    after_screen = getattr(game, "_raw_bar_screen", None)
    det = _detect_came_in(before, after, before_screen, after_screen)
    if det is None and game.clock() < until:
        return
    game.reward_pending = None
    game._pending_before_screen = None
    if det is None:
        log.info("Reward popup: no card came into the bar (the reward wasn't a troop or spell)")
        game.reward_picked = False
        return
    _card_came_in(game, before, after, (det[0], det[1]), shift_from=det[2])
    place_reward_troops(game, cfg)


def _card_came_in(game: Game, before: list[tuple[Card, bool]], after: list[tuple[Card, bool]],
                  new: tuple[int, int], shift_from: int | None = None) -> None:
    """A reward's card seen come into the bar: the cards right of it followed from now on."""
    i, moved = new
    card = after[i][0]
    if hasattr(game, "bar_retries"):
        game.bar_retries.clear()
        game.next_bar_check = 0.
        game.check_bar_end = False
    if moved:
        anchor = (shift_from if shift_from is not None else before[i][0].left) - CARD_MOVED
        game.bar_shift += ((anchor, moved),)
        if moved >= 40:
            game.reward_needs_sweep = True
    game.bar_top = min(c.top for c, _ in after) - BAR_ROWS_ABOVE
    # The first placement pass may have cleared this flag before the
    # delayed card arrived. Re-arm placement only on a confirmed insertion.
    game.reward_picked = True
    game.reward_cards = [*getattr(game, "reward_cards", []), (card.left, card.kind, len(game.bar_shift))]
    log.info("Reward popup: a %s card came into the bar at x=%d; the cards right of it moved %d px and are followed",
             card.kind, card.left, moved)


def _reinforcement_points(game: Game, cfg: Config, retry: int = 0, jitter: int = 3) -> list[Point]:
    """Find current buildings, but tap only on the measured deployment perimeter."""
    edges = getattr(game, "reward_edges", None)
    screen = game.screen
    if not edges or screen is None or not cfg.attack.tactical_ai:
        return []
    h, w = screen.shape[:2]
    scout = getattr(game, "_scout_screen", None)
    if scout is not None and scout.shape != screen.shape:
        return []
    # The scout includes buildings already destroyed. Never reuse those boxes.
    visible = tactical_vision.visible_regions(cfg.zone.exclude)
    scan = tactical_vision.scan_live(screen, visible, getattr(game, "tactical_scan", None))
    field_map = getattr(game, "battlefield", None)
    if field_map:
        field_map.update(scan, game.frame_at)
    if not scan or scan.image_size != (w, h) or not scan.detections:
        return []

    # Rubble can resemble a low-confidence tower. Require visible detail in
    # uncertain boxes before allowing one to redirect the whole reinforcement.
    def clear(det):
        if tactical_vision._in_excluded(det.center, w, h, visible):
            return False
        if det.confidence >= .65:
            return True
        # A weak isolated match against a perimeter decoration can be
        # closer than every surviving building inside the base.
        if any(math.dist(det.center, pt) < scaled(28, w) for pts in edges.values() for pt in pts):
            return False
        x, y, right, bottom = det.box
        patch = screen[max(0, y):bottom, max(0, x):right]
        return bool(patch.size and cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std() >= 28.)

    scan = replace(scan, detections=tuple(d for d in scan.detections if clear(d)))
    if not scan.detections:
        return []
    # A refused tap can reveal a more accurate red line. Never estimate a
    # smaller deployment ring from the rubble left late in the battle.
    edges = {s: edges[s] for s in cfg.attack.sides if s in edges}
    war = getattr(game.reward_points, "war_map", False)
    blocked = deployzone.open_ground(screen, cfg.zone) if not war else None
    if retry and cfg.redline.enabled:
        line = rl.detect(screen, cfg.redline)
        if line:
            for side in edges:
                pts = line.sides.get(side, [])
                if not war:
                    pts = on_open_ground(screen, pts, cfg, blocked, line.rims)
                if len(pts) >= cfg.redline.min_side_points:
                    edges[side] = pts
    limit = button_row_top(game) or Rect.from_list(cfg.bar.band).resolve(w, h).y
    excluded = [Rect.from_list(r).resolve(w, h) for r in cfg.zone.exclude]
    if blocked is not None and deployzone.unknown_ground(blocked):
        blocked = deployzone.texture(screen)
        threshold = deployzone.TEXTURE_BUSY
    else:
        threshold = cfg.zone.max_blocked

    def safe(point):
        x, y = point
        if not (4 <= x < w - 4 and 4 <= y < min(limit, h) - 3):
            return False
        if in_corner((x + jitter, y + jitter), w, h):
            return False
        if any(r.x - jitter <= x < r.x + r.w + jitter and r.y - jitter <= y < r.y + r.h + jitter
               for r in excluded):
            return False
        return blocked is None or blocked[y, x] <= threshold

    usable = {side: [p for p in pts if safe(p)] for side, pts in edges.items()}
    # Prefer live buildings away from an already engaged pack for cleanup.
    battle = getattr(game, "live_battle", None)
    if field_map and battle and 0 <= game.frame_at - battle.stamp <= live_spells.MAX_AGE:
        busy = [p.point for p in battle.packs if p.friendly and p.seen >= 3]
        free = tuple(d for d in scan.detections if d.confidence >= .55
                     and all(math.dist(d.center, pt) > scaled(95, w) for pt in busy))
        if busy and free:
            route = tactical_plan.reinforcement_route(replace(scan, detections=free), usable,
                                                        cfg.redline.iso_ratio, retry)
            if route:
                return route[1]
    route = tactical_plan.reinforcement_route(scan, usable, cfg.redline.iso_ratio, retry)
    if not route:
        return []
    side, points, target = route
    log.info("Reinforcements: %s at %s near %s at %s", side, points[0], target.label, target.center)
    return points


def _deploy_reward_card(game: Game, card: Card, points: Iterator[Point], cfg: Config) -> None:
    """Deploy a reward troop/hero/CC card cleanly with fixed-line fallback if edges fail."""
    reward_fb = getattr(game, "reward_fallback", None)
    if isinstance(points, DeployPoints) and not points.live:
        points.restore()
    route = _reinforcement_points(game, cfg)
    if route:
        # Uncounted troops and single cards still use the ordinary tap verification.
        deploy_card(game, card, itertools.cycle(route), cfg, points)
    elif reward_fb is not None:
        deploy_card(game, card, points, cfg, reward_fb)
    else:
        deploy_card(game, card, points, cfg)
    # deploy_card already tries the fallback. A subsequent retry must go
    # through _recover_bar so a neighbouring hero cannot be selected instead.


def _sync_live_spells(game, cfg, cards):
    """Restore missed spell stacks and reuse the same portrait reads for troops."""
    if (not getattr(game, "monitor_spells", False) or not getattr(game, "live_battle", None)
            or cfg.attack.spells not in ("auto", "all")):
        return
    # A reward can push a card offscreen before it was ever queued.
    # Read only the physical right margin, after the last complete card.
    if getattr(game, "check_bar_end", False) is not None:
        game.check_bar_end = False
        last = max(cards, key=lambda c: c.right, default=None)
        # Grey slots can disappear from find_cards, leaving a wide gap or
        # no complete cards at all. Inspect the narrow edge strip in either case.
        h, w = game.screen.shape[:2]
        edge = last.right if last else 0
        if w - edge >= 18:
            band = Rect.from_list(cfg.bar.band).resolve(w, h)
            start = max(edge + 6, w - cfg.bar.card_width // 3)
            height = max(6, round(band.h * cfg.bar.header_share))
            top = last.top if last else band.y
            header = game.screen[top:top + height, start:]
            if header.size:
                lo, hi = cfg.bar.spell_hue
                hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
                game.check_bar_end = cv2.inRange(hsv, (lo, 60, 100), (hi, 255, 255)).mean() > 255 * .60
    queued = {s.live_key for s in _live_candidates(game)}
    active = [card for card in cards if card.kind in ("troop", "spell")
              and armybar.card_is_active(game.screen, card)
              and not any(s.art is not None and armybar.card_is(game.screen, card, s.art, threshold=SPELL_ART_LIKE)
                          for s in game.later_spells)]
    found = roles.identify(game.screen, active, game.unit_pictures) if active else {}
    for card in active:
        name = found.get(card)
        key = _live_keys(game).get(name)
        if key and key not in queued and (count := read_count(game, card, cfg)):
            if card.kind != "spell":
                card = replace(card, kind="spell")
            _queue_live(game, card, name, count, scroll=True)
            queued.add(key)
            log.info("Restored %s x%d from visible spell bar", key, count)
    return found


def _selected_troop_count(game, cfg, card, art, previous_stamp):
    """Verify the same troop is still selected before sending any field taps."""
    raised = replace(card, top=card.top - 12, bottom=card.bottom - 12)
    if (game.frame_at <= previous_stamp or not _active_field(game)
            or not armybar.is_selected(game.screen, card)
            or not armybar.card_is_active(game.screen, card)
            or not any(armybar.card_is(game.screen, c, art, threshold=SPELL_ART_LIKE)
                       for c in (card, raised))):
        return None
    return read_count(game, card, cfg)


def _recover_bar(game: Game, cfg: Config, *, claimed: Card | None = None) -> bool:
    """Check physical slots even after reward detection or the initial retries ended.

    One short burst per look, leaving the hero, spell and result checks responsive.
    Only a verified decrease counts as progress for the no-loot timer.
    """
    points = getattr(game, "reward_points", None)
    if (points is None or game.screen is None or not hasattr(game, "bar_retries")
            or (claimed is None and (game.clock() < game.next_bar_check or getattr(game, "in_reward", False)))):
        return False
    game.next_bar_check = game.clock() + .5
    if time.monotonic() - game.frame_at > live_spells.MAX_AGE:
        game.refresh()
        if time.monotonic() - game.frame_at > live_spells.MAX_AGE:
            return False
    # A reward can insert a troop before the first original slot. The virtual
    # bar deliberately hides it. Read and tap in the same physical coordinates.
    shift = game.bar_shift
    prior, stamp_before = game.screen, game.frame_at
    if shift:
        game.bar_shift = ()
        game._rescale()
    try:
        cards = armybar.find_cards(game.screen, cfg.bar)
        portraits = _sync_live_spells(game, cfg, cards) if claimed is None else None
        for card in cards:
            if claimed is not None and abs(card.left - claimed.left) > CARD_MOVED:
                continue
            if card.kind not in ("troop", "spell") or not armybar.card_is_active(game.screen, card):
                continue
            art = _safe_card_art(game.screen, card)
            if art is None or any(s.art is not None and armybar.card_is(
                    game.screen, card, s.art, threshold=SPELL_ART_LIKE) for s in game.later_spells):
                continue
            found = portraits if portraits is not None else roles.identify(game.screen, [card], game.unit_pictures)
            card = _correct_card_kinds([card], found)[0][0]
            if card.kind != "troop":
                continue
            count = read_count(game, card, cfg)
            if not count:
                continue
            slot = round(card.center[0] / cfg.bar.card_width)
            previous, misses, retry_at = game.bar_retries.get(slot, (None, 0, 0.))
            if previous != count:
                misses = 0
            elif game.clock() < retry_at:
                continue
            if not _active_field(game):
                return False
            # Back off after three failures but never blacklist a live stack.
            delay = 1.2 if misses < 2 else min(18., 6. * (misses - 1))
            stamp = game.frame_at
            if not armybar.is_selected(game.screen, card):
                game.tap(*card.center)
                game.wait(.14, exact=True)
            game.refresh()
            selected_count = _selected_troop_count(game, cfg, card, art, stamp)
            if not selected_count and _active_field(game) and (
                    game.frame_at <= stamp or not armybar.is_selected(game.screen, card)):
                # Selection animations can outlast the first capture. Never
                # toggle the card again or penalize a burst we haven't sent.
                game.wait(.09, exact=True)
                game.refresh()
                selected_count = _selected_troop_count(game, cfg, card, art, stamp)
            if not selected_count:
                game.bar_retries[slot] = (count, misses, game.clock() + .6)
                log.info("Troop x%d at x=%d: selection not confirmed", count, card.left)
                return False
            if getattr(game, "live_battle", None):
                game.live_battle.spell_selected = False
                _observe_battle(game, cfg, game.live_battle)
            # A delayed burst may have landed while the card was rising.
            count = min(count, selected_count)
            observed = game.frame_at
            proven = getattr(game, "verified_drops", [])
            if misses >= 2 and proven:
                # After refused estimates, return to a point where a full
                # batch really landed. Rotate through the verified points.
                route = [proven[-1 - (misses - 2) % len(proven)]]
            else:
                route = _reinforcement_points(game, cfg, misses, jitter=1)
            if time.monotonic() - observed > live_spells.MAX_AGE:
                # Slow inference is not a refused burst. Recheck the card and
                # battlefield on a fresh frame without another selection tap.
                game.bar_retries[slot] = (count, misses, game.clock())
                if time.monotonic() - observed > live_spells.CANDIDATE_AGE:
                    return False
                game.refresh()
                checked = _selected_troop_count(game, cfg, card, art, observed)
                if (not checked or time.monotonic() - observed > live_spells.CANDIDATE_AGE
                        or time.monotonic() - game.frame_at > live_spells.MAX_AGE):
                    return False
                count = min(count, checked)
            if route:
                points = itertools.cycle(route)
            elif misses and getattr(game, "reward_fallback", None) is not None:
                points = game.reward_fallback
            if isinstance(points, DeployPoints) and not points.live:
                points.restore()
            taps = 1 if misses >= 2 else min(count, max(1, cfg.attack.taps_per_batch), LIVE_BATCH_LIMIT)
            batch = [next(points) for _ in range(taps)]
            stamp = game.frame_at
            game.bar_retries[slot] = (count, misses + 1, game.clock() + delay)
            if misses >= 2:
                # Probe once on a stubborn stack, then verify before sending more.
                game.tap(*batch[0], jitter=1)
            else:
                game.tap_many(batch, jitter=1 if route else 3, pause=_burst(game, cfg, taps, cfg.attack.tap_delay))
            game.wait(.2, exact=True)
            game.refresh()
            if game.frame_at <= stamp or not _active_field(game):
                return False
            left = 0 if armybar.is_spent(game.screen, card, cfg.bar) else read_count(game, card, cfg)
            log.info("Live troop recovery at x=%d: x%d -> %s", card.left, count, left if left is not None else "?")
            if left == count:
                _sample_training_frame(game, cfg, "unchanged_troops")
            if left is not None and 0 < count - left <= len(batch):
                _remember_entry(game, card, batch, count - left)
                _verified_drop(game, card, batch, count - left)
                game.bar_retries.pop(slot, None)
                game.reward_used_at = game.clock()
                game.next_bar_check = game.clock() + .1
                return True
            return False
        return False
    finally:
        if shift and game.bar_top is not None:
            game.bar_shift = shift
            if game.frame_at == stamp_before:
                game.screen = prior
            else:
                game._rescale()


def _active_field(game: Game) -> bool:
    """Require a fresh, unobstructed battle before each recovery action."""
    return (not _result_visible(game)
            and not (game.has(T.PICK_REWARD) and game.find(T.PICK_REWARD))
            and game.has(T.END_BATTLE) and game.find(T.END_BATTLE) is not None
            and time.monotonic() - game.frame_at <= live_spells.MAX_AGE)


def sweep_unspent_cards(game: Game, cfg: Config, *, force: bool = False) -> int:
    """Sweep leftover units without overriding spell policy or guarded troop retries."""
    points = getattr(game, "reward_points", None)
    if points is None or getattr(cfg, "bar", None) is None or game.screen is None:
        return 0
    if not force and not getattr(game, "reward_needs_sweep", False) and not getattr(game, "bar_shift", ()):
        return 0
    tries = getattr(game, "unspent_sweep_tries", 0)
    if tries >= 2:
        return 0
    now = game.clock()
    if not force and now - getattr(game, "unspent_sweep_at", 0.0) < 6.0:
        return 0
    if _result_visible(game):
        return 0
    game.unspent_sweep_tries = tries + 1
    game.unspent_sweep_at = now
    game.reward_needs_sweep = False
    pending_x = [s.card.left for s in (getattr(game, "later_spells", None) or ()) if getattr(s, "card", None) is not None]
    cards = armybar.find_cards(game.screen, cfg.bar)
    used = 0
    for card in cards:
        if card.kind not in ("troop", "castle"):
            continue
        if card.kind == "troop" and hasattr(game, "bar_retries"):
            # Only _recover_bar may retry these, including on stale/failed reads.
            continue
        if any(abs(card.left - px) <= CARD_MOVED * 3 for px in pending_x):
            continue
        cur_screen = game.refresh() if used > 0 else game.screen
        if isinstance(game, Game) and not _active_field(game):
            break
        if not armybar.card_is_active(cur_screen, card):
            continue
        log.info("Leftover sweep: placing unspent %s card at x=%d", card.kind, card.left)
        _deploy_reward_card(game, card, points, cfg)
        used += 1
        game.reward_used_at = game.clock()
    return used


def place_reward_troops(game: Game, cfg: Config) -> int:
    """The troops and spells reward popups brought (``follow_bar`` saw their cards
    come in): troops placed on the battle's points, spells cast on its spell spot.
    Returns the cards used."""
    if not getattr(game, "reward_picked", False):
        return 0
    game.reward_picked = False
    waiting, game.reward_cards = getattr(game, "reward_cards", []), []
    points = getattr(game, "reward_points", None)
    if not waiting or points is None or _result_visible(game):  # (the battle over: nothing to use)
        return 0
    shift, game.bar_shift = game.bar_shift, ()  # (the bar as it is: taps where the cards really are)
    used = 0
    try:
        for left, kind, since in waiting:
            game.bar_shift = shift
            x = _shifted(game, left, since)
            game.bar_shift = ()
            # (looked at until it's ready: just in, the card can still be sliding and read grey for a moment)
            card, until = None, game.clock() + REWARD_BAR_WAIT
            while card is None:
                game.refresh()
                if _result_visible(game):
                    return used
                bar = armybar.find_cards(game.screen, cfg.bar)
                card = next((c for c in bar if (c.kind == kind or {c.kind, kind} == {"troop", "spell"})
                             and abs(c.left - x) <= CARD_MOVED * 2
                             and not armybar.is_spent(game.screen, c, cfg.bar)), None)
                if card is None and game.clock() < until:
                    game.wait(0.4, exact=True)
                elif card is None:
                    break
            if card is not None:
                if getattr(game, "unit_pictures", None) and card.kind in ("spell", "troop"):
                    found = roles.identify(game.screen, [card], game.unit_pictures)
                    card = _correct_card_kinds([card], found)[0][0]
                kind = card.kind
            if card is None:
                log.info("Reward popup: the %s card at x=%d is gone or spent", kind, x)
                continue
            spot = getattr(game, "spell_spot", None)
            if kind == "spell" and getattr(game, "live_battle", None):
                name = roles.identify(game.screen, [card], game.unit_pictures).get(card)
                if name in _live_keys(game):
                    _queue_live(game, card, name, read_count(game, card, cfg), scroll=True)
                else:
                    log.info("Holding reward spell at x=%d without a supported target", x)
                continue
            if kind == "spell" and spot is not None:
                t_scan = getattr(game, "tactical_scan", None)
                t_sides = getattr(game, "tactical_sides", [])
                avoid = getattr(game, "cast_history", {}).get(roles.PUSH, [])
                if t_scan is not None and game.screen is not None:
                    live = track_live_wave(game, game.screen, cfg.zone.exclude)
                    threat = live_threat_cluster(game.screen, cfg.zone.exclude)
                    aim_pt = tactical_plan.tactical_spell_spot(
                        t_scan, live, threat, {}, None, t_sides, roles.PUSH,
                        game.screen.shape[1], avoid_points=avoid, fallback=spot,
                    )
                    if aim_pt is not None:
                        spot = aim_pt
                # Probe 1 tap inside the base first: if an event troop (e.g. Ice Wizard/Frost Yeti) was
                # misclassified as a spell, Clash of Clans rejects it in the red zone so its card stays full.
                probe_before = game.screen
                before_cnt = read_count(game, card, cfg)
                game.tap(*card.center)
                _wait(game, cfg, 0.1, SETTLE)
                game.tap(*spot, jitter=4)
                _wait(game, cfg, 0.35, SETTLE)
                probe_after = game.refresh()
                _record_cast(game, "reward_spell", spot)
                spent_now = armybar.is_spent(probe_after, card, cfg.bar)
                after_cnt = read_count(game, card, cfg)
                changed = (spent_now
                           or armybar.card_changed(probe_before, probe_after, card)
                           or (before_cnt is not None and after_cnt is not None and after_cnt < before_cnt))
                if not changed:
                    log.info("Reward popup: card at x=%d behaved as a troop (refused inside base at %s); deploying on edge",
                             card.left, spot)
                    _deploy_reward_card(game, card, points, cfg)
                    kind = "troop"
                elif not spent_now:
                    log.info("Reward popup: casting the spell card at x=%d on %s", card.left, spot)
                    cast_together(game, card, spot, after_cnt, cfg)
                else:
                    log.info("Reward popup: cast the spell card at x=%d on %s", card.left, spot)
            elif kind == "troop" and getattr(game, "reward_edges", None) and read_count(game, card, cfg):
                # Use the same guarded bursts for the first and subsequent drops.
                # Return to the battle loop between them for spells and fresh scans.
                used += int(_recover_bar(game, cfg, claimed=card))
                continue
            elif kind in ("troop", "single", "castle"):
                log.info("Reward popup: placing the %s card at x=%d", kind, card.left)
                _deploy_reward_card(game, card, points, cfg)
            else:
                log.info("Reward popup: a %s card at x=%d left as it is", kind, card.left)
                continue
            used += 1
            game.reward_used_at = game.clock()
            until, left_over = game.clock() + REWARD_USED_LOOK, True
            while left_over and game.clock() < until:  # (a held finger's troops still streaming out)
                game.wait(0.5, exact=True)
                now_screen = game.refresh()
                if _result_visible(game):
                    return used
                after = next((c for c in armybar.find_cards(now_screen, cfg.bar)
                              if abs(c.left - card.left) <= CARD_MOVED * 3), None)
                if after is not None:
                    ref = Card(after.left, after.right, after.top, after.bottom, after.kind,
                               max(card.saturation, after.saturation))
                    left_over = not armybar.is_spent(now_screen, ref, cfg.bar) or armybar.card_is_active(now_screen, after)
                else:
                    # Selected/raised card briefly missed by find_cards: verify original slot colour before calling spent.
                    left_over = not armybar.is_spent(now_screen, card, cfg.bar)
            if left_over:
                game.reward_needs_sweep = True
            log.info("Reward popup: the %s card at x=%d %s", kind, card.left,
                     "still has units after its use (queued for leftover sweep)" if left_over else "is used up")
        return used
    finally:
        if getattr(game, "bar_top", None) is not None:
            game.bar_shift = shift
        game.screen = None


ABILITY_CHECK = 0.5  # seconds between looks at the heroes' health
SPELL_BEAT = 0.8  # human-like: about this long between the heroes and the spells


def abilities_to_fire(placed: list[Card]) -> list[Card]:
    """The placed cards tapped again for their ability: the heroes. Not the
    siege machines: a second tap releases the troops inside and ends the
    machine's own damage (they come out anyway once it falls). Standalone
    Clan Castle troops have no hero ability either."""
    return [c for c in placed if c.kind == "single"]


ABILITY_USES = 3  # the most uses of one hero's ability in a battle (the user, 12 Dec: a King equipment's)
AGAIN_GAP = 3.0  # seconds after a tap before a lit card is taken for the ability ready again


@dataclass
class Again:
    """A hero whose ability was used: watched for it to come back."""
    card: Card
    page: int  # the bar's page it was tapped on
    art: np.ndarray | None  # its picture then: the same card still under the tap
    tapped_at: float
    uses: int = 1
    took: bool = False  # seen greyed by its ability once: it has one, and it took


def watch_ability(game: Game, card: Card, art: np.ndarray | None = None, page: int | None = None) -> None:
    """Note a hero whose ability was just tapped, for :func:`ability_again`."""
    if art is None and getattr(game, "screen", None) is not None:
        art = armybar.card_art(game.screen, card)
    if art is not None and not getattr(art, "size", 1):
        art = None
    game.recharging = [a for a in getattr(game, "recharging", []) if a.card != card]
    game.recharging.append(Again(card, getattr(game, "bar_page", 0) if page is None else page, art, game.clock()))


def ability_again(game: Game, cfg: Config) -> None:
    """Some equipment brings a hero's ability back in battle (12 Dec, BOB:
    the King's Blizzard Axe, 3 uses): the card greys once it's used and
    lights up again when the next is ready. Each watched hero's card seen
    greyed once, then lit (its health bar on it) ``AGAIN_GAP`` or more after
    its last tap, is tapped again, up to ``ABILITY_USES`` in all. An
    ordinary hero's card stays grey after its ability, so it's never tapped
    twice; nor is one never seen grey (no ability that took). The grey is
    waited for after the first use only: it lasts under 10 s and the battle
    is looked at less often than that (the King's third use went untaken
    so). On ``game.screen`` as last looked at; only on the bar's page it
    was tapped on, and only while its picture still shows there (another
    card under the tap could be a siege machine, whose second tap lets its
    troops out)."""
    watched = getattr(game, "recharging", None)
    screen = getattr(game, "screen", None)
    if not watched or screen is None or not cfg.attack.hero_abilities:
        return
    now = game.clock()
    for again in list(watched):
        if getattr(game, "bar_page", 0) != again.page:
            continue
        state = armybar.ability_state(screen, again.card, cfg.bar)
        if state == "down":
            watched.remove(again)  # (fallen)
        elif state == "used":
            again.took = True
        elif state == "ready" and again.took and now - again.tapped_at >= AGAIN_GAP:
            if again.art is not None and not armybar.card_is(screen, again.card, again.art):
                continue
            game.tap(*again.card.center)
            again.uses += 1
            again.tapped_at = now
            log.info("Ability at x=%d again: ready again (use %d of %d at most)",
                     again.card.left, again.uses, ABILITY_USES)
            if again.uses >= ABILITY_USES:
                watched.remove(again)


def fire_abilities_on_time(game: Game, cards: list[Card], cfg: Config, since: float | None = None) -> bool:
    """Return True if results interrupt the wait. Fire each ability after the configured delay:
    all together, or, human-like, each at its own time around it.
    ``since``: when the clock started (now, if not given)."""
    acfg = cfg.attack
    times = human.ability_times(game.rng, len(cards), acfg.hero_ability_delay, _rhythm(cfg))
    start = game.clock() if since is None else since
    for card, at in zip(human.order(game.rng, cards, _rhythm(cfg)), times):
        if getattr(game, "later_spells", None):
            game.refresh()
            if _result_visible(game):
                return True
            cast_due(game, cfg)
            if getattr(game, "live_battle", None) and _result_visible(game):
                return True
        deadline = start + at
        while True:
            wait = deadline - game.clock()
            if wait > 0:
                game.wait(min(wait, .12 if _live_candidates(game) else .5), exact=True)
            game.refresh()
            if _result_visible(game):
                return True
            if took_reward(game, cfg):
                if game.clock() >= deadline:
                    break
                continue
            check_late_reward(game, cfg)
            _recover_bar(game, cfg)
            if _result_visible(game):
                return True
            if _live_candidates(game):
                cast_due(game, cfg)
                if _result_visible(game):
                    return True
            if game.clock() >= deadline:
                break
        game.tap(*card.center)
        watch_ability(game, card)
        game.wait(0.2)
    return False


def fire_abilities_when_hurt(game: Game, cards: list[Card], cfg: Config, since: float | None = None) -> bool:
    """Return True if results interrupt the wait. Fire each ability when health drops
    to ``ability_health``, or when its bar disappears (about to fall), or at
    ``ability_max_wait`` at the latest (counted from ``since``, or now).

    A bar that has never shown (just landed and not drawn yet, or a card
    with no bar the bot can read) is no sign of a fall: that card fires
    on the timer instead, ``hero_ability_delay`` from ``since``. Firing it
    at once wasted the ability (15 Nov trials: 68 of 125 went off so)."""
    acfg = cfg.attack
    on = _rhythm(cfg)
    waiting = list(cards)
    arts = {id(card): _safe_card_art(getattr(game, "screen", None), card) for card in cards}
    library = getattr(getattr(game, "vision", None), "library", None)
    spear_pics = ([p for _, p in library.get(T.ROCKET_SPEAR)]
                  if library is not None and library.has(T.ROCKET_SPEAR) else [])
    arrow_pics = ([p for _, p in library.get(T.GIANT_ARROW)]
                  if library is not None and library.has(T.GIANT_ARROW) else [])
    spear_cards: set[int] = set()
    arrow_cards: set[int] = set(getattr(game, "giant_arrow_cards", ()) or ())
    seen: set[int] = set()  # cards whose bar has shown (by id: a Card may not hash)
    # Human-like: each hero's own threshold, and its own last moment.
    limit = {card: human.threshold(game.rng, acfg.ability_health, on) for card in cards}
    start = game.clock() if since is None else since
    # "At the latest" stays the latest: a hero's own deadline is a little
    # before it, never after.
    deadline = {card: start + acfg.ability_max_wait * (game.rng.uniform(0.85, 1.0) if on else 1.0)
                for card in cards}
    while waiting:
        screen = game.refresh()
        if _result_visible(game):
            return True
        if took_reward(game, cfg) and game.clock() < max(deadline[card] for card in waiting):
            continue  # (a popup that stays: the abilities still go at their latest)
        if getattr(game, "reward_pending", None):
            check_late_reward(game, cfg)
            game.refresh()
            if _result_visible(game):
                return True
        _recover_bar(game, cfg)
        if _result_visible(game):
            return True
        cast_due(game, cfg)
        if getattr(game, "live_battle", None) and _result_visible(game):
            return True
        screen = game.screen
        ability_again(game, cfg)  # (one fired early may be ready again before the rest go)
        now = game.clock()
        t_scan = getattr(game, "tactical_scan", None)
        field_map = getattr(game, "battlefield", None)
        battle = getattr(game, "live_battle", None)
        protect = False
        if field_map and battle and any(id(c) == game.warden_id for c in waiting):
            if _observe_battle(game, cfg, battle):
                if (game.frame_at - field_map.stamp >= .5 and any(
                        p.friendly and p.seen >= 3 and p.injured >= 2 for p in battle.packs)):
                    _live_map(game, cfg)
                protect = field_map.pressure(battle, time.monotonic())
        for card in list(waiting):
            tap_card, use_raw = _resolve_live_card(game, cfg, card, arts.get(id(card)), card.kind)
            if tap_card is None:
                waiting.remove(card)
                continue
            read_screen = screen
            if use_raw:
                # The popup snapshot can be seconds old by the time a hero
                # takes damage. Read the relocated portrait on this frame.
                _, read_screen = _unshifted_bar(game, cfg)
                if read_screen is None:
                    waiting.remove(card)
                    continue
            if spear_pics and id(card) not in spear_cards and now - start <= 4.0 and hasattr(tap_card, "top"):
                if any(armybar.shows_equipment(read_screen, tap_card, p) for p in spear_pics):
                    spear_cards.add(id(card))
            if arrow_pics and id(card) not in arrow_cards and now - start <= 4.0 and hasattr(tap_card, "top"):
                if any(armybar.shows_equipment(read_screen, tap_card, p) for p in arrow_pics):
                    arrow_cards.add(id(card))
            health = armybar.hero_health(read_screen, tap_card)
            late = now >= deadline[card]
            if health is not None:
                seen.add(id(card))
            gone = health is None and id(card) in seen
            unread = health is None and id(card) not in seen and now - start >= acfg.hero_ability_delay
            spear_ready = False
            if id(card) in spear_cards and acfg.walk_spear_early and health is not None:
                live_pt = live_troop_cluster(screen, cfg.zone.exclude)
                in_range = (
                    t_scan is not None
                    and getattr(t_scan, "detections", None)
                    and live_pt is not None
                    and tactical_plan.rocket_spear_in_range(live_pt, t_scan, screen.shape[1])
                )
                spear_ready = bool(in_range or health < 0.99 or now - start >= 2.5)
            arrow_ready = (
                id(card) in arrow_cards
                and now - start >= 1.2
                and (health is None or health >= 0.75)
            )
            shield = (protect and id(card) == game.warden_id and health is not None
                      and time.monotonic() - game.frame_at <= live_spells.MAX_AGE)
            if shield or late or gone or unread or spear_ready or arrow_ready or (health is not None and health <= limit[card]):
                if on and not shield and not late and not arrow_ready and health is not None:
                    game.wait(human.reaction(game.rng), exact=True)  # seen, then tapped
                if use_raw:
                    saved_shift, game.bar_shift = game.bar_shift, ()
                    try:
                        game.tap(*tap_card.center)
                    finally:
                        game.bar_shift = saved_shift
                else:
                    game.tap(*tap_card.center)
                watch_ability(game, tap_card, arts.get(id(card)))
                game.wait(0.15)
                waiting.remove(card)
                log.info("Ability at x=%d: %s", card.left,
                         "Protecting injured group" if shield else
                         "Giant Arrow aligned" if arrow_ready else
                         "Rocket Spear range" if spear_ready else
                         "time's up" if late else
                         "health gone" if gone else "no bar seen, on the timer" if unread
                         else f"health {health:.0%}")
        if waiting:
            game.wait(.12 if _live_candidates(game) else ABILITY_CHECK)
    return False
