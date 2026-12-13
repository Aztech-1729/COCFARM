"""Reading game numbers: split white text into characters, then match each
character against digit shapes learned from your own screenshots.

The game draws numbers as white glyphs with a dark outline, so a simple
"bright and unsaturated" mask isolates them. Each glyph is compared after
resizing to a fixed box, which also makes reading tolerant of small
changes in screen scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from farmbot import imagefile
from farmbot.geometry import Rect

GLYPH_BOX = (12, 18)  # width, height every glyph is compared at
BASELINE_SHARE = 0.25  # of the tallest piece: how far off the digits' line a piece may end
TALLER_SHARE = 1.4  # of the digits' usual height: a piece taller than this is something behind them


@dataclass(frozen=True)
class TextStyle:
    max_saturation: int = 70
    min_value: int = 190
    min_area: int = 8
    # Pieces shorter than this share of the tallest one are noise (dots,
    # icon highlights), not digits.
    min_height_ratio: float = 0.6
    # Hues left out of the text unless nearly grey (snow behind the digits
    # is bluish white), or None.
    skip_hue: tuple[int, int] | None = None
    skip_min_saturation: int = 40
    # Only these hues (and at least this saturation) are text, or None: for
    # numbers drawn in a colour rather than white.
    hue: tuple[int, int] | None = None
    min_saturation: int = 0
    # The digits' height taken from the biggest group of pieces alike in
    # height, rather than from the tall pieces: for a line of digits only
    # (a "7s" timer's digit and unit would tie).
    most_alike: bool = False


SNOW = TextStyle(skip_hue=(85, 125))  # tried when a number can't be read: snow behind it
# Tried last on loot: scenery taller than the digits beside them (a snow drift).
SCENERY = TextStyle(most_alike=True)
# Pale yellow digits: a base's loot while "Loot Available 2x" is on (16 Nov
# 2026): paler over a light base, deeper over a dark one; the light
# background and the cupcake's white frosting left out.
YELLOW = TextStyle(hue=(24, 36), min_saturation=40, max_saturation=230, min_value=215)


def crop(screen: np.ndarray, region: Rect) -> np.ndarray:
    """The part of ``screen`` inside ``region``, cut to the screen's edges."""
    h, w = screen.shape[:2]
    x0, y0 = max(region.x, 0), max(region.y, 0)
    return screen[y0:min(region.y + region.h, h), x0:min(region.x + region.w, w)]


def segment(screen: np.ndarray, region: Rect, style: TextStyle = TextStyle()) -> list[np.ndarray]:
    """Binary masks of the characters in ``region``, left to right."""
    return [mask for _, mask in pieces(screen, region, style)]


def pieces(screen: np.ndarray, region: Rect, style: TextStyle = TextStyle()) -> list[tuple[int, np.ndarray]]:
    """``(x, mask)`` of each character in ``region``, left to right."""
    area = crop(screen, region)
    if area.size == 0:
        return []
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] <= style.max_saturation) & (hsv[:, :, 2] >= style.min_value)
    if style.hue:
        lo, hi = style.hue
        mask &= (hsv[:, :, 0] >= lo) & (hsv[:, :, 0] <= hi) & (hsv[:, :, 1] >= style.min_saturation)
    if style.skip_hue:
        lo, hi = style.skip_hue
        mask &= ~((hsv[:, :, 0] >= lo) & (hsv[:, :, 0] <= hi) & (hsv[:, :, 1] >= style.skip_min_saturation))
    mask = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    parts = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= style.min_area]
    if not parts:
        return []
    # The digits' height: what most of the tall pieces stand. A thin bright
    # line behind the number (a wall's edge) runs taller, and a piece that
    # much taller than the digits isn't one. A piece as tall as the region
    # is scenery (digits sit inside it with room to spare) and doesn't count
    # as tall: one beside the elixir numbers made "tall" mean only itself,
    # and every digit fell under the filter.
    heights = [int(stats[i, cv2.CC_STAT_HEIGHT]) for i in parts]
    if style.most_alike:
        # What the most pieces stand, give or take (a tie: the taller).
        # Scenery is one piece however tall (a snow drift beside the
        # elixir, 33 px in a 34 px row, 13 Dec 2026): it can't outvote the digits.
        usual = float(np.median(max((_alike(heights, h) for h in heights), key=lambda a: (len(a), max(a)))))
    else:
        standing = [h for h in heights if h < area.shape[0]] or heights
        usual = float(np.median([h for h in standing if h >= 0.5 * max(standing)]))
    tallest = max(h for h in heights if h <= TALLER_SHARE * usual)
    parts = [i for i, h in zip(parts, heights) if style.min_height_ratio * tallest <= h <= tallest]
    # Digits stand on one line: a bright piece off it is something behind
    # the text (the builder base's resource bars are see-through, and the
    # edge of their fill shows as a thin bright line).
    bottoms = [stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in parts]
    line = float(np.median(bottoms))
    parts = [i for i, b in zip(parts, bottoms) if abs(b - line) <= BASELINE_SHARE * tallest]
    chars = []
    for i in sorted(parts, key=lambda i: stats[i, cv2.CC_STAT_LEFT]):
        x, y, w, h = (int(v) for v in stats[i, :4])
        chars.append((x, ((labels[y:y + h, x:x + w] == i) * 255).astype(np.uint8)))
    return chars


SAME_HEIGHT = 0.15  # pieces within this share of a height (and 1 px) stand the same: one line of text


def _alike(heights: list[int], height: int) -> list[int]:
    """The heights within :data:`SAME_HEIGHT` of ``height``."""
    return [h for h in heights if abs(h - height) <= max(1.0, SAME_HEIGHT * height)]


def digit_groups(boxes: list[tuple[int, int]]) -> list[int] | None:
    """Sizes of the space-separated digit groups ("12 345" → [2, 3]) from
    each character's ``(x, width)``, dropping anything after a wide gap
    (an icon, not part of the number). ``None`` if they can't be a number:
    every group after the first has exactly three digits."""
    if not boxes:
        return None
    width = float(np.median([w for x, w in boxes if w > 0.5 * max(w for _, w in boxes)] or [1]))
    groups = [1]
    for (x0, w0), (x1, _) in zip(boxes, boxes[1:]):
        gap = x1 - (x0 + w0)
        if gap > 2 * width:
            break
        if gap > 0.5 * width:
            groups.append(1)
        else:
            groups[-1] += 1
    if len(groups) > 1 and (groups[0] > 3 or any(g != 3 for g in groups[1:])):
        return _by_widest_gaps(boxes[:sum(groups)])
    return groups


def _by_widest_gaps(boxes: list[tuple[int, int]]) -> list[int] | None:
    """The groups of a number whose spaces came out narrow (half a digit
    and no more: "12 419 473" in the builder base's bar): the gaps where
    its thousands spaces belong must each be wider than every gap between
    its digits. ``None`` otherwise."""
    n = len(boxes)
    gaps = [x1 - (x0 + w0) for (x0, w0), (x1, _) in zip(boxes, boxes[1:])]
    spaces = {i for i in range(n - 4, -1, -3)}  # (gap i: between digit i and i + 1)
    if not spaces or n > 12:
        return None
    if min(gaps[i] for i in spaces) <= max((g for i, g in enumerate(gaps) if i not in spaces), default=-1):
        return None
    first = n % 3 or 3
    return [first] + [3] * ((n - first) // 3)


JOINED_WIDTH = 1.3  # a piece this many times wider than tall is digits touching (no digit is)
DIGIT_WIDTH = 0.8  # a digit's width, of its height


def _split_joined(found: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
    """Digits touching over a bright background (the trees behind a base's
    loot, say) come as one wide piece: cut it at its thinnest columns."""
    out = []
    for x, mask in found:
        h, w = mask.shape
        if w <= JOINED_WIDTH * h:
            out.append((x, mask))
            continue
        n = max(2, round(w / (DIGIT_WIDTH * h)))
        columns = (mask > 0).sum(axis=0)
        cuts, reach = [0], max(1, int(w / n * 0.3))
        for k in range(1, n):
            guess = round(k * w / n)
            lo, hi = max(guess - reach, cuts[-1] + 1), min(guess + reach, w - 1)
            cuts.append(lo + int(columns[lo:hi + 1].argmin()) if hi >= lo else guess)
        cuts.append(w)
        for a, b in zip(cuts, cuts[1:]):
            part = mask[:, a:b]
            used = np.flatnonzero(part.any(axis=0))
            if used.size:
                out.append((x + a + int(used[0]), part[:, used[0]:used[-1] + 1]))
    return out


def _number_run(found: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
    """The pieces of the number: split where there's a wide gap (an icon
    either side of it, such as the builder base's boat behind the resource
    bars, left of the digits), the run with the most pieces (the first of
    equal ones)."""
    if not found:
        return found
    widths = [mask.shape[1] for _, mask in found]
    width = float(np.median([w for w in widths if w > 0.5 * max(widths)] or [1]))
    runs = [[found[0]]]
    for (x0, m0), piece in zip(found, found[1:]):
        if piece[0] - (x0 + m0.shape[1]) > 2 * width:
            runs.append([])
        runs[-1].append(piece)
    return max(runs, key=len)


def _normalize(mask: np.ndarray) -> np.ndarray:
    resized = cv2.resize(mask, GLYPH_BOX, interpolation=cv2.INTER_AREA)
    return (resized >= 128).astype(np.float32)


def holes(mask: np.ndarray) -> int:
    """Enclosed background areas: 0 has one, 8 has two, 5 has none."""
    padded = cv2.copyMakeBorder((mask > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    _, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    return int(sum(1 for h in hierarchy[0] if h[3] >= 0))


@dataclass
class Glyph:
    char: str
    shape: np.ndarray  # normalized 0/1
    aspect: float  # width / height of the original
    holes: int

    @classmethod
    def from_mask(cls, char: str, mask: np.ndarray) -> Glyph:
        """A glyph learned from ``mask``, a black and white picture of ``char``."""
        return cls(char, _normalize(mask), mask.shape[1] / mask.shape[0], holes(mask))


class Font:
    def __init__(self, glyphs: list[Glyph]):
        if not glyphs:
            raise ValueError("font has no glyphs")
        self.glyphs = glyphs

    @classmethod
    def load(cls, directory: str | Path) -> Font:
        """A font from ``directory``'s pictures, one per character (``7.png``,
        ``7_2.png``...)."""
        glyphs = []
        for path in sorted(Path(directory).glob("*.png")):
            char = path.stem.split("_")[0]
            mask = imagefile.read(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None or not char:
                continue
            glyphs.append(Glyph.from_mask(char, mask))
        return cls(glyphs)

    def classify(self, mask: np.ndarray) -> tuple[str, float]:
        """The character ``mask`` looks most like, and how well (0 to 1)."""
        probe = Glyph.from_mask("", mask)
        best, best_score = "?", -1.0
        for g in self.glyphs:
            union = np.maximum(probe.shape, g.shape).sum()
            iou = float(np.minimum(probe.shape, g.shape).sum() / union) if union else 0.0
            # Squashed into the box, a "1" looks like a block, so a clearly
            # different width counts against a match, and so does a
            # different number of holes (9 vs 5, 8 vs 0).
            score = iou - max(0.0, abs(probe.aspect - g.aspect) - 0.15) - 0.3 * abs(probe.holes - g.holes)
            if score > best_score:
                best, best_score = g.char, score
        return best, best_score

    def read(self, screen: np.ndarray, region: Rect, style: TextStyle = TextStyle(), min_score: float = 0.45) -> str:
        """The text in ``region``: each character found, kept when it scores
        ``min_score`` or better."""
        out = []
        for mask in segment(screen, region, style):
            char, score = self.classify(mask)
            if score >= min_score:
                out.append(char)
        return "".join(out)

    def read_number(self, screen: np.ndarray, region: Rect, style: TextStyle = TextStyle(),
                    min_score: float = 0.45) -> int | None:
        """The number in ``region``, or ``None`` when it can't be read with
        confidence: a character inside it isn't recognised, or the digit
        grouping is wrong. Unlike :meth:`read`, nothing is silently dropped,
        so a hard-to-see digit can't turn 241 953 into 24 953."""
        found = _number_run(_split_joined(pieces(screen, region, style)))
        groups = digit_groups([(x, mask.shape[1]) for x, mask in found])
        if groups is None:
            return None
        digits = []
        for _, mask in found[:sum(groups)]:
            char, score = self.classify(mask)
            if score < min_score or not char.isdigit():
                return None
            digits.append(char)
        return int("".join(digits))


def learn(screen: np.ndarray, region: Rect, text: str, directory: str | Path,
          style: TextStyle = TextStyle(), replace: bool = False) -> list[Path]:
    """Save each character of ``text`` (spaces ignored) found in ``region``
    as a glyph in ``directory``. Existing glyphs are kept unless ``replace``."""
    chars = [c for c in text if not c.isspace()]
    if any(c in "/\\:" for c in chars):
        raise ValueError("a glyph's character can't be /, \\ or : (it becomes its file name)")
    masks = segment(screen, region, style)
    if len(masks) != len(chars):
        raise ValueError(f"found {len(masks)} characters in the region but the text has {len(chars)}")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for char, mask in zip(chars, masks):
        path = out / f"{char}.png"
        if path.exists() and not replace:
            continue
        imagefile.write(str(path), mask)
        saved.append(path)
    return saved
