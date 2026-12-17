"""COCFARM's loading screen, shown while the window is built (a first start
from a cold disk can take several seconds). Only Qt is imported here, so it
can show before the rest of COCFARM loads."""

from __future__ import annotations

import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEasingCurve, QEvent, QEventLoop, QObject, QPointF, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QWidget

from farmbot import __version__

log = logging.getLogger(__name__)

LOGO = Path(__file__).parent / "assets" / "cocfarm.png"
WIDTH, HEIGHT = 420, 300
RADIUS, WINDOW_RADIUS = 18, 8  # the card's corners, and a Windows 11 window's


@dataclass(frozen=True)
class _Palette:
    bg: QColor
    border: QColor
    inner_edge: QColor
    title: QColor
    muted: QColor
    accent: QColor
    gold: QColor
    shimmer_core: QColor
    glow_primary: QColor
    glow_gold: QColor
    pill_bg: QColor
    pill_border: QColor
    pill_text: QColor
    track: QColor
    btn_primary_bg: str
    btn_primary_fg: str
    btn_primary_hover: str
    btn_primary_pressed: str
    btn_primary_border: str
    btn_secondary_bg: str
    btn_secondary_fg: str
    btn_secondary_hover: str
    btn_secondary_pressed: str
    btn_secondary_border: str
    btn_quiet_fg: str
    btn_quiet_hover_bg: str
    btn_quiet_hover_fg: str
    choice_main_bg: str
    choice_main_hover: str
    choice_main_pressed: str
    choice_main_border: str
    choice_bg: str
    choice_hover: str
    choice_pressed: str
    choice_border: str
    focus_border: str


_DARK = _Palette(
    bg=QColor("#11151d"),
    border=QColor("#232b3a"),
    inner_edge=QColor(255, 255, 255, 14),
    title=QColor("#f3f6fb"),
    muted=QColor("#94a3b8"),
    accent=QColor("#58a6ff"),
    gold=QColor("#f5c542"),
    shimmer_core=QColor("#f5c542"),
    glow_primary=QColor(88, 166, 255, 48),
    glow_gold=QColor(245, 197, 66, 30),
    pill_bg=QColor("#181f2c"),
    pill_border=QColor("#263145"),
    pill_text=QColor("#cbd5e1"),
    track=QColor("#1d2534"),
    btn_primary_bg="#58a6ff",
    btn_primary_fg="#0b1220",
    btn_primary_hover="#79b8ff",
    btn_primary_pressed="#3b8eea",
    btn_primary_border="#58a6ff",
    btn_secondary_bg="#181f2c",
    btn_secondary_fg="#f3f6fb",
    btn_secondary_hover="#212a3b",
    btn_secondary_pressed="#141a24",
    btn_secondary_border="#2a3447",
    btn_quiet_fg="#94a3b8",
    btn_quiet_hover_bg="#1b2332",
    btn_quiet_hover_fg="#f3f6fb",
    choice_main_bg="#162336",
    choice_main_hover="#1d2d45",
    choice_main_pressed="#121d2d",
    choice_main_border="#58a6ff",
    choice_bg="#161c27",
    choice_hover="#1d2534",
    choice_pressed="#121721",
    choice_border="#232b3a",
    focus_border="#58a6ff",
)

_LIGHT = _Palette(
    bg=QColor("#ffffff"),
    border=QColor("#e2e8f0"),
    inner_edge=QColor(255, 255, 255, 180),
    title=QColor("#0f172a"),
    muted=QColor("#64748b"),
    accent=QColor("#0067c0"),
    gold=QColor("#d97706"),
    shimmer_core=QColor("#58a6ff"),
    glow_primary=QColor(0, 103, 192, 30),
    glow_gold=QColor(245, 197, 66, 24),
    pill_bg=QColor("#f1f5f9"),
    pill_border=QColor("#e2e8f0"),
    pill_text=QColor("#475569"),
    track=QColor("#e2e8f0"),
    btn_primary_bg="#0067c0",
    btn_primary_fg="#ffffff",
    btn_primary_hover="#005aa8",
    btn_primary_pressed="#004a8c",
    btn_primary_border="#0067c0",
    btn_secondary_bg="#f8fafc",
    btn_secondary_fg="#0f172a",
    btn_secondary_hover="#f1f5f9",
    btn_secondary_pressed="#e2e8f0",
    btn_secondary_border="#cbd5e1",
    btn_quiet_fg="#64748b",
    btn_quiet_hover_bg="#f1f5f9",
    btn_quiet_hover_fg="#0f172a",
    choice_main_bg="#eff6ff",
    choice_main_hover="#e0effe",
    choice_main_pressed="#d4e8fd",
    choice_main_border="#0067c0",
    choice_bg="#f8fafc",
    choice_hover="#f1f5f9",
    choice_pressed="#e2e8f0",
    choice_border="#e2e8f0",
    focus_border="#0067c0",
)

# Public palette aliases kept for compatibility.
BACKGROUND = _DARK.bg
BORDER = _DARK.border
ACCENT = _DARK.accent
GOLD = _DARK.gold
TEXT = _DARK.title
FAINT = _DARK.muted
LIGHT_BACKGROUND = _LIGHT.bg
LIGHT_BORDER = _LIGHT.border
LIGHT_ACCENT = _LIGHT.accent
LIGHT_TEXT = _LIGHT.title
LIGHT_FAINT = _LIGHT.muted

# Leaving it: the card grows into the window (to its size and place) while
# what's on it fades and the logo grows to GROW times its size; then the
# window is shown under it and the card fades away.
GROW = 1.5
GROW_MS = 380
PAINT_MS = 80  # the window's first paint, under the card, before it fades
FADE_MS = 180
LOGO_SIZE = 118
# Where things sit, from the card's middle (it was laid out 420x300).
LOGO_MIDDLE, TITLE_TOP, PILL_TOP, MESSAGE_TOP, BAR_BOTTOM = -54, 14, 52, 84, 22
SHIMMER_S = 1.6

_win_dark_cache: bool | None = None
_running: list[QVariantAnimation] = []  # kept until they finish
_leaving: QWidget | None = None  # the card, while it grows into the window and fades
_waiting: list = []  # what waits for it to go (``after``)


def _windows_dark() -> bool | None:
    """Detect OS dark mode via Qt's styleHints or Windows registry without loading qfluentwidgets."""
    app = QApplication.instance()
    if app is not None:
        try:
            scheme = app.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Dark:
                return True
            if scheme == Qt.ColorScheme.Light:
                return False
        except AttributeError:
            pass
    global _win_dark_cache
    if _win_dark_cache is not None:
        return _win_dark_cache
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
                _win_dark_cache = value == 0
                return _win_dark_cache
        except OSError:
            pass
    return None


def _is_dark_theme() -> bool:
    """Return True when dark mode is active (qfluentwidgets if loaded, else Windows/Qt, defaulting dark)."""
    qfw = sys.modules.get("qfluentwidgets")
    if qfw is not None:
        try:
            return bool(qfw.isDarkTheme())
        except Exception:
            pass
    detected = _windows_dark()
    return True if detected is None else detected


def _palette(dark: bool | None = None) -> _Palette:
    return _DARK if (_is_dark_theme() if dark is None else dark) else _LIGHT


def _tabular_font(size_pt: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont("Segoe UI")
    font.setPointSizeF(size_pt)
    font.setWeight(weight)
    try:
        font.setFeature(QFont.Tag.fromString("tnum"), 1)
    except (AttributeError, TypeError):
        pass
    return font


def _draw_crest(
    p: QPainter, center: QPointF, size: float, logo: QPixmap, pal: _Palette, glow_opacity: float = 1.0
) -> None:
    """Paint a soft ambient radial accent/gold glow behind the cocfarm.png crest."""
    if glow_opacity > 0:
        p.save()
        p.setOpacity(p.opacity() * glow_opacity)
        outer_r = size * 1.15
        outer = QRadialGradient(center, outer_r)
        outer.setColorAt(0.0, pal.glow_primary)
        outer.setColorAt(0.55, QColor(pal.glow_primary.red(), pal.glow_primary.green(), pal.glow_primary.blue(), 12))
        outer.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(outer)
        p.drawEllipse(center, outer_r, outer_r)

        inner_r = size * 0.78
        inner = QRadialGradient(QPointF(center.x(), center.y() - size * 0.06), inner_r)
        inner.setColorAt(0.0, pal.glow_gold)
        inner.setColorAt(0.65, QColor(pal.glow_gold.red(), pal.glow_gold.green(), pal.glow_gold.blue(), 6))
        inner.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setBrush(inner)
        p.drawEllipse(center, inner_r, inner_r)
        p.restore()
    if not logo.isNull():
        p.drawPixmap(
            QRectF(center.x() - size / 2, center.y() - size / 2, size, size),
            logo,
            QRectF(logo.rect()),
        )


def _draw_version_pill(p: QPainter, center_x: float, top: float, pal: _Palette) -> None:
    """Paint a rounded tabular version badge pill centered horizontally at ``center_x``."""
    label = f"v{__version__}"
    font = _tabular_font(8.5, QFont.Weight.DemiBold)
    metrics = QFontMetricsF(font)
    pill_w = max(58.0, metrics.horizontalAdvance(label) + 22.0)
    pill_h = 21.0
    pill = QRectF(center_x - pill_w / 2, top, pill_w, pill_h)
    path = QPainterPath()
    path.addRoundedRect(pill, pill_h / 2, pill_h / 2)
    p.fillPath(path, pal.pill_bg)
    p.setPen(QPen(pal.pill_border, 1.0))
    p.drawPath(path)
    p.setPen(pal.pill_text)
    p.setFont(font)
    p.drawText(pill, Qt.AlignmentFlag.AlignCenter, label)


def _draw_shimmer_bar(p: QPainter, rect: QRectF, started: float, pal: _Palette) -> None:
    """Paint a rounded indeterminate progress track with an animated accent shimmer sweep."""
    if rect.width() <= 0 or rect.height() <= 0:
        return
    radius = rect.height() / 2
    track = QPainterPath()
    track.addRoundedRect(rect, radius, radius)
    p.save()
    p.setClipPath(track)
    p.fillRect(rect, pal.track)

    phase = ((time.monotonic() - started) % SHIMMER_S) / SHIMMER_S
    eased = 0.5 - 0.5 * math.cos(math.pi * phase)
    span = 0.44
    left_frac = -span + (1.0 + span) * eased
    x0 = rect.left() + rect.width() * left_frac
    sweep_w = rect.width() * span

    grad = QLinearGradient(x0, rect.center().y(), x0 + sweep_w, rect.center().y())
    edge = QColor(pal.accent.red(), pal.accent.green(), pal.accent.blue(), 0)
    grad.setColorAt(0.0, edge)
    grad.setColorAt(0.32, pal.accent)
    grad.setColorAt(0.50, pal.shimmer_core)
    grad.setColorAt(0.68, pal.accent)
    grad.setColorAt(1.0, edge)
    p.fillRect(QRectF(x0, rect.top(), sweep_w, rect.height()), grad)
    p.restore()


def application() -> QApplication:
    """The one QApplication (made here if the loading screen comes first)."""
    if sys.platform == "win32":
        # Own taskbar entry and icon, rather than grouping under python.exe.
        import ctypes

        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("COCFARM.App")
        except (AttributeError, OSError) as exc:  # (only the taskbar's grouping is lost)
            log.debug("Taskbar: couldn't set COCFARM's own app id: %s", exc)
    from typing import cast

    return cast(QApplication, QApplication.instance() or QApplication(sys.argv[:1]))


class _Splash(QWidget):
    """The whole screen, see-through and click-through, with the card in
    the middle: one window from start to finish, so the card can grow into
    COCFARM's without another window taking over (which flickers)."""

    def __init__(self, screen) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput,  # Tool: no taskbar entry
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setScreen(screen)
        self.setGeometry(screen.availableGeometry())
        self.start = QRectF((self.width() - WIDTH) / 2, (self.height() - HEIGHT) / 2, WIDTH, HEIGHT)
        self.end = self.start
        self.text = ""
        self.logo = QPixmap(str(LOGO))
        self.grow = self.fade = 0.0
        self.asking = False  # a question on the card (``ask``): its own layout
        self._started = time.monotonic()
        self._shimmer = QTimer(self, interval=24, timeout=self.update)
        self._shimmer.start()

    def set_grow(self, t: float) -> None:
        if self._shimmer.isActive():
            self._shimmer.stop()
        self.grow = t
        self.update()

    def set_fade(self, t: float) -> None:
        self.fade = t
        self.update()

    def closeEvent(self, event) -> None:
        self._shimmer.stop()
        super().closeEvent(event)

    def paintEvent(self, event) -> None:
        t = self.grow
        pal = _palette()
        a, b = self.start, self.end
        card = QRectF(
            a.left() + (b.left() - a.left()) * t,
            a.top() + (b.top() - a.top()) * t,
            a.width() + (b.width() - a.width()) * t,
            a.height() + (b.height() - a.height()) * t,
        )
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.setOpacity(1 - self.fade)
        path = QPainterPath()
        radius = RADIUS + (WINDOW_RADIUS - RADIUS) * t
        card_rect = card.adjusted(0.5, 0.5, -0.5, -0.5)
        path.addRoundedRect(card_rect, radius, radius)
        p.fillPath(path, pal.bg)

        # Clip interior and paint subtle top hairline edge for Fluent Pro depth.
        p.save()
        p.setClipPath(path)
        p.setPen(QPen(pal.inner_edge, 1.0))
        p.drawRoundedRect(card_rect.adjusted(1.0, 1.0, -1.0, -1.0), max(0.0, radius - 1.0), max(0.0, radius - 1.0))

        # Card content: centred, fading as the logo grows into the main window.
        x, middle, width = card.left(), card.center().y(), card.width()
        center_x = card.center().x()
        p.setOpacity(p.opacity() * (1 - t))

        if self.asking:  # the logo smaller at the top, the name & badge under it; the question below
            top = card.top()
            _draw_crest(p, QPointF(center_x, top + ASK_LOGO_TOP + ASK_LOGO / 2), ASK_LOGO, self.logo, pal, 0.85)
            title_font = QFont("Segoe UI", 18, QFont.Weight.Bold)
            title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
            p.setPen(pal.title)
            p.setFont(title_font)
            p.drawText(QRectF(x, top + ASK_TITLE_TOP, width, 32), Qt.AlignmentFlag.AlignCenter, "COCFARM")
            _draw_version_pill(p, center_x, top + ASK_VERSION_TOP, pal)
            p.setPen(QPen(pal.border, 1.0))
            p.drawLine(QPointF(x + ASK_MARGIN, top + ASK_DIVIDER_TOP),
                       QPointF(x + width - ASK_MARGIN, top + ASK_DIVIDER_TOP))
            p.restore()
            p.setPen(QPen(pal.border, 1.0))
            p.drawPath(path)
            p.end()
            return

        size = LOGO_SIZE * (1 + (GROW - 1) * t)
        _draw_crest(p, QPointF(center_x, middle + LOGO_MIDDLE), size, self.logo, pal, 1 - t)

        title_font = QFont("Segoe UI", 20, QFont.Weight.Bold)
        title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.0)
        p.setPen(pal.title)
        p.setFont(title_font)
        p.drawText(QRectF(x, middle + TITLE_TOP, width, 34), Qt.AlignmentFlag.AlignCenter, "COCFARM")

        _draw_version_pill(p, center_x, middle + PILL_TOP, pal)

        if self.text:
            p.setPen(pal.muted)
            msg_font = QFont(QApplication.font())
            msg_font.setPointSizeF(9.5)
            p.setFont(msg_font)
            p.drawText(QRectF(x + 24, middle + MESSAGE_TOP, width - 48, 22), Qt.AlignmentFlag.AlignCenter, self.text)

        bar_rect = QRectF(x + 36, card.bottom() - BAR_BOTTOM, max(0.0, width - 72), 4.0)
        _draw_shimmer_bar(p, bar_rect, self._started, pal)

        p.restore()
        p.setPen(QPen(pal.border, 1.0))
        p.drawPath(path)
        p.end()


_splash: _Splash | None = None


def show() -> QWidget | None:
    """Show the loading screen (once; later calls return the same one)."""
    global _splash
    if _splash is None:
        screen = application().primaryScreen()
        if screen is None:
            return None
        _splash = _Splash(screen)
        _splash.show()
        message("Loading…")
    return _splash


def message(text: str) -> None:
    """Say what's loading, under the logo."""
    if _splash is not None:
        _splash.text = text
        _splash.repaint()
        QApplication.processEvents()


# Asking (``ask``): the card grows to fit, its logo smaller at the top, the
# question and its choices under the name.
ASK_WIDTH, ASK_HEIGHT = 480, 390  # (the least it is)
ASK_LOGO, ASK_LOGO_TOP, ASK_TITLE_TOP, ASK_VERSION_TOP, ASK_DIVIDER_TOP, ASK_BODY_TOP = 78, 22, 108, 143, 174, 186
ASK_MARGIN = 28

_BUTTON_QSS = (
    "QPushButton {{ background: {bg}; color: {fg}; border: 1px solid {border}; border-radius: 7px;"
    " padding: 8px 20px; font: {weight} 10pt 'Segoe UI'; }}"
    " QPushButton:hover {{ background: {hover}; }}"
    " QPushButton:pressed {{ background: {pressed}; }}"
    " QPushButton:focus {{ border: 1px solid {focus}; }}"
)
# A choice with a line saying what it does: a full-width row (Windows' "command link"),
# the recommended one tinted with the accent. Its words are labels inside it.
_CHOICE_QSS = (
    "QPushButton {{ background: {bg}; border: 1px solid {border}; border-radius: 8px; }}"
    " QPushButton:hover {{ background: {hover}; }}"
    " QPushButton:pressed {{ background: {pressed}; }}"
    " QPushButton:focus {{ border: 1px solid {focus}; }}"
)
_QUIET_QSS = (
    "QPushButton {{ background: transparent; color: {fg}; border: 1px solid transparent; border-radius: 7px;"
    " padding: 6px 14px; font: 9.5pt 'Segoe UI'; }}"
    " QPushButton:hover {{ background: {hover_bg}; color: {hover_fg}; }}"
    " QPushButton:focus {{ border: 1px solid {focus}; }}"
)


def ask(text: str, buttons: list, detail: str = "") -> int | None:
    """Ask on the loading card (it takes clicks meanwhile): ``text`` and a
    faint ``detail`` under it, then the answers, the first the main one
    (Enter). An answer is its words, a button; or (words, what it does): a
    full-width choice saying so, and the plain-word answers then sit small
    at the bottom (Close). Returns the index pressed, or None when the card
    isn't showing (the caller asks some other way)."""
    from PySide6.QtGui import QRegion
    from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout

    splash = _splash
    if splash is None:
        return None
    pal = _palette()
    listed = any(isinstance(b, tuple) for b in buttons)  # choices that say what they do
    panel = QWidget(splash)
    width = ASK_WIDTH - 2 * ASK_MARGIN
    rows = QVBoxLayout(panel)
    rows.setContentsMargins(0, 0, 0, 0)
    rows.setSpacing(10)
    align = Qt.AlignmentFlag.AlignLeft if listed else Qt.AlignmentFlag.AlignCenter

    def label(words: str, colour: QColor, font: str, parent=panel, selectable: bool = True) -> QLabel:
        made = QLabel(words, parent)
        made.setWordWrap(True)
        made.setAlignment(align)
        if selectable:
            made.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        made.setStyleSheet(f"color: {colour.name()}; font: {font}; background: transparent;")
        return made

    texts = QVBoxLayout()
    texts.setSpacing(4)
    if text:
        texts.addWidget(label(text, pal.title, "600 10.5pt 'Segoe UI'" if listed else "500 10.5pt 'Segoe UI'"))
    if detail:
        texts.addWidget(label(detail, pal.muted, "9pt 'Segoe UI'"))
    rows.addLayout(texts)
    rows.addSpacing(6 if listed else 0)
    if not listed:
        rows.addStretch(1)
    chosen: list[int] = []
    loop = QEventLoop()
    made: list[QPushButton] = []

    def pressed(n: int) -> None:
        chosen.append(n)
        loop.quit()

    if listed:
        footer = QHBoxLayout()
        footer.addStretch(1)
        first_tuple = next(n for n, b in enumerate(buttons) if isinstance(b, tuple))
        for i, answer in enumerate(buttons):
            button = QPushButton(panel)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            if isinstance(answer, tuple):
                words, note = answer
                main = i == first_tuple
                button.setStyleSheet(_CHOICE_QSS.format(
                    bg=pal.choice_main_bg if main else pal.choice_bg,
                    border=pal.choice_main_border if main else pal.choice_border,
                    hover=pal.choice_main_hover if main else pal.choice_hover,
                    pressed=pal.choice_main_pressed if main else pal.choice_pressed,
                    focus=pal.focus_border,
                ))
                inside = QVBoxLayout(button)
                inside.setContentsMargins(16, 11, 16, 12)
                inside.setSpacing(2)
                for line in (label(words, pal.title, "600 10.5pt 'Segoe UI'", button, False),
                             label(note, pal.muted, "9pt 'Segoe UI'", button, False)):
                    line.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                    inside.addWidget(line)
                # (a button doesn't size itself to a layout inside it: as tall as its two lines need)
                button.setFixedHeight(inside.totalHeightForWidth(width) if inside.hasHeightForWidth()
                                      else inside.sizeHint().height())
                button.setAccessibleName(f"{words}. {note}")
                rows.addWidget(button)
            else:
                button.setText(answer)
                button.setStyleSheet(_QUIET_QSS.format(
                    fg=pal.btn_quiet_fg,
                    hover_bg=pal.btn_quiet_hover_bg,
                    hover_fg=pal.btn_quiet_hover_fg,
                    focus=pal.focus_border,
                ))
                footer.addWidget(button)
            button.clicked.connect(lambda _=False, n=i: pressed(n))
            made.append(button)
        rows.addLayout(footer)
        first = made[first_tuple]
    else:
        # Up to three side by side; more on two rows (four don't fit on one).
        per_row = len(buttons) if len(buttons) <= 3 else (len(buttons) + 1) // 2
        row = None
        for i, words in enumerate(buttons):
            if i % per_row == 0:
                if row is not None:
                    row.addStretch(1)
                    rows.addLayout(row)
                row = QHBoxLayout()
                row.addStretch(1)
            button = QPushButton(words, panel)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            main = i == 0
            button.setStyleSheet(_BUTTON_QSS.format(
                bg=pal.btn_primary_bg if main else pal.btn_secondary_bg,
                fg=pal.btn_primary_fg if main else pal.btn_secondary_fg,
                border=pal.btn_primary_border if main else pal.btn_secondary_border,
                hover=pal.btn_primary_hover if main else pal.btn_secondary_hover,
                pressed=pal.btn_primary_pressed if main else pal.btn_secondary_pressed,
                weight="600" if main else "500",
                focus=pal.focus_border,
            ))
            button.clicked.connect(lambda _=False, n=i: pressed(n))
            row.addWidget(button)
            made.append(button)
        if row is not None:
            row.addStretch(1)
            rows.addLayout(row)
        first = made[0]
    first.setDefault(True)
    for button in made:
        button.setAutoDefault(True)
    # The card: as tall as what's on it needs (never less than before).
    body = rows.totalHeightForWidth(width) if rows.hasHeightForWidth() else rows.sizeHint().height()
    height = max(ASK_HEIGHT, ASK_BODY_TOP + body + ASK_MARGIN)
    centre = splash.start.center()
    card = QRectF(centre.x() - ASK_WIDTH / 2, centre.y() - height / 2, ASK_WIDTH, height)
    kept = splash.start
    splash.start = splash.end = card
    splash.asking = True
    splash._shimmer.stop()
    panel.setGeometry(round(card.left()) + ASK_MARGIN, round(card.top()) + ASK_BODY_TOP,
                      width, round(card.height()) - ASK_BODY_TOP - ASK_MARGIN)
    # Clicks reach the card (and only the card: the rest of the screen stays usable).
    splash.setWindowFlag(Qt.WindowType.WindowTransparentForInput, False)
    splash.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, False)
    splash.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, False)
    splash.setMask(QRegion(card.toAlignedRect()))
    panel.show()
    splash.show()
    splash.raise_()
    splash.activateWindow()
    first.setFocus()
    splash.update()
    loop.exec()
    panel.hide()
    panel.deleteLater()
    splash.clearMask()
    splash.setWindowFlag(Qt.WindowType.WindowTransparentForInput, True)
    splash.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    splash.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
    splash.asking = False
    splash.start = splash.end = kept
    if not splash.grow:
        splash._shimmer.start()
    splash.show()
    splash.repaint()
    QApplication.processEvents()
    return chosen[0] if chosen else None


def _animate(duration: int, curve: QEasingCurve.Type, step, done=None, parent=None) -> None:
    anim = QVariantAnimation(parent)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setDuration(duration)
    anim.setEasingCurve(curve)
    anim.valueChanged.connect(step)

    def finished() -> None:
        if done:
            done()
        if anim in _running:
            _running.remove(anim)

    anim.finished.connect(finished)
    anim.destroyed.connect(lambda *_: _running.remove(anim) if anim in _running else None)
    _running.append(anim)
    anim.start()


def _centre(window, screen) -> None:
    """Put ``window`` in the middle of ``screen`` (where the loading screen
    was), not wherever Windows would open it; shrunk to fit a small screen."""
    if screen is None:
        return
    area = screen.availableGeometry()
    window.resize(min(window.width(), area.width()), min(window.height(), area.height()))
    shown = window.geometry()  # what's on screen: the window has no frame (Qt's frameGeometry() is off for it)
    shown.moveCenter(area.center())
    window.setGeometry(shown)


def close() -> None:
    """Leave the loading screen without a window (the program is ending)."""
    global _splash
    splash, _splash = _splash, None
    if splash is not None:
        splash._shimmer.stop()
        splash.close()


PULSE = 0.09  # the logo grows and shrinks by this much while it loads
PULSE_S = 1.2  # one breath, in seconds
FRAME_S = 1 / 40
EVENTS_S = 0.5  # while it loads, Windows' messages are handled this often
REVEAL_GROW = 5.0  # loaded: the logo grows to this many times its size as the window shows through
REVEAL_MS = 450


class Overlay(QWidget):
    """A window covered while another farm's window is built: the logo in
    the middle, breathing. The build holds the window's thread, so it calls
    :meth:`tick` as it goes to keep the logo moving. :meth:`reveal` then
    grows the logo while the cover fades, showing the window under it."""

    def __init__(self, window: QWidget, dark: bool | None = None, text: str = "", scale: float = 1.0) -> None:
        super().__init__(window)
        self.dark = _is_dark_theme() if dark is None else bool(dark)
        self.text, self.base = text, scale
        self.logo = QPixmap(str(LOGO))
        self.started = time.monotonic()
        self.last_frame = self.last_events = 0.0
        self.revealing = 0.0  # 0: loading (breathing); up to 1: fully shown through
        # Covers it all while loading: nothing under it is drawn again for each frame.
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setGeometry(window.rect())
        window.installEventFilter(self)  # follows the window's size (maximized as it shows)
        self.timer = QTimer(self, interval=16, timeout=self.update)  # breathes between ticks too
        self.timer.start()
        self.raise_()
        self.show()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.parent() and event.type() == QEvent.Type.Resize:
            self.setGeometry(obj.rect())
        return False

    def scale(self) -> float:
        """The logo's size now, as a share of LOGO_SIZE."""
        if self.revealing:
            return self.base
        breath = math.sin(2 * math.pi * (time.monotonic() - self.started) / PULSE_S)
        return self.base * (1 + PULSE * breath)

    def tick(self) -> None:
        """Draw the next frame, if it's time: called while the window is built."""
        now = time.monotonic()
        if now - self.last_frame < FRAME_S:
            return
        self.last_frame = now
        self.repaint()  # just the cover, at once: handling every waiting event would slow the build
        if now - self.last_events >= EVENTS_S:  # so Windows doesn't call COCFARM "Not responding"
            self.last_events = now
            # Not the mouse or keyboard: a click now would reach a half-made page.
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def reveal(self) -> None:
        """Grow the logo away and fade the cover, showing the window."""
        self.timer.stop()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)  # the window is usable at once
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, False)  # see-through as it fades
        self.base = self.scale()
        self.revealing = 1e-6

        def step(t: float) -> None:
            self.revealing = max(t, 1e-6)
            self.update()

        def done() -> None:
            self.hide()
            self.deleteLater()

        _animate(REVEAL_MS, QEasingCurve.Type.InOutCubic, step, done, parent=self)

    def paintEvent(self, event) -> None:
        t = self.revealing
        pal = _palette(self.dark)
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.setOpacity(1 - t)
        p.fillRect(self.rect(), pal.bg)
        middle = self.rect().center()
        size = LOGO_SIZE * self.scale() * (1 + (REVEAL_GROW - 1) * t)
        p.setOpacity(1 - t * t)  # the logo stays a moment longer than the cover
        _draw_crest(p, QPointF(middle.x(), middle.y() - 20), size, self.logo, pal, 1 - t)
        if self.text and not t:
            p.setOpacity(1)
            p.setPen(pal.muted)
            msg_font = QFont(QApplication.font())
            msg_font.setPointSizeF(9.5)
            p.setFont(msg_font)
            text_y = middle.y() + LOGO_SIZE / 2 + 8
            p.drawText(QRectF(24, text_y, max(0.0, self.width() - 48), 24), Qt.AlignmentFlag.AlignCenter, self.text)
            bar_w = min(220.0, max(120.0, self.width() * 0.28))
            _draw_shimmer_bar(
                p,
                QRectF(middle.x() - bar_w / 2, text_y + 30, bar_w, 3.5),
                self.started,
                pal,
            )
        p.end()


def finish(window) -> None:
    """Show ``window`` and leave the loading screen: the card grows into
    the window, which is then shown under it, and fades away."""
    global _splash, _leaving
    splash, _splash = _splash, None
    if splash is None:
        _centre(window, QApplication.primaryScreen())
        window.show()
        return
    splash._shimmer.stop()
    _leaving = splash
    # Shown unseen first: its first show takes a moment, lays it out and
    # settles its size, which the card then grows to.
    window.setWindowOpacity(0.0)
    window.show()
    QApplication.processEvents()
    _centre(window, splash.screen())
    QApplication.processEvents()
    splash.end = QRectF(window.geometry().translated(-splash.geometry().topLeft()))

    def grown() -> None:
        window.setWindowOpacity(1.0)  # under the card (it stays on top), which covers it now

        def gone() -> None:
            splash.close()
            splash.deleteLater()
            _gone()

        QTimer.singleShot(PAINT_MS, lambda: _animate(FADE_MS, QEasingCurve.Type.OutQuad, splash.set_fade, gone))

    _animate(GROW_MS, QEasingCurve.Type.OutCubic, splash.set_grow, grown)


def leaving() -> bool:
    """True while the card grows into the window and fades: work on the
    window's thread then stalls it (it pauses on screen), so it waits."""
    return _leaving is not None


def after(do) -> None:
    """``do()`` once the card has gone: now if it has, else just after."""
    if _leaving is None:
        do()
    else:
        _waiting.append(do)


def _gone() -> None:
    global _leaving
    _leaving = None
    waiting, _waiting[:] = list(_waiting), []
    for do in waiting:  # one at a time: the window can paint between them
        def run(do=do):
            try:
                do()
            except RuntimeError:  # (its window was deleted meanwhile)
                pass

        QTimer.singleShot(0, run)
